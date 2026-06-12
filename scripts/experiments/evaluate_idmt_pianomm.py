"""
evaluate_idmt_pianomm.py
========================
Validacion en grabaciones REALES: evalua baseline / Modelo 1b / Modelo 4 sobre
IDMT-PIANO-MM (Abesser et al., 2021), 432 grabaciones reales de 9 piezas en 8
salas con 6 dispositivos (3 moviles, 2 tablets, 1 par de microfonos de estudio).

Reutiliza la MISMA metrica que el resto del TFG: note F1 (mir_eval, tol. 50 ms)
via TestSetEvaluator + midi_to_notes + evaluate_all_metrics. La unica novedad es
el mapeo del dataset al esquema generico del evaluador.

Verificado empiricamente (inspect_idmt_midi.py): el MIDI y el audio comparten
origen de tiempos (desfase audio-MIDI <= 0,4 s, que es cola de reverberacion tras
la ultima nota). Por tanto NO se aplica alineacion. Un eventual retardo A/D
constante afectaria por igual a los tres modelos, de modo que la COMPARACION
(Modelo 4 vs control) queda en cualquier caso sin sesgo.

Salidas en el directorio de evaluación configurado (results_idmt_*.csv).

Uso:
    python scripts/experiments/evaluate_idmt_pianomm.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scripts.evaluation.test_set_evaluator import TestSetEvaluator
from scripts.models.baseline_kong import KongBaselineModel
from scripts.config import EVAL_DIR, M1B_CKPT, M2_CKPT, IDMT_ROOT

OUT = EVAL_DIR
M1B = str(M1B_CKPT)
M4 = str(M2_CKPT)

# (etiqueta, checkpoint | None=baseline Kong por defecto)
JOBS = [
    ("baseline", None),
    ("1b", M1B),
    ("4", M4),
]

NAME_RE = re.compile(r"ROOM_(.+?)_MUS_(.+?)_DEV_(.+?)\.wav$")
# Familias de dispositivo para el desglose movil vs estudio.
PHONES = {"iphone", "redmi", "lg"}
TABLETS = {"ipad", "amazon"}


def build_metadata() -> Path:
    """Construye metadata_idmt.csv mapeando IDMT al esquema del evaluador."""
    audio_dir = IDMT_ROOT / "audio"
    midi_dir = IDMT_ROOT / "midi"
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"No existe {audio_dir}. Descomprime el zip primero.")

    rows, missing = [], []
    for wav in sorted(audio_dir.glob("*.wav")):
        m = NAME_RE.search(wav.name)
        if not m:
            continue
        room, music, device = m.groups()
        midi_rel = f"midi/ROOM_{room}_MUS_{music}.mid"
        if not (midi_dir / f"ROOM_{room}_MUS_{music}.mid").is_file():
            missing.append(wav.name)
            continue
        if device in PHONES:
            family = "phone"
        elif device in TABLETS:
            family = "tablet"
        else:
            family = "studio_mic"
        rows.append({
            "piece_id": f"{room}_{music}",
            "condition_id": device,
            "audio_path": f"audio/{wav.name}",
            "midi_path": midi_rel,
            "room": room,
            "music": music,
            "device": device,
            "device_family": family,
        })

    if missing:
        print(f"[AVISO] {len(missing)} audios sin MIDI emparejado (se omiten): {missing[:5]} ...")
    meta = pd.DataFrame(rows)
    meta_csv = IDMT_ROOT / "metadata_idmt.csv"
    meta.to_csv(meta_csv, index=False)
    print(f"  metadata: {len(meta)} grabaciones  ->  {meta_csv}")
    print(f"  piezas={meta['music'].nunique()}  salas={meta['room'].nunique()}  "
          f"dispositivos={sorted(meta['device'].unique())}")
    return meta_csv


def build_predict_fn(model: KongBaselineModel):
    counter = {"n": 0, "t": 0.0}

    def predict(audio_path: str) -> dict:
        t0 = time.time()
        notes = model.predict(audio_path)
        dt = time.time() - t0
        counter["n"] += 1
        counter["t"] += dt
        print(f"    pred {counter['n']:>3d}/432: {dt:5.1f}s "
              f"(medio={counter['t']/counter['n']:.1f}s)", flush=True)
        return notes

    return predict


def run_one(label: str, checkpoint, meta_csv: Path) -> pd.DataFrame:
    out_csv = OUT / f"results_idmt_{label}.csv"
    if out_csv.is_file() and out_csv.stat().st_size > 1000:
        print(f"#  SALTANDO {label}: ya existe {out_csv}")
        return pd.read_csv(out_csv)

    print("\n" + "#" * 70)
    print(f"#  EVAL IDMT-PIANO-MM: {label}  (checkpoint={checkpoint or 'baseline Kong'})")
    print("#" * 70)
    model = KongBaselineModel(checkpoint_path=checkpoint)
    print(f"  device: {model.device}")
    evaluator = TestSetEvaluator(test_set_dir=str(IDMT_ROOT), test_metadata_csv=str(meta_csv))
    df = evaluator.evaluate_model(model_predict_fn=build_predict_fn(model),
                                  model_name=f"idmt_{label}", verbose=False)
    df.to_csv(out_csv, index=False)
    valid = df.dropna(subset=["note_f1"])
    print(f"\n  {label}: note F1 global = {valid['note_f1'].mean():.4f} (n={len(valid)})")
    print("  por familia de dispositivo:")
    print(valid.groupby("device_family")["note_f1"].mean().round(4).to_string())
    return df


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 76)
    print("VALIDACION EN GRABACIONES REALES - IDMT-PIANO-MM")
    print("=" * 76)
    meta_csv = build_metadata()

    results = {}
    for label, ckpt in JOBS:
        results[label] = run_one(label, ckpt, meta_csv)

    # Resumen comparativo si estan los tres
    print("\n" + "=" * 76)
    print("RESUMEN COMPARATIVO (note F1)")
    print("=" * 76)
    for label, _ in JOBS:
        v = results[label].dropna(subset=["note_f1"])
        print(f"\n--- {label} --- global={v['note_f1'].mean():.4f}")
        print(v.groupby("device")["note_f1"].mean().round(4).sort_values(ascending=False).to_string())

    if all(k in results for k in ("1b", "4")):
        a = results["1b"].set_index(["piece_id", "condition_id"])["note_f1"]
        b = results["4"].set_index(["piece_id", "condition_id"])["note_f1"]
        joined = pd.DataFrame({"m1b": a, "m4": b}).dropna()
        delta = joined["m4"] - joined["m1b"]
        print("\n" + "-" * 60)
        print(f"Modelo 4 vs control 1b en grabaciones reales:")
        print(f"  media 1b={joined['m1b'].mean():.4f}  media 4={joined['m4'].mean():.4f}  "
              f"delta={delta.mean():+.4f}")
        print(f"  el 4 gana en {int((delta > 0).sum())}/{len(delta)} grabaciones "
              f"({100*(delta>0).mean():.0f}%)")
        try:
            from scipy.stats import wilcoxon
            if delta.abs().sum() > 0:
                stat, p = wilcoxon(joined["m4"], joined["m1b"])
                print(f"  Wilcoxon pareado: p = {p:.2e}")
        except Exception:
            pass
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
