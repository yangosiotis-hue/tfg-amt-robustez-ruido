"""Evalúa el baseline (Kong et al. 2021) en las 8 piezas limpias del subset.

Es la primera evaluación end-to-end del proyecto: confirma que
  (1) el wrapper del modelo funciona,
  (2) el sistema de evaluación funciona,
  (3) las dos cosas se conectan bien.

Resultados se guardan en:
  - `outputs/baseline_results_clean.csv` (una fila por pieza + resumen)
  - `outputs/baseline_predictions/<piece_id>_pred.mid` (MIDI predicho)

Uso:
    venv\Scripts\python.exe scripts\experiments\evaluate_baseline_clean.py
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.format_converters import midi_to_notes
from scripts.evaluation.metrics import evaluate_all_metrics
from scripts.models.baseline_kong import KongBaselineModel


SUBSET_DIR = PROJECT_ROOT / "MAESTRO_subset_16k"
SUBSET_META = SUBSET_DIR / "subset_metadata_16k.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "baseline_predictions"
RESULTS_CSV = OUTPUTS_DIR / "baseline_results_clean.csv"


def _piece_id_from_audio(audio_rel: str) -> str:
    """De '2013/ORIG-MIDI_..._wav--3.wav' a un id corto y filesystem-safe."""
    name = Path(audio_rel).stem
    # Trim very long names a bit for readability.
    return name[:80]


def main() -> int:
    if not SUBSET_META.is_file():
        print(f"[ERROR] No existe {SUBSET_META}")
        return 1

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(SUBSET_META)
    print(f"Subset: {len(meta)} piezas, total {meta['duration_after_resample_s'].sum() / 60:.1f} min de audio")

    print("\nLoading KongBaselineModel...")
    t0 = time.time()
    model = KongBaselineModel()
    print(f"  device: {model.device}  load time: {time.time() - t0:.2f}s")

    rows = []
    total_infer_time = 0.0
    total_audio_s = 0.0

    for i, row in meta.iterrows():
        audio_rel = row["audio_filename"]
        midi_rel = row["midi_filename"]
        audio_path = SUBSET_DIR / audio_rel
        midi_path = SUBSET_DIR / midi_rel
        duration_s = float(row["duration_after_resample_s"])

        piece_id = _piece_id_from_audio(audio_rel)
        title = f"{row['canonical_composer']} - {row['canonical_title']}"

        print(f"\n[{i+1}/{len(meta)}] {title}")
        print(f"  audio: {audio_rel}  ({duration_s:.1f}s)")

        if not audio_path.is_file():
            print(f"  [SKIP] audio file not found: {audio_path}")
            continue
        if not midi_path.is_file():
            print(f"  [SKIP] midi file not found: {midi_path}")
            continue

        # Inferencia.
        midi_out = PREDICTIONS_DIR / f"{piece_id}_pred.mid"
        t0 = time.time()
        est_notes = model.predict_to_midi(str(audio_path), str(midi_out))
        infer_time = time.time() - t0
        total_infer_time += infer_time
        total_audio_s += duration_s
        rtf = infer_time / duration_s

        # Ground truth.
        ref_notes = midi_to_notes(str(midi_path))

        # Métricas.
        res = evaluate_all_metrics(ref_notes, est_notes)
        summary = res["summary"]

        n_ref = len(ref_notes["intervals"])
        n_est = len(est_notes["intervals"])

        print(f"  infer: {infer_time:.1f}s  RTF={rtf:.3f}x  "
              f"notes ref/est: {n_ref}/{n_est}")
        print(f"  note F1={summary['note_f1']:.4f}  "
              f"offset F1={summary['note_offset_f1']:.4f}  "
              f"vel F1={summary['note_velocity_f1']:.4f}")

        rows.append({
            "piece_id": piece_id,
            "composer": row["canonical_composer"],
            "title": row["canonical_title"],
            "year": int(row["year"]),
            "duration_s": round(duration_s, 2),
            "n_ref_notes": n_ref,
            "n_est_notes": n_est,
            "note_f1": round(summary["note_f1"], 5),
            "note_precision": round(res["note"]["precision"], 5),
            "note_recall": round(res["note"]["recall"], 5),
            "note_offset_f1": round(summary["note_offset_f1"], 5),
            "note_velocity_f1": round(summary["note_velocity_f1"], 5),
            "frame_f1": "",   # no calculamos frame F1 (requeriría rolls)
            "infer_time_s": round(infer_time, 2),
            "rtf": round(rtf, 4),
            "audio_rel": audio_rel,
        })

    if not rows:
        print("[ERROR] No se evaluó ninguna pieza.")
        return 2

    df = pd.DataFrame(rows)

    # Estadísticas globales por columna numérica de F1.
    print("\n" + "=" * 76)
    print("RESULTADOS BASELINE (Kong et al. 2021) — 8 piezas limpias del subset")
    print("=" * 76)
    print(df[["piece_id", "n_ref_notes", "note_f1", "note_offset_f1", "note_velocity_f1"]].to_string(index=False))

    print("\nEstadísticas globales (mean ± std, min, max):")
    for col in ["note_f1", "note_offset_f1", "note_velocity_f1"]:
        v = df[col].astype(float)
        print(f"  {col:>20s}: {v.mean():.4f} ± {v.std():.4f}   median={v.median():.4f}   "
              f"min={v.min():.4f}   max={v.max():.4f}")

    print(f"\nTotal: {total_audio_s/60:.1f} min de audio en {total_infer_time/60:.1f} min de CPU "
          f"(RTF medio {total_infer_time/total_audio_s:.3f}x)")

    df.to_csv(RESULTS_CSV, index=False)
    print(f"\nCSV guardado en: {RESULTS_CSV.relative_to(PROJECT_ROOT)}")
    print(f"MIDIs predichos en: {PREDICTIONS_DIR.relative_to(PROJECT_ROOT)}/")

    # Sanity check final.
    mean_f1 = float(df["note_f1"].mean())
    if mean_f1 < 0.85:
        print(f"\n[WARN] Note F1 promedio = {mean_f1:.3f} < 0.85 — revisar wrapper/formato.")
        return 3
    print(f"\nOK: Note F1 promedio = {mean_f1:.4f} (objetivo > 0.85, esperado ~0.95).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
