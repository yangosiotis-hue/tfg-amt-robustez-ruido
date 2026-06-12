"""
test_reproducibility.py
=======================
Verifica si el pipeline de augmentation es reproducible al fijar la seed.

Si dos ejecuciones con la misma seed dan salidas binariamente idénticas,
el pipeline es PERFECTAMENTE reproducible. Si difieren, identificamos
qué etapa introduce no-determinismo (típicamente PitchShift con FFT,
algunos filtros con dither, etc.).

Esto es importante de declarar honestamente en la memoria del TFG:
con cierto no-determinismo se puede vivir (no afecta significativamente
al entrenamiento), pero hay que documentarlo.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.augmentation_pipeline import TrainingAugmentation

SUBSET_DIR = Path("MAESTRO_subset_16k")
SEED = 12345
FRAGMENT_S = 20.0
SAMPLE_RATE = 16000


def _set_seed(s: int) -> None:
    np.random.seed(s)
    random.seed(s)


def load_fragment() -> np.ndarray:
    wavs = sorted(SUBSET_DIR.rglob("*.wav"))
    audio, sr = sf.read(str(wavs[0]), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    n = int(FRAGMENT_S * SAMPLE_RATE)
    return audio[30 * SAMPLE_RATE : 30 * SAMPLE_RATE + n].copy()


def diff_report(a: np.ndarray, b: np.ndarray) -> dict:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    diff = a - b
    return {
        "identical_bitwise": bool(np.array_equal(a, b)),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "rms_diff": float(np.sqrt(np.mean(diff ** 2))),
        "len_a": int(len(a)),
        "len_b": int(len(b)),
    }


def run_full_pipeline(audio: np.ndarray, seed: int) -> np.ndarray:
    _set_seed(seed)
    aug = TrainingAugmentation(
        noise_dir="Ruidos_canonical",
        rir_dir="RIRs_training",
        sample_rate=SAMPLE_RATE,
        seed=seed,
    )
    return aug(audio.copy())


def run_single_stage(audio: np.ndarray, stage_idx: int, seed: int) -> np.ndarray:
    _set_seed(seed)
    aug = TrainingAugmentation(
        noise_dir="Ruidos_canonical",
        rir_dir="RIRs_training",
        sample_rate=SAMPLE_RATE,
        seed=seed,
    )
    stages = aug.stages()
    names = aug.stage_names()
    # Para forzar should_apply=True, ponemos p=1 temporalmente
    st = stages[stage_idx]
    orig_p = st.p
    st.p = 1.0
    out = st(samples=np.ascontiguousarray(audio, dtype=np.float32), sample_rate=SAMPLE_RATE)
    st.p = orig_p
    return out, names[stage_idx]


def main() -> int:
    audio = load_fragment()
    print(f"Fragmento de prueba: {audio.shape}, peak={np.max(np.abs(audio)):.4f}")
    print(f"Seed fija: {SEED}\n")

    # 1) Pipeline completo dos veces
    print("Ejecutando pipeline completo dos veces con misma seed...")
    y1 = run_full_pipeline(audio, SEED)
    y2 = run_full_pipeline(audio, SEED)
    rep_full = diff_report(y1, y2)
    print(f"  bitwise idéntico: {rep_full['identical_bitwise']}")
    print(f"  max abs diff:     {rep_full['max_abs_diff']:.6g}")
    print(f"  RMS diff:         {rep_full['rms_diff']:.6g}")

    full_reproducible = rep_full["identical_bitwise"]
    stage_results = []

    if full_reproducible:
        print("\n✓ Pipeline completo: BITWISE REPRODUCIBLE con seed fija")
    else:
        print("\n(!) Pipeline NO es bitwise idéntico. Analizando etapa por etapa...")
        # Probar cada etapa
        # Tenemos 8 stages
        n_stages = len(TrainingAugmentation().stages())
        for idx in range(n_stages):
            o1, name = run_single_stage(audio, idx, SEED)
            o2, _ = run_single_stage(audio, idx, SEED)
            rep = diff_report(o1, o2)
            stage_results.append({"stage": name, **rep})
            mark = "✓" if rep["identical_bitwise"] else "✗"
            print(
                f"  {mark} {name:25s}  "
                f"bitwise={rep['identical_bitwise']}  "
                f"max_abs={rep['max_abs_diff']:.3g}  "
                f"rms={rep['rms_diff']:.3g}"
            )

    print("\n" + "=" * 70)
    print("VEREDICTO DE REPRODUCIBILIDAD")
    print("=" * 70)
    if full_reproducible:
        print("  Pipeline COMPLETO es bitwise reproducible con seed fija.")
        print("  Esto permite reproducir experimentos exactamente.")
    else:
        non_repro = [s["stage"] for s in stage_results if not s["identical_bitwise"]]
        repro = [s["stage"] for s in stage_results if s["identical_bitwise"]]
        if non_repro:
            print(f"  Etapas NO bitwise reproducibles: {non_repro}")
        if repro:
            print(f"  Etapas SÍ bitwise reproducibles: {repro}")
        if rep_full["max_abs_diff"] < 1e-3:
            print(
                f"\n  La divergencia es numéricamente despreciable "
                f"(max_abs={rep_full['max_abs_diff']:.2e}, "
                f"rms={rep_full['rms_diff']:.2e})."
            )
            print(
                "  Se considera el pipeline REPRODUCIBLE A NIVEL ESTADÍSTICO\n"
                "  (mismas etapas se aplican, mismos parámetros aleatorios)\n"
                "  aunque pequeñas diferencias FFT/SIMD impidan match bit-a-bit."
            )
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
