"""
evaluate_modelo2_degraded.py
============================
Modelo 2: Demucs (htdemucs) como preprocesado + Kong baseline (sin afinar),
sobre el test set degradado. Para cada audio: denoise con Demucs -> predecir con
Kong. Mismo pipeline de evaluación que los demás modelos (TestSetEvaluator).

Salida en el directorio de evaluación configurado (results_modelo2_6s.csv).

Uso (necesita demucs instalado y pesos htdemucs en caché):
    python scripts/experiments/evaluate_modelo2_degraded.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.test_set_evaluator import TestSetEvaluator
from scripts.models.baseline_kong import KongBaselineModel
from scripts.preprocessing.demucs_denoise import denoise_audio
from scripts.config import EVAL_DIR

TEST_SET_DIR = PROJECT_ROOT / "test_set_degraded"
METADATA_CSV = TEST_SET_DIR / "metadata.csv"
OUT_CSV = EVAL_DIR / "results_modelo2_6s.csv"
REPORT_DIR = EVAL_DIR / "report_modelo2_6s"
VARIANT = "htdemucs_6s"


def main() -> int:
    print("=" * 76)
    print("EVAL Modelo 2 (Demucs htdemucs + Kong baseline) - test set DEGRADADO")
    print("=" * 76)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model = KongBaselineModel()                       # Kong baseline, sin afinar
    print(f"  device Kong: {model.device}")
    evaluator = TestSetEvaluator(test_set_dir=str(TEST_SET_DIR),
                                 test_metadata_csv=str(METADATA_CSV))
    print(f"  metadata: {len(evaluator.metadata)} filas")

    counter = {"n": 0, "t": 0.0}

    def predict(audio_path: str) -> dict:
        t0 = time.time()
        denoised = denoise_audio(audio_path, variant=VARIANT, out_sr=16000)
        notes = model.predict_from_audio(denoised, sample_rate=16000)
        dt = time.time() - t0
        counter["n"] += 1
        counter["t"] += dt
        print(f"    pred {counter['n']:>3d}/400: {dt:5.1f}s "
              f"(Demucs+Kong, medio={counter['t']/counter['n']:.1f}s)", flush=True)
        return notes

    df = evaluator.evaluate_model(model_predict_fn=predict,
                                  model_name="modelo_2_demucs", verbose=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nCSV guardado: {OUT_CSV}")
    evaluator.generate_report(results_df=df, output_dir=str(REPORT_DIR),
                              model_label="modelo_2_demucs")
    valid = df.dropna(subset=["note_f1"])
    print(f"\nNote F1 global modelo_2: {valid['note_f1'].mean():.4f}  (n={len(valid)})")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
