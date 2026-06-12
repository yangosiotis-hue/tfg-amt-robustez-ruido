"""Evalua el baseline (Kong et al. 2021) sobre el TEST SET DEGRADADO por capas.

Lee `test_set_degraded/metadata.csv` (versión por capas: clean / puro / comp),
aplica `KongBaselineModel.predict` a cada fila via `TestSetEvaluator` y guarda:

  - outputs/baseline_results_degraded.csv         DataFrame crudo
  - reports/baseline_degraded/                    tablas por condicion +
                                                    pivot escenario x SNR +
                                                    figuras F1-vs-SNR

Para los audios variant='comp' calcula adicionalmente F1 condicional por
solape con los transitorios documentados en `transit_info`. Esto aísla el
efecto local de los transitorios del F1 promedio sobre los 60 s.

Tiempo esperado en CPU: ~4-5 h (264 audios x 60 s x RTF~1.0-1.5).
Lanzar en background. Logs en outputs/baseline_degraded.log.

Uso:
    venv\\Scripts\\python.exe scripts\\experiments\\evaluate_baseline_degraded.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from scripts.evaluation.test_set_evaluator import TestSetEvaluator
from scripts.models.baseline_kong import KongBaselineModel


TEST_SET_DIR = PROJECT_ROOT / "test_set_degraded"
METADATA_CSV = TEST_SET_DIR / "metadata.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RESULTS_CSV = OUTPUTS_DIR / "baseline_results_degraded.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "baseline_degraded"


def _build_predict_fn(model: KongBaselineModel):
    """Envuelve model.predict para medir tiempos y dejar log incremental."""
    counter = {"n": 0, "t_total": 0.0, "audio_s": 0.0}

    def predict(audio_path: str) -> dict:
        t0 = time.time()
        notes = model.predict(audio_path)
        dt = time.time() - t0
        counter["n"] += 1
        counter["t_total"] += dt
        # Audios del test set son siempre 60s.
        counter["audio_s"] += 60.0
        rtf = dt / 60.0
        rtf_mean = counter["t_total"] / counter["audio_s"]
        print(f"    pred {counter['n']:>3d}: {dt:6.1f}s  (RTF inst={rtf:.3f}x, medio={rtf_mean:.3f}x)",
              flush=True)
        return notes

    predict.counter = counter
    return predict


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa un checkpoint (formato Kong) sobre el test set degradado."
    )
    parser.add_argument("--checkpoint", default=None,
                        help="Checkpoint a evaluar (.pth formato Kong). "
                             "None = baseline Kong por defecto.")
    parser.add_argument("--output-csv", default=str(RESULTS_CSV),
                        help="Ruta del CSV de resultados.")
    parser.add_argument("--model-label", default="kong_baseline",
                        help="Etiqueta del modelo (para CSV y reporte).")
    parser.add_argument("--report-dir", default=str(REPORT_DIR),
                        help="Directorio de reportes.")
    parser.add_argument("--test-set-dir", default=str(TEST_SET_DIR),
                        help="Directorio del banco de test (por defecto test_set_degraded).")
    parser.add_argument("--metadata-csv", default=None,
                        help="CSV de metadata (por defecto <test-set-dir>/metadata.csv).")
    args = parser.parse_args()
    test_set_dir = Path(args.test_set_dir)
    metadata_csv = Path(args.metadata_csv) if args.metadata_csv else test_set_dir / "metadata.csv"
    out_csv = Path(args.output_csv)
    report_dir = Path(args.report_dir)

    if not metadata_csv.is_file():
        print(f"[ERROR] No existe {metadata_csv}.")
        return 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(f"EVAL '{args.model_label}' - test set DEGRADADO")
    print("=" * 76)
    print(f"  test_set_dir: {test_set_dir}")
    print(f"  metadata:     {metadata_csv}")
    print(f"  checkpoint:   {args.checkpoint or '(baseline Kong por defecto)'}")
    print(f"  results CSV:  {out_csv}")
    print(f"  report dir:   {report_dir}")

    print("\nCargando modelo...")
    t0 = time.time()
    model = KongBaselineModel(checkpoint_path=args.checkpoint)
    print(f"  device: {model.device}  load time: {time.time() - t0:.2f}s")

    evaluator = TestSetEvaluator(
        test_set_dir=str(test_set_dir),
        test_metadata_csv=str(metadata_csv),
    )
    print(f"  metadata cargado: {len(evaluator.metadata)} filas")

    predict_fn = _build_predict_fn(model)

    print("\nEvaluando (verbose, log por fila)...")
    t0 = time.time()
    df = evaluator.evaluate_model(
        model_predict_fn=predict_fn,
        model_name=args.model_label,
        verbose=True,
    )
    elapsed = time.time() - t0
    print(f"\nEvaluacion terminada en {elapsed/60:.1f} min ({elapsed:.1f}s).")

    df.to_csv(out_csv, index=False)
    print(f"  CSV guardado: {out_csv}")

    # Reporte completo.
    generated = evaluator.generate_report(
        results_df=df, output_dir=str(report_dir), model_label=args.model_label
    )
    print("\nReporte generado:")
    for k, v in generated.items():
        try:
            shown = Path(v).relative_to(PROJECT_ROOT)
        except ValueError:
            shown = Path(v)
        print(f"  {k}: {shown}")

    # --- Resumen impreso ---
    print("\n" + "=" * 76)
    print("RESUMEN")
    print("=" * 76)

    # Global
    valid = df.dropna(subset=["note_f1"])
    print(f"  filas evaluadas: {len(valid)}/{len(df)}")
    print(f"  errores:         {int(df['error'].astype(str).str.len().gt(0).sum())}")
    print(f"  note F1 global:  mean={valid['note_f1'].mean():.4f}  "
          f"std={valid['note_f1'].std():.4f}  median={valid['note_f1'].median():.4f}")

    # Separar por variant si la columna está (test set por capas).
    if "variant" in df.columns:
        print("\n  Note F1 por variant:")
        by_var = valid.groupby("variant")["note_f1"].agg(["mean", "std", "count"]).round(4)
        print(by_var.to_string())

    # Pivot escenario × SNR, separado por variant si aplica.
    if "escenario" in df.columns and "snr_db" in df.columns:
        deg = valid[valid["escenario"] != "clean"]
        if "variant" in df.columns:
            for variant in sorted(deg["variant"].unique()):
                sub = deg[deg["variant"] == variant]
                pivot = (
                    sub.groupby(["escenario", "snr_db"])["note_f1"]
                    .mean()
                    .unstack("snr_db")
                    .round(4)
                )
                print(f"\n  Pivot note F1 (escenario x SNR) — variant={variant}:")
                print(pivot.to_string())
        else:
            pivot = (
                deg.groupby(["escenario", "snr_db"])["note_f1"]
                .mean()
                .unstack("snr_db")
                .round(4)
            )
            print("\n  Pivot note F1 (escenario x SNR):")
            print(pivot.to_string())

    # Clean only.
    clean_rows = valid[valid["escenario"] == "clean"]
    if len(clean_rows) > 0:
        print(f"\n  clean (n={len(clean_rows)}): "
              f"note F1 = {clean_rows['note_f1'].mean():.4f}")

    # F1 condicional por solape con transitorios (solo variant=comp tendrá valores).
    if "f1_overlap_transit" in df.columns:
        cond_rows = valid.dropna(subset=["f1_overlap_transit", "f1_no_overlap_transit"])
        if len(cond_rows) > 0:
            print("\n  F1 condicional por solape con transitorios "
                  f"(n={len(cond_rows)} audios con transit):")
            mean_over = cond_rows["f1_overlap_transit"].mean()
            mean_no   = cond_rows["f1_no_overlap_transit"].mean()
            mean_delta = cond_rows["delta_f1_transit"].mean()
            print(f"    notas SOLAPADAS con transit: F1 = {mean_over:.4f}")
            print(f"    notas NO solapadas:          F1 = {mean_no:.4f}")
            print(f"    delta medio (overlap - no):  {mean_delta:+.4f}  "
                  f"(negativo = transitorios degradan localmente)")

            # Tambien por escenario.
            if "escenario" in df.columns:
                by_scen = (
                    cond_rows.groupby("escenario")[
                        ["f1_overlap_transit", "f1_no_overlap_transit", "delta_f1_transit"]
                    ]
                    .mean()
                    .round(4)
                )
                print("\n  F1 condicional por escenario:")
                print(by_scen.to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
