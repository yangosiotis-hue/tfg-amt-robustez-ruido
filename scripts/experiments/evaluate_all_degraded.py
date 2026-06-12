"""
evaluate_all_degraded.py
========================
Corre las TRES evaluaciones sobre el test set degradado, secuencialmente en la
misma GPU (mismo pipeline → comparación limpia):
  1. baseline_kong  (checkpoint original de Kong, sin afinar)
  2. modelo_1b      (fine-tuning sin augmentation, control)
  3. modelo_4       (fine-tuning con augmentation, propuesta)

Requiere que existan los checkpoints fusionados (formato Kong); sus rutas se
configuran en scripts/config.py (o mediante variables de entorno). Crear con
merge_finetuned_checkpoint.py.

Salidas en el directorio de evaluación configurado (results_*.csv).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import EVAL_DIR, M1B_CKPT, M2_CKPT

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "evaluate_baseline_degraded.py")
PY = sys.executable
OUT = str(EVAL_DIR)
M1B = str(M1B_CKPT)
M4 = str(M2_CKPT)

# (checkpoint | None=baseline, csv de salida, etiqueta, dir de reporte)
JOBS = [
    (None, f"{OUT}/results_baseline.csv", "baseline_kong", f"{OUT}/report_baseline"),
    (M1B,  f"{OUT}/results_1b.csv",       "modelo_1b",     f"{OUT}/report_1b"),
    (M4,   f"{OUT}/results_4.csv",        "modelo_4",      f"{OUT}/report_4"),
]

os.makedirs(OUT, exist_ok=True)

for ckpt, out_csv, label, report in JOBS:
    if os.path.exists(out_csv) and os.path.getsize(out_csv) > 1000:
        print(f"\n#  SALTANDO {label}: ya existe {out_csv}", flush=True)
        continue
    print("\n" + "#" * 70, flush=True)
    print(f"#  EVALUANDO: {label}", flush=True)
    print("#" * 70, flush=True)
    cmd = [PY, EVAL, "--output-csv", out_csv, "--model-label", label,
           "--report-dir", report]
    if ckpt is not None:
        cmd += ["--checkpoint", ckpt]
    subprocess.run(cmd, check=True)

print("\n" + "=" * 70, flush=True)
print("TODAS LAS EVALUACIONES TERMINADAS. CSVs en:", OUT, flush=True)
print("=" * 70, flush=True)
