"""
config.py
=========
Rutas centralizadas del proyecto.

Por defecto, todas las rutas son **relativas a la raíz del repositorio**, de
modo que el código es portable y no contiene información de ningún entorno
concreto. Para ejecutar en otra ubicación —por ejemplo, un clúster con los
datos y las salidas en rutas distintas— basta con definir las variables de
entorno indicadas, sin tocar el código:

    export TFG_OUTPUTS=/ruta/a/salidas
    export TFG_EVAL_DIR=/ruta/a/salidas/eval
    export TFG_IDMT=/ruta/a/IDMT-PIANO-MM
    export TFG_HDF5=/ruta/a/maestro_hdf5
    export TFG_M1B=/ruta/al/checkpoint/control.pth
    export TFG_M2=/ruta/al/checkpoint/augmentation.pth
"""
from __future__ import annotations

import os
from pathlib import Path

# Raíz del repositorio (este fichero está en <repo>/scripts/config.py).
REPO_ROOT = Path(__file__).resolve().parent.parent


def _path(env_var: str, default: Path) -> Path:
    """Ruta tomada de la variable de entorno `env_var`, o `default` si no existe."""
    return Path(os.environ.get(env_var, str(default)))


# Directorio base de salidas (resultados, checkpoints afinados, reportes).
OUTPUTS_DIR = _path("TFG_OUTPUTS", REPO_ROOT / "outputs")

# Resultados de evaluación (CSV y reportes).
EVAL_DIR = _path("TFG_EVAL_DIR", OUTPUTS_DIR / "eval")

# Checkpoints afinados, en formato Kong (creados con merge_finetuned_checkpoint.py).
M1B_CKPT = _path("TFG_M1B", OUTPUTS_DIR / "modelo_1b" / "merged_kong.pth")  # control (Modelo 1b)
M2_CKPT = _path("TFG_M2", OUTPUTS_DIR / "modelo_4" / "merged_kong.pth")     # augmentation (Modelo 2)

# Conjunto de grabaciones reales IDMT-PIANO-MM.
IDMT_ROOT = _path("TFG_IDMT", REPO_ROOT / "IDMT-PIANO-MM")

# Corpus de entrenamiento empaquetado en HDF5.
HDF5_DIR = _path("TFG_HDF5", REPO_ROOT / "maestro_hdf5")
