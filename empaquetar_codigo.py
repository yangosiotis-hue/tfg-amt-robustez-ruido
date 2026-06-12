"""
empaquetar_codigo.py
====================
Crea un ZIP limpio del repositorio para la entrega del TFG.

Usa una LISTA BLANCA: solo se incluye el código y la documentación de
proyecto. Todo lo demás (datos de audio, bancos generados, checkpoints,
entorno virtual, reportes, documentos de la memoria, lanzador del clúster,
datos de sesión, temporales) queda fuera por construcción.

Uso:
    python empaquetar_codigo.py            # crea el ZIP
    python empaquetar_codigo.py --list     # solo lista lo que incluiría

Salida:
    ../TFG_codigo_<AAAA-MM-DD>.zip
"""
from __future__ import annotations

import datetime
import fnmatch
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --- LISTA BLANCA: únicos elementos del primer nivel que se incluyen ---
INCLUDE_TOP = [
    "scripts",                 # código propio
    "modelo_base",             # repositorio de Kong (filtrado: sin .git/checkpoints/pdf)
    "README.md",
    "requirements.txt",
    ".gitignore",
    "empaquetar_codigo.py",
]

# Dentro de lo anterior, se podan estas carpetas y se descartan estos ficheros
EXCLUDE_DIR_NAMES = {"__pycache__", ".git", ".ipynb_checkpoints", "checkpoints"}
EXCLUDE_EXT = {".pyc", ".pyo", ".pth", ".hdf5", ".h5", ".bak", ".zip", ".pdf",
               ".mp3", ".mid", ".png", ".jpg", ".jpeg", ".wav"}
EXCLUDE_FILE_GLOBS = ["~$*", "*_OLD.*", "*.tmp", ".DS_Store", "Thumbs.db"]

# Scripts auxiliares / de exploración: no esenciales para la entrega
EXCLUDE_REL = {
    "scripts/benchmark_augmentation.py",
    "scripts/demo_augmentation.py",
    "scripts/evaluation/demo_evaluation.py",
    "scripts/evaluation/test_evaluation_system.py",
    "scripts/experiments/compare_baseline_degraded.py",
    "scripts/experiments/compare_three_models.py",
    "scripts/experiments/inspect_idmt_midi.py",
    "scripts/experiments/inspect_idmt_pianomm.py",
    "scripts/experiments/results_breakdown.py",
    "scripts/experiments/smoke_modelo_2_cross.py",
}


def excluded_file(p: Path) -> bool:
    if p.relative_to(ROOT).as_posix() in EXCLUDE_REL:
        return True
    if p.suffix.lower() in EXCLUDE_EXT:
        return True
    if any(fnmatch.fnmatch(p.name, g) for g in EXCLUDE_FILE_GLOBS):
        return True
    # Tareas reales de Mesos (datos personales); se conserva la plantilla .template
    if p.parent.name == "mesos_jsons" and p.suffix == ".json":
        return True
    return False


def gather() -> list[Path]:
    files: list[Path] = []
    for top in INCLUDE_TOP:
        t = ROOT / top
        if not t.exists():
            continue
        if t.is_file():
            if not excluded_file(t):
                files.append(t)
            continue
        for dirpath, dirnames, filenames in os.walk(t):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIR_NAMES]
            for fn in filenames:
                f = Path(dirpath) / fn
                if not excluded_file(f):
                    files.append(f)
    return sorted(files)


def main() -> int:
    files = gather()
    if "--list" in sys.argv:
        for f in files:
            print(f.relative_to(ROOT).as_posix())
        print(f"\nTotal: {len(files)} ficheros")
        return 0

    fecha = datetime.date.today().isoformat()
    zip_path = ROOT.parent / f"TFG_codigo_{fecha}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, Path(ROOT.name) / f.relative_to(ROOT))
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"ZIP creado: {zip_path}")
    print(f"  ficheros incluidos: {len(files)}")
    print(f"  tamaño: {size_mb:.1f} MB")
    if size_mb > 30:
        print("  AVISO: supera 30 MB; revisa con --list que no se haya colado nada pesado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
