"""
align_rirs.py
=============
Alinea las RIRs a su PICO DE CAMINO DIRECTO (lo pone en t=0).

Por qué: convolucionar con una RIR cuyo pico directo está en la muestra d
retrasa TODOS los onsets del piano d muestras. Las RIRs sintéticas de
pyroomacoustics incluyen el tiempo de vuelo fuente->micro (hasta ~83 ms en
auditorio), lo que desalinea el audio respecto al MIDI de referencia y degrada
el onset-F1 (medido en scripts/experiments/verify_rir_alignment_impact.py).
Las RIRs "reales" descargadas ya venían recortadas al directo; este script deja
TODAS consistentes. Recortar el tiempo de vuelo NO altera la acústica (RT60 y
reflexiones relativas al directo se conservan): solo elimina el retardo de
propagación, que es exactamente lo que hace Edwards et al. (2024).

Diseño:
  - Actúa IN-PLACE sobre los .wav de cada carpeta, pero antes copia los
    originales a '<carpeta>_UNALIGNED_BACKUP'. Es idempotente: si el backup ya
    existe, NO vuelve a alinear (evita doble recorte).
  - Al alinear in-place, NO hay que tocar generate_test_set.py ni
    augmentation_pipeline.py: ambos siguen apuntando a las mismas carpetas, ya
    con las RIRs alineadas.

Uso:
    python scripts/preprocessing/align_rirs.py            # alinea test + training
    python scripts/preprocessing/align_rirs.py --dry-run  # solo informa
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Carpetas de RIRs a alinear (relativas a la raíz del repo)
RIR_DIRS = [
    Path("RIR/RIRs_test"),
    Path("RIR/RIRs_training"),
]


def _direct_peak_index(rir: np.ndarray) -> int:
    """Índice del pico de camino directo = muestra de máxima |amplitud|."""
    mono = rir.mean(axis=1) if rir.ndim > 1 else rir
    return int(np.argmax(np.abs(mono)))


def align_one(path: Path, dry_run: bool) -> int:
    """Alinea un .wav in-place. Devuelve nº de muestras recortadas."""
    data, sr = sf.read(str(path))
    peak = _direct_peak_index(data)
    if peak == 0:
        return 0
    if not dry_run:
        aligned = data[peak:]
        # preservar subtype original
        info = sf.info(str(path))
        sf.write(str(path), aligned, sr, subtype=info.subtype)
    return peak


def align_dir(rir_dir: Path, dry_run: bool) -> None:
    if not rir_dir.is_dir():
        print(f"[SKIP] no existe: {rir_dir}")
        return

    backup = rir_dir.parent / f"{rir_dir.name}_UNALIGNED_BACKUP"
    if backup.exists():
        print(f"[SKIP] backup ya existe ({backup}); asumo ya alineado. "
              f"Borra el backup si quieres re-alinear desde cero.")
        return

    wavs = sorted(rir_dir.rglob("*.wav"))
    if not wavs:
        print(f"[SKIP] sin .wav en {rir_dir}")
        return

    if not dry_run:
        shutil.copytree(rir_dir, backup)
        print(f"[BACKUP] {rir_dir} -> {backup}")

    print(f"\n=== {rir_dir}  ({len(wavs)} RIRs) ===")
    print(f"{'archivo':<50}{'pico@muestra':>13}{'ms@16k':>9}")
    print("-" * 72)
    trims = []
    for w in wavs:
        n = align_one(w, dry_run)
        trims.append(n)
        print(f"{w.name[:48]:<50}{n:>13}{1000*n/16000:>9.1f}")
    trims = np.array(trims)
    print("-" * 72)
    print(f"recorte: min={trims.min()}  mediana={int(np.median(trims))}  "
          f"max={trims.max()} muestras "
          f"({'DRY-RUN, nada escrito' if dry_run else 'aplicado in-place'})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="solo informa, no escribe ni hace backup")
    args = ap.parse_args()

    for d in RIR_DIRS:
        align_dir(d, args.dry_run)

    if not args.dry_run:
        print("\nHecho. Siguiente paso: regenerar el test set degradado")
        print("  python scripts/generate_test_set.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
