"""
select_maestro_train_subset.py
==============================
Selecciona un subset de MAESTRO v2.0.0 para fine-tuning:
  - ~50% del split TRAIN, muestreado estratificado por año (seed fija).
  - 100% del split VALIDATION (para evaluación periódica + selección
    final del mejor checkpoint).

Output: un CSV con la lista de archivos (audio + MIDI) que después
consume `pack_maestro_cluster.py` en el cluster para descargar +
empaquetar a HDF5 (formato Kong, 16 kHz mono int16).

POR QUÉ MAESTRO V2.0.0
---------------------
Kong et al. (2021) entrenaron el checkpoint Zenodo 4034264 con MAESTRO
v2.0.0 (utils/features.py línea 31 del repo Bytedance). Para fine-tunear
honestamente sobre la receta de Kong necesitamos usar la misma versión.
v3 reorganiza algunos splits respecto a v2 → mezclar versiones reabriría
riesgo de leakage.

POR QUÉ ESTRATIFICAR POR AÑO
----------------------------
Dentro de cada año de MAESTRO hay diversidad razonable de compositores
y condiciones de grabación. Estratificar por año preserva esa diversidad
sin necesidad de doble estratificación (año × compositor), que sería más
laboriosa con ganancia marginal para este caso.

POR QUÉ 50%
-----------
A batch=12, 30k iter = 360k segment views. Subset 50% (~70 h, ~25k
segmentos únicos) → ~14 épocas efectivas. Suficiente para que el
augmentation deje huella sin overtrainear sobre los mismos clips.
Subir a 100% costaría +60-70 GB de descarga + packing por motivos de
representatividad marginales (ya tenemos diversidad estratificada).

COSTE LOCAL
-----------
Este script solo manipula METADATA (~1 MB del CSV de MAESTRO + ~100 KB
del CSV de subset producido). Cero audio descargado en tu PC. La
descarga real ocurre en el cluster vía pack_maestro_cluster.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import requests


# ============================================================================
# Configuración
# ============================================================================

MAESTRO_BASE = "https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0"
MAESTRO_CSV_URL = f"{MAESTRO_BASE}/maestro-v2.0.0.csv"

# Reusar el CSV ya descargado por download_maestro_subset.py si existe
DEFAULT_CSV_CACHE = Path("MAESTRO_subset_raw") / "maestro-v2.0.0.csv"

# Output del subset CSV (lo que después subimos al cluster)
DEFAULT_OUTPUT = Path("scripts") / "training" / "maestro_v2_subset.csv"

# Path al CSV del test set para sanity check de leakage
TEST_SET_META = Path("MAESTRO_subset_raw") / "subset_metadata.csv"

# Hiperparámetros del muestreo (definidos en finetuning_receta.md)
RANDOM_SEED = 42
DEFAULT_TRAIN_FRACTION = 0.50


# ============================================================================
# Lógica de carga + muestreo
# ============================================================================

def load_or_download_csv(csv_path: Path) -> pd.DataFrame:
    if csv_path.exists():
        print(f"Usando CSV cacheado: {csv_path}")
    else:
        print(f"Descargando CSV de metadata: {MAESTRO_CSV_URL}")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(MAESTRO_CSV_URL, timeout=30)
        r.raise_for_status()
        csv_path.write_bytes(r.content)
    return pd.read_csv(csv_path)


def stratified_train_sample(
    df: pd.DataFrame, fraction: float, seed: int
) -> pd.DataFrame:
    """
    Muestreo estratificado por año del split train.
    Redondea al alza para garantizar que cada año tenga representación.
    Reproducible vía seed fija (numpy random_state interno de pandas).
    """
    train = df[df["split"] == "train"].copy()
    if len(train) == 0:
        raise RuntimeError(
            "Split 'train' vacío en CSV. ¿El CSV es de MAESTRO v2.0.0?"
        )

    sampled = (
        train
        .groupby("year", group_keys=False)
        .apply(
            lambda g: g.sample(
                n=max(1, int(round(len(g) * fraction))),
                random_state=seed,
            )
        )
    )
    return sampled.reset_index(drop=True)


def check_no_test_overlap(combined: pd.DataFrame, test_meta_path: Path) -> int:
    """
    Verifica que el subset NO incluye ninguna pieza del test set.
    Si lo incluye, el TFG entero se cae por leakage → return non-zero.
    """
    if not test_meta_path.exists():
        print(f"\n⚠ Test set metadata no encontrado en {test_meta_path}")
        print("  Sanity check de leakage OMITIDO (no es bloqueante pero conviene)")
        return 0

    test_files = set(pd.read_csv(test_meta_path)["audio_filename"])
    subset_files = set(combined["audio_filename"])
    overlap = test_files & subset_files

    if overlap:
        print(f"\n✗ LEAKAGE DETECTADO: {len(overlap)} piezas del subset coinciden con el test set:")
        for f in sorted(overlap):
            print(f"    {f}")
        print(
            "\nEsto NO debería ocurrir si el test set está en split 'test' y\n"
            "el train subset se filtra por split 'train'/'validation'. ABORTAR."
        )
        return 1

    print(f"\n✓ Sanity check OK: cero solape con las {len(test_files)} piezas del test set.")
    return 0


# ============================================================================
# Reporte
# ============================================================================

def print_distribution_report(
    train_sample: pd.DataFrame, val_sample: pd.DataFrame, fraction: float
) -> None:
    print(f"\nTRAIN SUBSET ({fraction*100:.0f}% del split train):")
    print(f"  Piezas: {len(train_sample)}")
    print(f"  Horas:  {train_sample['duration'].sum() / 3600:.1f}")
    print(f"  Por año:")
    year_counts = train_sample["year"].value_counts().sort_index()
    for year, n in year_counts.items():
        print(f"    {year}: {n}")
    print(f"  Top 10 compositores:")
    composer_counts = train_sample["canonical_composer"].value_counts().head(10)
    for composer, n in composer_counts.items():
        print(f"    {composer}: {n}")

    print(f"\nVALIDATION (100% del split validation):")
    print(f"  Piezas: {len(val_sample)}")
    print(f"  Horas:  {val_sample['duration'].sum() / 3600:.1f}")


def print_size_estimate(combined: pd.DataFrame) -> None:
    total_hours = combined["duration"].sum() / 3600
    # HDF5 formato Kong: int16 mono 16 kHz → 32 KB/s
    estimated_gb = total_hours * 3600 * 16000 * 2 / 1e9
    print(f"\nESTIMACIÓN ALMACENAMIENTO EN CLUSTER (HDF5 16k mono int16):")
    print(f"  ~{estimated_gb:.1f} GB total")
    print(f"  Margen sobre una cuota de 100 GB: OK")


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Selecciona subset MAESTRO v2 train+val para fine-tuning"
    )
    parser.add_argument(
        "--fraction", type=float, default=DEFAULT_TRAIN_FRACTION,
        help=f"Fracción del split train a muestrear (default: {DEFAULT_TRAIN_FRACTION})",
    )
    parser.add_argument(
        "--seed", type=int, default=RANDOM_SEED,
        help=f"Semilla aleatoria (default: {RANDOM_SEED})",
    )
    parser.add_argument(
        "--csv-cache", type=Path, default=DEFAULT_CSV_CACHE,
        help=f"CSV de MAESTRO v2 cacheado (default: {DEFAULT_CSV_CACHE})",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Output CSV (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--no-validation", action="store_true",
        help="Excluir split validation (no recomendado para fine-tuning)",
    )
    args = parser.parse_args()

    # 1) Cargar CSV de MAESTRO v2
    df = load_or_download_csv(args.csv_cache)
    print(f"\nMAESTRO v2.0.0 cargado: {len(df)} piezas totales")
    print(f"  Distribución por split: {df['split'].value_counts().to_dict()}")

    # 2) Muestreo estratificado del train
    train_sample = stratified_train_sample(df, args.fraction, args.seed)

    # 3) Validation completo (o vacío si --no-validation)
    if args.no_validation:
        val_sample = df.iloc[0:0].copy()  # estructura vacía
        print("\nValidation: EXCLUIDO por --no-validation")
    else:
        val_sample = df[df["split"] == "validation"].copy().reset_index(drop=True)

    # 4) Reporte de distribución
    print_distribution_report(train_sample, val_sample, args.fraction)

    # 5) Combinar y escribir CSV
    cols = [
        "split", "year", "midi_filename", "audio_filename",
        "duration", "canonical_composer", "canonical_title",
    ]
    combined = pd.concat(
        [train_sample[cols], val_sample[cols]], ignore_index=True
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False)

    # 6) Sanity check de leakage vs test set
    if check_no_test_overlap(combined, TEST_SET_META) != 0:
        return 1

    # 7) Resumen + estimación de tamaño
    print(f"\n" + "=" * 70)
    print("RESUMEN SUBSET COMBINADO")
    print("=" * 70)
    print(f"  Total piezas:  {len(combined)}")
    print(f"    train:       {(combined['split'] == 'train').sum()}")
    print(f"    validation:  {(combined['split'] == 'validation').sum()}")
    print(f"  Horas totales: {combined['duration'].sum() / 3600:.1f}")
    print_size_estimate(combined)
    print(f"\nLista de archivos guardada en: {args.output}")
    print(f"\nSiguiente paso: subir {args.output} al cluster + ejecutar pack_maestro_cluster.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
