"""
download_maestro_subset.py
==========================
Descarga un subset PEQUEÑO de MAESTRO v2.0.0 (8 piezas) DEL SPLIT TEST
oficial para usar como conjunto de test del TFG.

POR QUÉ v2 Y NO v3:
-------------------
Kong et al. (2021) entrenaron el checkpoint Zenodo 4034264 con MAESTRO
v2.0.0 (confirmado en `utils/features.py` del repo Bytedance, línea 31).
Para que el test set NO esté contaminado con piezas que Kong vio durante
training, las 8 piezas deben pertenecer al split test de v2 (no train,
no validation, no v3 — que reorganiza algunos splits respecto a v2).

POR QUÉ EL SPLIT TEST OFICIAL:
------------------------------
Una versión anterior de este script seleccionaba del split TRAIN de v3
y producía data leakage: el checkpoint Kong ya había visto esas piezas
durante su training original, inflando artificialmente el F1 limpio del
baseline a 0.99. Filtrando por `split=='test'` de v2 eliminamos esa
contaminación de raíz.

ESTRATEGIA DE DESCARGA:
-----------------------
MAESTRO v2.0.0 NO sirve archivos individuales por HTTP — solo el ZIP
agregado de ~120 GB. Bajar 120 GB para extraer 8 piezas (~1.5 GB) sería
absurdo y excedería el presupuesto de disco.

SOLUCIÓN: usamos `remotezip` (HTTP range requests sobre el ZIP). El
servidor de GCS soporta `Accept-Ranges: bytes`, así que remotezip
descarga primero el "central directory" del ZIP (unos KB al final del
fichero) y después solo los bytes correspondientes a las 8 piezas que
queremos. Tráfico real ~ tamaño de las 8 piezas (no 120 GB).

Mantenemos la estructura `MAESTRO_subset_raw/<año>/<filename>` que
luego espera el script de preprocesado.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import requests
from remotezip import RemoteZip
from tqdm import tqdm
import soundfile as sf

# ============================================================================
# Configuración
# ============================================================================

MAESTRO_BASE = "https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0"
MAESTRO_CSV_URL = f"{MAESTRO_BASE}/maestro-v2.0.0.csv"
MAESTRO_ZIP_URL = f"{MAESTRO_BASE}/maestro-v2.0.0.zip"

# Dentro del ZIP, todos los archivos cuelgan de "maestro-v2.0.0/"
ZIP_INTERNAL_ROOT = "maestro-v2.0.0/"

OUTPUT_DIR = Path("MAESTRO_subset_raw")

# Semilla fija para reproducibilidad de la selección
RANDOM_SEED = 42

# Composiciones a seleccionar por compositor.
# Total = 8 piezas, replicando el perfil del test set original (Bach, Chopin,
# Beethoven, Mozart, Schubert) pero ahora tomadas del split TEST oficial de v2.
# Si algún compositor no tiene suficientes piezas en v2 test, el script falla
# con mensaje claro y muestra los compositores disponibles para que ajustes
# esta lista manualmente.
COMPOSER_GROUPS = [
    ("Bach", 2),
    ("Chopin", 2),
    ("Beethoven", 2),
    ("Mozart", 1),
    ("Schubert", 1),
]


# ============================================================================
# Selección estratificada
# ============================================================================

def stratified_selection(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Selecciona 8 piezas del split 'test' DE MAESTRO V2 con estratificación
    por compositor (COMPOSER_GROUPS) y mix de duraciones (al menos una
    <5 min y una >10 min).

    Si algún compositor de COMPOSER_GROUPS no tiene suficientes piezas en el
    split test, lanza RuntimeError mostrando la distribución de compositores
    disponibles para que ajustes COMPOSER_GROUPS manualmente.
    """
    test_split = df[df["split"] == "test"].copy()
    test_split["duration_min"] = test_split["duration"] / 60.0

    if len(test_split) == 0:
        raise RuntimeError(
            "El CSV no contiene piezas con split='test'. "
            "¿Estás seguro de que el CSV es de MAESTRO v2.0.0?"
        )

    print(f"Piezas en split test de MAESTRO v2: {len(test_split)}")

    test_split = test_split.reset_index(drop=True)

    picks = []
    used_idx = set()

    # Selección estricta por COMPOSER_GROUPS — fallo con info útil si no hay
    for composer, n in COMPOSER_GROUPS:
        candidates = test_split[
            test_split["canonical_composer"].str.contains(composer, case=False, na=False)
        ]
        candidates = candidates[~candidates.index.isin(used_idx)]
        if len(candidates) < n:
            available = test_split["canonical_composer"].value_counts().head(15)
            raise RuntimeError(
                f"No hay suficientes piezas de '{composer}' en MAESTRO v2 test: "
                f"encontradas {len(candidates)}, necesarias {n}.\n\n"
                f"Compositores disponibles en v2 test (top 15 por nº de piezas):\n"
                f"{available.to_string()}\n\n"
                f"Edita COMPOSER_GROUPS en este script y vuelve a lanzar."
            )
        sel = candidates.sample(n=n, random_state=seed)
        picks.append(sel)
        used_idx.update(sel.index.tolist())

    selected = pd.concat(picks, ignore_index=True)

    # Verificar mix de duraciones; si no, sustituir desde el pool de test
    # sin tocar las piezas ya elegidas
    has_short = (selected["duration_min"] < 5).any()
    has_long = (selected["duration_min"] > 10).any()

    if not has_short:
        short_candidates = test_split[
            (test_split["duration_min"] < 5) & (~test_split.index.isin(used_idx))
        ]
        if len(short_candidates) > 0:
            replacement = short_candidates.sample(n=1, random_state=seed).iloc[0]
            longest_idx = selected["duration_min"].idxmax()
            print(f"  Sustituyendo pieza larga por corta ({replacement['canonical_title']})")
            for col in selected.columns:
                selected.at[longest_idx, col] = replacement[col]

    if not has_long:
        long_candidates = test_split[
            (test_split["duration_min"] > 10) & (~test_split.index.isin(used_idx))
        ]
        if len(long_candidates) > 0:
            replacement = long_candidates.sample(n=1, random_state=seed).iloc[0]
            shortest_idx = selected["duration_min"].idxmin()
            print(f"  Sustituyendo pieza corta por larga ({replacement['canonical_title']})")
            for col in selected.columns:
                selected.at[shortest_idx, col] = replacement[col]

    return selected.reset_index(drop=True)


# ============================================================================
# Descarga con remotezip
# ============================================================================

def download_with_remotezip(selected: pd.DataFrame, output_dir: Path) -> None:
    """
    Extrae solo los archivos seleccionados del ZIP remoto vía HTTP range.
    """
    files_to_extract = []
    for _, row in selected.iterrows():
        files_to_extract.append(row["audio_filename"])
        files_to_extract.append(row["midi_filename"])

    print(f"\nAbriendo ZIP remoto ({MAESTRO_ZIP_URL}) y leyendo central directory...")
    print("(esto descarga unos KB al final del ZIP, no el ZIP completo)")

    with RemoteZip(MAESTRO_ZIP_URL, support_suffix_range=True) as rz:
        # remotezip usa rutas internas que incluyen "maestro-v3.0.0/"
        namelist = set(rz.namelist())

        for rel_path in tqdm(files_to_extract, desc="Extrayendo archivos"):
            internal_path = ZIP_INTERNAL_ROOT + rel_path
            if internal_path not in namelist:
                raise RuntimeError(
                    f"Archivo no encontrado en el ZIP: {internal_path}\n"
                    f"Esto indica un cambio en la estructura del ZIP. ABORTAR."
                )

            target = output_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)

            # Si ya existe y tiene tamaño no nulo, saltar (idempotente)
            info = rz.getinfo(internal_path)
            if target.exists() and target.stat().st_size == info.file_size:
                continue

            # Leer del ZIP y escribir a disco
            with rz.open(internal_path) as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)


# ============================================================================
# Verificación del formato real de los WAV descargados
# ============================================================================

def inspect_downloaded_audios(selected: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    sr_counts: dict = {}
    rows = []
    for _, row in selected.iterrows():
        wav_path = output_dir / row["audio_filename"]
        info = sf.info(str(wav_path))
        sr_counts[info.samplerate] = sr_counts.get(info.samplerate, 0) + 1
        rows.append(
            {
                "audio_filename": row["audio_filename"],
                "canonical_composer": row["canonical_composer"],
                "canonical_title": row["canonical_title"],
                "duration": row["duration"],
                "samplerate_original": info.samplerate,
                "channels_original": info.channels,
                "subtype_original": info.subtype,
            }
        )
    print("\nDistribución de sample rates originales:")
    for sr, count in sorted(sr_counts.items()):
        print(f"  {sr} Hz: {count} ficheros")
    return pd.DataFrame(rows)


def disk_usage_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) CSV de metadata
    csv_path = OUTPUT_DIR / "maestro-v2.0.0.csv"
    if not csv_path.exists():
        print(f"Descargando CSV de metadata: {MAESTRO_CSV_URL}")
        r = requests.get(MAESTRO_CSV_URL, timeout=30)
        r.raise_for_status()
        csv_path.write_bytes(r.content)
    else:
        print(f"CSV ya existe: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"MAESTRO v2.0.0 cargado: {len(df)} piezas totales")
    print(f"  Distribución por split: {df['split'].value_counts().to_dict()}")

    # 2) Verificación previa: los archivos individuales NO se sirven sueltos
    #    (esto justifica el uso de remotezip)
    print("\nVerificando que las URLs individuales NO funcionan (esperado: 404)...")
    sample = df.iloc[0]["audio_filename"]
    test_url = f"{MAESTRO_BASE}/{sample}"
    try:
        head = requests.head(test_url, allow_redirects=True, timeout=10)
        if head.status_code == 200:
            print("  (!) URLs individuales SÍ funcionan ahora — podríamos descargar directo,")
            print("       pero usamos remotezip para uniformidad. Continúa.")
        else:
            print(f"  OK: URL individual da {head.status_code}. Usando remotezip.")
    except requests.RequestException as e:
        print(f"  Excepción en HEAD: {e}. Usando remotezip igualmente.")

    # 3) Selección estratificada
    print(f"\nSeleccionando 8 piezas (seed={RANDOM_SEED})...")
    selected = stratified_selection(df, seed=RANDOM_SEED)

    print("\nPiezas seleccionadas:")
    for _, row in selected.iterrows():
        print(
            f"  - [{row['canonical_composer']}] {row['canonical_title']}  "
            f"({row['duration']/60:.1f} min)"
        )

    # Guardar la lista
    subset_meta_path = OUTPUT_DIR / "subset_metadata.csv"
    selected.to_csv(subset_meta_path, index=False)
    print(f"\nLista guardada en: {subset_meta_path}")

    # 4) Descarga con remotezip
    download_with_remotezip(selected, OUTPUT_DIR)

    # 5) Inspeccionar formato real de los WAV
    print("\nInspeccionando formato real de los WAV descargados...")
    inspection = inspect_downloaded_audios(selected, OUTPUT_DIR)

    # Guardar metadata ampliada (incluye sample rate original)
    enriched = selected.merge(
        inspection[
            ["audio_filename", "samplerate_original", "channels_original", "subtype_original"]
        ],
        on="audio_filename",
        how="left",
    )
    enriched.to_csv(subset_meta_path, index=False)

    # 6) Reporte final
    total_bytes = disk_usage_bytes(OUTPUT_DIR)
    print("\n" + "=" * 70)
    print("RESUMEN DE DESCARGA")
    print("=" * 70)
    print(f"URL base usada (ZIP remoto vía range):\n  {MAESTRO_ZIP_URL}")
    print(f"\n8 piezas en {OUTPUT_DIR.resolve()}:")
    for _, row in enriched.iterrows():
        print(
            f"  - {row['canonical_composer']:25s} | "
            f"{row['canonical_title'][:35]:35s} | "
            f"{row['duration']/60:5.1f} min | "
            f"{row['samplerate_original']} Hz / "
            f"{row['channels_original']} ch / {row['subtype_original']}"
        )
    print(f"\nEspacio total ocupado por subset raw: {total_bytes / 1e9:.2f} GB")
    print(f"Metadata enriquecida: {subset_meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
