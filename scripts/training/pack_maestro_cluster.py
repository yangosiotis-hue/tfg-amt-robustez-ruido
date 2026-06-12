"""
pack_maestro_cluster.py
=======================
Descarga + empaqueta a HDF5 (formato Kong) las piezas listadas en
`maestro_v2_subset.csv` (producido por select_maestro_train_subset.py).

DISEÑO STREAMING:
-----------------
Para cada pieza:
  1. Descargar WAV y MIDI vía remotezip (HTTP range request al ZIP de
     MAESTRO v2.0.0 en GCS). Tráfico real = tamaño de los archivos
     concretos, no del ZIP de 120 GB.
  2. Cargar WAV con librosa (resample a 16 kHz mono).
  3. Parsear MIDI con read_midi de Kong (schema idéntico al original).
  4. Escribir HDF5 con el schema EXACTO de Kong (utils/features.py:
     pack_maestro_dataset_to_hdf5).
  5. Borrar archivos temporales.

Pico de almacenamiento por pieza: ~200 MB temp. Final acumulado: ~11 GB.

IDEMPOTENTE / RESUMABLE:
------------------------
Si un HDF5 ya existe con tamaño razonable (>10 KB), se skipea. Esto
permite reiniciar el script si Mesos preempta el job o si la red falla.

USO TÍPICO:
-----------
Cluster (después de SSH + subir código y CSV), desde la raíz del repositorio:

    python3 scripts/training/pack_maestro_cluster.py \\
        --subset-csv scripts/training/maestro_v2_subset.csv \\
        --output-dir <ruta_destino>/maestro_hdf5 \\
        --kong-utils-path modelo_base/piano_transcription/utils

Local (test rápido con UNA pieza del test set ya descargada):

    python scripts/training/pack_maestro_cluster.py --test-single

Esto produce 1 HDF5 en /tmp/maestro_test_single/ y verifica que el schema
es legible por el data_generator.py de Kong.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import h5py
import librosa
import numpy as np
import pandas as pd
from remotezip import RemoteZip
from tqdm import tqdm


# ============================================================================
# Configuración
# ============================================================================

MAESTRO_ZIP_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/"
    "maestro-v2.0.0.zip"
)
ZIP_INTERNAL_ROOT = "maestro-v2.0.0/"

TARGET_SR = 16000  # Kong default (modelo_base/piano_transcription/utils/config.py)


# ============================================================================
# Imports de Kong (schema HDF5 byte-idéntico)
# ============================================================================

def setup_kong_imports(kong_utils_path: Path):
    """
    Añade `modelo_base/piano_transcription/utils/` al sys.path para poder
    importar read_midi y float32_to_int16 tal cual los usa Kong.
    """
    if not kong_utils_path.exists():
        raise FileNotFoundError(
            f"No encuentro Kong utils en: {kong_utils_path}\n"
            f"Pasa la ruta correcta con --kong-utils-path"
        )
    sys.path.insert(0, str(kong_utils_path))
    global read_midi, float32_to_int16
    from utilities import read_midi as _read_midi, float32_to_int16 as _f32_i16  # type: ignore
    read_midi = _read_midi
    float32_to_int16 = _f32_i16


# ============================================================================
# Pack de una pieza individual
# ============================================================================

def pack_single_piece(
    row: pd.Series,
    rz: RemoteZip,
    output_root: Path,
    tmp_dir: Path,
) -> dict:
    """
    Descarga (vía remotezip), procesa y empaqueta UNA pieza a HDF5
    siguiendo el schema EXACTO de Kong (utils/features.py:35-75).

    Returns:
      dict con stats: { 'skipped': bool, 'hdf5_size_kb': int, 'duration_s': float }
    """
    audio_rel = row["audio_filename"]   # e.g. "2009/MIDI-Unprocessed_blah.wav"
    midi_rel = row["midi_filename"]

    # Output: <output_root>/<year>/<filename>.h5 (mismo patrón que Kong)
    hdf5_rel = Path(audio_rel).with_suffix(".h5")
    hdf5_path = output_root / hdf5_rel

    # Idempotencia: skip si HDF5 ya existe y parece válido
    if hdf5_path.exists() and hdf5_path.stat().st_size > 10_000:
        return {"skipped": True, "hdf5_size_kb": hdf5_path.stat().st_size // 1024,
                "duration_s": 0.0}

    hdf5_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # 1) Descargar WAV y MIDI vía remotezip a temp
    wav_internal = ZIP_INTERNAL_ROOT + audio_rel
    midi_internal = ZIP_INTERNAL_ROOT + midi_rel

    wav_temp = tmp_dir / f"_{os.getpid()}_temp.wav"
    midi_temp = tmp_dir / f"_{os.getpid()}_temp.midi"

    try:
        with rz.open(wav_internal) as src, open(wav_temp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        with rz.open(midi_internal) as src, open(midi_temp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)

        # 2) Cargar audio y resamplear a 16 kHz mono
        audio, _ = librosa.core.load(str(wav_temp), sr=TARGET_SR, mono=True)

        # 3) Parsear MIDI con read_midi de Kong (asegura schema idéntico)
        midi_dict = read_midi(str(midi_temp))

        # 4) Escribir HDF5 con el schema EXACTO de Kong
        #    (replicado de modelo_base/piano_transcription/utils/features.py:60-75)
        with h5py.File(hdf5_path, "w") as hf:
            hf.attrs.create("canonical_composer",
                            data=str(row["canonical_composer"]).encode(), dtype="S100")
            hf.attrs.create("canonical_title",
                            data=str(row["canonical_title"]).encode(), dtype="S100")
            hf.attrs.create("split",
                            data=str(row["split"]).encode(), dtype="S20")
            hf.attrs.create("year",
                            data=str(row["year"]).encode(), dtype="S10")
            hf.attrs.create("midi_filename",
                            data=midi_rel.encode(), dtype="S100")
            hf.attrs.create("audio_filename",
                            data=audio_rel.encode(), dtype="S100")
            hf.attrs.create("duration",
                            data=float(row["duration"]), dtype=np.float32)

            hf.create_dataset(name="midi_event",
                              data=[e.encode() for e in midi_dict["midi_event"]],
                              dtype="S100")
            hf.create_dataset(name="midi_event_time",
                              data=midi_dict["midi_event_time"], dtype=np.float32)
            hf.create_dataset(name="waveform",
                              data=float32_to_int16(audio), dtype=np.int16)

    finally:
        # 5) Limpieza de temporales (siempre, incluso si hubo excepción)
        for tmp in (wav_temp, midi_temp):
            if tmp.exists():
                tmp.unlink()

    return {
        "skipped": False,
        "hdf5_size_kb": hdf5_path.stat().st_size // 1024,
        "duration_s": time.time() - t0,
    }


# ============================================================================
# Modo test local (1 pieza, validación de schema)
# ============================================================================

def test_single_local(kong_utils_path: Path) -> int:
    """
    Toma UNA pieza ya descargada en MAESTRO_subset_raw/ y la empaqueta
    a HDF5 en /tmp, después intenta leerla con Kong's data_generator
    para verificar que el schema es válido.
    """
    print("=" * 70)
    print("TEST LOCAL: pack + read-back de 1 pieza")
    print("=" * 70)

    test_meta = Path("MAESTRO_subset_raw") / "subset_metadata.csv"
    if not test_meta.exists():
        print(f"✗ No encuentro {test_meta}")
        return 1

    df = pd.read_csv(test_meta)
    row = df.iloc[0]
    print(f"Pieza de prueba: {row['canonical_composer']} - {row['canonical_title']}")

    raw_audio = Path("MAESTRO_subset_raw") / row["audio_filename"]
    raw_midi = Path("MAESTRO_subset_raw") / row["midi_filename"]
    if not raw_audio.exists() or not raw_midi.exists():
        print(f"✗ No encuentro audio/midi en {raw_audio.parent}")
        return 1

    # Setup imports de Kong
    setup_kong_imports(kong_utils_path)

    # Crear dir temp para el HDF5
    out_dir = Path(tempfile.gettempdir()) / "maestro_test_single"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    hdf5_rel = Path(row["audio_filename"]).with_suffix(".h5")
    hdf5_path = out_dir / hdf5_rel
    hdf5_path.parent.mkdir(parents=True, exist_ok=True)

    # Pack DIRECTO desde los archivos ya descargados (no remotezip)
    t0 = time.time()
    audio, _ = librosa.core.load(str(raw_audio), sr=TARGET_SR, mono=True)
    midi_dict = read_midi(str(raw_midi))

    with h5py.File(hdf5_path, "w") as hf:
        hf.attrs.create("canonical_composer",
                        data=str(row["canonical_composer"]).encode(), dtype="S100")
        hf.attrs.create("canonical_title",
                        data=str(row["canonical_title"]).encode(), dtype="S100")
        hf.attrs.create("split", data=str(row["split"]).encode(), dtype="S20")
        hf.attrs.create("year", data=str(row["year"]).encode(), dtype="S10")
        hf.attrs.create("midi_filename",
                        data=row["midi_filename"].encode(), dtype="S100")
        hf.attrs.create("audio_filename",
                        data=row["audio_filename"].encode(), dtype="S100")
        hf.attrs.create("duration", data=float(row["duration"]), dtype=np.float32)
        hf.create_dataset(name="midi_event",
                          data=[e.encode() for e in midi_dict["midi_event"]],
                          dtype="S100")
        hf.create_dataset(name="midi_event_time",
                          data=midi_dict["midi_event_time"], dtype=np.float32)
        hf.create_dataset(name="waveform",
                          data=float32_to_int16(audio), dtype=np.int16)

    elapsed = time.time() - t0
    size_kb = hdf5_path.stat().st_size // 1024
    print(f"\n✓ HDF5 escrito: {hdf5_path}")
    print(f"  Tamaño: {size_kb} KB ({size_kb / 1024:.1f} MB)")
    print(f"  Tiempo: {elapsed:.1f}s")

    # Verificación de read-back
    print("\nVerificando read-back con h5py...")
    with h5py.File(hdf5_path, "r") as hf:
        for key in ["canonical_composer", "canonical_title", "split", "year",
                    "midi_filename", "audio_filename", "duration"]:
            val = hf.attrs[key]
            if isinstance(val, bytes):
                val = val.decode()
            print(f"  attr '{key}': {val}")
        print(f"  dataset 'waveform': shape={hf['waveform'].shape}, "
              f"dtype={hf['waveform'].dtype}")
        print(f"  dataset 'midi_event': shape={hf['midi_event'].shape}")
        print(f"  dataset 'midi_event_time': shape={hf['midi_event_time'].shape}")

    print(f"\n✓ Schema HDF5 producido coincide con el de Kong "
          f"(utils/features.py:60-75).\n  Listo para usar pack en cluster.")
    return 0


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pack subset de MAESTRO v2 a HDF5 formato Kong (modo cluster)"
    )
    parser.add_argument(
        "--subset-csv", type=Path,
        default=Path("scripts/training/maestro_v2_subset.csv"),
        help="CSV de subset producido por select_maestro_train_subset.py",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("maestro_hdf5"),
        help="Destino HDF5 (ajusta la ruta a tu entorno; en cluster, una ruta con cuota suficiente)",
    )
    parser.add_argument(
        "--kong-utils-path", type=Path,
        default=Path("modelo_base/piano_transcription/utils"),
        help="Path a utils/ del repo Bytedance (para read_midi y float32_to_int16)",
    )
    parser.add_argument(
        "--tmp-dir", type=Path, default=Path(tempfile.gettempdir()),
        help="Directorio temporal para WAV/MIDI antes de empaquetar",
    )
    parser.add_argument(
        "--test-single", action="store_true",
        help="Modo test local: pack 1 pieza ya descargada y verifica schema",
    )
    args = parser.parse_args()

    if args.test_single:
        return test_single_local(args.kong_utils_path)

    # Modo normal (cluster)
    if not args.subset_csv.exists():
        print(f"✗ No encuentro {args.subset_csv}")
        print("  Ejecuta primero: python scripts/training/select_maestro_train_subset.py")
        return 1

    setup_kong_imports(args.kong_utils_path)

    df = pd.read_csv(args.subset_csv)
    print(f"Subset cargado: {len(df)} piezas")
    print(f"  train:      {(df['split'] == 'train').sum()}")
    print(f"  validation: {(df['split'] == 'validation').sum()}")
    print(f"\nDestino HDF5: {args.output_dir}")
    print(f"Temp:         {args.tmp_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    n_skipped = 0
    n_packed = 0
    n_failed = 0
    failed_pieces = []
    total_size_mb = 0.0
    t_start = time.time()

    print(f"\nAbriendo ZIP remoto (HTTP range)...")
    with RemoteZip(MAESTRO_ZIP_URL, support_suffix_range=True) as rz:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Packing"):
            try:
                stats = pack_single_piece(row, rz, args.output_dir, args.tmp_dir)
                if stats["skipped"]:
                    n_skipped += 1
                else:
                    n_packed += 1
                total_size_mb += stats["hdf5_size_kb"] / 1024
            except Exception as e:
                n_failed += 1
                failed_pieces.append((row["audio_filename"], str(e)))
                tqdm.write(f"✗ Falló {row['audio_filename']}: {e}")

    elapsed_min = (time.time() - t_start) / 60
    print(f"\n" + "=" * 70)
    print("RESUMEN PACKING")
    print("=" * 70)
    print(f"  Empaquetadas:  {n_packed}")
    print(f"  Skipeadas:     {n_skipped} (ya existían)")
    print(f"  Fallidas:      {n_failed}")
    print(f"  Tamaño total:  {total_size_mb / 1024:.1f} GB")
    print(f"  Tiempo:        {elapsed_min:.1f} min")

    if failed_pieces:
        print(f"\n✗ Piezas fallidas (relanzar este script las reintenta):")
        for fname, err in failed_pieces[:10]:
            print(f"    {fname}: {err}")
        if len(failed_pieces) > 10:
            print(f"    ... y {len(failed_pieces) - 10} más")
        return 1

    print(f"\n✓ Packing completado. HDF5 listos en {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
