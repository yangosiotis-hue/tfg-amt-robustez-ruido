"""
prepare_maestro_subset.py
=========================
Convierte el subset MAESTRO descargado (raw, 44.1/48 kHz stereo)
al formato CANÓNICO del pipeline (16 kHz mono 16-bit PCM).

JUSTIFICACIÓN:
--------------
Onsets & Frames internamente trabaja a 16 kHz mono porque su STFT está
calibrada con hop_length=512 dando ~32 ms de resolución temporal a esa
frecuencia. Los trabajos de referencia (Hawthorne et al. 2018, Kong et al.
2021, Kim & Lerch 2024) también trabajan a 16 kHz mono. El resampleo se
hace UNA SOLA VEZ offline aquí; durante el training se carga directo.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

# Importar verificación del módulo del proyecto
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.audio_utils import verify_directory, CANONICAL_FS, CANONICAL_SUBTYPE

INPUT_DIR = Path("MAESTRO_subset_raw")
OUTPUT_DIR = Path("MAESTRO_subset_16k")
TARGET_SR = CANONICAL_FS  # 16000


# ============================================================================
# Conversión por fichero
# ============================================================================

def convert_one(src_wav: Path, dst_wav: Path) -> dict:
    """
    Carga src_wav, resamplea a 16 kHz mono, guarda como WAV 16-bit PCM.
    Devuelve dict con info pre/post.
    """
    src_info = sf.info(str(src_wav))
    src_size = src_wav.stat().st_size

    # librosa.load resamplea + convierte a mono automáticamente
    audio, sr = librosa.load(str(src_wav), sr=TARGET_SR, mono=True)
    assert sr == TARGET_SR, f"librosa devolvió sr={sr} != {TARGET_SR}"
    assert audio.ndim == 1, f"librosa devolvió shape {audio.shape}, no mono"

    # Limitar peak a [-1, 1] para PCM_16
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99:
        audio = audio * (0.99 / peak)

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), audio, TARGET_SR, subtype=CANONICAL_SUBTYPE)

    dst_size = dst_wav.stat().st_size
    return {
        "file": src_wav.name,
        "sr_orig": src_info.samplerate,
        "sr_new": TARGET_SR,
        "channels_orig": src_info.channels,
        "duration_orig_s": src_info.duration,
        "duration_new_s": len(audio) / TARGET_SR,
        "size_orig_mb": src_size / 1e6,
        "size_new_mb": dst_size / 1e6,
    }


# ============================================================================
# Main
# ============================================================================

def main() -> int:
    metadata_csv = INPUT_DIR / "subset_metadata.csv"
    if not metadata_csv.exists():
        print(f"ERROR: no existe {metadata_csv}. Ejecuta primero download_maestro_subset.py")
        return 1

    df = pd.read_csv(metadata_csv)
    print(f"Procesando {len(df)} piezas de {INPUT_DIR} -> {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    conversion_log = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Convirtiendo"):
        # Audio
        src_wav = INPUT_DIR / row["audio_filename"]
        dst_wav = OUTPUT_DIR / row["audio_filename"]
        info = convert_one(src_wav, dst_wav)
        conversion_log.append(info)

        # MIDI (copia tal cual, sin tocar)
        src_midi = INPUT_DIR / row["midi_filename"]
        dst_midi = OUTPUT_DIR / row["midi_filename"]
        dst_midi.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_midi, dst_midi)

    log_df = pd.DataFrame(conversion_log)

    # Metadata 16k: copia de la original + duración exacta tras resampleo
    df_16k = df.copy()
    df_16k["duration_after_resample_s"] = log_df["duration_new_s"].values
    df_16k["samplerate_16k"] = TARGET_SR
    df_16k["channels_16k"] = 1
    df_16k["subtype_16k"] = CANONICAL_SUBTYPE
    meta_16k_path = OUTPUT_DIR / "subset_metadata_16k.csv"
    df_16k.to_csv(meta_16k_path, index=False)

    # Verificación con audio_utils.verify_directory
    print("\nVerificando formato canónico del directorio resultante:")
    report = verify_directory(OUTPUT_DIR, recursive=True)

    if report["non_canonical_files"]:
        print("\n(!) Hay archivos NO canónicos:")
        for item in report["non_canonical_files"]:
            print(f"  - {item}")
        return 2

    # Resumen disco
    def dir_bytes(p: Path) -> int:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

    raw_bytes = dir_bytes(INPUT_DIR)
    new_bytes = dir_bytes(OUTPUT_DIR)
    reduction = 100 * (1 - new_bytes / raw_bytes) if raw_bytes else 0.0

    print("\n" + "=" * 70)
    print("RESUMEN CONVERSIÓN")
    print("=" * 70)
    print(f"  Raw  ({INPUT_DIR}): {raw_bytes / 1e9:.3f} GB")
    print(f"  16k  ({OUTPUT_DIR}): {new_bytes / 1e9:.3f} GB")
    print(f"  Reducción: {reduction:.1f}%")
    print(f"\n  Metadata 16k: {meta_16k_path}")
    print(f"  WAVs canónicos verificados: {report['canonical_files']}/{report['total_files']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
