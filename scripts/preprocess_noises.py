"""
preprocess_noises.py
====================
Verifica y/o preprocesa los archivos de ruido al formato canónico del pipeline.

Formato canónico:
    - WAV
    - 16000 Hz sample rate
    - Mono (1 canal)
    - 16 bit PCM
    - Loudness normalizado a -23 LUFS

Uso:
    1. Solo verificar:
        python preprocess_noises.py verify
    
    2. Verificar y procesar (genera carpeta nueva con archivos canónicos):
        python preprocess_noises.py process

Ajusta las rutas RUIDOS_DIR_ORIGINAL y RUIDOS_DIR_CANONICAL según tu estructura.
"""

import sys
from pathlib import Path
import numpy as np
import soundfile as sf

from audio_utils import (
    verify_directory,
    convert_to_canonical,
    detect_audio_events,
    trim_edge_silence,
    CANONICAL_FS,
    CANONICAL_CHANNELS,
    CANONICAL_SUBTYPE,
)


# ============================================================================
# CONFIGURACIÓN — AJUSTA ESTAS RUTAS A TU ESTRUCTURA
# ============================================================================

# Ruta a la carpeta donde tienes los ruidos descargados
# (organización 2026-05: las fuentes viven dentro de Ruidos/, no en la raíz)
RUIDOS_DIR_ORIGINAL = Path("../Ruidos/Ruidos training")

# Ruta donde se guardarán los ruidos en formato canónico
# (solo se usa si ejecutas el modo 'process')
RUIDOS_DIR_CANONICAL = Path("../Ruidos/Ruidos_canonical")

# Subcategorías esperadas (deben coincidir con las subcarpetas reales bajo RUIDOS_DIR_ORIGINAL)
CATEGORIAS_ESPERADAS = ["conversacion", "aplausos", "vitoreos", "ambiente", "transitorio"]

# Extensiones de entrada admitidas. La salida siempre es .wav (PCM_16, 16 kHz, mono).
# Incluye mayúsculas/minúsculas porque pathlib.glob distingue caso en todas las plataformas.
EXTENSIONES_ENTRADA = [
    "*.wav", "*.WAV",
    "*.flac", "*.FLAC",
    "*.mp3", "*.MP3",
    "*.ogg", "*.OGG",
]

# Nivel de loudness objetivo (LUFS)
TARGET_LUFS = -23.0

# Categorías que reciben tratamiento "split por eventos" en lugar de "trim de bordes".
# Para estas, cada clip de origen puede generar 1..N clips de salida, uno por evento.
CATEGORIAS_SPLIT_EVENTOS = {"transitorio"}

# Parámetros de la detección de actividad acústica.
# Aplican a todas las categorías (mismo umbral), pero el efecto cambia:
#   - en SPLIT_EVENTOS  → se separan eventos internos (gap por defecto 300 ms)
#   - en el resto       → solo recorta bordes (gap interno se ignora)
EVENT_THRESHOLD_DB = -40.0
EVENT_MIN_MS = 50.0          # eventos más cortos se descartan
EVENT_GAP_MS = 300.0         # gaps menores se cierran (forman un mismo evento)
EVENT_MARGIN_MS = 50.0       # margen añadido a cada lado del evento detectado
EDGE_TRIM_MARGIN_MS = 100.0  # margen para el trim de bordes (más generoso)


def _procesar_clip_canonico(audio, sr_objetivo, target_lufs, normalize_loudness):
    """Aplica resampleo a sr_objetivo, mono, LUFS y peak-limit. Devuelve el
    audio listo para detectar eventos o guardar.

    Reimplementa la lógica de convert_to_canonical() pero trabajando en memoria
    (no toca disco). Necesario porque la detección de eventos debe correr DESPUÉS
    del resampleo y normalización LUFS, no antes.
    """
    import librosa
    import pyloudnorm as pyln

    # Si el audio ya está en sr_objetivo no resamplea (ahorra tiempo).
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # (La carga con librosa.load(sr=sr_objetivo, mono=True) ya hace esto, pero
    # nos cubre por si en el futuro este código se reusa con audio precargado).

    if normalize_loudness:
        try:
            meter = pyln.Meter(sr_objetivo)
            loudness = meter.integrated_loudness(audio)
            if not np.isinf(loudness) and not np.isnan(loudness):
                audio = pyln.normalize.loudness(audio, loudness, target_lufs)
        except Exception as e:
            print(f"    [WARN] LUFS skip: {e}")

    peak = np.max(np.abs(audio))
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    return audio.astype(np.float32)


def _listar_audios(directorio: Path):
    """Devuelve todos los archivos de audio en 'directorio' cuya extensión está
    en EXTENSIONES_ENTRADA. No recursivo.

    NOTA: en Windows pathlib.glob es case-insensitive, por lo que '*.wav' y
    '*.WAV' devuelven los mismos archivos. Deduplicamos por path resuelto
    para evitar procesar dos veces el mismo clip."""
    vistos = set()
    archivos = []
    for patron in EXTENSIONES_ENTRADA:
        for p in directorio.glob(patron):
            clave = str(p.resolve()).lower()
            if clave not in vistos:
                vistos.add(clave)
                archivos.append(p)
    return sorted(archivos)


# ============================================================================
# Verificación
# ============================================================================

def verify_noises():
    """Verifica que los ruidos están en formato canónico."""
    print("=" * 70)
    print("VERIFICACIÓN DE RUIDOS")
    print("=" * 70)
    
    if not RUIDOS_DIR_ORIGINAL.exists():
        print(f"ERROR: No existe la carpeta {RUIDOS_DIR_ORIGINAL}")
        print("Ajusta la variable RUIDOS_DIR_ORIGINAL al inicio del script.")
        return False
    
    # Verificar que existen las subcategorías esperadas
    print(f"\nBuscando subcategorías en {RUIDOS_DIR_ORIGINAL.absolute()}:")
    categorias_encontradas = []
    for cat in CATEGORIAS_ESPERADAS:
        cat_path = RUIDOS_DIR_ORIGINAL / cat
        if cat_path.exists() and cat_path.is_dir():
            n_files = len(_listar_audios(cat_path))
            print(f"  ✓ {cat}/  ({n_files} archivos de audio)")
            categorias_encontradas.append(cat)
        else:
            print(f"  ✗ {cat}/  NO ENCONTRADA")
    
    if not categorias_encontradas:
        print("\nERROR: No se encontró ninguna subcategoría esperada.")
        return False
    
    # Verificar formato de cada categoría
    todo_canonico = True
    for cat in categorias_encontradas:
        cat_path = RUIDOS_DIR_ORIGINAL / cat
        report = verify_directory(cat_path, recursive=True, verbose=True)
        if report['non_canonical_files']:
            todo_canonico = False
    
    print("\n" + "=" * 70)
    if todo_canonico:
        print("✓ TODOS los ruidos están en formato canónico")
        print("  Puedes usarlos directamente en el pipeline.")
    else:
        print("⚠ Algunos archivos NO están en formato canónico")
        print("  Ejecuta: python preprocess_noises.py process")
    print("=" * 70)
    
    return todo_canonico


# ============================================================================
# Procesamiento (conversión a formato canónico)
# ============================================================================

def process_noises(normalize_loudness=True):
    """
    Convierte todos los ruidos al formato canónico.
    
    Args:
        normalize_loudness: si True, normaliza loudness a TARGET_LUFS.
    """
    print("=" * 70)
    print("PROCESAMIENTO DE RUIDOS A FORMATO CANÓNICO")
    print("=" * 70)
    
    if not RUIDOS_DIR_ORIGINAL.exists():
        print(f"ERROR: No existe la carpeta {RUIDOS_DIR_ORIGINAL}")
        return
    
    print(f"\nOrigen:  {RUIDOS_DIR_ORIGINAL.absolute()}")
    print(f"Destino: {RUIDOS_DIR_CANONICAL.absolute()}")
    print(f"Normalización LUFS: {'sí (-23 LUFS)' if normalize_loudness else 'NO'}")
    
    # Crear carpeta destino
    RUIDOS_DIR_CANONICAL.mkdir(parents=True, exist_ok=True)
    
    import librosa  # local import para no penalizar el import del modulo

    total_clips_origen = 0
    total_clips_salida = 0
    total_errores = 0
    stats_por_cat = {}  # cat -> (n_in, n_out)

    for cat in CATEGORIAS_ESPERADAS:
        cat_origen = RUIDOS_DIR_ORIGINAL / cat
        cat_destino = RUIDOS_DIR_CANONICAL / cat

        if not cat_origen.exists():
            print(f"\n[!] Saltando {cat}/ (no existe en origen)")
            continue

        cat_destino.mkdir(parents=True, exist_ok=True)

        archivos = _listar_audios(cat_origen)
        modo = "SPLIT EVENTOS" if cat in CATEGORIAS_SPLIT_EVENTOS else "TRIM BORDES"
        print(f"\n--- Procesando {cat}/ ({len(archivos)} archivos, modo: {modo}) ---")

        n_in = len(archivos)
        n_out = 0

        for archivo in archivos:
            try:
                # 1) Cargar a SR canónico, mono.
                audio, _ = librosa.load(str(archivo), sr=CANONICAL_FS, mono=True)
                # 2) Normalizar LUFS + peak limit.
                audio = _procesar_clip_canonico(
                    audio, CANONICAL_FS, TARGET_LUFS, normalize_loudness
                )
                # 3) Decidir trim vs split por categoría.
                if cat in CATEGORIAS_SPLIT_EVENTOS:
                    eventos = detect_audio_events(
                        audio, CANONICAL_FS,
                        threshold_db=EVENT_THRESHOLD_DB,
                        min_event_ms=EVENT_MIN_MS,
                        min_gap_ms=EVENT_GAP_MS,
                        margin_ms=EVENT_MARGIN_MS,
                    )
                    if not eventos:
                        print(f"  ! SKIP (sin actividad): {archivo.name}")
                        continue
                    # Un fichero por evento. Si solo hay 1, mantiene el stem original.
                    for i, (s, e) in enumerate(eventos):
                        sub = audio[s:e]
                        if len(eventos) == 1:
                            destino = cat_destino / (archivo.stem + ".wav")
                        else:
                            destino = cat_destino / f"{archivo.stem}_e{i+1:02d}.wav"
                        sf.write(str(destino), sub, CANONICAL_FS, subtype=CANONICAL_SUBTYPE)
                        n_out += 1
                    if len(eventos) > 1:
                        print(f"  + {archivo.name}  ({len(eventos)} eventos -> {len(eventos)} clips)")
                    else:
                        print(f"  + {archivo.name}")
                else:
                    # Trim de bordes, conserva pausas internas.
                    trimmed = trim_edge_silence(
                        audio, CANONICAL_FS,
                        threshold_db=EVENT_THRESHOLD_DB,
                        margin_ms=EDGE_TRIM_MARGIN_MS,
                    )
                    destino = cat_destino / (archivo.stem + ".wav")
                    sf.write(str(destino), trimmed, CANONICAL_FS, subtype=CANONICAL_SUBTYPE)
                    n_out += 1
                    dur_in = len(audio) / CANONICAL_FS
                    dur_out = len(trimmed) / CANONICAL_FS
                    saved = dur_in - dur_out
                    note = f"  ({dur_in:.1f}s -> {dur_out:.1f}s, -{saved:.2f}s silencio)"
                    print(f"  + {archivo.name}{note}")
            except Exception as e:
                total_errores += 1
                print(f"  ! ERROR {archivo.name}: {e}")

        stats_por_cat[cat] = (n_in, n_out)
        total_clips_origen += n_in
        total_clips_salida += n_out

    print("\n" + "=" * 70)
    print(f"Resumen: {total_clips_origen} clips de origen -> {total_clips_salida} clips canonicos")
    print(f"         {total_errores} errores")
    for cat, (ni, no) in stats_por_cat.items():
        delta = no - ni
        marca = f"(+{delta})" if delta > 0 else "(=)" if delta == 0 else f"({delta})"
        print(f"  {cat:<14} {ni:>3} -> {no:>3}  {marca}")
    print("=" * 70)
    
    if total_clips_salida > 0:
        print(f"\nVerificando archivos generados en {RUIDOS_DIR_CANONICAL}...")
        verify_directory(RUIDOS_DIR_CANONICAL, recursive=True, verbose=True)


# ============================================================================
# Punto de entrada
# ============================================================================

def print_usage():
    print(__doc__)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(0)
    
    mode = sys.argv[1].lower()
    
    if mode == "verify":
        verify_noises()
    elif mode == "process":
        # Por defecto SÍ normaliza loudness
        # Para desactivar, pasa --no-normalize como argumento adicional
        normalize = "--no-normalize" not in sys.argv
        process_noises(normalize_loudness=normalize)
    else:
        print(f"Modo desconocido: {mode}")
        print_usage()
        sys.exit(1)
