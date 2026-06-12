"""
audio_utils.py
==============
Utilidades comunes para el pipeline de TFG:
- Estimación de RT60 (método Schroeder)
- Verificación de formato canónico
- Visualización de RIRs
- Cálculo y normalización de loudness

Formato canónico del pipeline:
    - WAV
    - 16000 Hz sample rate
    - 16 bit PCM
    - Mono (1 canal)
"""

from pathlib import Path
import numpy as np
import soundfile as sf


# ============================================================================
# Constantes de formato canónico
# ============================================================================

CANONICAL_FS = 16000
CANONICAL_CHANNELS = 1
CANONICAL_SUBTYPE = 'PCM_16'


# ============================================================================
# Estimación de RT60
# ============================================================================

def estimate_rt60(rir, fs):
    """
    Estima el RT60 de una RIR usando el método de Schroeder integration.
    
    Mide el decay de -5 dB a -35 dB (T30) y extrapola a RT60 multiplicando por 2.
    
    Args:
        rir: numpy array con la respuesta al impulso
        fs: sample rate en Hz
    
    Returns:
        rt60: RT60 estimado en segundos. -1.0 si no se pudo calcular
              (RIR demasiado corta o sin decay suficiente).
    """
    rir = np.asarray(rir).flatten()
    
    # Energía cuadrática
    rir_squared = rir ** 2
    
    # Integral de Schroeder (suma acumulada inversa)
    sch = np.cumsum(rir_squared[::-1])[::-1]
    
    # Convertir a dB normalizado
    if sch[0] <= 0:
        return -1.0
    
    sch_db = 10 * np.log10(sch / sch[0] + 1e-12)
    
    # Buscar los tiempos donde cruza -5 dB y -35 dB
    try:
        idx_5db = np.where(sch_db <= -5)[0][0]
        idx_35db = np.where(sch_db <= -35)[0][0]
        
        t_30 = (idx_35db - idx_5db) / fs
        rt60 = 2 * t_30
        return rt60
    except IndexError:
        return -1.0


# ============================================================================
# Verificación de formato canónico
# ============================================================================

def check_audio_format(filepath, expected_fs=CANONICAL_FS,
                       expected_channels=CANONICAL_CHANNELS,
                       expected_subtype=CANONICAL_SUBTYPE):
    """
    Verifica si un archivo de audio cumple con el formato canónico.
    
    Returns:
        (is_canonical, info_dict): tupla con booleano y diccionario de info.
    """
    info = sf.info(str(filepath))
    
    issues = []
    if info.samplerate != expected_fs:
        issues.append(f"sample_rate={info.samplerate} (esperado {expected_fs})")
    if info.channels != expected_channels:
        issues.append(f"channels={info.channels} (esperado {expected_channels})")
    if info.subtype != expected_subtype:
        issues.append(f"subtype={info.subtype} (esperado {expected_subtype})")
    
    info_dict = {
        'samplerate': info.samplerate,
        'channels': info.channels,
        'subtype': info.subtype,
        'duration_s': info.duration,
        'frames': info.frames,
        'issues': issues,
    }
    
    return len(issues) == 0, info_dict


def verify_directory(directory, recursive=True, verbose=True):
    """
    Verifica todos los archivos WAV de un directorio recursivamente.
    
    Returns:
        report: dict con estadísticas y archivos problemáticos.
    """
    directory = Path(directory)
    
    if recursive:
        files = list(directory.rglob("*.wav"))
    else:
        files = list(directory.glob("*.wav"))
    
    report = {
        'total_files': len(files),
        'canonical_files': 0,
        'non_canonical_files': [],
        'sample_rates': {},
        'channels': {},
        'subtypes': {},
    }
    
    for f in files:
        is_ok, info = check_audio_format(f)
        
        # Estadísticas
        sr = info['samplerate']
        ch = info['channels']
        st = info['subtype']
        report['sample_rates'][sr] = report['sample_rates'].get(sr, 0) + 1
        report['channels'][ch] = report['channels'].get(ch, 0) + 1
        report['subtypes'][st] = report['subtypes'].get(st, 0) + 1
        
        if is_ok:
            report['canonical_files'] += 1
        else:
            report['non_canonical_files'].append({
                'path': str(f.relative_to(directory)),
                'issues': info['issues'],
            })
    
    if verbose:
        print(f"\n=== Verificación de {directory} ===")
        print(f"Total archivos WAV: {report['total_files']}")
        print(f"En formato canónico: {report['canonical_files']}")
        print(f"Sample rates encontrados: {report['sample_rates']}")
        print(f"Canales encontrados: {report['channels']}")
        print(f"Subtypes encontrados: {report['subtypes']}")
        
        if report['non_canonical_files']:
            print(f"\nArchivos NO canónicos ({len(report['non_canonical_files'])}):")
            for item in report['non_canonical_files'][:10]:
                print(f"  - {item['path']}: {', '.join(item['issues'])}")
            if len(report['non_canonical_files']) > 10:
                print(f"  ... y {len(report['non_canonical_files']) - 10} más")
        else:
            print("\n✓ Todos los archivos están en formato canónico")
    
    return report


# ============================================================================
# Conversión a formato canónico
# ============================================================================

def convert_to_canonical(input_path, output_path, target_lufs=-23.0,
                         normalize_loudness=True):
    """
    Convierte un archivo de audio al formato canónico.
    
    Pasos:
        1. Carga (cualquier formato)
        2. Convierte a mono (promedio de canales si stereo)
        3. Resamplea a 16 kHz
        4. Normaliza loudness a target_lufs (si normalize_loudness=True)
        5. Guarda como WAV 16 bit PCM
    
    Args:
        input_path: ruta del archivo original
        output_path: ruta donde guardar el archivo canónico
        target_lufs: nivel de loudness objetivo en LUFS
        normalize_loudness: si False, solo convierte formato sin tocar loudness
    """
    import librosa
    
    # Cargar con librosa (resamplea y convierte a mono automáticamente)
    audio, _ = librosa.load(str(input_path), sr=CANONICAL_FS, mono=True)
    
    # Normalizar loudness
    if normalize_loudness:
        try:
            import pyloudnorm as pyln
            meter = pyln.Meter(CANONICAL_FS)
            current_loudness = meter.integrated_loudness(audio)
            
            # Si el audio es válido (no silencio absoluto)
            if not np.isinf(current_loudness) and not np.isnan(current_loudness):
                audio = pyln.normalize.loudness(audio, current_loudness, target_lufs)
        except ImportError:
            print("ADVERTENCIA: pyloudnorm no instalado. Saltando normalización LUFS.")
            print("  Instala con: pip install pyloudnorm")
    
    # Limitar a [-1, 1] para evitar clipping al guardar PCM
    peak = np.max(np.abs(audio))
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    
    # Guardar como WAV 16 bit PCM
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, CANONICAL_FS, subtype=CANONICAL_SUBTYPE)


# ============================================================================
# Detección de eventos y trimming de silencios
# ============================================================================

def detect_audio_events(audio, sr, threshold_db=-40.0, win_ms=20.0,
                        min_event_ms=50.0, min_gap_ms=300.0, margin_ms=50.0):
    """
    Detecta intervalos de actividad acústica en un clip por umbral de RMS.

    El algoritmo:
        1. Calcula RMS por ventanas de `win_ms` ms.
        2. Marca como "activo" las ventanas cuyo RMS está por encima del pico
           del clip menos `threshold_db` (p.ej. pico - 40 dB).
        3. Junta tramos activos separados por <= `min_gap_ms` (gaps cortos
           pertenecen al mismo evento, p.ej. fases dentro de una tos).
        4. Descarta tramos más cortos que `min_event_ms` (ruidito espurio).
        5. Añade un margen de `margin_ms` ms a cada lado de cada evento
           para preservar ataque y cola.

    Returns:
        Lista de tuplas (start_sample, end_sample). Vacía si no hay actividad.
    """
    audio = np.asarray(audio).flatten()
    win = max(1, int(round(win_ms / 1000.0 * sr)))
    n_frames = len(audio) // win
    if n_frames == 0:
        return []
    rms = np.array([
        np.sqrt(np.mean(audio[i*win:(i+1)*win] ** 2))
        for i in range(n_frames)
    ])
    if rms.max() == 0:
        return []
    rms_db = 20.0 * np.log10(rms + 1e-12)
    active = rms_db > (rms_db.max() + threshold_db)

    # Bridge small gaps (closing morfológico simple).
    gap_frames = max(1, int(round((min_gap_ms / 1000.0 * sr) / win)))
    closed = active.copy()
    i = 0
    while i < len(closed):
        if closed[i]:
            i += 1
            continue
        j = i
        while j < len(closed) and not closed[j]:
            j += 1
        # Solo cierra gaps interiores (no recortes externos).
        if j - i <= gap_frames and i > 0 and j < len(closed):
            closed[i:j] = True
        i = j

    # Extraer eventos como tramos contiguos activos.
    events_frames = []
    in_ev = False
    start = 0
    for i in range(len(closed)):
        if closed[i] and not in_ev:
            start = i
            in_ev = True
        elif not closed[i] and in_ev:
            events_frames.append((start, i))
            in_ev = False
    if in_ev:
        events_frames.append((start, len(closed)))

    # Filtrar por longitud mínima.
    min_event_frames = max(1, int(round(min_event_ms / 1000.0 * sr / win)))
    events_frames = [(s, e) for (s, e) in events_frames if (e - s) >= min_event_frames]

    # Convertir a samples y añadir margen.
    margin = int(round(margin_ms / 1000.0 * sr))
    events_samples = []
    for (s, e) in events_frames:
        start_sample = max(0, s * win - margin)
        end_sample = min(len(audio), e * win + margin)
        events_samples.append((start_sample, end_sample))
    return events_samples


def trim_edge_silence(audio, sr, threshold_db=-40.0, win_ms=20.0, margin_ms=100.0):
    """
    Recorta solo el silencio del principio y del final, conservando pausas
    internas. Pensado para clips de fondo continuo (conversación, ambiente,
    aplausos sostenidos, vítores) donde las pausas internas son naturales.

    Returns:
        Audio recortado. Si el clip está enteramente en silencio devuelve el
        clip original sin tocar.
    """
    audio = np.asarray(audio).flatten()
    events = detect_audio_events(
        audio, sr,
        threshold_db=threshold_db,
        win_ms=win_ms,
        min_event_ms=50.0,
        min_gap_ms=5000.0,  # gap enorme para que no parta nada
        margin_ms=margin_ms,
    )
    if not events:
        return audio
    start = events[0][0]
    end = events[-1][1]
    return audio[start:end]


# ============================================================================
# Normalización de RIR (peak, no loudness)
# ============================================================================

def normalize_rir(rir):
    """
    Normaliza una RIR por su peak absoluto.
    
    Las RIRs no se normalizan por loudness porque tienen un perfil
    de energía muy distinto (impulso + decay) que no encaja bien con
    métricas de loudness integrado.
    """
    peak = np.max(np.abs(rir))
    if peak > 0:
        return rir / peak
    return rir


# ============================================================================
# Visualización de RIRs
# ============================================================================

def visualize_rir(rir_path, save_to=None, show=True):
    """
    Visualiza una RIR: forma temporal + Schroeder decay.
    
    Útil para verificar visualmente que las RIRs generadas tienen sentido.
    """
    import matplotlib.pyplot as plt
    
    rir, fs = sf.read(str(rir_path))
    if rir.ndim > 1:
        rir = rir.mean(axis=1)
    
    t = np.arange(len(rir)) / fs
    rt60 = estimate_rt60(rir, fs)
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    
    # Forma temporal
    axes[0].plot(t, rir)
    axes[0].set_xlabel("Tiempo (s)")
    axes[0].set_ylabel("Amplitud")
    axes[0].set_title(f"RIR: {Path(rir_path).name}  |  RT60 ≈ {rt60:.2f}s")
    axes[0].grid(True, alpha=0.3)
    
    # Schroeder decay
    rir_squared = rir ** 2
    sch = np.cumsum(rir_squared[::-1])[::-1]
    sch_db = 10 * np.log10(sch / (sch[0] + 1e-12) + 1e-12)
    axes[1].plot(t, sch_db)
    axes[1].axhline(-5, color='gray', linestyle='--', alpha=0.5, label='-5 dB')
    axes[1].axhline(-35, color='gray', linestyle='--', alpha=0.5, label='-35 dB')
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].set_ylabel("Energía (dB)")
    axes[1].set_title("Schroeder decay")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([-80, 5])
    axes[1].legend()
    
    plt.tight_layout()
    
    if save_to:
        plt.savefig(save_to, dpi=100, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_rt60_histogram(rir_directory, save_to=None, show=True):
    """
    Histograma de RT60 de todas las RIRs de un directorio.
    
    Útil para verificar que la distribución de RT60 cubre el rango
    deseado y no está concentrada.
    """
    import matplotlib.pyplot as plt
    
    rir_directory = Path(rir_directory)
    rir_files = list(rir_directory.rglob("*.wav"))
    
    if not rir_files:
        print(f"No se encontraron RIRs en {rir_directory}")
        return
    
    # Calcular RT60 de cada RIR, agrupando por subcarpeta (categoría)
    categorias = {}
    for f in rir_files:
        rir, fs = sf.read(str(f))
        if rir.ndim > 1:
            rir = rir.mean(axis=1)
        rt60 = estimate_rt60(rir, fs)
        
        categoria = f.parent.name
        if categoria not in categorias:
            categorias[categoria] = []
        categorias[categoria].append(rt60)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(categorias)))
    for (cat, valores), color in zip(categorias.items(), colors):
        ax.hist(valores, bins=15, alpha=0.6, label=cat, color=color)
    
    ax.set_xlabel("RT60 (s)")
    ax.set_ylabel("Número de RIRs")
    ax.set_title(f"Distribución de RT60 en {rir_directory.name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_to:
        plt.savefig(save_to, dpi=100, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()
    
    # También imprimir estadísticas
    print(f"\n=== Estadísticas RT60 en {rir_directory.name} ===")
    for cat, valores in categorias.items():
        valores_validos = [v for v in valores if v > 0]
        if valores_validos:
            print(f"  {cat}: n={len(valores_validos)}, "
                  f"min={min(valores_validos):.2f}s, "
                  f"max={max(valores_validos):.2f}s, "
                  f"mean={np.mean(valores_validos):.2f}s")


# ============================================================================
# Punto de entrada (modo CLI)
# ============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Uso:")
        print("  python audio_utils.py verify <directorio>")
        print("  python audio_utils.py rt60_hist <directorio_rirs>")
        print("  python audio_utils.py visualize <archivo_rir.wav>")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "verify":
        verify_directory(sys.argv[2])
    elif command == "rt60_hist":
        plot_rt60_histogram(sys.argv[2])
    elif command == "visualize":
        visualize_rir(sys.argv[2])
    else:
        print(f"Comando desconocido: {command}")
        sys.exit(1)
