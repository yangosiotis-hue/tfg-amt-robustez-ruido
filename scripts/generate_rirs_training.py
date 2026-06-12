"""
generate_rirs_training.py
=========================
Genera el conjunto de RIRs para training, combinando:
    - 1 RIR real (Naumburg Bandshell, RT60 ≈ 0.23s) preprocesada a formato canónico
    - 22 RIRs sintéticas generadas con pyroomacoustics

Las otras 6 RIRs reales se distribuyen al test set por RT60 medido (no son
training). Naumburg se queda en training porque su RT60 (0.23s) no encaja con
ningún escenario de test pero aporta diversidad seca al augmentation.

Distribución de las 22 sintéticas por perfil de sala (recalibrado 2026-05
contra Beranek 2004 / ISO 3382-1):
    - small_room: 5 RIRs (salón, oficina pequeña)   RT60 ≈ 0.3-0.5s
    - medium_room: 10 RIRs (bar, cafetería, aula)   RT60 ≈ 0.5-1.0s
    - concert_hall_small: 7 RIRs (teatro/sala mediana ocupada) RT60 ≈ 1.0-1.6s

Perfil `large_reverberant` eliminado: los RT60 que generaba (2.5-4s) no son
representativos de salas reales ocupadas (datos Beranek). Las salas reverberantes
realistas (auditorio ocupado, 1.8-2.4s) se generan en el test set.

Estructura de salida:
    ../RIR/RIRs_training/
        descargadas/        (1 RIR real: Naumburg)
        small_room/         (5 RIRs sintéticas)
        medium_room/        (10 RIRs sintéticas)
        concert_hall_small/ (7 RIRs sintéticas)

Total: 23 RIRs.

Uso:
    python generate_rirs_training.py
"""

import sys
import shutil
from pathlib import Path
import numpy as np
import soundfile as sf

try:
    import pyroomacoustics as pra
except ImportError:
    print("ERROR: pyroomacoustics no instalado.")
    print("Instala con: pip install pyroomacoustics")
    sys.exit(1)

from audio_utils import (
    estimate_rt60,
    normalize_rir,
    convert_to_canonical,
    CANONICAL_FS,
)


# ============================================================================
# CONFIGURACIÓN — AJUSTA ESTAS RUTAS A TU ESTRUCTURA
# ============================================================================

# Carpeta donde tienes las 7 RIRs descargadas (reorganizada 2026-05)
RIRS_DESCARGADAS_DIR = Path("../RIR/RIRs_descargadas")

# Carpeta de salida con las RIRs de training
RIRS_TRAINING_DIR = Path("../RIR/RIRs_training")

# RIRs descargadas asignadas a training (por RT60 medido).
# Solo Naumburg (RT60 = 0.23s, bandshell exterior) entra en training porque
# su acústica muy seca no encaja con ningún escenario de test (bar 0.6-0.9s,
# sala 1.0-1.4s, auditorio 1.8-2.4s). El resto van a test.
TRAINING_REAL_RIRS = [
    "Naumburg Bandshell Central Park New York.wav",
]

# Semilla global para reproducibilidad
SEED_TRAINING = 42


# ============================================================================
# Perfiles de salas sintéticas
# ============================================================================

ROOM_PROFILES = {
    'small_room': {
        'dim_ranges': {
            'length': (3.0, 5.0),
            'width':  (3.0, 5.0),
            'height': (2.4, 2.8),
        },
        'absorption_range': (0.20, 0.40),
        'n_rirs': 5,
        'description': 'Salón / oficina pequeña, RT60 esperado 0.3-0.5s',
    },
    'medium_room': {
        'dim_ranges': {
            'length': (6.0, 12.0),
            'width':  (5.0, 10.0),
            'height': (2.8, 4.0),
        },
        'absorption_range': (0.15, 0.35),
        'n_rirs': 10,
        'description': 'Bar/cafetería/aula mediana, RT60 esperado 0.5-1.0s',
    },
    'concert_hall_small': {
        'dim_ranges': {
            'length': (15.0, 25.0),
            'width':  (10.0, 18.0),
            'height': (5.0, 8.0),
        },
        # Recalibrado 2026-05: previo (0.10-0.25) generaba RT60 1.46-2.55s
        # (too high para teatros pequeños/medianos ocupados, que están en
        # 1.0-1.6s según Beranek). Subimos absorción a 0.22-0.38 para bajar
        # el RT60 al rango realista. Sabine sobre V≈2000m³ predice α=0.18-0.30
        # para 1.0-1.6s; añadimos margen por sobrestimación de ray-tracing.
        'absorption_range': (0.22, 0.38),
        'n_rirs': 7,
        'description': 'Teatro mediano / sala concierto pequeña ocupada, RT60 esperado 1.0-1.6s',
    },
    # 'large_reverberant' eliminado en recalibración 2026-05.
    # Las salas con RT60 > 2s ocupadas son raras (solo grandes auditorios y
    # catedrales). Los rangos 2.5-4s que se generaban aquí no son representativos
    # del caso de uso (móvil en concierto/bar). Las salas reverberantes realistas
    # (auditorio grande ocupado, RT60 1.8-2.4s) se generan SOLO en el test set.
}


# ============================================================================
# Generación de una RIR individual
# ============================================================================

def generate_rir(room_dim, absorption, fs=CANONICAL_FS, max_order=12,
                 source_pos=None, mic_pos=None, rng=None,
                 use_ray_tracing=True):
    """
    Genera una RIR para una sala rectangular (ShoeBox) con parámetros dados.

    Por defecto combina Image Source Method (reflexiones tempranas hasta
    `max_order`) con Ray Tracing estocástico para la cola tardía. Sin ray
    tracing, las salas grandes obtienen un RT60 medido muy por debajo del real
    porque la cola se trunca en `max_order`.

    Args:
        room_dim: [largo, ancho, alto] en metros
        absorption: coeficiente de absorción (0-1) homogéneo en paredes
        fs: sample rate de salida
        max_order: número máximo de reflexiones ISM (early reflections)
        source_pos: posición [x, y, z] de la fuente (piano). Si None, aleatoria.
        mic_pos: posición [x, y, z] del micrófono. Si None, aleatoria.
        rng: numpy random Generator (para reproducibilidad)
        use_ray_tracing: si True, añade ray tracing para cola tardía realista

    Returns:
        rir: numpy array con la respuesta al impulso
    """
    if rng is None:
        rng = np.random.default_rng()

    # Material homogéneo
    material = pra.Material(energy_absorption=absorption)

    # Crear sala (con ray tracing y air absorption)
    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=material,
        max_order=max_order,
        ray_tracing=use_ray_tracing,
        air_absorption=True,
    )

    if use_ray_tracing:
        # Cola larga estocástica. n_rays alto = mejor estimación pero más lento.
        room.set_ray_tracing(
            receiver_radius=0.5,
            n_rays=10000,
            energy_thres=1e-7,
        )

    # Posición de la fuente
    if source_pos is None:
        source_pos = [
            rng.uniform(0.5, room_dim[0] - 0.5),
            rng.uniform(0.5, room_dim[1] - 0.5),
            rng.uniform(0.8, min(1.5, room_dim[2] - 0.5)),  # piano a altura típica
        ]

    # Posición del micrófono, asegurando distancia mínima de 1m respecto a la fuente
    if mic_pos is None:
        for _ in range(100):  # máximo 100 intentos
            mic_pos = [
                rng.uniform(0.5, room_dim[0] - 0.5),
                rng.uniform(0.5, room_dim[1] - 0.5),
                rng.uniform(1.2, min(1.8, room_dim[2] - 0.5)),  # altura de oyente
            ]
            distance = np.linalg.norm(np.array(source_pos) - np.array(mic_pos))
            if distance >= 1.0:
                break

    room.add_source(source_pos)
    room.add_microphone(mic_pos)

    # Computar RIR
    room.compute_rir()
    rir = np.array(room.rir[0][0])

    return rir


# ============================================================================
# Generación de RIRs por perfil
# ============================================================================

def generate_rirs_for_profile(profile_name, output_dir, base_seed=0):
    """Genera todas las RIRs sintéticas para un perfil de sala."""
    profile = ROOM_PROFILES[profile_name]
    output_path = Path(output_dir) / profile_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    n_rirs = profile['n_rirs']
    print(f"\n--- {profile_name} ({n_rirs} RIRs) ---")
    print(f"    {profile['description']}")
    
    rt60_values = []
    
    for i in range(n_rirs):
        # RNG independiente por RIR para reproducibilidad
        rng = np.random.default_rng(base_seed + i)
        
        # Muestrear dimensiones y absorción
        length = rng.uniform(*profile['dim_ranges']['length'])
        width  = rng.uniform(*profile['dim_ranges']['width'])
        height = rng.uniform(*profile['dim_ranges']['height'])
        room_dim = [length, width, height]
        absorption = rng.uniform(*profile['absorption_range'])
        
        # Generar RIR
        rir = generate_rir(
            room_dim=room_dim,
            absorption=absorption,
            fs=CANONICAL_FS,
            max_order=12,
            rng=rng,
        )
        
        # Normalizar por peak
        rir = normalize_rir(rir)
        
        # Estimar RT60
        rt60 = estimate_rt60(rir, CANONICAL_FS)
        rt60_values.append(rt60)
        
        # Guardar
        filename = f"{profile_name}_{i:03d}_rt60_{rt60:.2f}s.wav"
        sf.write(
            str(output_path / filename),
            rir,
            CANONICAL_FS,
            subtype='PCM_16',
        )
        
        print(f"    [{i+1}/{n_rirs}] dim=[{length:.1f}x{width:.1f}x{height:.1f}] "
              f"abs={absorption:.2f}  RT60={rt60:.2f}s")
    
    # Estadísticas del perfil
    valores_validos = [v for v in rt60_values if v > 0]
    if valores_validos:
        print(f"    RT60: min={min(valores_validos):.2f}s, "
              f"max={max(valores_validos):.2f}s, "
              f"mean={np.mean(valores_validos):.2f}s")


# ============================================================================
# Procesamiento de RIRs descargadas (5 para training)
# ============================================================================

def process_downloaded_rirs():
    """
    Convierte las RIRs descargadas asignadas a training (lista nominal en
    TRAINING_REAL_RIRS) al formato canónico y las guarda en
    'descargadas/' de RIRs_training.

    Asignación por RT60 medido (no por orden alfabético), justificada en la
    cabecera del módulo.
    """
    print("\n--- Procesando RIRs descargadas para training ---")

    if not RIRS_DESCARGADAS_DIR.exists():
        print(f"[!] No existe {RIRS_DESCARGADAS_DIR}, saltando RIRs descargadas.")
        return

    destino_dir = RIRS_TRAINING_DIR / "descargadas"
    destino_dir.mkdir(parents=True, exist_ok=True)

    para_training = []
    for nombre in TRAINING_REAL_RIRS:
        candidato = RIRS_DESCARGADAS_DIR / nombre
        if candidato.is_file():
            para_training.append(candidato)
        else:
            print(f"[!] No encontrado: {nombre}")

    if not para_training:
        print(f"[!] Ninguna de las RIRs de training se encontró en {RIRS_DESCARGADAS_DIR}.")
        return

    for rir_path in para_training:
        # Cargar
        rir, fs = sf.read(str(rir_path))
        
        # Convertir a mono si es necesario
        if rir.ndim > 1:
            rir = rir.mean(axis=1)
        
        # Resamplear a 16 kHz si es necesario
        if fs != CANONICAL_FS:
            import librosa
            rir = librosa.resample(rir, orig_sr=fs, target_sr=CANONICAL_FS)
        
        # Normalizar por peak (no por loudness, son RIRs)
        rir = normalize_rir(rir)
        
        # Estimar RT60
        rt60 = estimate_rt60(rir, CANONICAL_FS)
        
        # Guardar con nombre informativo
        nombre_base = rir_path.stem
        filename = f"descargada_{nombre_base}_rt60_{rt60:.2f}s.wav"
        destino = destino_dir / filename
        
        sf.write(str(destino), rir.astype(np.float32), CANONICAL_FS, subtype='PCM_16')
        print(f"    ✓ {nombre_base}  →  RT60={rt60:.2f}s")

    print(f"    {len(para_training)} RIRs descargadas procesadas")


# ============================================================================
# Punto de entrada
# ============================================================================

def main():
    print("=" * 70)
    print("GENERACIÓN DE RIRS PARA TRAINING")
    print("=" * 70)
    print(f"\nDestino: {RIRS_TRAINING_DIR.absolute()}")
    
    # Limpiar destino si existe (para evitar mezclar runs antiguos)
    if RIRS_TRAINING_DIR.exists():
        respuesta = input(f"\n{RIRS_TRAINING_DIR} ya existe. ¿Borrar y regenerar? [s/N]: ")
        if respuesta.strip().lower() == 's':
            shutil.rmtree(RIRS_TRAINING_DIR)
            print("Carpeta anterior eliminada.")
        else:
            print("Abortado.")
            return
    
    RIRS_TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1) Procesar las RIRs descargadas para training
    process_downloaded_rirs()
    
    # 2) Generar RIRs sintéticas por perfil
    print("\n--- Generando RIRs sintéticas ---")
    base_seed = SEED_TRAINING * 1000
    for i, profile_name in enumerate(ROOM_PROFILES.keys()):
        # Cada perfil usa una semilla diferente para no solapar
        profile_seed = base_seed + i * 100
        generate_rirs_for_profile(profile_name, RIRS_TRAINING_DIR, profile_seed)
    
    # 3) Resumen
    n_reales = len(TRAINING_REAL_RIRS)
    total = sum(p['n_rirs'] for p in ROOM_PROFILES.values()) + n_reales
    print("\n" + "=" * 70)
    print(f"✓ Generadas {total} RIRs en total:")
    print(f"  - {n_reales} real(es) descargada(s)")
    for name, prof in ROOM_PROFILES.items():
        print(f"  - {prof['n_rirs']} sintéticas en {name}/")
    print(f"\nUbicación: {RIRS_TRAINING_DIR.absolute()}")
    print("\nVerifica la distribución de RT60 con:")
    print(f"  python audio_utils.py rt60_hist {RIRS_TRAINING_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
