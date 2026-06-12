"""
generate_rirs_test.py
=====================
Genera el conjunto de RIRs para test set, combinando:
    - 6 RIRs reales (de las 7 descargadas) distribuidas por RT60 medido a su
      escenario correspondiente
    - 8 RIRs sintéticas generadas con pyroomacoustics (recalibradas 2026-05)

IMPORTANTE: Estas RIRs se generan con una semilla DIFERENTE a las de training
para garantizar que NO hay solapamiento entre conjuntos sintéticos.

Cambios respecto a versión anterior (mayo 2026):
    - Eliminado el escenario `descargada_real` (las reales se distribuyen por
      RT60 a los escenarios apropiados, no son escenario propio).
    - `auditorio_grande` recalibrado a RT60 1.8-2.4s (era 4.5-6.4s, irrealista
      para concert halls ocupados según Beranek 2004).
    - Ampliados auditorio_grande de 2 a 4 RIRs sintéticas para más variedad.

Distribución resultante por escenario:
    bar_cafeteria      = 2 sintéticas + 3 reales (Mills, City Heights, Steinman)
    sala_concierto     = 2 sintéticas + 3 reales (Conrad Prebys, Space 4, Orpheum)
    auditorio_grande   = 4 sintéticas (no hay reales en su rango de RT60)

Estructura de salida:
    ../RIR/RIRs_test/
        bar_cafeteria/      (5 RIRs: 2 sintéticas + 3 reales)
        sala_concierto/     (5 RIRs: 2 sintéticas + 3 reales)
        auditorio_grande/   (4 RIRs sintéticas)

Total: 14 RIRs para test.

Uso:
    python generate_rirs_test.py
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
    CANONICAL_FS,
)

from generate_rirs_training import (
    generate_rir,
    RIRS_DESCARGADAS_DIR,
)


# ============================================================================
# CONFIGURACIÓN — AJUSTA ESTAS RUTAS A TU ESTRUCTURA
# ============================================================================

# Carpeta de salida con las RIRs de test (reorganizada 2026-05)
RIRS_TEST_DIR = Path("../RIR/RIRs_test")

# Semilla específica para test (DIFERENTE de la de training: 42)
SEED_TEST = 9999

# Asignación nominal de RIRs reales a escenarios por RT60 medido.
# Justificación de cada asignación en docs (RT60 contrastado con Beranek 2004).
TEST_REAL_RIRS_ASSIGNMENT = {
    "bar_cafeteria": [
        # Rango bar_cafeteria objetivo: 0.6-0.9s
        "Mills Greek Theater Oakland California.wav",                        # 0.66s
        "City Heights Performance Annex San Diego California.wav",           # 0.60s
        "Steinman Hall Millersville University Pennsylvania.wav",            # 0.93s
    ],
    "sala_concierto": [
        # Rango sala_concierto objetivo: 1.0-1.4s (teatro mediano ocupado)
        "Conrad Prebys Concert Hall Seat F111 UC San Diego California.wav",  # 1.21s
        "Space 4 Art Gallery San Diego California.wav",                      # 1.24s
        "Orpheum Theatre Omaha Grand Tier D8 Nebraska.wav",                  # 1.34s
    ],
    # auditorio_grande: ninguna RIR real llega a 1.8-2.4s; solo sintéticas.
}


# ============================================================================
# Perfiles de salas para test
# Cada perfil tiene parámetros FIJOS (no rangos aleatorios) para reproducibilidad
# ============================================================================

TEST_ROOM_CONFIGS = {
    'bar_cafeteria': [
        # 2 RIRs con configuraciones específicas, RT60 objetivo 0.6-0.9s
        {
            'room_dim': [8.0, 6.0, 3.0],
            'absorption': 0.25,
            'description': 'Bar mediano',
        },
        {
            'room_dim': [10.0, 7.5, 3.2],
            'absorption': 0.20,
            'description': 'Cafetería amplia',
        },
    ],
    'sala_concierto': [
        # 2 RIRs con RT60 objetivo 1.0-1.4s (teatro mediano ocupado, tipo Orpheum)
        # Absorción subida respecto a versión anterior para alinearse con
        # Beranek 2004 / ISO 3382 (salas reales ocupadas).
        {
            'room_dim': [18.0, 12.0, 6.0],
            'absorption': 0.25,
            'description': 'Sala de concierto pequeña ocupada',
        },
        {
            'room_dim': [22.0, 15.0, 7.0],
            'absorption': 0.22,
            'description': 'Sala de concierto mediana ocupada',
        },
    ],
    'auditorio_grande': [
        # 4 RIRs con RT60 objetivo 1.8-2.4s (auditorio ocupado tipo Carnegie /
        # Symphony Hall Boston / Concertgebouw, según mediciones de Beranek 2004).
        # Calibrado iterativamente contra ray-tracing pyroomacoustics: las
        # predicciones de Sabine subestiman ~15-20% el RT60 que produce el
        # ray-tracing, por lo que los valores α aquí son ~20% más altos que
        # los que daría Sabine para los RT60 objetivo.
        {
            'room_dim': [28.0, 20.0, 9.0],
            'absorption': 0.22,
            'description': 'Auditorio universitario grande ocupado (objetivo ~2.0s)',
        },
        {
            'room_dim': [30.0, 22.0, 10.0],
            'absorption': 0.26,
            'description': 'Concert hall tipo Carnegie (objetivo ~1.9s)',
        },
        {
            'room_dim': [32.0, 24.0, 11.0],
            'absorption': 0.24,
            'description': 'Concert hall tipo Symphony Boston (objetivo ~2.1s)',
        },
        {
            'room_dim': [35.0, 22.0, 12.0],
            'absorption': 0.25,
            'description': 'Auditorio amplio tipo Royal Albert Hall (objetivo ~2.3s)',
        },
    ],
}


# ============================================================================
# Generación de RIRs sintéticas para test
# ============================================================================

def generate_test_rirs_synthetic():
    """Genera las RIRs sintéticas con configuraciones fijas."""
    print("\n--- Generando RIRs sintéticas para test ---")
    
    for escenario, configs in TEST_ROOM_CONFIGS.items():
        escenario_dir = RIRS_TEST_DIR / escenario
        escenario_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n  {escenario}/")
        
        for i, config in enumerate(configs):
            # RNG independiente para cada RIR de test, con semilla específica
            rng = np.random.default_rng(SEED_TEST + hash(escenario) % 1000 + i)
            
            rir = generate_rir(
                room_dim=config['room_dim'],
                absorption=config['absorption'],
                fs=CANONICAL_FS,
                max_order=12,
                rng=rng,
            )
            
            # Normalizar por peak
            rir = normalize_rir(rir)
            
            # Estimar RT60
            rt60 = estimate_rt60(rir, CANONICAL_FS)
            
            # Guardar
            filename = f"{escenario}_{i:02d}_rt60_{rt60:.2f}s.wav"
            sf.write(
                str(escenario_dir / filename),
                rir,
                CANONICAL_FS,
                subtype='PCM_16',
            )
            
            print(f"    ✓ {config['description']}: dim={config['room_dim']} "
                  f"abs={config['absorption']:.2f} RT60={rt60:.2f}s")


# ============================================================================
# Procesamiento de las 2 RIRs descargadas reservadas para test
# ============================================================================

def distribute_real_rirs_to_scenarios():
    """
    Distribuye las RIRs reales descargadas a los escenarios de test según
    la asignación nominal por RT60 medido (TEST_REAL_RIRS_ASSIGNMENT).

    Cada RIR se procesa al formato canónico (16 kHz mono, normalización peak)
    y se guarda en la subcarpeta del escenario asignado, junto con las
    sintéticas. Resultado: cada escenario contiene una mezcla heterogénea
    de RIRs reales y sintéticas que cubren el rango de RT60 objetivo.
    """
    print("\n--- Distribuyendo RIRs reales a escenarios por RT60 ---")

    if not RIRS_DESCARGADAS_DIR.exists():
        print(f"[!] No existe {RIRS_DESCARGADAS_DIR}, saltando RIRs reales.")
        return

    total_distribuidas = 0
    for escenario, rir_filenames in TEST_REAL_RIRS_ASSIGNMENT.items():
        destino_dir = RIRS_TEST_DIR / escenario
        destino_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n  → {escenario}/")
        for nombre in rir_filenames:
            origen = RIRS_DESCARGADAS_DIR / nombre
            if not origen.is_file():
                print(f"    [!] No encontrada: {nombre}")
                continue

            # Cargar y procesar a canónico
            rir, fs = sf.read(str(origen))
            if rir.ndim > 1:
                rir = rir.mean(axis=1)
            if fs != CANONICAL_FS:
                import librosa
                rir = librosa.resample(rir, orig_sr=fs, target_sr=CANONICAL_FS)
            rir = normalize_rir(rir)
            rt60 = estimate_rt60(rir, CANONICAL_FS)

            nombre_base = origen.stem
            filename = f"real_{nombre_base}_rt60_{rt60:.2f}s.wav"
            destino = destino_dir / filename
            sf.write(str(destino), rir.astype(np.float32), CANONICAL_FS, subtype='PCM_16')
            print(f"    ✓ {nombre_base[:55]}  RT60={rt60:.2f}s")
            total_distribuidas += 1

    print(f"\n    {total_distribuidas} RIRs reales distribuidas")


# ============================================================================
# Punto de entrada
# ============================================================================

def main():
    print("=" * 70)
    print("GENERACIÓN DE RIRS PARA TEST SET")
    print("=" * 70)
    print(f"\nDestino: {RIRS_TEST_DIR.absolute()}")
    print(f"Semilla: {SEED_TEST} (DIFERENTE a la de training para evitar solapamiento)")
    
    # Confirmación
    if RIRS_TEST_DIR.exists():
        respuesta = input(f"\n{RIRS_TEST_DIR} ya existe. ¿Borrar y regenerar? [s/N]: ")
        if respuesta.strip().lower() == 's':
            shutil.rmtree(RIRS_TEST_DIR)
            print("Carpeta anterior eliminada.")
        else:
            print("Abortado.")
            return
    
    RIRS_TEST_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Generar RIRs sintéticas (primero, así crea las subcarpetas de escenario)
    generate_test_rirs_synthetic()

    # 2) Distribuir las RIRs reales por escenario según RT60 medido
    distribute_real_rirs_to_scenarios()

    # 3) Resumen
    n_synthetic = sum(len(v) for v in TEST_ROOM_CONFIGS.values())
    n_real = sum(len(v) for v in TEST_REAL_RIRS_ASSIGNMENT.values())
    n_total = n_synthetic + n_real
    print("\n" + "=" * 70)
    print(f"✓ Generadas {n_total} RIRs de test:")
    print(f"  - {n_synthetic} sintéticas + {n_real} reales distribuidas")
    for escenario, configs in TEST_ROOM_CONFIGS.items():
        n_real_esc = len(TEST_REAL_RIRS_ASSIGNMENT.get(escenario, []))
        print(f"  - {escenario:<20} {len(configs)} sintéticas + {n_real_esc} reales = {len(configs)+n_real_esc}")
    print(f"\nUbicación: {RIRS_TEST_DIR.absolute()}")
    print("\nVerifica con:")
    print(f"  python audio_utils.py rt60_hist {RIRS_TEST_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
