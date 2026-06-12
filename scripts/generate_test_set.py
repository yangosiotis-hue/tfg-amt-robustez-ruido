"""Generador del TEST SET DEGRADADO del TFG — versión LAYERED (mayo 2026).

Para cada (pieza × escenario × SNR × variante) produce un WAV con:
  - variante 'puro'      : piano + RIR + 1 capa de ruido continuo (bed)
  - variante 'compuesto' : piano + RIR + bed + evento_escenario + 1-3 transitorios

Justificación del cambio respecto a versión anterior (mayo 2026):
  - Un único ruido cubriendo los 60s era poco realista (Edwards et al. 2024,
    Maman & Bermano 2024 ya señalan que escenarios reales tienen múltiples
    fuentes sonoras superpuestas).
  - La composición por capas refleja la realidad acústica: en un auditorio
    hay murmullo de fondo + aplausos al final + tos puntual del público.
  - Permite reservar el test puro como ablation de capas (compuesto vs puro
    cuantifica el efecto del layering adicional).
  - Soluciona el problema de duración: las capas-bed pueden cicllarse (no son
    audibles las repeticiones en ruido continuo), los eventos solo necesitan
    durar lo que dure el evento.

Diseño de escenarios (4):
  bar_cafeteria              : bed=conversación, no evento, 1-3 transit.
  sala_concierto_ambiente    : bed=ambiente,     evento=aplauso 8-12s, 1-3 transit.
  sala_concierto_conversacion: bed=conversación, evento=aplauso 5-8s,  1-3 transit.
  auditorio_grande           : bed=ambiente,     evento=vítor 8-12s,   1-3 transit.

SNRs: 0, 5, 10, 20 dB (rango 0-20 con resolución reforzada en el extremo difícil).

Interpretación del SNR (Opción C — SNR controla el BED continuo):
  - snr_bed_db    = SNR objetivo (controla el ruido de fondo continuo)
  - snr_event_db  = snr_bed_db − 3 dB (eventos suenan 3 dB más fuerte que bed)
  - snr_transit_db= snr_bed_db − 5 dB (transitorios suenan 5 dB más fuerte que bed)
Cada SNR de capa se escala LOCALMENTE en la región donde la capa está activa
(no sobre los 60s enteros), de modo que el SNR etiquetado refleja la potencia
del solape real con la señal de piano.

Determinismo: cada decisión aleatoria (selección de RIR, clips, instantes,
duraciones) se deriva de hash MD5 de (piece_id | escenario | propósito).
Resultado: byte-a-byte reproducible.

Estructura de salida:
    test_set_degraded/
    ├── metadata.csv                                        264 filas
    ├── audio/
    │   ├── <piece_id>__clean.wav                            8 archivos
    │   ├── <piece_id>__<escenario>__snr<TAG>__puro.wav    128 archivos
    │   └── <piece_id>__<escenario>__snr<TAG>__comp.wav    128 archivos
    └── midi/
        └── <piece_id>__excerpt.midi                         8 archivos

Uso:
    venv\\Scripts\\python.exe scripts\\generate_test_set.py
    venv\\Scripts\\python.exe scripts\\generate_test_set.py --dry-run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.signal import fftconvolve


# ============================================================================
# Configuración
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Reusar la cadena de captura del pipeline de training para la variante 'movil'
# (mismo código => consistencia train↔test, incluida la corrección de
# alineación del MP3).
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.augmentation_pipeline import AlignedMp3Compression, RandomAGC  # noqa: E402
from audiomentations import Compose, HighPassFilter  # noqa: E402

SUBSET_DIR = PROJECT_ROOT / "MAESTRO_subset_16k"
SUBSET_META = SUBSET_DIR / "subset_metadata_16k.csv"
RIRS_TEST_DIR = PROJECT_ROOT / "RIR" / "RIRs_test"
NOISES_TEST_DIR = PROJECT_ROOT / "Ruidos" / "Ruidos_canonical_test"
OUTPUT_DIR = PROJECT_ROOT / "test_set_degraded"

SAMPLE_RATE = 16000
EXCERPT_DURATION_S = 60.0
EXCERPT_START_S = 30.0  # skip 30s del inicio, todas las piezas son >= 128s

# SNRs del test (0-20 dB, 4 niveles con más resolución en el extremo difícil)
SNRS_DB = [20.0, 10.0, 5.0, 0.0]
SNR_CLEAN_PLACEHOLDER = 100.0

# Offsets de SNR entre capas (Opción C)
EVENT_SNR_OFFSET_DB = -3.0       # evento 3 dB MÁS FUERTE que el bed
TRANSIT_SNR_OFFSET_DB = -5.0     # transitorios 5 dB MÁS FUERTES que el bed

# Rango del número de transitorios en variante 'compuesto'
N_TRANSIT_RANGE = (1, 3)

# Composición de cada escenario
SCENARIOS: Dict[str, Dict] = {
    "bar_cafeteria": {
        "rir_subdir": "bar_cafeteria",
        "bed_category": "conversacion",
        "event_category": None,           # sin evento de escenario
        "event_duration_range_s": None,
    },
    "sala_concierto_ambiente": {
        "rir_subdir": "sala_concierto",
        "bed_category": "ambiente",
        "event_category": "aplausos",
        "event_duration_range_s": (8.0, 12.0),
    },
    "sala_concierto_conversacion": {
        "rir_subdir": "sala_concierto",
        "bed_category": "conversacion",
        "event_category": "aplausos",
        "event_duration_range_s": (5.0, 8.0),
    },
    "auditorio_grande": {
        "rir_subdir": "auditorio_grande",
        "bed_category": "ambiente",
        "event_category": "vitoreos",
        "event_duration_range_s": (8.0, 12.0),
    },
}

VARIANTS = ("puro", "comp", "movil")

# --- Variante 'movil': cadena de captura de móvil SOBRE el audio 'comp' ---
# (HPF del micro -> control de ganancia -> compresión MP3). Se aplica DESPUÉS
# del ruido y la reverb, igual que en una grabación real con el teléfono.
# Parámetros FIJOS dentro del rango del training (test determinista e
# interpretable). MP3 = proxy de compresión con pérdida; AlignedMp3Compression
# corrige el retardo de cabecera del códec (1105 muestras) para no desalinear.
# Por defecto se genera para TODOS los SNRs; para abaratar, recorta MOVIL_SNRS.
MOVIL_SNRS = list(SNRS_DB)          # p.ej. [10.0, 0.0] para la mitad de coste
MOVIL_HPF_HZ = 100.0
MOVIL_AGC_THRESHOLD_DB = -20.0
MOVIL_AGC_RATIO = 3.0
MOVIL_MP3_BITRATE = 128

_CAPTURE_CHAIN = None


def apply_capture_chain(audio: np.ndarray) -> np.ndarray:
    """HPF -> AGC -> MP3(alineado), manteniendo la longitud original (y por
    tanto la alineación con el MIDI). Determinista: parámetros fijos, p=1.0."""
    global _CAPTURE_CHAIN
    if _CAPTURE_CHAIN is None:
        _CAPTURE_CHAIN = Compose([
            HighPassFilter(min_cutoff_freq=MOVIL_HPF_HZ,
                           max_cutoff_freq=MOVIL_HPF_HZ, p=1.0),
            RandomAGC(min_threshold_db=MOVIL_AGC_THRESHOLD_DB,
                      max_threshold_db=MOVIL_AGC_THRESHOLD_DB,
                      min_ratio=MOVIL_AGC_RATIO, max_ratio=MOVIL_AGC_RATIO, p=1.0),
            AlignedMp3Compression(min_bitrate=MOVIL_MP3_BITRATE,
                                  max_bitrate=MOVIL_MP3_BITRATE,
                                  backend="lameenc", p=1.0),
        ])
    n = len(audio)
    x = np.ascontiguousarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(x)))
    if peak > 0.99:                 # evitar que el códec sature
        x = x * (0.95 / peak)
    out = _CAPTURE_CHAIN(samples=x, sample_rate=SAMPLE_RATE)
    if len(out) > n:                # reajustar la cola a la longitud original
        out = out[:n]
    elif len(out) < n:
        out = np.concatenate([out, np.zeros(n - len(out), dtype=out.dtype)])
    return out


# ============================================================================
# Utilidades de hash determinista
# ============================================================================

def _stable_hash(s: str) -> int:
    """Hash MD5 determinista entre procesos, primeros 64 bits."""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:16], 16)


def _select_by_hash(items: List, key: str):
    if not items:
        raise ValueError("lista vacía para seleccionar")
    return items[_stable_hash(key) % len(items)]


def _uniform_by_hash(lo: float, hi: float, key: str) -> float:
    """Float determinista en [lo, hi) usando RNG numpy semilladdo por hash.
    Más uniforme que `(h % N) / N` para muestras pequeñas."""
    rng = np.random.default_rng(_stable_hash(key))
    return float(rng.uniform(lo, hi))


def _int_by_hash(lo: int, hi: int, key: str) -> int:
    """Entero determinista en [lo, hi] inclusive usando RNG numpy semilladdo
    por hash. Necesario porque `h % N` muestra sesgo apreciable con N pequeño
    y muestras de tamaño ~32 (ej.: P(n_transit=3) ~56% en lugar de 33%)."""
    rng = np.random.default_rng(_stable_hash(key))
    return int(rng.integers(lo, hi + 1))


# ============================================================================
# Carga y guardado
# ============================================================================

def _load_audio_mono(path: Path) -> np.ndarray:
    """Carga WAV asumiendo formato canónico (16 kHz mono PCM_16). Verifica SR."""
    audio, sr = sf.read(str(path))
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path} tiene SR={sr}, esperado {SAMPLE_RATE}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


def _save_wav(path: Path, audio: np.ndarray) -> None:
    """Guarda WAV PCM_16 limitando peak a 0.99."""
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")


# ============================================================================
# Operaciones de audio
# ============================================================================

def _apply_rir(signal: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolución lineal FFT, recortada a la longitud original.
    La RIR se normaliza por peak para que la energía de salida sea
    comparable a la de entrada (la cola de reverb sale de cola del audio
    y se descarta, como en cualquier grabación real)."""
    if rir.ndim > 1:
        rir = rir.mean(axis=1)
    rir = rir.astype(np.float32)
    peak = float(np.max(np.abs(rir)))
    if peak > 0:
        rir = rir / peak
    convolved = fftconvolve(signal.astype(np.float32), rir, mode="full")
    return convolved[: len(signal)]


def _fit_continuous_to_length(noise: np.ndarray, target_len: int,
                              offset_seed: int) -> np.ndarray:
    """Cicla o recorta el ruido continuo a target_len. Si recorta, usa offset
    determinista derivado de offset_seed."""
    n = len(noise)
    if n == target_len:
        return noise
    if n > target_len:
        rng = np.random.default_rng(offset_seed)
        offset = int(rng.integers(0, n - target_len + 1))
        return noise[offset : offset + target_len]
    n_repeats = int(np.ceil(target_len / n))
    return np.tile(noise, n_repeats)[:target_len]


def _scale_continuous_snr(signal: np.ndarray, noise: np.ndarray,
                          target_snr_db: float) -> np.ndarray:
    """Escala ruido continuo (cubre toda la pista) para alcanzar SNR objetivo
    computado sobre la potencia media del fragmento entero."""
    ps = float(np.mean(signal ** 2)) + 1e-12
    pn = float(np.mean(noise ** 2)) + 1e-12
    pn_target = ps / (10.0 ** (target_snr_db / 10.0))
    return noise * float(np.sqrt(pn_target / pn))


def _scale_events_local_snr(signal: np.ndarray, event_track: np.ndarray,
                            regions: List[Tuple[int, int]],
                            target_snr_db: float) -> np.ndarray:
    """Escala una pista de eventos para que el SNR LOCAL en las regiones
    activas alcance el objetivo. Esto hace que el SNR etiquetado refleje
    la prominencia real del evento durante el solape con el piano."""
    if not regions:
        return event_track
    sig_concat = np.concatenate([signal[s:e] for s, e in regions])
    ev_concat = np.concatenate([event_track[s:e] for s, e in regions])
    ps = float(np.mean(sig_concat ** 2)) + 1e-12
    pe = float(np.mean(ev_concat ** 2)) + 1e-12
    pe_target = ps / (10.0 ** (target_snr_db / 10.0))
    return event_track * float(np.sqrt(pe_target / pe))


# ============================================================================
# MIDI
# ============================================================================

def _crop_midi(midi_path: Path, out_path: Path,
               start_s: float, duration_s: float) -> int:
    """Recorta MIDI al tramo [start, start+duration). Devuelve nº notas."""
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    end_s = start_s + duration_s
    new_pm = pretty_midi.PrettyMIDI(resolution=pm.resolution, initial_tempo=120.0)
    n_kept = 0
    for inst in pm.instruments:
        new_inst = pretty_midi.Instrument(
            program=inst.program, is_drum=inst.is_drum, name=inst.name
        )
        for note in inst.notes:
            n_start, n_end = float(note.start), float(note.end)
            if n_end <= start_s or n_start >= end_s:
                continue
            new_inst.notes.append(pretty_midi.Note(
                velocity=int(note.velocity),
                pitch=int(note.pitch),
                start=max(0.0, n_start - start_s),
                end=min(duration_s, n_end - start_s),
            ))
            n_kept += 1
        for cc in inst.control_changes:
            if cc.time < start_s or cc.time >= end_s:
                continue
            new_inst.control_changes.append(pretty_midi.ControlChange(
                number=cc.number, value=cc.value, time=cc.time - start_s
            ))
        if new_inst.notes:
            new_pm.instruments.append(new_inst)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_pm.write(str(out_path))
    return n_kept


# ============================================================================
# Diseño y aplicación de composiciones
# ============================================================================

def design_composition(piece_id: str, scenario_name: str, snr_db: float,
                       rirs_pool: List[Path], clips_by_cat: Dict[str, List[Path]]
                       ) -> Dict:
    """Determina TODOS los parámetros de la composición de un audio test.
    100% determinista por hash de (piece_id | scenario | propósito).

    Returns: dict con todos los parámetros de la composición.
    """
    cfg = SCENARIOS[scenario_name]
    base = f"{piece_id}|{scenario_name}"

    # 1) RIR
    rir_path = _select_by_hash(rirs_pool, f"{base}|rir")

    # 2) Bed clip (continuo)
    bed_pool = clips_by_cat[cfg["bed_category"]]
    bed_path = _select_by_hash(bed_pool, f"{base}|bed")

    composition = {
        "rir": rir_path,
        "bed_category": cfg["bed_category"],
        "bed_clip": bed_path,
        "snr_bed_db": float(snr_db),
        "event_category": cfg["event_category"],
        "event_clip": None,
        "event_start_s": None,
        "event_duration_s": None,
        "snr_event_db": None,
        "transitorios": [],   # lista de dicts
        "snr_transit_db": float(snr_db + TRANSIT_SNR_OFFSET_DB),
    }

    # 3) Evento de escenario (si aplica)
    if cfg["event_category"]:
        ev_pool = clips_by_cat[cfg["event_category"]]
        ev_path = _select_by_hash(ev_pool, f"{base}|event")
        ev_clip_dur = sf.info(str(ev_path)).duration
        dur_lo, dur_hi = cfg["event_duration_range_s"]
        ev_dur = _uniform_by_hash(dur_lo, dur_hi, f"{base}|event_dur")
        ev_dur = min(ev_dur, ev_clip_dur)
        max_start = max(0.0, EXCERPT_DURATION_S - ev_dur)
        ev_start = _uniform_by_hash(0.0, max_start, f"{base}|event_start")
        composition["event_clip"] = ev_path
        composition["event_start_s"] = ev_start
        composition["event_duration_s"] = ev_dur
        composition["snr_event_db"] = float(snr_db + EVENT_SNR_OFFSET_DB)

    # 4) Transitorios (1-3)
    transit_pool = clips_by_cat["transitorio"]
    n_transit = _int_by_hash(N_TRANSIT_RANGE[0], N_TRANSIT_RANGE[1],
                             f"{base}|n_transit")
    for i in range(n_transit):
        t_path = _select_by_hash(transit_pool, f"{base}|transit_{i}|clip")
        t_dur = sf.info(str(t_path)).duration
        max_start = max(0.0, EXCERPT_DURATION_S - t_dur)
        t_start = _uniform_by_hash(0.0, max_start, f"{base}|transit_{i}|start")
        composition["transitorios"].append({
            "clip": t_path,
            "start_s": t_start,
            "end_s": t_start + t_dur,
            "duration_s": t_dur,
        })

    return composition


def apply_composition(piano_excerpt: np.ndarray, composition: Dict,
                      variant: str) -> np.ndarray:
    """Aplica RIR + capas de ruido al excerpt limpio según variante.
    variant: 'puro' (solo bed) o 'comp' (bed + evento + transitorios)."""
    n_samples = len(piano_excerpt)
    sr = SAMPLE_RATE

    # 1) RIR sobre piano
    rir = _load_audio_mono(composition["rir"])
    piano_reverbed = _apply_rir(piano_excerpt, rir)

    # 2) Bed continuo (ambas variantes lo llevan)
    bed = _load_audio_mono(composition["bed_clip"])
    offset_seed = _stable_hash(str(composition["bed_clip"]) + "|offset")
    bed_filled = _fit_continuous_to_length(bed, n_samples, offset_seed)
    bed_scaled = _scale_continuous_snr(piano_reverbed, bed_filled,
                                       composition["snr_bed_db"])

    output = piano_reverbed + bed_scaled

    if variant == "puro":
        return output

    # ---- Variante COMPUESTO: añadir evento y transitorios ----

    # 3) Evento de escenario
    if composition["event_clip"] is not None:
        ev_audio = _load_audio_mono(composition["event_clip"])
        ev_dur_samples = int(round(composition["event_duration_s"] * sr))
        ev_audio = ev_audio[:ev_dur_samples]
        ev_start_sample = int(round(composition["event_start_s"] * sr))
        ev_end_sample = min(n_samples, ev_start_sample + len(ev_audio))
        if ev_end_sample > ev_start_sample:
            ev_track = np.zeros(n_samples, dtype=np.float32)
            ev_track[ev_start_sample:ev_end_sample] = \
                ev_audio[: ev_end_sample - ev_start_sample]
            ev_track = _scale_events_local_snr(
                piano_reverbed, ev_track,
                [(ev_start_sample, ev_end_sample)],
                composition["snr_event_db"],
            )
            output = output + ev_track

    # 4) Transitorios
    if composition["transitorios"]:
        t_track = np.zeros(n_samples, dtype=np.float32)
        t_regions = []
        for t in composition["transitorios"]:
            t_audio = _load_audio_mono(t["clip"])
            t_start_sample = int(round(t["start_s"] * sr))
            t_end_sample = min(n_samples, t_start_sample + len(t_audio))
            if t_end_sample > t_start_sample:
                t_track[t_start_sample:t_end_sample] += \
                    t_audio[: t_end_sample - t_start_sample]
                t_regions.append((t_start_sample, t_end_sample))
        t_track = _scale_events_local_snr(
            piano_reverbed, t_track, t_regions,
            composition["snr_transit_db"],
        )
        output = output + t_track

    return output


# ============================================================================
# Carga de pools de assets
# ============================================================================

def load_pools() -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """Devuelve (rirs_por_escenario, clips_por_categoria)."""
    rirs = {}
    for scen_name, cfg in SCENARIOS.items():
        rir_dir = RIRS_TEST_DIR / cfg["rir_subdir"]
        files = sorted(rir_dir.glob("*.wav"))
        if not files:
            raise FileNotFoundError(f"Sin RIRs en {rir_dir}")
        rirs[scen_name] = files

    clips = {}
    for cat_dir in sorted(NOISES_TEST_DIR.iterdir()):
        if not cat_dir.is_dir():
            continue
        files = sorted(cat_dir.glob("*.wav"))
        if files:
            clips[cat_dir.name] = files

    return rirs, clips


# ============================================================================
# Función principal
# ============================================================================

def _piece_id_from_audio_rel(audio_rel: str) -> str:
    return Path(audio_rel).stem[:80]


def _snr_tag(snr: float) -> str:
    """Convierte SNR a tag filesystem-safe: 'snrp10', 'snrp0', etc."""
    sign = "p" if snr >= 0 else "m"
    return f"snr{sign}{abs(int(snr))}"


def generate(dry_run: bool = False, verbose: bool = True) -> Tuple[List[dict], dict]:
    """Genera el test set por capas. Devuelve (filas_metadata, stats)."""
    import pandas as pd

    if not SUBSET_META.is_file():
        raise FileNotFoundError(f"no existe {SUBSET_META}")

    meta = pd.read_csv(SUBSET_META)
    rirs_by_scen, clips_by_cat = load_pools()

    if verbose:
        print(f"Subset: {len(meta)} piezas. Excerpt {EXCERPT_DURATION_S}s @ +{EXCERPT_START_S}s")
        print(f"Escenarios: {list(SCENARIOS.keys())}")
        print(f"SNRs (dB): {SNRS_DB}")
        print(f"Variantes: {VARIANTS}")
        print(f"Transitorios por audio compuesto: {N_TRANSIT_RANGE[0]}-{N_TRANSIT_RANGE[1]}")
        print(f"Dry-run: {dry_run}")
        print(f"\nPools cargados:")
        for s, rs in rirs_by_scen.items():
            print(f"  RIRs {s}: {len(rs)}")
        for c, cs in clips_by_cat.items():
            print(f"  Clips {c}: {len(cs)}")

    audio_dir = OUTPUT_DIR / "audio"
    midi_dir = OUTPUT_DIR / "midi"
    rows: List[dict] = []
    stats = {"n_clean": 0, "n_puro": 0, "n_comp": 0, "n_movil": 0,
             "n_skipped": 0, "bytes_audio": 0}

    t0 = time.time()

    for i, piece in meta.iterrows():
        audio_rel = piece["audio_filename"]
        midi_rel = piece["midi_filename"]
        piece_id = _piece_id_from_audio_rel(audio_rel)
        audio_src = SUBSET_DIR / audio_rel
        midi_src = SUBSET_DIR / midi_rel

        if not audio_src.is_file() or not midi_src.is_file():
            stats["n_skipped"] += 1
            if verbose:
                print(f"  [SKIP] {piece_id}: falta audio o MIDI")
            continue

        if verbose:
            print(f"\n[{i+1}/{len(meta)}] {piece_id}")

        # ---- Excerpt + MIDI ----
        full = _load_audio_mono(audio_src)
        start_n = int(round(EXCERPT_START_S * SAMPLE_RATE))
        dur_n = int(round(EXCERPT_DURATION_S * SAMPLE_RATE))
        if len(full) < start_n + dur_n:
            stats["n_skipped"] += 1
            if verbose:
                print(f"  [SKIP] pieza demasiado corta")
            continue
        excerpt = full[start_n : start_n + dur_n].copy()

        midi_out_rel = Path("midi") / f"{piece_id}__excerpt.midi"
        midi_out = OUTPUT_DIR / midi_out_rel
        if not dry_run:
            n_notes = _crop_midi(midi_src, midi_out,
                                 EXCERPT_START_S, EXCERPT_DURATION_S)
            if verbose:
                print(f"  MIDI excerpt: {n_notes} notas")

        # ---- Condición CLEAN ----
        clean_rel = Path("audio") / f"{piece_id}__clean.wav"
        clean_out = OUTPUT_DIR / clean_rel
        if not dry_run:
            _save_wav(clean_out, excerpt)
            stats["bytes_audio"] += clean_out.stat().st_size
        rows.append({
            "piece_id": piece_id,
            "condition_id": "clean",
            "audio_path": str(clean_rel).replace("\\", "/"),
            "midi_path": str(midi_out_rel).replace("\\", "/"),
            "condition_label": "Clean",
            "snr_db": SNR_CLEAN_PLACEHOLDER,
            "escenario": "clean",
            "variant": "clean",
            "rir_path": "",
            "bed_category": "none",
            "bed_clip": "",
            "snr_bed_db": "",
            "event_category": "none",
            "event_clip": "",
            "event_start_s": "",
            "event_duration_s": "",
            "snr_event_db": "",
            "n_transit": 0,
            "transit_info": "",
            "snr_transit_db": "",
            "excerpt_start_s": EXCERPT_START_S,
            "excerpt_duration_s": EXCERPT_DURATION_S,
        })
        stats["n_clean"] += 1

        # ---- Condición CLEAN + MOVIL (aísla la cadena de captura) ----
        cleanmov_rel = Path("audio") / f"{piece_id}__clean_movil.wav"
        cleanmov_out = OUTPUT_DIR / cleanmov_rel
        if not dry_run:
            _save_wav(cleanmov_out, apply_capture_chain(excerpt))
            stats["bytes_audio"] += cleanmov_out.stat().st_size
        rows.append({
            "piece_id": piece_id,
            "condition_id": "clean_movil",
            "audio_path": str(cleanmov_rel).replace("\\", "/"),
            "midi_path": str(midi_out_rel).replace("\\", "/"),
            "condition_label": "Clean + movil",
            "snr_db": SNR_CLEAN_PLACEHOLDER,
            "escenario": "clean",
            "variant": "clean_movil",
            "rir_path": "",
            "bed_category": "none",
            "bed_clip": "",
            "snr_bed_db": "",
            "event_category": "none",
            "event_clip": "",
            "event_start_s": "",
            "event_duration_s": "",
            "snr_event_db": "",
            "n_transit": 0,
            "transit_info": "",
            "snr_transit_db": "",
            "excerpt_start_s": EXCERPT_START_S,
            "excerpt_duration_s": EXCERPT_DURATION_S,
        })
        stats["n_movil"] += 1

        # ---- Condiciones degradadas (escenario × SNR × variante) ----
        for scen_name in SCENARIOS.keys():
            for snr in SNRS_DB:
                # Diseño de la composición (se decide UNA vez, vale para
                # ambas variantes — solo cambia qué capas se renderizan).
                comp = design_composition(
                    piece_id, scen_name, snr,
                    rirs_by_scen[scen_name], clips_by_cat,
                )

                for variant in VARIANTS:
                    if variant == "movil" and snr not in MOVIL_SNRS:
                        continue
                    snr_tag = _snr_tag(snr)
                    cond_id = f"{scen_name}__{snr_tag}__{variant}"
                    audio_rel_out = Path("audio") / f"{piece_id}__{cond_id}.wav"
                    audio_out = OUTPUT_DIR / audio_rel_out

                    if not dry_run:
                        if variant == "movil":
                            # captura de móvil SOBRE el audio 'comp' (stack realista:
                            # reverb + ruido + evento + transitorios + teléfono)
                            base = apply_composition(excerpt, comp, "comp")
                            degraded = apply_capture_chain(base)
                        else:
                            degraded = apply_composition(excerpt, comp, variant)
                        _save_wav(audio_out, degraded)
                        stats["bytes_audio"] += audio_out.stat().st_size

                    # Metadata según variante
                    if variant == "puro":
                        # En puro solo hay bed, sin evento ni transitorios
                        ev_clip = ""
                        ev_start_s = ""
                        ev_dur_s = ""
                        snr_event = ""
                        n_transit = 0
                        transit_info = ""
                        snr_transit = ""
                    else:  # comp
                        ev_clip = (
                            str(comp["event_clip"].relative_to(PROJECT_ROOT)).replace("\\", "/")
                            if comp["event_clip"] else ""
                        )
                        ev_start_s = (f"{comp['event_start_s']:.3f}"
                                      if comp["event_start_s"] is not None else "")
                        ev_dur_s = (f"{comp['event_duration_s']:.3f}"
                                    if comp["event_duration_s"] is not None else "")
                        snr_event = (f"{comp['snr_event_db']:.2f}"
                                     if comp["snr_event_db"] is not None else "")
                        n_transit = len(comp["transitorios"])
                        transit_info = json.dumps([
                            {
                                "clip": str(t["clip"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
                                "start_s": round(t["start_s"], 3),
                                "end_s": round(t["end_s"], 3),
                            } for t in comp["transitorios"]
                        ])
                        snr_transit = f"{comp['snr_transit_db']:.2f}"

                    rows.append({
                        "piece_id": piece_id,
                        "condition_id": cond_id,
                        "audio_path": str(audio_rel_out).replace("\\", "/"),
                        "midi_path": str(midi_out_rel).replace("\\", "/"),
                        "condition_label": f"{scen_name} @ {snr:+.0f}dB [{variant}]",
                        "snr_db": float(snr),
                        "escenario": scen_name,
                        "variant": variant,
                        "rir_path": str(comp["rir"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "bed_category": comp["bed_category"],
                        "bed_clip": str(comp["bed_clip"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
                        "snr_bed_db": f"{comp['snr_bed_db']:.2f}",
                        "event_category": comp["event_category"] or "none",
                        "event_clip": ev_clip,
                        "event_start_s": ev_start_s,
                        "event_duration_s": ev_dur_s,
                        "snr_event_db": snr_event,
                        "n_transit": n_transit,
                        "transit_info": transit_info,
                        "snr_transit_db": snr_transit,
                        "excerpt_start_s": EXCERPT_START_S,
                        "excerpt_duration_s": EXCERPT_DURATION_S,
                    })

                    if variant == "puro":
                        stats["n_puro"] += 1
                    elif variant == "comp":
                        stats["n_comp"] += 1
                    else:
                        stats["n_movil"] += 1

                if verbose:
                    print(f"  {scen_name:<30s} SNR={snr:+5.0f}dB "
                          f"rir={comp['rir'].name[:35]:<35s} "
                          f"n_transit={len(comp['transitorios'])}")

    stats["elapsed_s"] = time.time() - t0

    # ---- Escribir metadata.csv ----
    if not dry_run:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_csv = OUTPUT_DIR / "metadata.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
        if verbose:
            print(f"\nmetadata.csv -> {out_csv}  ({len(rows)} filas)")

    return rows, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="Calcula la matriz pero no escribe nada.")
    parser.add_argument("--quiet", action="store_true",
                        help="Silencia el log fila a fila.")
    args = parser.parse_args()

    rows, stats = generate(dry_run=args.dry_run, verbose=not args.quiet)

    print("\n" + "=" * 76)
    print("RESUMEN GENERACION TEST SET (layered)")
    print("=" * 76)
    print(f"  filas totales:    {len(rows)}")
    print(f"  clean:            {stats['n_clean']}")
    print(f"  variante puro:    {stats['n_puro']}")
    print(f"  variante comp:    {stats['n_comp']}")
    print(f"  variante movil:   {stats['n_movil']}")
    print(f"  skipped:          {stats['n_skipped']}")
    print(f"  audio en disco:   {stats['bytes_audio'] / 1e6:.1f} MB")
    print(f"  tiempo total:     {stats['elapsed_s']:.1f} s")
    if args.dry_run:
        print("\n[DRY RUN] no se escribió nada.")
    else:
        print(f"\nSalida: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
