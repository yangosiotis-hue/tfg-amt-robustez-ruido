"""Conversores entre formatos de notas para evaluación de transcripción de piano.

Tres formatos:
  - MIDI file (.mid/.midi) cargado con pretty_midi
  - "notes dict": el formato consumido por mir_eval
  - Piano roll: matrices (n_frames, 88) usadas como salida del modelo de Kong et al.

Convenciones:
  - Pitches MIDI 21-108 (88 teclas del piano) -> índice 0-87 en el piano roll.
  - hop_length = 512 samples a 16 kHz => ~32 ms por frame (estándar Kong et al. 2021).
  - Velocities en escala MIDI [0, 127].
"""
from __future__ import annotations

from typing import Optional

import librosa
import numpy as np
import pretty_midi


PIANO_MIDI_MIN = 21   # A0
PIANO_MIDI_MAX = 108  # C8
N_PIANO_KEYS = PIANO_MIDI_MAX - PIANO_MIDI_MIN + 1  # 88


def _empty_notes_dict() -> dict:
    return {
        "intervals": np.zeros((0, 2), dtype=np.float64),
        "pitches_hz": np.zeros((0,), dtype=np.float64),
        "pitches_midi": np.zeros((0,), dtype=np.int32),
        "velocities": np.zeros((0,), dtype=np.int32),
    }


def _notes_dict_from_arrays(
    intervals: np.ndarray,
    pitches_midi: np.ndarray,
    velocities: np.ndarray,
) -> dict:
    intervals = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
    pitches_midi = np.asarray(pitches_midi, dtype=np.int32)
    velocities = np.asarray(velocities, dtype=np.int32)
    pitches_hz = librosa.midi_to_hz(pitches_midi).astype(np.float64)
    return {
        "intervals": intervals,
        "pitches_hz": pitches_hz,
        "pitches_midi": pitches_midi,
        "velocities": velocities,
    }


def midi_to_notes(
    midi_path: str,
    start_time_s: float = 0.0,
    duration_s: Optional[float] = None,
) -> dict:
    """Carga un MIDI y devuelve un dict con el formato esperado por mir_eval.

    Args:
        midi_path: ruta al archivo MIDI.
        start_time_s: si > 0, descarta notas que terminen antes de start_time_s.
        duration_s: si se especifica, descarta notas que empiecen después de
            start_time_s + duration_s. Los intervalos se recortan al [start, end)
            y se les resta start_time_s para que sean relativos al fragmento.

    Returns:
        dict con claves 'intervals', 'pitches_hz', 'pitches_midi', 'velocities'.
    """
    pm = pretty_midi.PrettyMIDI(midi_path)

    intervals = []
    pitches_midi = []
    velocities = []

    end_time_s = None if duration_s is None else start_time_s + duration_s

    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            n_start, n_end = float(note.start), float(note.end)
            if n_end <= n_start:
                continue  # nota degenerada
            # Recorte temporal.
            if n_end <= start_time_s:
                continue
            if end_time_s is not None and n_start >= end_time_s:
                continue
            clipped_start = max(n_start, start_time_s)
            clipped_end = n_end if end_time_s is None else min(n_end, end_time_s)
            if clipped_end <= clipped_start:
                continue
            intervals.append([
                clipped_start - start_time_s,
                clipped_end - start_time_s,
            ])
            pitches_midi.append(int(note.pitch))
            velocities.append(int(note.velocity))

    if not intervals:
        return _empty_notes_dict()

    # Ordenar por onset (mir_eval no lo exige, pero ayuda para debugging).
    order = np.argsort([iv[0] for iv in intervals])
    intervals = np.array(intervals, dtype=np.float64)[order]
    pitches_midi = np.array(pitches_midi, dtype=np.int32)[order]
    velocities = np.array(velocities, dtype=np.int32)[order]

    return _notes_dict_from_arrays(intervals, pitches_midi, velocities)


def piano_roll_to_notes(
    onset_roll: np.ndarray,
    frame_roll: np.ndarray,
    velocity_roll: Optional[np.ndarray] = None,
    hop_length: int = 512,
    sample_rate: int = 16000,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.5,
    pitch_min_midi: int = PIANO_MIDI_MIN,
) -> dict:
    """Convierte piano rolls de un modelo (estilo Kong et al.) en notas mir_eval.

    Algoritmo:
      1. Detecta onsets: cada (frame, pitch) con onset_roll > onset_threshold
         que NO sea continuación de una activación anterior es un onset.
      2. Para cada onset, busca el primer frame posterior con
         frame_roll[f, pitch] < frame_threshold (o final del roll) como offset.
      3. Velocity del frame de onset, desnormalizada a [0, 127].

    Args:
        onset_roll: (n_frames, 88) con probabilidades de onset.
        frame_roll: (n_frames, 88) con probabilidades de actividad.
        velocity_roll: (n_frames, 88) con velocity normalizada [0, 1].
            Si es None, todas las notas reciben velocity=64.
        hop_length: muestras por frame.
        sample_rate: en Hz.
        onset_threshold: umbral para activar un onset.
        frame_threshold: umbral para considerar el frame activo.
        pitch_min_midi: nota MIDI correspondiente al índice 0 del roll.

    Returns:
        dict en formato mir_eval (igual que midi_to_notes).
    """
    onset_roll = np.asarray(onset_roll)
    frame_roll = np.asarray(frame_roll)
    n_frames, n_pitches = onset_roll.shape
    assert frame_roll.shape == (n_frames, n_pitches), "shapes deben coincidir"
    if velocity_roll is not None:
        velocity_roll = np.asarray(velocity_roll)
        assert velocity_roll.shape == (n_frames, n_pitches), "shapes deben coincidir"

    frames_per_sec = sample_rate / hop_length

    # Detecta onsets como "rising edges": el frame supera el umbral y el anterior no.
    onset_active = onset_roll > onset_threshold
    prev = np.zeros((1, n_pitches), dtype=bool)
    onset_prev = np.concatenate([prev, onset_active[:-1]], axis=0)
    rising = onset_active & (~onset_prev)

    intervals = []
    pitches_midi = []
    velocities = []

    onset_frames, onset_pitches = np.where(rising)
    for f, p in zip(onset_frames, onset_pitches):
        # Buscar offset: primer frame >= f+1 con frame_roll < threshold.
        # Empezamos en f (no f+1) por consistencia: el onset cuenta como activo.
        active_after = frame_roll[f:, p] >= frame_threshold
        if not active_after.any():
            offset_rel = 0  # sin actividad: nota mínima de 1 frame
        else:
            # encuentra el primer False
            inactive_after = ~active_after
            if not inactive_after.any():
                offset_rel = n_frames - 1 - f
            else:
                offset_rel = int(np.argmax(inactive_after))  # primer True (=inactivo)
                if offset_rel == 0:
                    # el frame de onset ya está por debajo del umbral: usar 1 frame.
                    offset_rel = 1

        onset_time = f / frames_per_sec
        offset_time = (f + offset_rel) / frames_per_sec
        # Asegurar nota no-degenerada.
        if offset_time <= onset_time:
            offset_time = onset_time + 1.0 / frames_per_sec

        intervals.append([onset_time, offset_time])
        pitches_midi.append(int(p) + pitch_min_midi)

        if velocity_roll is None:
            vel = 64
        else:
            v = float(velocity_roll[f, p])
            vel = int(np.clip(round(v * 127.0), 0, 127))
        velocities.append(vel)

    if not intervals:
        return _empty_notes_dict()

    order = np.argsort([iv[0] for iv in intervals])
    intervals = np.array(intervals, dtype=np.float64)[order]
    pitches_midi = np.array(pitches_midi, dtype=np.int32)[order]
    velocities = np.array(velocities, dtype=np.int32)[order]

    return _notes_dict_from_arrays(intervals, pitches_midi, velocities)


def notes_to_piano_roll(
    notes_dict: dict,
    n_frames: int,
    hop_length: int = 512,
    sample_rate: int = 16000,
    pitch_min_midi: int = PIANO_MIDI_MIN,
    n_pitches: int = N_PIANO_KEYS,
) -> dict:
    """Convierte notas en piano rolls binarios (+ velocity normalizada).

    Returns:
        dict con 'onset', 'frame', 'offset' (binarios) y 'velocity' (float [0,1]).
    """
    onset = np.zeros((n_frames, n_pitches), dtype=np.float32)
    frame = np.zeros((n_frames, n_pitches), dtype=np.float32)
    offset = np.zeros((n_frames, n_pitches), dtype=np.float32)
    velocity = np.zeros((n_frames, n_pitches), dtype=np.float32)

    frames_per_sec = sample_rate / hop_length
    intervals = notes_dict["intervals"]
    pitches_midi = notes_dict["pitches_midi"]
    vels = notes_dict["velocities"]

    for (t_on, t_off), midi, vel in zip(intervals, pitches_midi, vels):
        p = int(midi) - pitch_min_midi
        if p < 0 or p >= n_pitches:
            continue
        f_on = int(round(t_on * frames_per_sec))
        f_off = int(round(t_off * frames_per_sec))
        f_on = max(0, min(f_on, n_frames - 1))
        f_off = max(f_on + 1, min(f_off, n_frames))
        onset[f_on, p] = 1.0
        frame[f_on:f_off, p] = 1.0
        offset[min(f_off - 1, n_frames - 1), p] = 1.0
        velocity[f_on, p] = float(vel) / 127.0

    return {"onset": onset, "frame": frame, "offset": offset, "velocity": velocity}
