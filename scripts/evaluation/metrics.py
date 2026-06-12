"""Métricas estándar de transcripción de piano usando mir_eval.

Las cuatro métricas devueltas son las usadas en la literatura de piano AMT
(Hawthorne et al. 2018, Kong et al. 2021, Kim & Lerch 2024, Edwards et al. 2024):

  - Note F1 (note-on only): match si onset dentro de 50 ms y pitch correcto.
    Métrica principal de MIREX y reporte.
  - Note F1 with offset: añade requisito de offset (tolerancia =
    max(20% duración de la nota, 50 ms)).
  - Note F1 with velocity: añade requisito de velocity (10% normalizada).
  - Frame F1: precisión a nivel de frame (cada ~32 ms en setup Kong).

Adicionalmente para el test set por capas:
  - F1 condicional por solape con transitorios: divide las notas en dos
    grupos (solapan con algún transitorio vs no) y reporta F1 separado.
    Mide el efecto local de los transitorios sin diluirlo en los 60 s.

Las tolerancias por defecto siguen la convención MIREX.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import mir_eval


# Tolerancias estándar de literatura (MIREX / Kong et al. / Hawthorne et al.).
ONSET_TOLERANCE_S = 0.05         # 50 ms
OFFSET_RATIO = 0.2               # 20% duración de nota
OFFSET_MIN_TOLERANCE_S = 0.05    # 50 ms mínimo
PITCH_TOLERANCE_CENTS = 50.0     # medio tono (estándar mir_eval; en piano es exacto)
VELOCITY_TOLERANCE = 0.1         # 10% de velocity normalizada


# --- Helpers internos --------------------------------------------------------

def _safe_pr_f1(matched: int, n_ref: int, n_est: int) -> tuple:
    precision = matched / n_est if n_est > 0 else 0.0
    recall = matched / n_ref if n_ref > 0 else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return float(precision), float(recall), float(f1)


def _both_empty(ref_notes: dict, est_notes: dict) -> Optional[dict]:
    """Caso especial: ambas vacías -> F1 = 1.0 por convención (no hay nada que fallar)."""
    n_ref = len(ref_notes["intervals"])
    n_est = len(est_notes["intervals"])
    if n_ref == 0 and n_est == 0:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "avg_overlap_ratio": 1.0,
            "matched_notes": 0,
            "ref_total": 0,
            "est_total": 0,
        }
    if n_ref == 0 or n_est == 0:
        # Una vacía: P, R, F1 = 0 (mir_eval también lo trata así).
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "avg_overlap_ratio": 0.0,
            "matched_notes": 0,
            "ref_total": n_ref,
            "est_total": n_est,
        }
    return None


# --- Métricas a nivel de nota ------------------------------------------------

def evaluate_note_f1(
    ref_notes: dict,
    est_notes: dict,
    onset_tolerance: float = ONSET_TOLERANCE_S,
) -> dict:
    """Note F1 sin requerir offset (note-on only).

    Tolerancia onset = 50 ms (MIREX). Tolerancia pitch = 50 cents (exacto para piano).
    """
    short = _both_empty(ref_notes, est_notes)
    if short is not None:
        return short

    p, r, f1, avg_overlap = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals=ref_notes["intervals"],
        ref_pitches=ref_notes["pitches_hz"],
        est_intervals=est_notes["intervals"],
        est_pitches=est_notes["pitches_hz"],
        onset_tolerance=onset_tolerance,
        pitch_tolerance=PITCH_TOLERANCE_CENTS,
        offset_ratio=None,          # <- clave: no requerir offset
    )
    matched = mir_eval.transcription.match_notes(
        ref_intervals=ref_notes["intervals"],
        ref_pitches=ref_notes["pitches_hz"],
        est_intervals=est_notes["intervals"],
        est_pitches=est_notes["pitches_hz"],
        onset_tolerance=onset_tolerance,
        pitch_tolerance=PITCH_TOLERANCE_CENTS,
        offset_ratio=None,
    )
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "avg_overlap_ratio": float(avg_overlap),
        "matched_notes": int(len(matched)),
        "ref_total": int(len(ref_notes["intervals"])),
        "est_total": int(len(est_notes["intervals"])),
    }


def evaluate_note_f1_with_offset(
    ref_notes: dict,
    est_notes: dict,
    onset_tolerance: float = ONSET_TOLERANCE_S,
    offset_ratio: float = OFFSET_RATIO,
    offset_min_tolerance: float = OFFSET_MIN_TOLERANCE_S,
) -> dict:
    """Note F1 con requisito de offset.

    Tolerancia de offset = max(offset_ratio * duración_nota, offset_min_tolerance).
    Por defecto: 20% de duración o 50 ms, lo mayor.
    """
    short = _both_empty(ref_notes, est_notes)
    if short is not None:
        return short

    p, r, f1, avg_overlap = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals=ref_notes["intervals"],
        ref_pitches=ref_notes["pitches_hz"],
        est_intervals=est_notes["intervals"],
        est_pitches=est_notes["pitches_hz"],
        onset_tolerance=onset_tolerance,
        pitch_tolerance=PITCH_TOLERANCE_CENTS,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )
    matched = mir_eval.transcription.match_notes(
        ref_intervals=ref_notes["intervals"],
        ref_pitches=ref_notes["pitches_hz"],
        est_intervals=est_notes["intervals"],
        est_pitches=est_notes["pitches_hz"],
        onset_tolerance=onset_tolerance,
        pitch_tolerance=PITCH_TOLERANCE_CENTS,
        offset_ratio=offset_ratio,
        offset_min_tolerance=offset_min_tolerance,
    )
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "avg_overlap_ratio": float(avg_overlap),
        "matched_notes": int(len(matched)),
        "ref_total": int(len(ref_notes["intervals"])),
        "est_total": int(len(est_notes["intervals"])),
    }


def evaluate_note_f1_with_velocity(
    ref_notes: dict,
    est_notes: dict,
    onset_tolerance: float = ONSET_TOLERANCE_S,
    velocity_tolerance: float = VELOCITY_TOLERANCE,
) -> dict:
    """Note F1 sin offset pero con requisito de velocity (10% normalizado).

    mir_eval normaliza las velocities estimadas mediante un ajuste por mínimos
    cuadrados antes de comparar; la tolerancia se aplica sobre el rango [0,1].
    """
    short = _both_empty(ref_notes, est_notes)
    if short is not None:
        return short

    # Las velocidades deben ser float arrays; mir_eval acepta cualquier escala
    # consistente (la normaliza internamente). Mantenemos la escala MIDI [0,127].
    ref_vel = np.asarray(ref_notes["velocities"], dtype=np.float64)
    est_vel = np.asarray(est_notes["velocities"], dtype=np.float64)

    p, r, f1, avg_overlap = mir_eval.transcription_velocity.precision_recall_f1_overlap(
        ref_intervals=ref_notes["intervals"],
        ref_pitches=ref_notes["pitches_hz"],
        ref_velocities=ref_vel,
        est_intervals=est_notes["intervals"],
        est_pitches=est_notes["pitches_hz"],
        est_velocities=est_vel,
        onset_tolerance=onset_tolerance,
        pitch_tolerance=PITCH_TOLERANCE_CENTS,
        offset_ratio=None,  # nota-on + velocity (sin offset)
        velocity_tolerance=velocity_tolerance,
    )
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "avg_overlap_ratio": float(avg_overlap),
        "matched_notes": -1,  # mir_eval no expone match_notes para velocity directamente
        "ref_total": int(len(ref_notes["intervals"])),
        "est_total": int(len(est_notes["intervals"])),
    }


# --- Métrica a nivel de frame ------------------------------------------------

def evaluate_frame_f1(
    ref_roll: np.ndarray,
    est_roll: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Precision/recall/F1 acumulados sobre todos los frames y pitches.

    Args:
        ref_roll: (n_frames, 88) ground-truth. Si es float, se binariza con threshold.
        est_roll: (n_frames, 88) predicción.
        threshold: umbral para binarizar (ambos rolls, si son float).
    """
    ref = np.asarray(ref_roll)
    est = np.asarray(est_roll)
    if ref.shape != est.shape:
        # Tolerar diferencia mínima en n_frames (cuantización de duración).
        n = min(ref.shape[0], est.shape[0])
        ref = ref[:n]
        est = est[:n]

    ref_bin = ref > threshold
    est_bin = est > threshold

    tp = int(np.sum(ref_bin & est_bin))
    fp = int(np.sum((~ref_bin) & est_bin))
    fn = int(np.sum(ref_bin & (~est_bin)))

    n_ref = tp + fn
    n_est = tp + fp
    p, r, f1 = _safe_pr_f1(tp, n_ref, n_est)
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ref_active_frames": n_ref,
        "est_active_frames": n_est,
    }


# --- F1 condicional por solape con intervalos de transitorios ---------------

def _overlap_mask(intervals: np.ndarray,
                  transit_intervals: np.ndarray) -> np.ndarray:
    """Vectorizado: devuelve máscara booleana de longitud N donde mask[i] = True
    si intervals[i] solapa con algún intervalo de transit_intervals.

    Dos intervalos [a, b] y [c, d] solapan si a < d y b > c (criterio
    half-open estándar para evitar contar como solape los toques justos).
    """
    intervals = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
    if len(intervals) == 0:
        return np.zeros(0, dtype=bool)
    transit_intervals = np.asarray(transit_intervals, dtype=np.float64).reshape(-1, 2)
    if len(transit_intervals) == 0:
        return np.zeros(len(intervals), dtype=bool)

    starts = intervals[:, 0:1]                      # (N, 1)
    ends   = intervals[:, 1:2]                      # (N, 1)
    t_starts = transit_intervals[:, 0:1].T          # (1, T)
    t_ends   = transit_intervals[:, 1:2].T          # (1, T)
    overlap = (starts < t_ends) & (ends > t_starts) # (N, T)
    return np.any(overlap, axis=1)


def _subset_notes(notes: dict, mask: np.ndarray) -> dict:
    """Devuelve un nuevo notes_dict aplicando la máscara a todos los arrays."""
    out = {}
    for k, v in notes.items():
        arr = np.asarray(v)
        if arr.ndim == 0:
            out[k] = v
        else:
            out[k] = arr[mask]
    return out


def evaluate_note_f1_conditional_overlap(
    ref_notes: dict,
    est_notes: dict,
    transit_intervals: List[Tuple[float, float]],
    onset_tolerance: float = ONSET_TOLERANCE_S,
) -> dict:
    """Note F1 dividido por solape con intervalos de transitorios.

    Una nota (ref o est) se clasifica como 'overlap' si su intervalo solapa
    con algún transitorio. Las ref y est se clasifican con el mismo criterio
    (solape de intervalos, no solo onset), porque una nota cuyo sustain cae
    bajo un transitorio también está afectada por él aunque su onset sea limpio.

    Args:
        ref_notes, est_notes: notes_dict estándar.
        transit_intervals: lista [(start_s, end_s), ...] de los transitorios
            del audio. Si está vacía, devuelve NaN para el F1 condicional.
        onset_tolerance: tolerancia de onset (50 ms por defecto, MIREX).

    Returns:
        dict con f1_overlap, f1_no_overlap, conteos por grupo, y delta_f1
        (overlap − no_overlap; valor negativo indica que los transitorios
        degradan el F1 localmente, que es el caso típico).
    """
    if not transit_intervals:
        return {
            "f1_overlap": float("nan"),
            "f1_no_overlap": float("nan"),
            "n_ref_overlap": 0,
            "n_ref_no_overlap": int(len(ref_notes["intervals"])),
            "n_est_overlap": 0,
            "n_est_no_overlap": int(len(est_notes["intervals"])),
            "delta_f1": float("nan"),
        }

    transit_arr = np.asarray(transit_intervals, dtype=np.float64).reshape(-1, 2)
    mask_ref = _overlap_mask(ref_notes["intervals"], transit_arr)
    mask_est = _overlap_mask(est_notes["intervals"], transit_arr)

    ref_over = _subset_notes(ref_notes, mask_ref)
    est_over = _subset_notes(est_notes, mask_est)
    ref_no   = _subset_notes(ref_notes, ~mask_ref)
    est_no   = _subset_notes(est_notes, ~mask_est)

    res_over = evaluate_note_f1(ref_over, est_over, onset_tolerance=onset_tolerance)
    res_no   = evaluate_note_f1(ref_no,   est_no,   onset_tolerance=onset_tolerance)

    return {
        "f1_overlap":       res_over["f1"],
        "f1_no_overlap":    res_no["f1"],
        "n_ref_overlap":    int(mask_ref.sum()),
        "n_ref_no_overlap": int((~mask_ref).sum()),
        "n_est_overlap":    int(mask_est.sum()),
        "n_est_no_overlap": int((~mask_est).sum()),
        "delta_f1":         res_over["f1"] - res_no["f1"],
    }


# --- Wrapper -----------------------------------------------------------------

def evaluate_all_metrics(
    ref_notes: dict,
    est_notes: dict,
    ref_roll: Optional[np.ndarray] = None,
    est_roll: Optional[np.ndarray] = None,
) -> dict:
    """Llama a todas las métricas y devuelve un dict consolidado.

    Si ref_roll y est_roll son None, omite el cálculo de frame F1.
    El sub-dict 'summary' contiene los 4 F1 en versión compacta para tablas.
    """
    note = evaluate_note_f1(ref_notes, est_notes)
    note_off = evaluate_note_f1_with_offset(ref_notes, est_notes)
    note_vel = evaluate_note_f1_with_velocity(ref_notes, est_notes)

    summary = {
        "note_f1": note["f1"],
        "note_offset_f1": note_off["f1"],
        "note_velocity_f1": note_vel["f1"],
    }

    result = {
        "note": note,
        "note_with_offset": note_off,
        "note_with_velocity": note_vel,
    }

    if ref_roll is not None and est_roll is not None:
        frame = evaluate_frame_f1(ref_roll, est_roll)
        result["frame"] = frame
        summary["frame_f1"] = frame["f1"]
    else:
        summary["frame_f1"] = float("nan")

    result["summary"] = summary
    return result
