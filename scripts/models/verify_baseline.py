"""Smoke test del wrapper KongBaselineModel sobre una pieza real.

Carga el modelo, transcribe la pieza más corta del subset (Chopin Etude Op. 10
No. 8, ~128 s) y reporta tiempo, número de notas, rangos. Guarda el MIDI
predicho en `outputs/baseline_predictions/`.

Uso:
    venv\Scripts\python.exe scripts\models\verify_baseline.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.baseline_kong import KongBaselineModel


# Pieza más corta del subset (~128 s) — buena para verificación rápida.
TEST_PIECE_REL = (
    "MAESTRO_subset_16k/2013/"
    "ORIG-MIDI_02_7_7_13_Group__MID--AUDIO_17_R1_2013_wav--3.wav"
)
PIECE_ID = "chopin_etude_op10_no8"


def main() -> int:
    audio_path = PROJECT_ROOT / TEST_PIECE_REL
    if not audio_path.is_file():
        print(f"[ERROR] Audio no encontrado: {audio_path}")
        return 1

    midi_out = PROJECT_ROOT / "outputs" / "baseline_predictions" / f"{PIECE_ID}_pred.mid"

    # Duración del audio (sin cargar el WAV entero — usamos soundfile.info).
    import soundfile as sf
    info = sf.info(str(audio_path))
    audio_duration_s = info.frames / info.samplerate
    print(f"Audio: {audio_path.name}")
    print(f"  duration: {audio_duration_s:.2f} s ({audio_duration_s/60:.2f} min)")
    print(f"  sr: {info.samplerate} Hz, channels: {info.channels}")

    # Construir modelo.
    print("\nLoading KongBaselineModel...")
    t0 = time.time()
    model = KongBaselineModel()
    load_time = time.time() - t0
    print(f"  device: {model.device}")
    print(f"  checkpoint: {Path(model.checkpoint_path).name}")
    print(f"  load time: {load_time:.2f} s")

    # Inferencia.
    print("\nRunning inference...")
    t0 = time.time()
    notes = model.predict_to_midi(str(audio_path), str(midi_out))
    infer_time = time.time() - t0
    rtf = infer_time / audio_duration_s

    n = len(notes["intervals"])
    print(f"  inference time: {infer_time:.2f} s")
    print(f"  RTF (s_real / s_audio): {rtf:.3f}x  ({'faster than RT' if rtf < 1 else 'slower than RT'})")
    print(f"  notes detected: {n}")

    if n == 0:
        print("[ERROR] El modelo no detectó NINGUNA nota — bug en el wrapper.")
        return 2

    intervals = notes["intervals"]
    pitches_midi = notes["pitches_midi"]
    vels = notes["velocities"]
    print(f"  pitch range: MIDI {int(pitches_midi.min())}-{int(pitches_midi.max())} "
          f"(piano range = 21-108)")
    print(f"  time range: {intervals[:, 0].min():.2f}s -- {intervals[:, 1].max():.2f}s")
    print(f"  velocity range: {int(vels.min())}-{int(vels.max())} (MIDI scale 0-127)")
    print(f"  mean note duration: {(intervals[:, 1] - intervals[:, 0]).mean():.3f} s")
    print(f"  notes per second: {n / audio_duration_s:.2f}")

    print(f"\nPredicted MIDI saved to: {midi_out.relative_to(PROJECT_ROOT)}")

    # Sanity check: pitches dentro del rango piano.
    if pitches_midi.min() < 21 or pitches_midi.max() > 108:
        print("[WARN] Pitches fuera del rango 21-108.")

    print("\nOK: verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
