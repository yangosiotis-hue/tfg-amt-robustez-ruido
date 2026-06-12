"""
wpe_dereverb.py
===============
Dereverberación por WPE (Weighted Prediction Error, nara_wpe) como preprocesado
del Modelo 4: dereverbera el audio y lo entrega a Kong baseline (sin afinar).

WPE es el método estándar de dereverberación por procesado de señal: estima, por
predicción lineal, la cola reverberante a partir de tramas pasadas y la resta.
Es numpy/scipy puro (sin torch ni CUDA). Aquí se usa en su forma monocanal,
porque nuestras grabaciones son mono.

Pipeline por audio:
  1. Carga a 16 kHz mono (lo que espera Kong).
  2. STFT.
  3. WPE (taps/delay/iteraciones configurables).
  4. iSTFT y ajuste de longitud al original.

Uso (cluster, venv; necesita nara_wpe instalado):
    pip install nara_wpe
"""
from __future__ import annotations

import numpy as np
import librosa

from nara_wpe.wpe import wpe
from nara_wpe.utils import stft, istft

SR = 16000
STFT_SIZE = 512
STFT_SHIFT = 128


def dereverb_audio(audio_path: str, out_sr: int = SR,
                   taps: int = 10, delay: int = 3, iterations: int = 3) -> np.ndarray:
    """Dereverbera un audio con WPE monocanal.

    Args:
        audio_path: ruta al wav (cualquier SR/canales; se resamplea a 16k mono).
        out_sr: SR de salida (16k para Kong).
        taps, delay, iterations: parámetros de WPE.

    Returns:
        np.ndarray float32, mono, a out_sr.
    """
    y, _ = librosa.load(audio_path, sr=SR, mono=True)
    y = y.astype(np.float32, copy=False)
    n = len(y)

    # STFT -> (frames, freq) -> (canales=1, freq, frames) que es lo que espera wpe.
    Y = stft(y, size=STFT_SIZE, shift=STFT_SHIFT)        # (T, F) complejo
    Y = np.ascontiguousarray(Y.T)[None, ...]             # (1, F, T)

    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations,
            statistics_mode="full")                      # (1, F, T)

    z = istft(np.ascontiguousarray(Z[0].T),              # (T, F) -> tiempo
              size=STFT_SIZE, shift=STFT_SHIFT)
    z = np.asarray(z, dtype=np.float32)

    # Ajustar longitud exacta a la del original (la STFT/iSTFT puede variar unas muestras).
    if len(z) >= n:
        z = z[:n]
    else:
        z = np.pad(z, (0, n - len(z)))

    if out_sr != SR:
        z = librosa.resample(z, orig_sr=SR, target_sr=out_sr).astype(np.float32)
    return z
