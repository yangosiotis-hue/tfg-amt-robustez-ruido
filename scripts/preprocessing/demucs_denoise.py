"""Preprocesado con Demucs: separa stems y reconstruye audio "limpio" para AMT.

Se usa en Modelo 2 (Demucs + Kong baseline sin training). Dos variantes:
  - `htdemucs`     (4 stems: drums/bass/other/vocals) → suma `bass + other`
  - `htdemucs_6s`  (6 stems: + guitar + piano)         → solo `piano`

Pipeline por audio:
  1. Carga a 44.1 kHz mono (Demucs trabaja nativamente a esa SR).
  2. Duplica canal mono → stereo (Demucs espera stereo; mono → ambos canales iguales).
  3. `apply_model` → tensor (1, n_stems, 2, samples).
  4. Suma de stems relevantes según variante.
  5. Media de canales (vuelve a mono).
  6. Resample a 16 kHz (lo que Kong espera).

El modelo se carga UNA sola vez por variante (singleton). Reutilizable entre
audios para evitar el coste de carga (~3 s + descarga de pesos la primera vez).
"""
from __future__ import annotations

from typing import Optional

import librosa
import numpy as np
import torch

from demucs.apply import apply_model
from demucs.pretrained import get_model


# Sample rate nativo de Demucs (htdemucs y htdemucs_6s).
DEMUCS_SR = 44100
# Sample rate de Kong.
KONG_SR = 16000

# Stems que sumamos por variante. Decidido tras revisar sources (.sources):
#   htdemucs    → ['drums', 'bass', 'other', 'vocals']         → 'bass'+'other'
#   htdemucs_6s → ['drums', 'bass', 'other', 'vocals',
#                  'guitar', 'piano']                            → 'piano'
STEMS_TO_KEEP = {
    "htdemucs":    ("bass", "other"),
    "htdemucs_6s": ("piano",),
}


# Caché global del modelo (carga única por variante).
_MODEL_CACHE: dict = {}


def _get_model_cached(variant: str, device: str):
    """Devuelve el modelo Demucs cargado (singleton por variante)."""
    if variant not in STEMS_TO_KEEP:
        raise ValueError(
            f"Variante desconocida: {variant!r}. Opciones: {list(STEMS_TO_KEEP)}"
        )
    key = (variant, device)
    if key not in _MODEL_CACHE:
        model = get_model(variant)
        model.to(device)
        model.eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key]


def denoise_audio(
    audio_path: str,
    variant: str = "htdemucs",
    out_sr: int = KONG_SR,
    device: Optional[str] = None,
) -> np.ndarray:
    """Denoising via Demucs source separation.

    Args:
        audio_path: ruta al wav de entrada (cualquier SR/canales — se resamplea).
        variant: 'htdemucs' o 'htdemucs_6s'.
        out_sr: sample rate del audio devuelto (default 16k para Kong).
        device: 'cuda' / 'cpu' / None (auto-detect).

    Returns:
        np.ndarray float32, shape (n_samples,), mono, sample rate = out_sr.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = _get_model_cached(variant, device)

    # 1) Carga a 44.1k mono. librosa hace resample con kaiser_best por defecto.
    audio_mono, _ = librosa.load(audio_path, sr=DEMUCS_SR, mono=True)
    audio_mono = audio_mono.astype(np.float32, copy=False)

    # 2) Mono → "stereo fake" (canales idénticos). Demucs espera (channels, samples).
    audio_stereo = np.stack([audio_mono, audio_mono], axis=0)  # (2, N)

    # 3) apply_model espera (batch, channels, samples). Devuelve (batch, n_stems, channels, samples).
    audio_tensor = torch.from_numpy(audio_stereo).unsqueeze(0).to(device)
    with torch.no_grad():
        # split=True trocea internamente para no quedarnos sin RAM con audios largos.
        # overlap=0.25 es el default de Demucs (cross-fade entre chunks).
        stems = apply_model(model, audio_tensor, split=True, overlap=0.25, progress=False)
    stems = stems[0].cpu().numpy()  # (n_stems, 2, N)

    # 4) Suma stems relevantes según variante.
    keep_names = STEMS_TO_KEEP[variant]
    sources = list(model.sources)
    keep_idx = [sources.index(name) for name in keep_names]
    kept = stems[keep_idx].sum(axis=0)  # (2, N)

    # 5) Stereo → mono (promedio simple).
    mono_out = kept.mean(axis=0)  # (N,)

    # 6) Resample a SR de salida (16k para Kong).
    if out_sr != DEMUCS_SR:
        mono_out = librosa.resample(mono_out, orig_sr=DEMUCS_SR, target_sr=out_sr)

    return mono_out.astype(np.float32, copy=False)
