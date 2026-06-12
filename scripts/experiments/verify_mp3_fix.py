"""
verify_mp3_fix.py
=================
Comprueba que el arreglo (AlignedMp3Compression: recortar 1105 muestras de
cabecera + reajuste de longitud en TrainingAugmentation.__call__) deja el
audio ALINEADO con el MIDI. Antes del fix el lag era 1105; tras el fix ~0.
Ejecutar desde la raíz del repo.
"""
import numpy as np
import soundfile as sf
from scipy.signal import correlate
from audiomentations import Mp3Compression

SR = 16000
HEAD_DELAY = 1105  # mismo valor que AlignedMp3Compression.HEAD_DELAY_SAMPLES

def measure_lag(original, processed):
    n = min(len(original), len(processed))
    a = original[:n] - original[:n].mean()
    b = processed[:n] - processed[:n].mean()
    xc = correlate(b, a, mode="full")
    lags = np.arange(-n + 1, n)
    return int(lags[np.argmax(np.abs(xc))])

def mp3_raw(x, br):
    t = Mp3Compression(min_bitrate=br, max_bitrate=br, backend="lameenc", p=1.0)
    return t(samples=x.astype(np.float32), sample_rate=SR)

def mp3_aligned(x, br):
    out = mp3_raw(x, br)
    if len(out) > HEAD_DELAY:
        out = out[HEAD_DELAY:]          # AlignedMp3Compression.apply
    n = len(x)
    if len(out) > n:                    # TrainingAugmentation.__call__
        out = out[:n]
    elif len(out) < n:
        out = np.concatenate([out, np.zeros(n - len(out), dtype=out.dtype)])
    return out

def impulses(n):
    x = np.zeros(n, dtype=np.float32)
    for p in range(2000, n - 1000, 4000):
        x[p] = 0.8
    return x

real, sr = sf.read("demos/00_original.wav")
if real.ndim > 1: real = real.mean(axis=1)
if sr != SR:
    import librosa; real = librosa.resample(real.astype(np.float32), orig_sr=sr, target_sr=SR)
real = real.astype(np.float32)[: SR * 3]

cases = {"impulsos_3s": impulses(SR * 3), "real_3s": real}

print(f"{'señal':<14}{'bitrate':>8}{'lag_antes':>11}{'lag_despues':>13}")
print("-" * 46)
all_fixed = True
for name, sig in cases.items():
    for br in [96, 128, 160, 192]:
        lag_before = measure_lag(sig, mp3_raw(sig, br))
        lag_after = measure_lag(sig, mp3_aligned(sig, br))
        all_fixed &= abs(lag_after) <= 1
        print(f"{name:<14}{br:>8}{lag_before:>11}{lag_after:>13}")
print("-" * 46)
print("RESULTADO:", "ALINEADO (lag~0 en todos)" if all_fixed else "AÚN HAY DESFASE")
