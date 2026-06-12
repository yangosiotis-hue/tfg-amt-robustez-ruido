"""
verify_mp3_lag_constant.py
==========================
¿El retardo de cabecera del MP3 es SIEMPRE el mismo? Barremos bitrate (rango
real del pipeline: 96-192), longitud y contenido, y medimos en cada caso:
  - delta_len : cuántas muestras crece el audio (relleno del último frame)
  - lag       : el DESPLAZAMIENTO de cabecera (lo que importa para la
                alineación con el MIDI), medido por correlación cruzada.

Resultado (verificado): lag = 1105 muestras CONSTANTE en todos los casos;
solo delta_len varía. => un recorte fijo de cabecera vale para TODOS los datos.
Ejecutar desde la raíz del repo.
"""
import numpy as np
import soundfile as sf
from scipy.signal import correlate
from audiomentations import Mp3Compression

SR = 16000

def measure_lag(original, processed):
    n = min(len(original), len(processed))
    a = original[:n] - original[:n].mean()
    b = processed[:n] - processed[:n].mean()
    xc = correlate(b, a, mode="full")
    lags = np.arange(-n + 1, n)
    return int(lags[np.argmax(np.abs(xc))])

def mp3(x, bitrate):
    t = Mp3Compression(min_bitrate=bitrate, max_bitrate=bitrate,
                       backend="lameenc", p=1.0)
    return t(samples=x.astype(np.float32), sample_rate=SR)

def impulses(n):
    x = np.zeros(n, dtype=np.float32)
    for p in range(2000, n - 1000, 4000):
        x[p] = 0.8
    return x

real, sr = sf.read("demos/00_original.wav")
if real.ndim > 1:
    real = real.mean(axis=1)
if sr != SR:
    import librosa
    real = librosa.resample(real.astype(np.float32), orig_sr=sr, target_sr=SR)
real = real.astype(np.float32)

signals = {
    "impulsos_1s": impulses(SR),
    "impulsos_3s": impulses(SR * 3),
    "ruido_2s":    (np.random.RandomState(1).randn(SR * 2).astype(np.float32) * 0.05),
    "real_3s":     real[: SR * 3],
}
bitrates = [96, 128, 160, 192]

print(f"{'señal':<14}{'bitrate':>8}{'delta_len':>11}{'lag':>7}")
print("-" * 42)
lags = []
for name, sig in signals.items():
    for br in bitrates:
        y = mp3(sig, br)
        lag = measure_lag(sig, y)
        lags.append(lag)
        print(f"{name:<14}{br:>8}{len(y) - len(sig):>11}{lag:>7}")

lags = np.array(lags)
print("-" * 42)
print(f"lag: min={lags.min()}  max={lags.max()}  único={set(lags.tolist())}")
if lags.min() == lags.max():
    print(f"\n=> CONSTANTE en todos los casos: {lags[0]} muestras.")
    print("   Un recorte fijo de cabecera vale para TODOS los datos.")
else:
    print(f"\n=> VARÍA (rango {lags.min()}-{lags.max()}). Un recorte fijo NO basta.")
