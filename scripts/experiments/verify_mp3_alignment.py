"""
verify_mp3_alignment.py
=======================
Verifica empíricamente si Mp3Compression (backend lameenc, tal como se usa en
augmentation_pipeline.py) introduce un desfase temporal entre el audio original
y el audio procesado, y si ese desfase está al PRINCIPIO (cabecera) o al FINAL.

Idea: si el MP3 mete un retardo de cabecera de D muestras, entonces el audio
procesado es ~ el original "empujado" D muestras hacia la derecha. La
correlacion cruzada entre original y procesado tendra su maximo en lag = D.
Recortar el exceso por la COLA (como hace ahora el pipeline) NO corrige ese
desfase: deja el audio adelantado/atrasado respecto a las etiquetas MIDI.

Medimos el lag de dos formas independientes:
  A) Con un tren de impulsos (senal con eventos perfectamente localizables).
  B) Con un clip de audio real (demos/00_original.wav).
"""

import numpy as np
import soundfile as sf
from scipy.signal import correlate
from audiomentations import Mp3Compression

SR = 16000


def measure_lag(original: np.ndarray, processed: np.ndarray) -> int:
    """Devuelve el lag (en muestras) que hay que aplicar a 'processed' para
    alinearlo con 'original'. lag > 0 => processed esta RETRASADO respecto al
    original (el MP3 metio silencio/retardo al principio)."""
    n = min(len(original), len(processed))
    a = original[:n] - np.mean(original[:n])
    b = processed[:n] - np.mean(processed[:n])
    xcorr = correlate(b, a, mode="full")
    lags = np.arange(-n + 1, n)
    best_lag = lags[np.argmax(np.abs(xcorr))]
    return int(best_lag)


def run_mp3_only(x: np.ndarray) -> np.ndarray:
    """Aplica SOLO Mp3Compression con p=1.0, mismo backend que el pipeline."""
    mp3 = Mp3Compression(min_bitrate=128, max_bitrate=128,
                         backend="lameenc", p=1.0)
    return mp3(samples=x.astype(np.float32), sample_rate=SR)


print("=" * 64)
print("TEST A — Tren de impulsos (eventos perfectamente localizables)")
print("=" * 64)
x = np.zeros(SR, dtype=np.float32)            # 1 s de silencio
impulse_positions = [2000, 6000, 10000, 14000]
for p in impulse_positions:
    x[p] = 0.8                                # 4 clicks nitidos
y = run_mp3_only(x)
print(f"len original : {len(x)} muestras")
print(f"len procesado: {len(y)} muestras  (delta = {len(y) - len(x)})")

# Posicion del primer pico claro en cada senal
def first_peak(sig, thr=0.05):
    idx = np.where(np.abs(sig) > thr)[0]
    return int(idx[0]) if len(idx) else -1

p_in = first_peak(x)
p_out = first_peak(y)
print(f"primer impulso  original : muestra {p_in}")
print(f"primer impulso  procesado: muestra {p_out}")
print(f"desplazamiento directo del primer impulso: {p_out - p_in} muestras "
      f"({1000 * (p_out - p_in) / SR:.1f} ms)")

lag = measure_lag(x, y)
print(f"lag por correlacion cruzada: {lag} muestras "
      f"({1000 * lag / SR:.1f} ms)")

print()
print("=" * 64)
print("TEST B — Clip de audio real (demos/00_original.wav)")
print("=" * 64)
audio, sr = sf.read("demos/00_original.wav")
if audio.ndim > 1:
    audio = audio.mean(axis=1)
if sr != SR:
    import librosa
    audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=SR)
audio = audio.astype(np.float32)
# Usar solo los primeros 3 s para que la correlacion sea rapida
audio = audio[: SR * 3]
yb = run_mp3_only(audio)
print(f"len original : {len(audio)} muestras")
print(f"len procesado: {len(yb)} muestras  (delta = {len(yb) - len(audio)})")
lag_b = measure_lag(audio, yb)
print(f"lag por correlacion cruzada: {lag_b} muestras "
      f"({1000 * lag_b / SR:.1f} ms)")

print()
print("=" * 64)
print("INTERPRETACION")
print("=" * 64)
if abs(lag) <= 1 and abs(lag_b) <= 1:
    print("No hay desfase apreciable: el backend ya compensa el retardo.")
    print("=> Recortar por la cola es inocuo. No hay bug de alineacion.")
else:
    side = "CABECERA (al principio)" if lag > 0 else "COLA (al final)"
    print(f"Hay un retardo de ~{lag} muestras y esta en la {side}.")
    if lag > 0:
        print("=> El pipeline recorta por la COLA, pero el retardo esta en la")
        print("   CABECERA: el audio MP3 queda DESPLAZADO respecto al MIDI.")
        print("   En los samples con MP3 (30%), los onsets caen en frames")
        print("   equivocados. CONFIRMA el bug. Fix: recortar 'lag' muestras")
        print("   por delante antes de re-igualar longitud.")
