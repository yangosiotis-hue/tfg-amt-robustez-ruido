# -*- coding: utf-8 -*-
"""Genera variantes de aislamiento ruido/reverb a partir del metadata del banco:
   - 'seco'   : piano DRY + ruido bed (sin RIR)        -> aisla el ruido
   - 'reverb' : piano a traves de RIR, SIN ruido       -> aisla la reverberacion
Reproduce las formulas de generate_test_set.py (apply_rir, scale_continuous_snr).
Salida: test_set_noise_only/{audio,metadata.csv}; reutiliza los MIDI excerpt del banco.
"""
import csv, hashlib, os
import numpy as np
from scipy.signal import fftconvolve
from scipy.io import wavfile

SR = 16000
ROOT = "."
SRC = "test_set_degraded"
OUT = "test_set_noise_only"
os.makedirs(OUT + "/audio", exist_ok=True)

def load_mono(path):
    rate, data = wavfile.read(path)
    if rate != SR: raise ValueError(f"{path} SR={rate}")
    if data.dtype == np.int16: data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32: data = data.astype(np.float32) / 2147483648.0
    else: data = data.astype(np.float32)
    if data.ndim > 1: data = data.mean(axis=1)
    return data

def save_wav(path, audio):
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99: audio = audio * (0.99 / peak)
    wavfile.write(path, SR, (np.clip(audio, -1, 1) * 32767).astype(np.int16))

def apply_rir(signal, rir):
    if rir.ndim > 1: rir = rir.mean(axis=1)
    peak = float(np.max(np.abs(rir)))
    if peak > 0: rir = rir / peak
    return fftconvolve(signal, rir, mode="full")[:len(signal)]

def fit_len(noise, n, seed):
    if len(noise) == n: return noise
    if len(noise) > n:
        off = int(np.random.default_rng(seed).integers(0, len(noise) - n + 1))
        return noise[off:off+n]
    return np.tile(noise, int(np.ceil(n/len(noise))))[:n]

def scale_snr(signal, noise, snr_db):
    ps = float(np.mean(signal**2)) + 1e-12
    pn = float(np.mean(noise**2)) + 1e-12
    return noise * float(np.sqrt((ps / 10.0**(snr_db/10.0)) / pn))

def h(s): return int(hashlib.md5(s.encode()).hexdigest()[:16], 16)

rows = list(csv.DictReader(open(f"{SRC}/metadata.csv")))
puro = [r for r in rows if r["variant"] == "puro"]
out_rows = []
done_reverb = set()
for r in puro:
    pid, scen, snr = r["piece_id"], r["escenario"], r["snr_db"]
    tag = r["condition_id"].split("__")[1]  # snrp20 etc.
    clean = load_mono(f"{SRC}/audio/{pid}__clean.wav")
    n = len(clean)
    midi_rel = f"midi/{pid}__excerpt.midi"
    # --- SECO: piano dry + bed (sin RIR) ---
    bed = load_mono(r["bed_clip"])
    bed = fit_len(bed, n, h(r["condition_id"] + "|seco|offset"))
    bed = scale_snr(clean, bed, float(r["snr_bed_db"]))
    seco = clean + bed
    fn = f"{pid}__{scen}__{tag}__seco.wav"
    if not os.path.exists(f"{OUT}/audio/{fn}"): save_wav(f"{OUT}/audio/{fn}", seco)
    out_rows.append(dict(piece_id=pid, condition_id=f"{scen}__{tag}__seco",
        audio_path=f"audio/{fn}", midi_path=midi_rel,
        condition_label=f"{scen} @ {snr} dB (seco)", snr_db=snr, escenario=scen,
        variant="seco", rir_path="", bed_category=r["bed_category"],
        bed_clip=r["bed_clip"], snr_bed_db=r["snr_bed_db"]))
    # --- REVERB-ONLY: piano via RIR, sin ruido (una por pieza x escenario) ---
    key = (pid, scen)
    if key not in done_reverb:
        done_reverb.add(key)
        fn2 = f"{pid}__{scen}__reverb.wav"
        if not os.path.exists(f"{OUT}/audio/{fn2}"):
            rev = apply_rir(clean, load_mono(r["rir_path"]))
            save_wav(f"{OUT}/audio/{fn2}", rev)
        out_rows.append(dict(piece_id=pid, condition_id=f"{scen}__reverb",
            audio_path=f"audio/{fn2}", midi_path=midi_rel,
            condition_label=f"{scen} (reverb-only)", snr_db="100.0", escenario=scen,
            variant="reverb", rir_path=r["rir_path"], bed_category="none",
            bed_clip="", snr_bed_db=""))

cols = ["piece_id","condition_id","audio_path","midi_path","condition_label","snr_db",
        "escenario","variant","rir_path","bed_category","bed_clip","snr_bed_db"]
with open(f"{OUT}/metadata.csv","w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out_rows)
print(f"seco: {sum(1 for x in out_rows if x['variant']=='seco')}  reverb-only: {sum(1 for x in out_rows if x['variant']=='reverb')}  total wav: {len(out_rows)}")
