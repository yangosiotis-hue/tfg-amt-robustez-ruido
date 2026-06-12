"""
verify_rir_alignment_impact.py
==============================
Cuantifica el coste en onset-F1 de la DESALINEACIÓN introducida por convolucionar
con RIRs cuyo pico de camino directo no está en t=0 (caso de las RIRs sintéticas
de pyroomacoustics). Aísla ese efecto de la dificultad de reverb/ruido: simula un
transcriptor que "oye" el audio desplazado (referencia + shift del retardo de la
RIR + jitter del modelo σ) y mide su Note F1 (onset 50ms + pitch) contra el MIDI
verdadero. Ejecutar desde la raíz del repo.

Hallazgo: el coste es muy no-lineal por la tolerancia de ±50ms. Retardos <25ms se
absorben; >50ms colapsan el F1. En el test set actual, las RIRs de auditorio_grande
incluyen una de 83.5ms que deja ~25% de los audios de ese escenario intranscribibles
por puro desfase. Fix: alinear cada RIR a su pico directo antes de convolucionar.
"""
import csv, glob, os, collections
import numpy as np, soundfile as sf, pretty_midi
import mir_eval

SR = 16000
TOL_MS = 50.0

def rir_delay_ms(path):
    x, sr = sf.read(path)
    if x.ndim > 1: x = x.mean(axis=1)
    return int(np.argmax(np.abs(x))) * 1000.0 / sr

def load_ref(midi_path):
    pm = pretty_midi.PrettyMIDI(midi_path)
    on, off, pit = [], [], []
    for inst in pm.instruments:
        for n in inst.notes:
            on.append(n.start); off.append(n.end)
            pit.append(440.0 * 2 ** ((n.pitch - 69) / 12.0))
    return np.array(on), np.array(off), np.array(pit)

def note_f1_onset(ref, shift_s, sigma_s, rng):
    on, off, pit = ref
    if len(on) == 0: return np.nan
    ri = np.stack([on, off], axis=1)
    est_on = np.maximum(0.0, on + shift_s + rng.normal(0, sigma_s, size=len(on)))
    est_off = np.maximum(est_on + 1e-3, off + shift_s)
    ei = np.stack([est_on, est_off], axis=1)
    _, _, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ri, pit, ei, pit, onset_tolerance=TOL_MS/1000.0,
        pitch_tolerance=50.0, offset_ratio=None)
    return f

rows = [r for r in csv.DictReader(open('test_set_degraded/metadata.csv')) if r['rir_path']]
rir_d = {rp: rir_delay_ms(rp) for rp in set(r['rir_path'] for r in rows)}

delays = np.array([rir_d[r['rir_path']] for r in rows])
print("=== GLOBAL (audios con reverb) ===")
print(f"delay RIR: min={delays.min():.1f}ms  mediana={np.median(delays):.1f}ms  max={delays.max():.1f}ms")
print(f"audios con delay > {TOL_MS:.0f}ms: {(delays>TOL_MS).sum()}/{len(delays)} ({100*(delays>TOL_MS).mean():.0f}%)")
print(f"audios con delay > 25ms: {(delays>25).sum()} ({100*(delays>25).mean():.0f}%)")

refs = {os.path.basename(p).replace('__excerpt.midi',''): load_ref(p)
        for p in glob.glob('test_set_degraded/midi/*.midi')}
rng = np.random.default_rng(0)

print("\n=== Coste PURO de la desalineacion en onset-F1 ===")
print(f"{'delay(ms)':>10}{'F1 perf':>10}{'F1 s=15ms':>11}{'F1 s=25ms':>11}")
print("-"*42)
for d in [0, 8, 12, 23, 40, 50, 60, 83.5]:
    f0 = np.nanmean([note_f1_onset(r, d/1000, 0.0, rng) for r in refs.values()])
    f15 = np.nanmean([np.nanmean([note_f1_onset(r, d/1000, 0.015, rng) for _ in range(5)]) for r in refs.values()])
    f25 = np.nanmean([np.nanmean([note_f1_onset(r, d/1000, 0.025, rng) for _ in range(5)]) for r in refs.values()])
    print(f"{d:>10.1f}{f0:>10.3f}{f15:>11.3f}{f25:>11.3f}")

print("\n=== AUDITORIO_GRANDE: impacto por RIR real ===")
aud = [r for r in rows if r['escenario']=='auditorio_grande']
print(f"{'RIR':<38}{'delay(ms)':>10}{'#aud':>6}{'F1 s=15':>9}")
print("-"*63)
for rp, cnt in sorted(collections.Counter(r['rir_path'] for r in aud).items(), key=lambda x: rir_d[x[0]]):
    d = rir_d[rp]
    f15 = np.nanmean([np.nanmean([note_f1_onset(r, d/1000, 0.015, rng) for _ in range(5)]) for r in refs.values()])
    print(f"{os.path.basename(rp):<38}{d:>10.1f}{cnt:>6}{f15:>9.3f}")
