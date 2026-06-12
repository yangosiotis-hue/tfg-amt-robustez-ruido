"""
verify_seed_fix.py
==================
Comprueba las tres propiedades del arreglo de semilla:

  1) Construir TrainingAugmentation YA NO contamina el RNG global del proceso.
  2) Dos workers (semillas distintas via seed_worker) producen augmentations
     DISTINTAS  -> hay diversidad real entre workers.
  3) El mismo worker_seed produce SIEMPRE la misma augmentation
     -> reproducible run a run.

Y de paso demuestra el BUG original: sin reseedar, dos workers que comparten
el estado global tras el fork generan augmentations IDÉNTICAS.
"""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from scripts.augmentation_pipeline import TrainingAugmentation

NOISE = "Ruidos/Ruidos_canonical_train"
RIR = "RIR/RIRs_training"
SR = 16000


def build():
    return TrainingAugmentation(noise_dir=NOISE, rir_dir=RIR, sample_rate=SR)


# Señal de prueba fija
x = (np.random.RandomState(0).randn(SR).astype(np.float32) * 0.05)


print("=" * 64)
print("1) Construir el pipeline NO debe tocar el RNG global")
print("=" * 64)
np.random.seed(12345)
state_before = np.random.get_state()[1].copy()
_ = build()                       # construir el objeto
state_after = np.random.get_state()[1].copy()
unchanged = np.array_equal(state_before, state_after)
print(f"estado np.random intacto tras construir: {unchanged}")
assert unchanged, "FALLO: construir el pipeline aún contamina el RNG global"


def aug_with_worker_seed(worker_seed: int) -> np.ndarray:
    """Simula lo que hace un worker. seed_worker() hace exactamente esto:
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed); random.seed(worker_seed)
    En un worker real, torch.initial_seed() es distinto y determinista por
    worker. Aquí inyectamos ese valor directamente (sin depender de torch)."""
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    aug = build()
    return aug(x.copy())


print()
print("=" * 64)
print("2) Dos workers (seeds distintas) -> augmentations DISTINTAS")
print("=" * 64)
out_w0 = aug_with_worker_seed(1000)
out_w1 = aug_with_worker_seed(2000)
diff = float(np.mean(np.abs(out_w0 - out_w1)))
distinct = diff > 1e-6
print(f"diferencia media |w0 - w1|: {diff:.6e}  -> distintas: {distinct}")
assert distinct, "FALLO: los workers producen lo mismo (siguen correlacionados)"

print()
print("=" * 64)
print("3) Mismo worker_seed -> misma augmentation (reproducible)")
print("=" * 64)
out_a = aug_with_worker_seed(1000)
out_b = aug_with_worker_seed(1000)
identical = np.array_equal(out_a, out_b)
print(f"idénticas con misma seed: {identical}")
assert identical, "FALLO: no es reproducible con la misma semilla"

print()
print("=" * 64)
print("BUG ORIGINAL (demostración): sin reseedar, estado global compartido")
print("=" * 64)
np.random.seed(777); random.seed(777)
aug_shared = build()
shared_a = aug_shared(x.copy())
# 'segundo worker' que heredó EXACTAMENTE el mismo estado (fork sin reseed)
np.random.seed(777); random.seed(777)
shared_b = aug_shared(x.copy())
print(f"idénticas sin reseed (= workers correlacionados): "
      f"{np.array_equal(shared_a, shared_b)}")

print()
print("TODOS LOS CHECKS PASAN ✔")
