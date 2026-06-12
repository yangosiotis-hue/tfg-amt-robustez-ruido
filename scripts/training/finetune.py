"""finetune.py — Fine-tunes Kong (Bytedance) piano transcription on MAESTRO v2 subset.

Used by Modelo 1b (--augmentation-mode none, control activo) and Modelo 4
(--augmentation-mode custom, augmentation propuesta del TFG). La única
diferencia entre ambos modelos es ese flag — el resto de hiperparámetros
y el orden de batches es idéntico, lo que aísla metodológicamente el efecto
de la augmentation como única variable experimental.

Receta congelada: ../Documentacion del proceso/finetuning_receta.md
Plan de adaptación Kong → este script: ../Documentacion del proceso/finetune_plan.md
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.optim as optim
import torch.utils.data


# ---------------------------------------------------------------------------
# Importación de Kong (paths relativos al repo del TFG; PYTHONPATH del JSON
# de Mesos también los añade — duplicado intencional por robustez).
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
_TFG_ROOT = _HERE.parent.parent
_KONG_ROOT = _TFG_ROOT / "modelo_base" / "piano_transcription"

for sub in ("utils", "pytorch"):
    sys.path.insert(0, str(_KONG_ROOT / sub))
sys.path.insert(0, str(_TFG_ROOT))

# Stub de sox: data_generator.py de Kong hace `import sox` a nivel módulo
# para su Augmentor (que NO usamos: Modelo 1b va sin augmentation y Modelo 4
# usa TrainingAugmentation de scripts/augmentation_pipeline.py). Stub mínimo
# para que el `import sox` no truene en cluster ni en local.
if "sox" not in sys.modules:
    import types as _types
    _sox_stub = _types.ModuleType("sox")
    _sox_stub.Transformer = type("Transformer", (), {})  # nunca instanciado
    sys.modules["sox"] = _sox_stub

# Compatibilidad PyTorch 2.x: Kong (escrito para PyTorch 1.x) usa operaciones
# in-place que PyTorch 2.x bloquea durante backward por motivos de seguridad
# del grafo de autograd (`F.relu_` en models.py:95-96 y `F.dropout(...,
# inplace=True)` en models.py:149). Las redirigimos a sus versiones no-inplace
# antes de que se importen los módulos de modelo. Equivalencia matemática
# exacta — solo cambia que devuelven un tensor nuevo en vez de modificar el
# existente. No tocamos el repo de Kong.
import torch.nn.functional as _F  # noqa: E402
_F.relu_ = _F.relu
_orig_dropout = _F.dropout
def _dropout_no_inplace(input, p=0.5, training=True, inplace=False):
    return _orig_dropout(input, p=p, training=training, inplace=False)
_F.dropout = _dropout_no_inplace

import config as kong_config  # noqa: E402
import data_generator as _kong_dg  # noqa: E402

# Patch defensivo para Windows local: Kong's Sampler hace
# `hdf5_path.split('/')[-1]` para extraer el nombre, lo cual asume separador
# POSIX. En Linux (cluster) ya es no-op porque os.path.join usa '/'. En
# Windows convertimos '\' → '/' en los paths devueltos por traverse_folder.
_orig_traverse = _kong_dg.traverse_folder
def _posix_traverse(folder):
    names, paths = _orig_traverse(folder)
    return names, [p.replace("\\", "/") for p in paths]
_kong_dg.traverse_folder = _posix_traverse

from data_generator import MaestroDataset, Sampler, collate_fn  # noqa: E402
from losses import get_loss_func  # noqa: E402
from models import Regress_onset_offset_frame_velocity_CRNN  # noqa: E402
from pytorch_utils import forward, move_data_to_device  # noqa: E402
from utilities import RegressionPostProcessor, TargetProcessor, int16_to_float32  # noqa: E402

from scripts.evaluation.metrics import evaluate_note_f1  # noqa: E402


# ---------------------------------------------------------------------------
# Determinismo
# ---------------------------------------------------------------------------

def set_determinism(seed: int) -> None:
    """Fija seeds de numpy/random/torch. La seed=1234 hardcoded en Kong's
    Sampler NO se toca: 1b y 4 ven exactamente los mismos batches y eso es
    parte del diseño experimental (single variable change)."""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Augmentor: Kong's MaestroDataset espera .augment(waveform); nuestro
# TrainingAugmentation usa __call__. Adapter trivial sin tocar el código.
# ---------------------------------------------------------------------------

class _AugmentorAdapter:
    def __init__(self, inner):
        self._inner = inner

    def augment(self, waveform):
        return self._inner(waveform)


def build_augmentor(mode: str):
    if mode == "none":
        return None
    if mode == "custom":
        from scripts.augmentation_pipeline import TrainingAugmentation
        return _AugmentorAdapter(TrainingAugmentation())
    raise ValueError(f"--augmentation-mode no soportado: {mode!r}")


# ---------------------------------------------------------------------------
# Selección determinista de 20 piezas de validación, estratificada por
# compositor. Misma seed (43, receta) en cada run → mismo subset → val F1
# comparable byte-a-byte entre Modelo 1b y Modelo 4.
# ---------------------------------------------------------------------------

def pick_val_pieces(hdf5_dir: Path, n_pieces: int, seed: int = 43) -> list:
    rng = np.random.RandomState(seed)
    by_composer: dict = defaultdict(list)
    for hdf5 in sorted(hdf5_dir.rglob("*.h5")):
        with h5py.File(hdf5, "r") as hf:
            if hf.attrs["split"].decode() != "validation":
                continue
            composer = hf.attrs["canonical_composer"].decode()
        by_composer[composer].append(hdf5)

    if not by_composer:
        raise RuntimeError(f"No hay piezas con split='validation' en {hdf5_dir}")

    composers = sorted(by_composer.keys())
    for c in composers:
        rng.shuffle(by_composer[c])

    selected: list = []
    round_idx = 0
    while len(selected) < n_pieces:
        added = False
        for c in composers:
            if round_idx < len(by_composer[c]):
                selected.append(by_composer[c][round_idx])
                added = True
                if len(selected) >= n_pieces:
                    break
        round_idx += 1
        if not added:
            break
    return selected[:n_pieces]


# ---------------------------------------------------------------------------
# Ground truth: notas extraídas del HDF5 (en cluster no tenemos .midi sueltos).
# Usamos TargetProcessor de Kong con segment cubriendo la pieza entera para
# garantizar que el parser de pedal/notas es idéntico al usado en training.
# ---------------------------------------------------------------------------

def notes_from_hdf5(hdf5_path: Path) -> dict:
    import librosa

    with h5py.File(hdf5_path, "r") as hf:
        duration = float(hf.attrs["duration"])
        midi_events = [e.decode() for e in hf["midi_event"][:]]
        midi_events_time = hf["midi_event_time"][:]

    tp = TargetProcessor(
        segment_seconds=duration + 1.0,
        frames_per_second=kong_config.frames_per_second,
        begin_note=kong_config.begin_note,
        classes_num=kong_config.classes_num,
    )
    _target, note_events, _pedal = tp.process(
        start_time=0.0,
        midi_events_time=midi_events_time,
        midi_events=midi_events,
        extend_pedal=True,
        note_shift=0,
    )
    return _notes_dict_from_events(note_events)


def _notes_dict_from_events(events: list) -> dict:
    import librosa

    if not events:
        return {
            "intervals": np.zeros((0, 2), dtype=np.float64),
            "pitches_hz": np.zeros((0,), dtype=np.float64),
            "pitches_midi": np.zeros((0,), dtype=np.int32),
            "velocities": np.zeros((0,), dtype=np.int32),
        }
    intervals = np.array(
        [[float(ev["onset_time"]), float(ev["offset_time"])] for ev in events],
        dtype=np.float64,
    )
    pitches_midi = np.array(
        [int(ev["midi_note"]) for ev in events], dtype=np.int32
    )
    pitches_hz = librosa.midi_to_hz(pitches_midi).astype(np.float64)
    velocities = np.array(
        [int(round(ev.get("velocity", 64))) for ev in events], dtype=np.int32
    )
    return {
        "intervals": intervals,
        "pitches_hz": pitches_hz,
        "pitches_midi": pitches_midi,
        "velocities": velocities,
    }


# ---------------------------------------------------------------------------
# Inferencia full-piece: replica el flujo de PianoTranscription.transcribe
# pero acepta el `model` ya cargado en memoria (no relee checkpoint).
# ---------------------------------------------------------------------------

def _enframe(audio_1xN: np.ndarray, segment_samples: int) -> np.ndarray:
    batch = []
    pointer = 0
    while pointer + segment_samples <= audio_1xN.shape[1]:
        batch.append(audio_1xN[:, pointer:pointer + segment_samples])
        pointer += segment_samples // 2
    return np.concatenate(batch, axis=0)


def _deframe(x: np.ndarray) -> np.ndarray:
    if x.shape[0] == 1:
        return x[0]
    x = x[:, :-1, :]
    n, seg, _ = x.shape
    q = seg // 4
    parts = [x[0, : 3 * q]]
    for i in range(1, n - 1):
        parts.append(x[i, q : 3 * q])
    parts.append(x[-1, q:])
    return np.concatenate(parts, axis=0)


def transcribe_piece(
    model,
    audio: np.ndarray,
    segment_samples: int,
    post_processor: RegressionPostProcessor,
    forward_batch_size: int = 1,
) -> dict:
    audio = audio[None, :]
    pad = int(np.ceil(audio.shape[1] / segment_samples)) * segment_samples - audio.shape[1]
    audio_padded = np.concatenate(
        (audio, np.zeros((1, pad), dtype=audio.dtype)), axis=1
    )
    segments = _enframe(audio_padded, segment_samples)
    output_dict = forward(model, segments, batch_size=forward_batch_size)
    audio_len = audio.shape[1]
    for k in list(output_dict.keys()):
        output_dict[k] = _deframe(output_dict[k])[:audio_len]
    est_note_events, _est_pedal = post_processor.output_dict_to_midi_events(output_dict)
    return _notes_dict_from_events(est_note_events)


# ---------------------------------------------------------------------------
# Hook de validación: Note F1 (MIREX 50 ms onset) media sobre N piezas.
# ---------------------------------------------------------------------------

def evaluate_val_pieces(
    model,
    val_paths: list,
    segment_samples: int,
    post_processor: RegressionPostProcessor,
) -> float:
    f1s = []
    for path in val_paths:
        with h5py.File(path, "r") as hf:
            audio = int16_to_float32(hf["waveform"][:])
        ref = notes_from_hdf5(path)
        est = transcribe_piece(model, audio, segment_samples, post_processor)
        f1s.append(evaluate_note_f1(ref, est)["f1"])
    return float(np.mean(f1s)) if f1s else 0.0


# ---------------------------------------------------------------------------
# Checkpoints: iter_*.pth (últimos 3) + best.pth (mejor val F1).
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    model,
    optimizer,
    sampler,
    iteration: int,
    val_f1: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "iteration": iteration,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sampler": sampler.state_dict(),
        "val_f1": val_f1,
    }
    torch.save(payload, path)


def rotate_checkpoints(ckpt_dir: Path, keep: int = 3) -> None:
    files = sorted(
        ckpt_dir.glob("iter_*.pth"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    for old in files[:-keep]:
        try:
            old.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Carga del checkpoint Kong (estructura: {'model': {'note_model': ..., 'pedal_model': ...}}).
# Solo cargamos note_model porque entrenamos Regress_onset_offset_frame_velocity_CRNN.
# ---------------------------------------------------------------------------

def load_kong_note_state(checkpoint_path: str) -> dict:
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict) \
            and "note_model" in ck["model"]:
        return ck["model"]["note_model"]
    if isinstance(ck, dict) and "note_model" in ck:
        return ck["note_model"]
    if isinstance(ck, dict) and "model" in ck:
        return ck["model"]
    return ck


# ---------------------------------------------------------------------------
# Sanity check del subset CSV vs HDF5s presentes (no es bloqueante, solo log).
# ---------------------------------------------------------------------------

def sanity_check_subset(subset_csv: Path, hdf5_dir: Path, log) -> None:
    if not subset_csv.exists():
        log.warning("Subset CSV no encontrado en %s (sigo con HDF5s del dir)",
                    subset_csv)
        return
    import csv as _csv
    with open(subset_csv, newline="", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val = sum(1 for r in rows if r["split"] == "validation")
    n_h5 = sum(1 for _ in hdf5_dir.rglob("*.h5"))
    log.info("Subset CSV: %d train, %d val. HDF5 en disco: %d",
             n_train, n_val, n_h5)


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------

def main_finetune(args) -> None:
    set_determinism(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    outdir = Path(args.output_dir)
    ckpt_dir = outdir / "checkpoints"
    outdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_path = outdir / "train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("finetune")
    log.info("Args: %s", vars(args))
    log.info("Device: %s", device)

    sr = kong_config.sample_rate
    segment_seconds = kong_config.segment_seconds
    segment_samples = int(segment_seconds * sr)
    hop_seconds = kong_config.hop_seconds

    sanity_check_subset(Path(args.subset_csv), Path(args.hdf5_dir), log)

    # Modelo + checkpoint Kong
    model = Regress_onset_offset_frame_velocity_CRNN(
        frames_per_second=kong_config.frames_per_second,
        classes_num=kong_config.classes_num,
    )
    state = load_kong_note_state(args.checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device)
    log.info("Checkpoint Kong cargado: %s", args.checkpoint)

    # Augmentor (única variable que diferencia 1b vs 4)
    augmentor = build_augmentor(args.augmentation_mode)
    log.info("Augmentation mode: %s (augmentor=%r)", args.augmentation_mode, augmentor)

    # Dataset + Sampler de Kong
    train_dataset = MaestroDataset(
        hdf5s_dir=args.hdf5_dir,
        segment_seconds=segment_seconds,
        frames_per_second=kong_config.frames_per_second,
        max_note_shift=0,
        augmentor=augmentor,
    )
    train_sampler = Sampler(
        hdf5s_dir=args.hdf5_dir,
        split="train",
        segment_seconds=segment_seconds,
        hop_seconds=hop_seconds,
        batch_size=args.batch_size,
        mini_data=False,
    )
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Val pieces (deterministas, estratificadas; seed=43 de la receta)
    val_paths = pick_val_pieces(
        Path(args.hdf5_dir), n_pieces=args.val_pieces, seed=43
    )
    log.info("Val: %d piezas seleccionadas (seed=43)", len(val_paths))
    for p in val_paths[:5]:
        log.info("  - %s", p.name)
    if len(val_paths) > 5:
        log.info("  ... (+%d más)", len(val_paths) - 5)

    post_processor = RegressionPostProcessor(
        kong_config.frames_per_second,
        classes_num=kong_config.classes_num,
        onset_threshold=0.3,
        offset_threshold=0.3,
        frame_threshold=0.1,
        pedal_offset_threshold=0.2,
    )

    # Loss + optimizer (Adam amsgrad=True idéntico a Kong, lr de la receta)
    loss_fn = get_loss_func("regress_onset_offset_frame_velocity_bce")
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        amsgrad=True,
    )

    # Log de validación
    val_history_path = outdir / "val_history.csv"
    write_header = not val_history_path.exists()
    val_fp = open(val_history_path, "a", newline="", encoding="utf-8")
    val_writer = csv.writer(val_fp)
    if write_header:
        val_writer.writerow(["iteration", "val_note_f1", "wallclock_s"])

    best_f1 = -1.0
    last_improve_iter = 0
    train_start = time.time()
    iteration = 0

    log.info(
        "Entrenando: iterations=%d, val_every=%d, ckpt_every=%d, "
        "early_stop_patience=%d",
        args.iterations, args.val_every, args.checkpoint_every,
        args.early_stop_patience,
    )

    try:
        for batch in train_loader:
            # Validación periódica
            if iteration % args.val_every == 0 and iteration > 0:
                t0 = time.time()
                f1 = evaluate_val_pieces(
                    model, val_paths, segment_samples, post_processor
                )
                elapsed = time.time() - train_start
                val_writer.writerow([iteration, f"{f1:.4f}", f"{elapsed:.1f}"])
                val_fp.flush()
                log.info(
                    "iter %d | val Note F1 = %.4f | val took %.1fs",
                    iteration, f1, time.time() - t0,
                )
                if f1 > best_f1:
                    best_f1 = f1
                    last_improve_iter = iteration
                    save_checkpoint(
                        outdir / "best.pth", model, optimizer,
                        train_sampler, iteration, f1,
                    )
                    log.info("  -> nuevo best (guardado en best.pth)")

            # Checkpoint periódico
            if iteration % args.checkpoint_every == 0 and iteration > 0:
                save_checkpoint(
                    ckpt_dir / f"iter_{iteration}.pth",
                    model, optimizer, train_sampler, iteration, best_f1,
                )
                rotate_checkpoints(ckpt_dir, keep=3)
                log.info("iter %d | checkpoint guardado", iteration)

            # Early stop por val F1 plateau
            if (best_f1 >= 0
                    and iteration - last_improve_iter >= args.early_stop_patience):
                log.info(
                    "Early stop: %d iter sin mejora en val (best=%.4f en iter %d)",
                    args.early_stop_patience, best_f1, last_improve_iter,
                )
                break

            # Paso de entrenamiento
            for k in batch.keys():
                batch[k] = move_data_to_device(batch[k], device)
            model.train()
            output_dict = model(batch["waveform"])
            loss = loss_fn(model, output_dict, batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if iteration % 100 == 0:
                log.info(
                    "iter %d | loss=%.4f | elapsed=%.1fs",
                    iteration, float(loss.item()), time.time() - train_start,
                )

            iteration += 1
            if iteration >= args.iterations:
                log.info("Alcanzado --iterations=%d, parando.", args.iterations)
                break
    finally:
        save_checkpoint(
            ckpt_dir / f"iter_{iteration}.pth",
            model, optimizer, train_sampler, iteration, best_f1,
        )
        rotate_checkpoints(ckpt_dir, keep=3)
        val_fp.close()

    log.info(
        "Done. Best val F1 = %.4f en iter %d. Total: %.1fs.",
        best_f1, last_improve_iter, time.time() - train_start,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--subset-csv", required=True,
                   help="CSV con la lista de piezas del subset (solo sanity check).")
    p.add_argument("--hdf5-dir", required=True,
                   help="Directorio raíz con HDF5s de MAESTRO.")
    p.add_argument("--checkpoint", required=True,
                   help="Checkpoint preentrenado de Kong (.pth).")
    p.add_argument("--augmentation-mode", required=True,
                   choices=["none", "custom"],
                   help="none = sin augmentation (Modelo 1b); "
                        "custom = TrainingAugmentation (Modelo 4).")
    p.add_argument("--output-dir", required=True,
                   help="Directorio de salida (checkpoints, logs, val_history).")
    p.add_argument("--lr", type=float, default=5e-5,
                   help="Learning rate constante (default: 5e-5).")
    p.add_argument("--iterations", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--checkpoint-every", type=int, default=5000)
    p.add_argument("--val-pieces", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-stop-patience", type=int, default=5000,
                   help="Iter sin mejora en val F1 para cortar (default: 5000).")
    p.add_argument("--num-workers", type=int, default=8,
                   help="DataLoader workers (default: 8, baja a 0 en local).")
    return p


def main() -> None:
    args = build_parser().parse_args()
    main_finetune(args)


if __name__ == "__main__":
    main()
