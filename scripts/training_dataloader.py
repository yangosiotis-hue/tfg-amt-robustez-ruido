"""
training_dataloader.py
======================
Dataset y DataLoader de PyTorch para training con augmentation on-the-fly.

Cada __getitem__:
    1. Carga un fragmento aleatorio de 20s de una pieza del subset
    2. Aplica el pipeline TrainingAugmentation
    3. Convierte el MIDI correspondiente al fragmento a piano-roll targets
       estilo Onsets & Frames (onset, frame, offset, velocity).
    4. Devuelve {audio, targets}

NOTA: la función _midi_to_targets implementa la lógica básica pero los
detalles exactos (ensanchar el onset, etc.) se ajustarán al integrar con
el repo de Bytedance (Kong et al.) más adelante.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import pretty_midi
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.augmentation_pipeline import TrainingAugmentation

# Constantes Onsets & Frames
MIN_MIDI = 21    # A0
MAX_MIDI = 108   # C8
N_KEYS = MAX_MIDI - MIN_MIDI + 1  # 88
HOP_LENGTH = 512  # ~32 ms @ 16 kHz


def seed_worker(worker_id: int) -> None:
    """worker_init_fn para el DataLoader.

    Da a cada worker una semilla distinta pero REPRODUCIBLE, derivada de la
    semilla base del run vía torch.initial_seed(). Sin esto, con num_workers>0
    todos los workers heredan el mismo estado de RNG al hacer fork y producen
    augmentations idénticas (el pipeline y audiomentations 0.35 usan los RNG
    globales `numpy.random` y `random`). Es la receta oficial de PyTorch
    (docs: "Reproducibility" / "DataLoader").
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class MAESTROTrainingDataset(Dataset):
    """
    Dataset de PyTorch para training con augmentation on-the-fly.

    Args:
        maestro_csv_path: ruta al CSV con metadata (formato MAESTRO)
        maestro_dir: directorio con los WAV/MIDI ya en formato canónico
        augmentation: instancia de TrainingAugmentation
        fragment_duration_s: longitud de los fragmentos extraídos
        sample_rate: 16000 por defecto
        split: 'train' | 'validation' | 'test'
    """

    def __init__(
        self,
        maestro_csv_path: str,
        maestro_dir: str,
        augmentation: Optional[TrainingAugmentation],
        fragment_duration_s: float = 20.0,
        sample_rate: int = 16000,
        split: str = "train",
    ):
        self.metadata = pd.read_csv(maestro_csv_path)
        if "split" in self.metadata.columns:
            self.metadata = self.metadata[
                self.metadata["split"] == split
            ].reset_index(drop=True)
        else:
            # CSVs locales pueden no tener split — usar todo
            self.metadata = self.metadata.reset_index(drop=True)

        if len(self.metadata) == 0:
            raise ValueError(f"No hay piezas para split='{split}' en {maestro_csv_path}")

        self.maestro_dir = Path(maestro_dir)
        self.augmentation = augmentation
        self.fragment_duration_s = fragment_duration_s
        self.sample_rate = sample_rate
        self.fragment_samples = int(fragment_duration_s * sample_rate)
        self.n_frames = self.fragment_samples // HOP_LENGTH

    def __len__(self) -> int:
        return len(self.metadata)

    def _midi_to_targets(
        self, midi_path: Path, start_time_s: float, duration_s: float
    ) -> Dict[str, torch.Tensor]:
        """
        Convierte MIDI a representación target estilo Onsets & Frames.

        Returns:
            onset, frame, offset: (n_frames, 88) binarios
            velocity: (n_frames, 88) en [0, 1]
        """
        n_frames = self.n_frames
        onset = np.zeros((n_frames, N_KEYS), dtype=np.float32)
        frame = np.zeros((n_frames, N_KEYS), dtype=np.float32)
        offset = np.zeros((n_frames, N_KEYS), dtype=np.float32)
        velocity = np.zeros((n_frames, N_KEYS), dtype=np.float32)

        midi = pretty_midi.PrettyMIDI(str(midi_path))
        end_time_s = start_time_s + duration_s

        for inst in midi.instruments:
            for note in inst.notes:
                if note.end < start_time_s or note.start >= end_time_s:
                    continue
                pitch_idx = note.pitch - MIN_MIDI
                if not (0 <= pitch_idx < N_KEYS):
                    continue

                note_start_rel = max(0.0, note.start - start_time_s)
                note_end_rel = min(duration_s, note.end - start_time_s)

                onset_frame = int(note_start_rel * self.sample_rate / HOP_LENGTH)
                offset_frame = int(note_end_rel * self.sample_rate / HOP_LENGTH)
                onset_frame = max(0, min(onset_frame, n_frames - 1))
                offset_frame = max(0, min(offset_frame, n_frames - 1))

                onset[onset_frame, pitch_idx] = 1.0
                offset[offset_frame, pitch_idx] = 1.0
                # frame activo entre onset y offset
                if offset_frame > onset_frame:
                    frame[onset_frame:offset_frame, pitch_idx] = 1.0
                else:
                    frame[onset_frame, pitch_idx] = 1.0
                velocity[onset_frame, pitch_idx] = note.velocity / 127.0

        return {
            "onset": torch.from_numpy(onset),
            "frame": torch.from_numpy(frame),
            "offset": torch.from_numpy(offset),
            "velocity": torch.from_numpy(velocity),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.metadata.iloc[idx]
        audio_path = self.maestro_dir / row["audio_filename"]
        midi_path = self.maestro_dir / row["midi_filename"]

        # 1. Cargar audio completo (en este subset no es muy grande)
        audio, sr = sf.read(str(audio_path), dtype="float32")
        assert sr == self.sample_rate, f"sr mismatch: {sr} vs {self.sample_rate}"
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # 2. Fragmento aleatorio (o pad si la pieza es más corta)
        if len(audio) > self.fragment_samples:
            start = np.random.randint(0, len(audio) - self.fragment_samples)
            fragment = audio[start : start + self.fragment_samples]
        else:
            fragment = np.zeros(self.fragment_samples, dtype=audio.dtype)
            fragment[: len(audio)] = audio
            start = 0
        start_time_s = start / self.sample_rate

        # 3. Augmentation
        if self.augmentation is not None:
            fragment = self.augmentation(fragment)

        # 4. Targets desde MIDI alineados al fragmento
        targets = self._midi_to_targets(
            midi_path, start_time_s, self.fragment_duration_s
        )

        return {
            "audio": torch.from_numpy(np.ascontiguousarray(fragment, dtype=np.float32)),
            "start_time_s": torch.tensor(start_time_s, dtype=torch.float32),
            **targets,
        }


def create_training_dataloader(
    maestro_csv_path: str,
    maestro_dir: str,
    augmentation: Optional[TrainingAugmentation],
    batch_size: int = 8,
    num_workers: int = 0,
    shuffle: bool = True,
    split: str = "train",
    base_seed: int = 42,
) -> DataLoader:
    dataset = MAESTROTrainingDataset(
        maestro_csv_path=maestro_csv_path,
        maestro_dir=maestro_dir,
        augmentation=augmentation,
        split=split,
    )
    # Generator dedicado para que el orden de shuffle sea reproducible run a run
    # sin depender del RNG global. Junto con worker_init_fn=seed_worker, cada
    # worker recibe una semilla distinta y determinista => augmentations
    # diversas Y reproducibles. (Receta de reproducibilidad de PyTorch.)
    g = torch.Generator()
    g.manual_seed(base_seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=g,
    )


# ---------------------------------------------------------------- smoke test

if __name__ == "__main__":
    aug = TrainingAugmentation(
        noise_dir="Ruidos_canonical",
        rir_dir="RIRs_training",
        sample_rate=16000,
        seed=0,
    )
    dl = create_training_dataloader(
        maestro_csv_path="MAESTRO_subset_16k/subset_metadata_16k.csv",
        maestro_dir="MAESTRO_subset_16k",
        augmentation=aug,
        batch_size=2,
        num_workers=0,
        shuffle=True,
    )
    print(f"Tamaño del dataset: {len(dl.dataset)}")
    batch = next(iter(dl))
    print("Claves del batch:", list(batch.keys()))
    print(f"audio shape:    {tuple(batch['audio'].shape)}  dtype={batch['audio'].dtype}")
    print(f"onset shape:    {tuple(batch['onset'].shape)}  sum={batch['onset'].sum().item():.0f}")
    print(f"frame shape:    {tuple(batch['frame'].shape)}  sum={batch['frame'].sum().item():.0f}")
    print(f"offset shape:   {tuple(batch['offset'].shape)} sum={batch['offset'].sum().item():.0f}")
    print(f"velocity shape: {tuple(batch['velocity'].shape)} max={batch['velocity'].max().item():.3f}")
    print(f"start_time_s:   {batch['start_time_s'].tolist()}")
    print("OK")
