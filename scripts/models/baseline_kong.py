"""Wrapper sobre el modelo de Kong et al. (2021) para uso desde el resto del TFG.

Carga el checkpoint público (Zenodo 4034264) y expone una interfaz limpia que
devuelve notas en el formato `notes_dict` consumido por `scripts/evaluation/`.

Notas de diseño:
  - El repo original (`modelo_base/piano_transcription/`) se mantiene intacto;
    aquí solo lo importamos manipulando sys.path puntualmente. Si en el futuro
    se hace fine-tuning, se debería modificar `pytorch/main.py` u otro entry
    del propio repo, no este wrapper.
  - Sample rate fijado a 16 kHz mono (config del repo). Audios a otra SR se
    resamplean automáticamente al cargarlos.
  - Para audios largos, el repo procesa en segmentos solapados de 10 s
    (gestionado por `PianoTranscription.transcribe()`); el wrapper lo expone
    transparentemente.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import torch


# Raíz del proyecto y rutas del repo de Bytedance.
_THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _THIS_DIR.parent.parent
BYTEDANCE_REPO = PROJECT_ROOT / "modelo_base" / "piano_transcription"
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "modelo_base"
    / "checkpoints"
    / "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"
)

# Configuración intrínseca al modelo de Kong (utils/config.py del repo).
SAMPLE_RATE = 16000
FRAMES_PER_SECOND = 100
CLASSES_NUM = 88
DEFAULT_SEGMENT_SECONDS = 10.0


def _ensure_bytedance_on_path() -> None:
    """Añade el repo al sys.path para poder importar sus módulos.

    El repo usa imports absolutos como `from models import ...` y
    `from utilities import ...`, por lo que hay que añadir las dos subcarpetas
    al path. Es idempotente.
    """
    pytorch_dir = str(BYTEDANCE_REPO / "pytorch")
    utils_dir = str(BYTEDANCE_REPO / "utils")
    for p in (pytorch_dir, utils_dir):
        if p not in sys.path:
            sys.path.insert(0, p)


class KongBaselineModel:
    """Wrapper sobre `PianoTranscription` (repo Bytedance) con interfaz limpia.

    Uso típico:

        model = KongBaselineModel()              # auto-detecta checkpoint y device
        notes = model.predict("piece.wav")        # notes_dict mir_eval
        model.predict_to_midi("piece.wav", "out.mid")
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        segment_seconds: float = DEFAULT_SEGMENT_SECONDS,
        post_processor_type: str = "regression",
    ) -> None:
        """Args:
            checkpoint_path: ruta al .pth. Si es None, usa el checkpoint por
                defecto en `modelo_base/checkpoints/`.
            device: 'cuda', 'cpu', o None (auto-detect).
            segment_seconds: longitud del segmento de inferencia. El repo usa
                10 s con solapamiento del 50%.
            post_processor_type: 'regression' (alta resolución, recomendado por
                Kong et al.) o 'onsets_frames' (post-proceso estilo Hawthorne,
                solo para comparación).
        """
        if checkpoint_path is None:
            checkpoint_path = str(DEFAULT_CHECKPOINT)
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                f"Checkpoint no encontrado: {checkpoint_path}.\n"
                f"Descárgalo de https://zenodo.org/record/4034264 y guárdalo en "
                f"{DEFAULT_CHECKPOINT.parent}/"
            )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.segment_seconds = segment_seconds
        self.segment_samples = int(round(segment_seconds * SAMPLE_RATE))
        self.post_processor_type = post_processor_type

        # Importa el repo y construye el transcriptor.
        _ensure_bytedance_on_path()
        from inference import PianoTranscription  # del repo Bytedance

        self._transcriptor = PianoTranscription(
            model_type="Note_pedal",
            checkpoint_path=checkpoint_path,
            segment_samples=self.segment_samples,
            device=torch.device(device),
            post_processor_type=post_processor_type,
        )

    # ------------------------------------------------------------------ I/O

    def _load_audio(self, audio_path: str) -> np.ndarray:
        """Carga audio mono a 16 kHz. Resamplea si es necesario."""
        audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        return audio.astype(np.float32)

    # ------------------------------------------------------------------ API

    def predict(self, audio_path: str) -> dict:
        """Transcribe un audio y devuelve un notes_dict (formato mir_eval).

        Args:
            audio_path: ruta al .wav (mono, idealmente a 16 kHz; se resamplea
                automáticamente si es necesario).

        Returns:
            dict con claves:
              - 'intervals'    np.ndarray (N, 2) [onset_s, offset_s]
              - 'pitches_hz'   np.ndarray (N,)
              - 'pitches_midi' np.ndarray (N,) int32
              - 'velocities'   np.ndarray (N,) int32 [0, 127]
        """
        audio = self._load_audio(audio_path)
        transcribed = self._transcriptor.transcribe(audio, midi_path=None)
        return self._note_events_to_notes_dict(transcribed["est_note_events"])

    def predict_to_midi(self, audio_path: str, midi_output_path: str) -> dict:
        """Transcribe un audio y guarda el MIDI resultante (con pedales).

        El MIDI es el que produce el post-procesador del repo, idéntico al que
        Bytedance distribuye en sus demos. Devuelve también el notes_dict
        (solo notas, sin pedal) para uso inmediato.
        """
        audio = self._load_audio(audio_path)
        Path(midi_output_path).parent.mkdir(parents=True, exist_ok=True)
        transcribed = self._transcriptor.transcribe(audio, midi_path=midi_output_path)
        return self._note_events_to_notes_dict(transcribed["est_note_events"])

    def predict_from_audio(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
        """Variante que acepta un array numpy en lugar de una ruta.

        Útil para integración con pre-procesado (p.ej. Demucs) que produce el
        audio en memoria sin escribirlo a disco.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = librosa.to_mono(audio)
        if sample_rate != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        transcribed = self._transcriptor.transcribe(audio, midi_path=None)
        return self._note_events_to_notes_dict(transcribed["est_note_events"])

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _note_events_to_notes_dict(note_events) -> dict:
        """Convierte la lista de dicts del repo en el formato mir_eval.

        Cada item del repo es {'onset_time', 'offset_time', 'midi_note', 'velocity'}
        con velocity en escala MIDI [0, 127] (el repo ya multiplica por
        velocity_scale=128 en el post-procesador).
        """
        if not note_events:
            return {
                "intervals": np.zeros((0, 2), dtype=np.float64),
                "pitches_hz": np.zeros((0,), dtype=np.float64),
                "pitches_midi": np.zeros((0,), dtype=np.int32),
                "velocities": np.zeros((0,), dtype=np.int32),
            }

        intervals = np.array(
            [[float(n["onset_time"]), float(n["offset_time"])] for n in note_events],
            dtype=np.float64,
        )
        pitches_midi = np.array([int(n["midi_note"]) for n in note_events], dtype=np.int32)
        velocities = np.array([int(n["velocity"]) for n in note_events], dtype=np.int32)

        # Asegurar intervalos no degenerados (mir_eval falla si offset <= onset).
        degenerate = intervals[:, 1] <= intervals[:, 0]
        if degenerate.any():
            intervals[degenerate, 1] = intervals[degenerate, 0] + 1.0 / FRAMES_PER_SECOND

        order = np.argsort(intervals[:, 0])
        intervals = intervals[order]
        pitches_midi = pitches_midi[order]
        velocities = velocities[order]

        pitches_hz = librosa.midi_to_hz(pitches_midi).astype(np.float64)

        return {
            "intervals": intervals,
            "pitches_hz": pitches_hz,
            "pitches_midi": pitches_midi,
            "velocities": velocities,
        }
