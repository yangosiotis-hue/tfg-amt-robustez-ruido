# Modelos de transcripción (TFG)

Wrappers de los modelos de transcripción de piano utilizados en el TFG
"Transcripción automática de piano en entornos ruidosos". Todos los modelos
parten del **mismo checkpoint base** (Kong et al. 2021); aquí se documenta cómo
cargarlo y cómo se conecta con el resto del pipeline.

## Estructura

```
scripts/models/
├── __init__.py
├── baseline_kong.py        # Wrapper KongBaselineModel (modelo 1: baseline)
├── verify_baseline.py      # Smoke test: inferencia sobre 1 pieza, mide tiempo
└── README.md               # este archivo
```

El código del repo de Bytedance vive en `modelo_base/piano_transcription/`
**sin modificaciones**, para mantenerlo reproducible. Toda adaptación se hace
en este directorio.

## Modelo 1 — Baseline (Kong et al. 2021)

Implementación: **Regress_onset_offset_frame_velocity_CRNN + Regress_pedal_CRNN**
combinados (`Note_pedal` en el repo). ~43 M parámetros.

- Paper: Kong, Li, Song, Wan, Wang. *High-resolution Piano Transcription with
  Pedals by Regressing Onsets and Offsets Times.* arXiv:2010.01815 (2020).
- Código: https://github.com/bytedance/piano_transcription
- Checkpoint: https://zenodo.org/record/4034264 (~172 MB, F1 reportado en
  MAESTRO test = 0.9677 para notas, 0.9186 para pedales).

### Cargar el checkpoint

```python
from scripts.models import KongBaselineModel

# Auto-detect device (cuda si está disponible) y usa el checkpoint por defecto
# en modelo_base/checkpoints/.
model = KongBaselineModel()

# O explícito:
model = KongBaselineModel(
    checkpoint_path="modelo_base/checkpoints/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth",
    device="cpu",
)
```

### Inferencia

```python
# 1) Devolver notes_dict (formato mir_eval, compatible con scripts/evaluation/):
notes = model.predict("piece.wav")
# notes = {'intervals': (N,2), 'pitches_hz': (N,), 'pitches_midi': (N,), 'velocities': (N,)}

# 2) Guardar también un MIDI predicho:
notes = model.predict_to_midi("piece.wav", "out.mid")

# 3) Inferencia desde array numpy (útil con preprocesado en memoria, p.ej. Demucs):
import librosa
audio, sr = librosa.load("piece.wav", sr=None, mono=True)
notes = model.predict_from_audio(audio, sample_rate=sr)
```

### Formato de salida

`notes_dict` con cuatro arrays alineados (formato `mir_eval`):

| Clave           | Shape  | dtype   | Descripción                          |
|-----------------|--------|---------|--------------------------------------|
| `intervals`     | (N, 2) | float64 | `[onset_s, offset_s]` en segundos    |
| `pitches_hz`    | (N,)   | float64 | Frecuencia en Hz                     |
| `pitches_midi`  | (N,)   | int32   | Nota MIDI (21–108 para piano)        |
| `velocities`    | (N,)   | int32   | Velocity MIDI (0–127)                |

Convención compartida con `scripts/evaluation/format_converters.py`: pitches
en el rango piano (A0=21 a C8=108), velocities en escala MIDI.

### Sample rate

El modelo está entrenado a **16 kHz mono** (config del repo). El wrapper
resamplea automáticamente cualquier audio a esta SR usando `librosa.load`. No
es necesario normalizar la amplitud — el repo aplica `BatchNorm` interno sobre
los mel-bins antes del backbone.

### Pedales

El modelo `Note_pedal` predice también pedales (sostenuto). El MIDI escrito
por `predict_to_midi()` incluye los eventos `control_change channel=0 control=64`
(pedal sustain), pero `notes_dict` solo contiene notas. Esto es coherente con
el setup de evaluación del TFG: las métricas estándar (Note F1, Frame F1, etc.)
miden solo notas; los pedales se evalúan por separado si hace falta.

## Diferencias con "Onsets & Frames original" (Hawthorne et al. 2018)

Para citar correctamente en la memoria:

| Aspecto              | Hawthorne 2018 (O&F)           | Kong 2021 (este baseline)         |
|----------------------|--------------------------------|-----------------------------------|
| Onset/offset target  | Binary classification          | **Regression** (cont. 0–1)        |
| Frame post-proc      | Threshold + onset gating       | Threshold + regression refinement |
| Resolución temporal  | ~32 ms (frame-level)           | Sub-frame (regresión a la fracción dentro del frame) |
| Pedales              | No modelados                   | Modelo separado entrenado igual   |
| Velocity             | Predicha en el head de onset   | Head dedicado, condiciona onsets  |
| Backbone             | 3 CNN + BiLSTM (~26 M)         | 4 CNN + 2-layer BiGRU × 4 ramas (~43 M)|
| Resultado en MAESTRO | Note F1 ≈ 0.95 (test)          | Note F1 = 0.9677 (test)           |

En la memoria conviene aclarar que **lo que usamos no es Onsets & Frames
original**, sino su sucesor de Bytedance — misma familia conceptual (multi-head
con condicionamiento entre ramas) pero con regresión temporal de alta
resolución y modelado de pedales.

## Performance esperada

Sobre el subset MAESTRO usado en el TFG (8 piezas, ~82 min de audio),
el Note F1 promedio (limpio, sin ruido) está alrededor de **0.95**. Los
resultados detallados pieza por pieza se guardan en
[`outputs/baseline_results_clean.csv`](../../outputs/baseline_results_clean.csv)
tras ejecutar:

```
venv\Scripts\python.exe scripts\experiments\evaluate_baseline_clean.py
```

Si el F1 promedio cae por debajo de 0.85, hay un bug — probablemente en la
conversión del formato de salida del repo a `notes_dict`, o en una versión
incompatible de `torchlibrosa`.

## Dependencias

Entorno: el mismo `venv/` que usa el resto del proyecto (Python 3.8.10).
Paquetes añadidos para este wrapper:

| Paquete       | Versión instalada | Pinned en repo Bytedance | Compatible |
|---------------|-------------------|--------------------------|------------|
| torch         | 2.4.1 (CPU)       | 1.4.0                    | sí         |
| torchlibrosa  | 0.1.0             | 0.0.4                    | sí (probado) |
| h5py          | 3.11.0            | 2.10.0                   | sí (solo se importa en utilities) |
| librosa       | 0.10.2.post1      | 0.6.0                    | sí         |
| mido          | 1.3.3             | 1.2.9                    | sí         |
| numba         | 0.58.1            | 0.48                     | sí         |
| audioread     | 3.0.1             | (no pinned)              | sí         |
| pretty_midi   | 0.2.11            | (no usado por el repo)   | usado por nosotros |

**No se aplicó ningún parche al código del repo de Bytedance.** El wrapper
añade `modelo_base/piano_transcription/{pytorch,utils}` al `sys.path` y
re-usa `inference.PianoTranscription` tal cual.

## Próximos pasos

- **Modelo 1b (control)**: fine-tuning del checkpoint sin augmentation, mismo
  número de iteraciones que los modelos experimentales. Para esto se modificará
  `modelo_base/piano_transcription/pytorch/main.py` (o se hará una copia
  parcheada bajo `scripts/training/`).
- **Modelo 2 (Demucs como preprocesado)**: aplicar Demucs y pasar el audio
  resultante por `KongBaselineModel.predict_from_audio()`.
- **Modelo 3 (fine-tuning con audio Demucs)**.
- **Modelo 4 (fine-tuning con augmentation orientada a ruido)** — el pipeline
  de augmentation ya existe en `scripts/augmentation_pipeline.py`.
