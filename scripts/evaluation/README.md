# Sistema de evaluación de transcripción de piano (TFG)

Sistema completo para evaluar modelos de transcripción automática de piano (AMT)
con métricas estándar de la literatura: Note F1 (note-on), Note F1 with offset,
Note F1 with velocity y Frame F1.

Diseñado para evaluar 4 modelos (baseline, preprocesado, retraining con Demucs,
augmentation orientada a ruido) sobre un test set degradado con múltiples
condiciones de ruido + reverberación.

## Estructura

```
scripts/evaluation/
├── __init__.py
├── format_converters.py      # MIDI <-> notes_dict <-> piano roll
├── metrics.py                # las 4 métricas estándar (mir_eval)
├── test_set_evaluator.py     # clase TestSetEvaluator: corre el test set, genera reportes
├── test_evaluation_system.py # tests de validación (8 tests con sub-checks)
├── demo_evaluation.py        # ejemplo ejecutable con predicciones simuladas
└── README.md                 # este archivo
```

## Métricas implementadas

Las tolerancias siguen MIREX 2007+ (estándar en piano AMT). Referencias:
Hawthorne et al. 2018 (Onsets & Frames), Kong et al. 2021 (HPPT),
Kim & Lerch 2024, Edwards et al. 2024.

| Métrica                | Onset tol | Pitch tol | Offset                                 | Velocity         |
|------------------------|-----------|-----------|----------------------------------------|------------------|
| Note F1 (note-on)      | 50 ms     | 50 cents  | ignorado                               | ignorada         |
| Note F1 with offset    | 50 ms     | 50 cents  | max(20% duración, 50 ms)               | ignorada         |
| Note F1 with velocity  | 50 ms     | 50 cents  | ignorado                               | 10% normalizado  |
| Frame F1               | -         | exacto    | resolución de frame (~32 ms en Kong)   | -                |

Implementadas en [scripts/evaluation/metrics.py](scripts/evaluation/metrics.py) usando
`mir_eval.transcription.precision_recall_f1_overlap` y
`mir_eval.transcription_velocity.precision_recall_f1_overlap`.

## El formato `notes_dict`

Es el formato común que consume `mir_eval` y producen todas las funciones del
sistema. Diccionario con 4 claves:

```python
{
    "intervals":    np.ndarray (N, 2),   # [onset_s, offset_s] en segundos
    "pitches_hz":   np.ndarray (N,),     # frecuencias en Hz (librosa.midi_to_hz)
    "pitches_midi": np.ndarray (N,),     # nº MIDI [21, 108] para piano
    "velocities":   np.ndarray (N,),     # velocity en escala MIDI [0, 127]
}
```

## Uso básico

### 1) Cargar ground-truth desde MIDI

```python
from scripts.evaluation.format_converters import midi_to_notes

ref = midi_to_notes("MAESTRO_subset_16k/2013/.../file.midi")
# Para evaluar un fragmento concreto:
ref = midi_to_notes(midi_path, start_time_s=10.0, duration_s=20.0)
```

### 2) Convertir la salida de un modelo (piano rolls) a notas

```python
from scripts.evaluation.format_converters import piano_roll_to_notes

# onset_roll, frame_roll, velocity_roll: np.ndarray (n_frames, 88)
est = piano_roll_to_notes(
    onset_roll=onset_pred,
    frame_roll=frame_pred,
    velocity_roll=velocity_pred,
    hop_length=512,
    sample_rate=16000,
    onset_threshold=0.5,
    frame_threshold=0.5,
)
```

### 3) Calcular las métricas

```python
from scripts.evaluation.metrics import evaluate_all_metrics

res = evaluate_all_metrics(ref, est)
print(res["summary"])  # {'note_f1': ..., 'note_offset_f1': ..., 'note_velocity_f1': ..., 'frame_f1': nan}
print(res["note"])     # detalles: precision, recall, F1, matched_notes, ref_total, est_total
```

### 4) Evaluar un test set completo

```python
from scripts.evaluation.test_set_evaluator import TestSetEvaluator

evaluator = TestSetEvaluator(
    test_set_dir="test_set_degraded/",
    test_metadata_csv="test_set_degraded/metadata.csv",
)

def my_model_predict(audio_path: str) -> dict:
    # 1) cargar audio
    # 2) pasar por el modelo
    # 3) postproceso a notes_dict
    return est_notes

results_df = evaluator.evaluate_model(my_model_predict, model_name="kong_baseline")
generated = evaluator.generate_report(results_df, output_dir="reports/kong_baseline/")
```

### 5) Comparar varios modelos

```python
results = {
    "baseline":        evaluator.evaluate_model(predict_baseline, "baseline"),
    "preproc_demucs":  evaluator.evaluate_model(predict_demucs, "preproc_demucs"),
    "retrain_demucs":  evaluator.evaluate_model(predict_retrain, "retrain_demucs"),
    "noise_augment":   evaluator.evaluate_model(predict_aug, "noise_augment"),
}
evaluator.generate_comparison_report(results, output_dir="reports/comparison/")
```

## Schema esperado del CSV de metadata del test set

Columnas REQUERIDAS:

- `piece_id` — identificador de la pieza
- `condition_id` — identificador de la condición (ej. `salon_10db_speech`)
- `audio_path` — ruta al wav degradado (relativa al `test_set_dir` o absoluta)
- `midi_path` — ruta al MIDI ground-truth (idem)

Columnas OPCIONALES (se usan automáticamente en las tablas/figuras si están):

- `condition_label` — etiqueta legible
- `snr_db` — SNR (float)
- `escenario` — `clean` / `salon` / `sala_grande` / ...
- `with_mobile` — bool / 0|1
- `noise_category` — `speech` / `music` / `ambient` / ...

## Tests de validación

```
python scripts/evaluation/test_evaluation_system.py
```

Verifica 8 casos con respuesta conocida (identidad → F1=1.0; vacío → F1=0;
omisiones; inserciones; jitter de onsets; velocity; offset; roundtrip).
Si alguno falla, hay un bug en el sistema.

## Demo ejecutable

```
python scripts/evaluation/demo_evaluation.py
```

Genera un test set sintético con las 8 piezas del subset MAESTRO × 4 condiciones,
simula 2 modelos de calidad variable, evalúa, y produce los reportes completos
en `reports/demo/`.

## Integración con un modelo real

La única función que necesitas escribir es:

```python
def model_predict(audio_path: str) -> dict:
    """
    Devuelve notes_dict (formato mir_eval) con la transcripción del audio.
    El sistema se encarga de cargar el MIDI ground-truth y calcular métricas.
    """
    ...
```

Para Kong et al. (regress_onset_offset_frame_velocity_CRNN):

```python
import torch, librosa
from scripts.evaluation.format_converters import piano_roll_to_notes

def kong_predict(audio_path: str) -> dict:
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    audio_t = torch.from_numpy(audio).unsqueeze(0)
    with torch.no_grad():
        out = model(audio_t)  # {'onset_output', 'frame_output', 'velocity_output', ...}
    return piano_roll_to_notes(
        onset_roll=out["onset_output"][0].cpu().numpy(),
        frame_roll=out["frame_output"][0].cpu().numpy(),
        velocity_roll=out["velocity_output"][0].cpu().numpy(),
    )
```

## Referencias

- **mir_eval transcription metrics**:
  Raffel et al. (2014), *mir_eval: A Transparent Implementation of Common MIR Metrics*.
- **Tolerancias estándar (50 ms onset, 20%/50 ms offset)**:
  Bay, Ehmann, Downie (2009) — MIREX Note Transcription evaluation.
- **Onsets & Frames + métricas de piano AMT**:
  Hawthorne et al. (2018), *Onsets and Frames: Dual-Objective Piano Transcription*.
- **Modelo de referencia con piano rolls**:
  Kong et al. (2021), *High-resolution Piano Transcription with Pedals by Regressing Onsets and Offsets Times*.
- **Estado del arte reciente**:
  Kim & Lerch (2024); Edwards et al. (2024).
