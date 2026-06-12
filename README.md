# Robustez al ruido en la transcripción automática de piano

Código del Trabajo Fin de Grado **«Robustez frente a condiciones acústicas reales en la transcripción automática de piano: adaptación del modelo frente a limpieza de la señal»** (Grado en Ingeniería de Sonido e Imagen, Universidad Carlos III de Madrid).

El trabajo caracteriza y mejora la robustez del transcriptor de piano de alta resolución de Kong *et al.* (2021) frente al ruido de fondo, la reverberación de sala y la captura con dispositivos móviles, comparando dos familias de estrategias: **adaptar el modelo** mediante aumentación de datos (*fine-tuning*) frente a **limpiar la señal** antes de transcribir (separación de fuentes y dereverberación).

---

## Modelos comparados

| Modelo | Descripción | Estrategia |
|--------|-------------|------------|
| 1 — baseline | Checkpoint público de Kong *et al.*, sin modificar | ninguna (referencia) |
| 1b — control | *Fine-tuning* sin aumentación | ninguna (aísla el efecto de la aumentación) |
| 2 — augmentation | *Fine-tuning* con aumentación de datos | adaptar el modelo |
| 3 — Demucs | Separación de fuentes + Kong | limpiar la señal |
| 4 — WPE | Dereverberación + Kong | limpiar la señal |

---

## Estructura del repositorio

```
scripts/
├── generate_test_set.py            Banco sintético degradado (determinista)
├── generate_rirs_training.py/_test.py   Generación de RIR sintéticas
├── generate_noise_only.py          Banco de ablación (ruido / reverb por separado)
├── preprocess_noises.py            Conversión de los ruidos a formato canónico
├── audio_utils.py                  Utilidades: formato canónico, RT60, detección de eventos
├── augmentation_pipeline.py        Cadena de aumentación de datos
├── training_dataloader.py          Carga con aumentación al vuelo
├── models/
│   └── baseline_kong.py            Envoltura del transcriptor de Kong
├── preprocessing/
│   ├── align_rirs.py               Alineado de las RIR al pico de camino directo
│   ├── demucs_denoise.py           Preprocesado con Demucs (Modelo 3)
│   └── wpe_dereverb.py             Preprocesado con WPE (Modelo 4)
├── evaluation/
│   ├── metrics.py                  Métricas (note F1, offset, solape con transitorios)
│   ├── format_converters.py        Conversión MIDI ↔ notas ↔ piano-roll
│   └── test_set_evaluator.py       Orquestación de la evaluación
├── training/
│   ├── finetune.py                 Bucle de fine-tuning (control y augmentation)
│   ├── select_maestro_train_subset.py  Selección del subconjunto de MAESTRO
│   ├── pack_maestro_cluster.py     Empaquetado en HDF5
│   └── merge_finetuned_checkpoint.py   Reinserción del modelo afinado en Kong
└── experiments/
    ├── evaluate_*.py               Evaluaciones de cada modelo
    ├── verify_*.py                 Scripts de verificación metodológica
    └── transcribe_demo.py          Demo: transcribe un audio a MIDI

modelo_base/piano_transcription/    Repositorio público de Kong et al. (sin modificar)
```

> Los datos de audio (corpus, ruidos, RIR) y los checkpoints **no se incluyen** en el repositorio por su tamaño; su procedencia se documenta en el Anexo B de la memoria. Véase la sección *Datos* más abajo.

---

## Instalación

Requiere Python 3.8+. Se recomienda un entorno virtual:

```bash
python -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate
pip install -r requirements.txt
```

El transcriptor base (`modelo_base/piano_transcription/`) es el repositorio público de Kong *et al.*, incluido sin modificaciones.

---

## Datos

Los recursos no se distribuyen con el código. Para reproducir el trabajo:

- **MAESTRO v2.0.0** (entrenamiento): https://magenta.tensorflow.org/datasets/maestro
- **IDMT-PIANO-MM** (evaluación real): https://www.idmt.fraunhofer.de/en/publications/datasets/piano-mm.html
- **Checkpoint de Kong** (`CRNN_note_F1=0.9677_pedal_F1=0.9186.pth`): Zenodo 4034264
- **RIR reales**: EchoThief Impulse Response Library (https://www.echothief.com/)
- **Ruidos**: Freesound (https://freesound.org), clips bajo licencia CC0

---

## Uso

El flujo experimental completo, en orden:

```bash
# 1) Preparar los recursos de degradación
python scripts/preprocess_noises.py
python scripts/generate_rirs_training.py
python scripts/generate_rirs_test.py
python scripts/preprocessing/align_rirs.py

# 2) Generar el banco de evaluación sintético (400 condiciones)
python scripts/generate_test_set.py

# 3) Fine-tuning (control = sin aumentación; modelo propuesto = con aumentación)
python scripts/training/finetune.py --subset-csv <subset.csv> --hdf5-dir <hdf5> \
    --checkpoint <kong.pth> --augmentation-mode none   --output-dir <salida_1b>
python scripts/training/finetune.py --subset-csv <subset.csv> --hdf5-dir <hdf5> \
    --checkpoint <kong.pth> --augmentation-mode custom --output-dir <salida_2>

# 4) Reinsertar el modelo de notas afinado en la estructura de Kong
python scripts/training/merge_finetuned_checkpoint.py \
    --finetuned <salida_2>/best.pth --kong <kong.pth> --output <merged.pth>

# 5) Evaluar un modelo sobre el banco degradado
python scripts/experiments/evaluate_baseline_degraded.py \
    --checkpoint <merged.pth> --output-csv resultados.csv --model-label modelo_2

# Demo cualitativa: transcribe un audio propio a MIDI
python scripts/experiments/transcribe_demo.py grabacion.wav <merged.pth>
```

Cada script admite `--help` para ver sus parámetros. **Nota:** algunos scripts contienen rutas que conviene ajustar al entorno propio.

---

## Licencia y atribución

Este trabajo se apoya en software de código abierto (Kong *et al.*, Apache 2.0; Demucs, audiomentations, pyroomacoustics, nara_wpe, MIT) y en datos con licencias Creative Commons (MAESTRO, CC BY-NC-SA 4.0; IDMT-PIANO-MM, CC BY-NC-ND 4.0). El carácter no comercial de los datos de piano restringe el uso de los modelos resultantes a fines de investigación.

## Autor

Ioannis Siotis — Trabajo Fin de Grado, Universidad Carlos III de Madrid, 2026.
