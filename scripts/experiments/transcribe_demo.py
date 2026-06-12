"""
transcribe_demo.py
==================
Demo cualitativa: transcribe una grabación propia (ruidosa) con el baseline de
Kong y, opcionalmente, con el modelo afinado con augmentation, y escribe un
MIDI por modelo para poder escucharlos y compararlos.

Uso:
    python scripts/experiments/transcribe_demo.py grabacion.wav [checkpoint_afinado.pth]

Salidas (junto al audio de entrada):
    <nombre>_baseline.mid
    <nombre>_augmentation.mid   (solo si se pasa el checkpoint afinado)

Notas:
  - Funciona en CPU (portátil o nodo de login del clúster); un audio de unos
    minutos tarda del orden de minutos.
  - El audio puede ser WAV/MP3/etc.; se resamplea a 16 kHz mono automáticamente.
  - El checkpoint afinado (augmentation) se indica como segundo argumento; su
    ruta se configura en scripts/config.py o mediante la variable TFG_M2.
  - Para escuchar y VER la partitura: abrir los .mid en MuseScore (gratuito).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.models.baseline_kong import KongBaselineModel


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    wav = Path(sys.argv[1])
    if not wav.is_file():
        print(f"No existe el audio: {wav}")
        return 1
    ckpt = sys.argv[2] if len(sys.argv) > 2 else None
    stem = str(wav.with_suffix(""))

    print("[1/2] Transcribiendo con el BASELINE de Kong…")
    KongBaselineModel(device="cpu").predict_to_midi(str(wav), f"{stem}_baseline.mid")
    print(f"      -> {stem}_baseline.mid")

    if ckpt:
        print("[2/2] Transcribiendo con el modelo AFINADO (augmentation)…")
        KongBaselineModel(checkpoint_path=ckpt, device="cpu").predict_to_midi(
            str(wav), f"{stem}_augmentation.mid"
        )
        print(f"      -> {stem}_augmentation.mid")
    else:
        print("[2/2] (omitido: no se ha indicado checkpoint afinado)")

    print("\nHecho. Abre los .mid en MuseScore para escucharlos y ver la partitura.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
