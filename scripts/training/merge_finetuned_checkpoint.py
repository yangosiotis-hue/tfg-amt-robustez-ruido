"""
merge_finetuned_checkpoint.py
=============================
Fusiona el modelo de NOTAS afinado (best.pth producido por finetune.py) con el
modelo de PEDAL original de Kong, generando un checkpoint en el FORMATO de Kong
  {'model': {'note_model': <afinado>, 'pedal_model': <Kong original>}}
que KongBaselineModel puede cargar tal cual para evaluar.

Por qué: solo afinamos el note_model (Regress_onset_offset_frame_velocity_CRNN);
el pedal lo dejamos como el de Kong. El evaluador usa el modelo combinado
Note_pedal, así que necesita ambas piezas. El note F1 (tu métrica) solo depende
del note_model, así que reusar el pedal de Kong no afecta a la comparación.

Uso:
    python scripts/training/merge_finetuned_checkpoint.py \
        --finetuned <salida_finetuning>/best.pth \
        --kong modelo_base/checkpoints/CRNN_note_F1=0.9677_pedal_F1=0.9186.pth \
        --output <salida>/merged_kong.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser(description="Fusiona note_model afinado + pedal_model de Kong.")
    ap.add_argument("--finetuned", required=True,
                    help="best.pth de finetune.py ({'model': <note_state_dict>}).")
    ap.add_argument("--kong", required=True,
                    help="Checkpoint original de Kong ({'model': {'note_model','pedal_model'}}).")
    ap.add_argument("--output", required=True,
                    help="Checkpoint fusionado de salida (formato Kong).")
    args = ap.parse_args()

    ft = torch.load(args.finetuned, map_location="cpu", weights_only=False)
    kong = torch.load(args.kong, map_location="cpu", weights_only=False)

    # --- note_model afinado ---
    if not (isinstance(ft, dict) and "model" in ft):
        raise SystemExit("El checkpoint afinado no tiene clave 'model'.")
    ft_note = ft["model"]
    if isinstance(ft_note, dict) and "note_model" in ft_note:
        ft_note = ft_note["note_model"]   # por si viniera anidado

    # --- pedal_model y note_model de Kong ---
    if not (isinstance(kong, dict) and "model" in kong
            and "pedal_model" in kong["model"] and "note_model" in kong["model"]):
        raise SystemExit("El checkpoint de Kong no tiene {'model': {'note_model','pedal_model'}}.")
    kong_note = kong["model"]["note_model"]
    kong_pedal = kong["model"]["pedal_model"]

    # --- sanity: las claves del note afinado deben coincidir con las de Kong ---
    if set(ft_note.keys()) != set(kong_note.keys()):
        miss = list(set(kong_note) - set(ft_note))[:3]
        extra = list(set(ft_note) - set(kong_note))[:3]
        raise SystemExit(f"Claves del note_model no coinciden. faltan={miss} extra={extra}")

    merged = {"model": {"note_model": ft_note, "pedal_model": kong_pedal}}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, str(out))

    # --- cuánto cambió el note vs Kong (cordura: >0 = se afinó de verdad) ---
    diff = 0.0
    for k in ft_note:
        if ft_note[k].shape == kong_note[k].shape and ft_note[k].dtype.is_floating_point:
            diff += float((ft_note[k].float() - kong_note[k].float()).abs().sum())

    print(f"OK -> {out}")
    print(f"  note_model:  afinado ({len(ft_note)} tensores)")
    print(f"  pedal_model: Kong original ({len(kong_pedal)} tensores)")
    print(f"  cambio total |afinado - Kong| en note_model: {diff:.1f}  (0 = idéntico a Kong)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
