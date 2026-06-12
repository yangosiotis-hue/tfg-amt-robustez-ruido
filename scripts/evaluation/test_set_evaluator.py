"""Evaluador de un modelo sobre el test set degradado.

Toma un CSV con metadatos del test set (cada fila = una combinación pieza × condición)
y una función `model_predict_fn(audio_path) -> notes_dict` que produce las notas
predichas. Calcula las métricas por fila, las acumula en un DataFrame y genera
reportes (tablas CSV/LaTeX + figuras matplotlib).

Schema esperado del CSV (todas las columnas excepto las marcadas como * son
opcionales pero se incluyen en el reporte si están presentes):

    piece_id*       identificador de la pieza (string)
    condition_id*   identificador de la condición (string)
    audio_path*     ruta al wav degradado (relativa al test_set_dir o absoluta)
    midi_path*      ruta al MIDI ground-truth (idem)
    condition_label etiqueta legible de la condición (string)
    snr_db          SNR en dB (float)
    escenario       'clean' / 'salon' / 'sala_grande' / etc.
    with_mobile     bool/0/1
    noise_category  'speech' / 'music' / 'ambient' / ...

El sistema NO necesita un modelo real: la función `model_predict_fn` puede
simular predicciones (útil para validación y demos).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .format_converters import midi_to_notes
from .metrics import evaluate_all_metrics, evaluate_note_f1_conditional_overlap


# Columnas REQUERIDAS en el CSV de metadata.
_REQUIRED_COLS = ["piece_id", "condition_id", "audio_path", "midi_path"]

# Columna opcional con info de transitorios (JSON con clip, start_s, end_s).
# Si está presente, se calculan métricas condicionales por solape.
_TRANSIT_COL = "transit_info"


def _parse_transit_intervals(transit_info_value) -> List[Tuple[float, float]]:
    """Parsea la columna transit_info (JSON) a lista de (start_s, end_s).

    Acepta NaN, cadena vacía o JSON malformado y devuelve lista vacía.
    """
    if transit_info_value is None or pd.isna(transit_info_value):
        return []
    s = str(transit_info_value).strip()
    if not s:
        return []
    try:
        items = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return []
    intervals = []
    for it in items:
        try:
            intervals.append((float(it["start_s"]), float(it["end_s"])))
        except (KeyError, TypeError, ValueError):
            continue
    return intervals


class TestSetEvaluator:
    """Evalúa un modelo de transcripción en el test set degradado."""

    def __init__(self, test_set_dir: str, test_metadata_csv: str) -> None:
        self.test_set_dir = Path(test_set_dir)
        self.metadata = pd.read_csv(test_metadata_csv)
        missing = [c for c in _REQUIRED_COLS if c not in self.metadata.columns]
        if missing:
            raise ValueError(
                f"CSV de metadata no tiene las columnas requeridas: {missing}"
            )

    # -- utilidades internas -------------------------------------------------

    def _resolve(self, p: str) -> str:
        path = Path(p)
        if path.is_absolute():
            return str(path)
        return str(self.test_set_dir / p)

    # -- evaluación ----------------------------------------------------------

    def evaluate_model(
        self,
        model_predict_fn: Callable[[str], dict],
        model_name: str,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """Aplica el modelo a cada fila del test set y devuelve resultados.

        Args:
            model_predict_fn: función que recibe audio_path y devuelve un
                notes_dict (formato mir_eval). Puede recibir también el
                ground-truth como hint si el modelo es "tramposo" (no recomendado).
            model_name: nombre del modelo (queda en columna 'model').
            verbose: imprime progreso fila a fila.

        Returns:
            DataFrame con una fila por (pieza × condición) y columnas:
                model, piece_id, condition_id, [columnas opcionales],
                note_f1, note_precision, note_recall,
                note_offset_f1, note_velocity_f1, frame_f1,
                ref_notes, est_notes, error (si hubo).
        """
        rows = []
        for i, row in self.metadata.iterrows():
            audio_path = self._resolve(row["audio_path"])
            midi_path = self._resolve(row["midi_path"])

            base = {"model": model_name}
            for col in self.metadata.columns:
                if col not in ("audio_path", "midi_path"):
                    base[col] = row[col]

            try:
                ref_notes = midi_to_notes(midi_path)
                est_notes = model_predict_fn(audio_path)
                metrics = evaluate_all_metrics(ref_notes, est_notes)
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"[{i+1}/{len(self.metadata)}] ERROR {row['piece_id']}/{row['condition_id']}: {e}")
                base.update({
                    "note_f1": np.nan, "note_precision": np.nan, "note_recall": np.nan,
                    "note_offset_f1": np.nan, "note_velocity_f1": np.nan, "frame_f1": np.nan,
                    "ref_notes": np.nan, "est_notes": np.nan,
                    "f1_overlap_transit": np.nan, "f1_no_overlap_transit": np.nan,
                    "n_ref_overlap_transit": np.nan, "delta_f1_transit": np.nan,
                    "error": str(e),
                })
                rows.append(base)
                continue

            base.update({
                "note_f1": metrics["note"]["f1"],
                "note_precision": metrics["note"]["precision"],
                "note_recall": metrics["note"]["recall"],
                "note_offset_f1": metrics["note_with_offset"]["f1"],
                "note_velocity_f1": metrics["note_with_velocity"]["f1"],
                "frame_f1": metrics["summary"]["frame_f1"],
                "ref_notes": metrics["note"]["ref_total"],
                "est_notes": metrics["note"]["est_total"],
                "error": "",
            })

            # F1 condicional por solape con transitorios (solo si la metadata
            # incluye la columna y la fila tiene transitorios documentados).
            if _TRANSIT_COL in self.metadata.columns:
                transit_intervals = _parse_transit_intervals(row[_TRANSIT_COL])
                cond = evaluate_note_f1_conditional_overlap(
                    ref_notes, est_notes, transit_intervals
                )
                base.update({
                    "f1_overlap_transit":    cond["f1_overlap"],
                    "f1_no_overlap_transit": cond["f1_no_overlap"],
                    "n_ref_overlap_transit": cond["n_ref_overlap"],
                    "delta_f1_transit":      cond["delta_f1"],
                })

            rows.append(base)
            if verbose:
                msg = (f"[{i+1}/{len(self.metadata)}] "
                       f"{row['piece_id']}/{row['condition_id']}: "
                       f"note F1 = {base['note_f1']:.3f}")
                # Si hay transitorios, añadir el F1 condicional
                if base.get("n_ref_overlap_transit", 0) and base.get("n_ref_overlap_transit") > 0:
                    msg += (f"  [overlap n={base['n_ref_overlap_transit']}: "
                            f"F1={base['f1_overlap_transit']:.3f}, "
                            f"delta={base['delta_f1_transit']:+.3f}]")
                print(msg)

        return pd.DataFrame(rows)

    # -- reporte -------------------------------------------------------------

    def generate_report(
        self,
        results_df: pd.DataFrame,
        output_dir: str,
        model_label: Optional[str] = None,
    ) -> dict:
        """Genera tablas (CSV) y figuras (PNG) del rendimiento por condición.

        Returns:
            dict con rutas a los archivos generados.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if model_label is None:
            model_label = results_df["model"].iloc[0] if "model" in results_df else "model"
        prefix = model_label.replace(" ", "_")

        generated = {}

        # 1) Tabla cruda completa
        raw_csv = out / f"{prefix}_results_raw.csv"
        results_df.to_csv(raw_csv, index=False)
        generated["raw_csv"] = str(raw_csv)

        metric_cols = ["note_f1", "note_offset_f1", "note_velocity_f1", "frame_f1"]
        present_metrics = [c for c in metric_cols if c in results_df.columns]

        # 2) Tabla por condición (filas = condiciones, columnas = métricas).
        by_cond = (
            results_df.groupby("condition_id")[present_metrics]
            .agg(["mean", "std", "median"])
            .round(4)
        )
        by_cond_csv = out / f"{prefix}_by_condition.csv"
        by_cond.to_csv(by_cond_csv)
        generated["by_condition_csv"] = str(by_cond_csv)

        # 3) Tabla por escenario × SNR si las columnas están.
        if "escenario" in results_df.columns and "snr_db" in results_df.columns:
            pivot = (
                results_df.groupby(["escenario", "snr_db"])["note_f1"]
                .mean()
                .unstack("snr_db")
                .round(4)
            )
            scen_csv = out / f"{prefix}_by_escenario_snr.csv"
            pivot.to_csv(scen_csv)
            generated["by_escenario_snr_csv"] = str(scen_csv)

        # 4) Tabla por categoría de ruido
        if "noise_category" in results_df.columns:
            by_noise = (
                results_df.groupby("noise_category")["note_f1"]
                .agg(["mean", "std", "median", "count"])
                .round(4)
            )
            noise_csv = out / f"{prefix}_by_noise.csv"
            by_noise.to_csv(noise_csv)
            generated["by_noise_csv"] = str(noise_csv)

        # 5) Estadísticas globales
        stats = (
            results_df[present_metrics]
            .agg(["mean", "std", "median", "min", "max"])
            .round(4)
        )
        stats_csv = out / f"{prefix}_global_stats.csv"
        stats.to_csv(stats_csv)
        generated["global_stats_csv"] = str(stats_csv)

        # --- Figuras ---
        # Fig A: curva F1 vs SNR por escenario
        if "snr_db" in results_df.columns and "escenario" in results_df.columns:
            fig_path = out / f"{prefix}_f1_vs_snr.png"
            self._plot_f1_vs_snr(results_df, fig_path, model_label)
            generated["fig_f1_vs_snr"] = str(fig_path)

        # Fig B: histograma de F1 por condición (boxplot horizontal)
        fig_path = out / f"{prefix}_f1_by_condition.png"
        self._plot_f1_by_condition(results_df, fig_path, model_label)
        generated["fig_f1_by_condition"] = str(fig_path)

        return generated

    # -- comparación ---------------------------------------------------------

    def compare_models(self, results_dfs: dict) -> pd.DataFrame:
        """Concatena resultados de varios modelos en un único DataFrame largo."""
        frames = []
        for name, df in results_dfs.items():
            df_copy = df.copy()
            df_copy["model"] = name
            frames.append(df_copy)
        long = pd.concat(frames, ignore_index=True)
        return long

    def generate_comparison_report(
        self,
        results_dfs: dict,
        output_dir: str,
    ) -> dict:
        """Tabla y bar chart comparando varios modelos por condición."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        long = self.compare_models(results_dfs)
        generated = {}

        # Tabla pivote: filas = condición, columnas = modelo, valor = mean note_f1.
        pivot = (
            long.groupby(["condition_id", "model"])["note_f1"]
            .mean()
            .unstack("model")
            .round(4)
        )
        comp_csv = out / "comparison_by_condition.csv"
        pivot.to_csv(comp_csv)
        generated["comparison_csv"] = str(comp_csv)

        # Bar chart global por modelo (media note_f1).
        fig_path = out / "comparison_overall.png"
        self._plot_model_comparison(long, fig_path)
        generated["fig_comparison_overall"] = str(fig_path)

        return generated

    # -- plotters internos ---------------------------------------------------

    @staticmethod
    def _plot_f1_vs_snr(df: pd.DataFrame, out_path: Path, label: str) -> None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for escenario, g in df.groupby("escenario"):
            agg = g.groupby("snr_db")["note_f1"].agg(["mean", "std"]).reset_index()
            ax.errorbar(
                agg["snr_db"], agg["mean"], yerr=agg["std"],
                marker="o", capsize=3, label=str(escenario),
            )
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Note F1")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Note F1 vs SNR — {label}")
        ax.grid(True, alpha=0.3)
        ax.legend(title="Escenario", loc="best")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def _plot_f1_by_condition(df: pd.DataFrame, out_path: Path, label: str) -> None:
        cond_means = df.groupby("condition_id")["note_f1"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(cond_means) + 1)))
        ax.barh(cond_means.index.astype(str), cond_means.values, color="#3a7ca5")
        ax.set_xlabel("Note F1 (media)")
        ax.set_xlim(0, 1.05)
        ax.set_title(f"Note F1 por condición — {label}")
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def _plot_model_comparison(long: pd.DataFrame, out_path: Path) -> None:
        means = long.groupby("model")["note_f1"].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(means.index.astype(str), means.values, color="#e07a5f")
        ax.set_ylabel("Note F1 (media global)")
        ax.set_ylim(0, 1.05)
        ax.set_title("Comparación de modelos — note F1 global")
        ax.grid(True, axis="y", alpha=0.3)
        for i, v in enumerate(means.values):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
