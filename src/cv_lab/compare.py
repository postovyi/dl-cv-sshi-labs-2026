"""Comparison utilities for trained model runs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from cv_lab.config import PathsConfig

sns.set_theme(style="whitegrid")


def load_model_summary(summary_path: Path) -> dict[str, object]:
    """Load a JSON training summary from disk."""
    return json.loads(summary_path.read_text(encoding="utf-8"))


def build_comparison_table(paths: PathsConfig, model_names: list[str]) -> pd.DataFrame:
    """Build a compact comparison table across multiple trained models."""
    rows: list[dict[str, object]] = []
    for model_name in model_names:
        summary_path = paths.checkpoints_dir / model_name / "summary.json"
        summary = load_model_summary(summary_path)
        for phase_key in ("head_phase", "fine_tuning_phase"):
            phase = summary[phase_key]
            rows.append(
                {
                    "model_name": summary["model_name"],
                    "phase": phase["phase_name"],
                    "test_loss": phase["test_loss"],
                    "test_accuracy": phase["test_accuracy"],
                    "test_macro_f1": phase["test_macro_f1"],
                    "duration_seconds": phase["duration_seconds"],
                    "trainable_parameters": summary["parameter_counts"]["trainable"],
                    "total_parameters": summary["parameter_counts"]["total"],
                }
            )
    return pd.DataFrame(rows)


def save_comparison_outputs(paths: PathsConfig, model_names: list[str]) -> dict[str, str]:
    """Save tables and plots comparing the selected model runs."""
    comparison_dir = paths.plots_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    comparison_df = build_comparison_table(paths, model_names)
    comparison_csv_path = comparison_dir / "comparison_summary.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)

    save_metric_barplot(
        comparison_df,
        output_path=comparison_dir / "test_accuracy_comparison.png",
        metric_name="test_accuracy",
        title="Test accuracy by model and phase",
    )
    save_metric_barplot(
        comparison_df,
        output_path=comparison_dir / "test_macro_f1_comparison.png",
        metric_name="test_macro_f1",
        title="Test macro-F1 by model and phase",
    )
    save_learning_curves(paths, model_names, comparison_dir)
    write_comparison_report(comparison_df, comparison_dir / "comparison_report.md")

    return {
        "comparison_csv": str(comparison_csv_path),
        "comparison_report": str(comparison_dir / "comparison_report.md"),
        "output_dir": str(comparison_dir),
    }


def save_metric_barplot(
    comparison_df: pd.DataFrame,
    *,
    output_path: Path,
    metric_name: str,
    title: str,
) -> None:
    """Save a grouped bar plot for a comparison metric."""
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(data=comparison_df, x="model_name", y=metric_name, hue="phase", ax=axis)
    axis.set_title(title)
    axis.set_xlabel("Model")
    axis.set_ylabel(metric_name.replace("_", " ").title())
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_learning_curves(paths: PathsConfig, model_names: list[str], output_dir: Path) -> None:
    """Overlay validation curves for all model phases."""
    metrics_to_plot = ("val_loss", "val_accuracy")
    for metric_name in metrics_to_plot:
        figure, axis = plt.subplots(figsize=(10, 6))
        for model_name in model_names:
            for phase_name in ("head_training", "fine_tuning"):
                history_path = paths.checkpoints_dir / model_name / f"{phase_name}_history.csv"
                history_df = pd.read_csv(history_path)
                axis.plot(
                    history_df["epoch"],
                    history_df[metric_name],
                    label=f"{model_name}-{phase_name}",
                )
        axis.set_title(metric_name.replace("_", " ").title())
        axis.set_xlabel("Epoch")
        axis.set_ylabel(metric_name.replace("_", " ").title())
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / f"{metric_name}_curves.png", dpi=200, bbox_inches="tight")
        plt.close(figure)


def write_comparison_report(comparison_df: pd.DataFrame, output_path: Path) -> None:
    """Write a concise markdown report interpreting the model comparison."""
    best_row = comparison_df.sort_values("test_accuracy", ascending=False).iloc[0]
    total_images = 1295
    sufficiency_note = (
        "The dataset is suitable for transfer learning experiments but remains too small for "
        "confident conclusions about large-capacity backbones without repeated runs."
        if total_images < 5000
        else "The dataset size is more comfortable for comparing larger backbones."
    )

    lines = [
        "# Model Comparison Report",
        "",
        f"- Best configuration: `{best_row['model_name']}` during `{best_row['phase']}`.",
        f"- Best test accuracy: `{best_row['test_accuracy']:.4f}`.",
        f"- Best test macro-F1: `{best_row['test_macro_f1']:.4f}`.",
        f"- Dataset sufficiency note: {sufficiency_note}",
        "",
        "## Full Table",
        "",
        "```text",
        comparison_df.to_string(index=False),
        "```",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")
