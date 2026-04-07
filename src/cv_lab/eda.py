"""Exploratory data analysis helpers for the beans dataset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from datasets import DatasetDict

from cv_lab.config import PathsConfig
from cv_lab.data import get_class_names, load_beans_dataset

sns.set_theme(style="whitegrid")


def compute_class_distribution(dataset_dict: DatasetDict, class_names: list[str]) -> pd.DataFrame:
    """Build a dataframe with per-split class counts."""
    rows: list[dict[str, int | str]] = []
    for split_name, split_data in dataset_dict.items():
        labels = split_data["labels"]
        counts = pd.Series(labels).value_counts().sort_index()
        for class_index, class_name in enumerate(class_names):
            rows.append(
                {
                    "split": split_name,
                    "class_index": class_index,
                    "class_name": class_name,
                    "count": int(counts.get(class_index, 0)),
                }
            )
    return pd.DataFrame(rows)


def compute_image_size_statistics(dataset_dict: DatasetDict) -> pd.DataFrame:
    """Measure width and height statistics for every image."""
    rows: list[dict[str, int | str]] = []
    for split_name, split_data in dataset_dict.items():
        for sample in split_data:
            width, height = sample["image"].size
            rows.append(
                {
                    "split": split_name,
                    "width": width,
                    "height": height,
                    "area": width * height,
                }
            )
    return pd.DataFrame(rows)


def save_sample_grid(dataset_dict: DatasetDict, class_names: list[str], output_path: Path) -> None:
    """Save a compact grid of labeled training examples."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes_flat = axes.flatten()

    for axis, sample in zip(
        axes_flat,
        dataset_dict["train"].select(range(len(axes_flat))),
        strict=False,
    ):
        axis.imshow(sample["image"])
        axis.set_title(class_names[int(sample["labels"])])
        axis.axis("off")

    figure.suptitle("Beans dataset samples", fontsize=16)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_class_distribution_plot(distribution_df: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart for class balance across splits."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(data=distribution_df, x="class_name", y="count", hue="split", ax=axis)
    axis.set_title("Class distribution by split")
    axis.set_xlabel("Class")
    axis.set_ylabel("Image count")
    axis.legend(title="Split")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def save_image_size_plots(size_df: pd.DataFrame, output_dir: Path) -> None:
    """Save visual summaries of image dimensions."""
    output_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=size_df, x="width", y="height", hue="split", alpha=0.6, ax=axis)
    axis.set_title("Image width and height by split")
    figure.tight_layout()
    figure.savefig(output_dir / "image_size_scatter.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    histogram, axis = plt.subplots(figsize=(10, 6))
    sns.histplot(data=size_df, x="area", hue="split", bins=20, kde=False, ax=axis)
    axis.set_title("Image area distribution")
    axis.set_xlabel("Pixel area")
    histogram.tight_layout()
    histogram.savefig(output_dir / "image_area_histogram.png", dpi=200, bbox_inches="tight")
    plt.close(histogram)


def _build_augmentation_recommendation(size_df: pd.DataFrame, distribution_df: pd.DataFrame) -> str:
    total_images = len(size_df)
    class_counts = distribution_df.groupby("class_name")["count"].sum()
    class_ratio = class_counts.max() / class_counts.min()

    if total_images < 5000 and class_ratio < 1.5:
        return (
            "The dataset is small but reasonably balanced, so mild augmentations are recommended. "
            "Random crops, horizontal flips, and light color jitter should improve robustness "
            "without distorting disease patterns."
        )

    if total_images < 5000:
        return (
            "The dataset is small and somewhat imbalanced, so augmentations should be combined "
            "with careful monitoring of class-wise metrics."
        )

    return "The dataset is large enough that augmentation can stay conservative."


def write_eda_summary(
    output_path: Path,
    class_names: list[str],
    split_sizes: dict[str, int],
    size_df: pd.DataFrame,
    distribution_df: pd.DataFrame,
) -> None:
    """Write a compact markdown summary with actionable observations."""
    width_stats = size_df["width"].describe().round(2).to_dict()
    height_stats = size_df["height"].describe().round(2).to_dict()
    recommendation = _build_augmentation_recommendation(size_df, distribution_df)

    summary = {
        "class_names": class_names,
        "split_sizes": split_sizes,
        "width_statistics": width_stats,
        "height_statistics": height_stats,
        "augmentation_recommendation": recommendation,
    }

    lines = [
        "# EDA Summary",
        "",
        f"- Classes: {', '.join(class_names)}",
        f"- Split sizes: {json.dumps(split_sizes)}",
        f"- Width statistics: {json.dumps(width_stats)}",
        f"- Height statistics: {json.dumps(height_stats)}",
        f"- Recommendation: {recommendation}",
        "",
        "## JSON Snapshot",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_eda(paths: PathsConfig) -> dict[str, str | int]:
    """Run the complete EDA pipeline and return key output locations."""
    paths.ensure_directories()
    dataset_dict = load_beans_dataset(paths.data_dir)
    class_names = get_class_names(dataset_dict)
    split_sizes = {split_name: len(split_data) for split_name, split_data in dataset_dict.items()}

    distribution_df = compute_class_distribution(dataset_dict, class_names)
    size_df = compute_image_size_statistics(dataset_dict)

    eda_output_dir = paths.plots_dir / "eda"
    eda_output_dir.mkdir(parents=True, exist_ok=True)

    save_sample_grid(dataset_dict, class_names, eda_output_dir / "sample_grid.png")
    save_class_distribution_plot(distribution_df, eda_output_dir / "class_distribution.png")
    save_image_size_plots(size_df, eda_output_dir)
    write_eda_summary(
        eda_output_dir / "eda_summary.md",
        class_names,
        split_sizes,
        size_df,
        distribution_df,
    )

    distribution_df.to_csv(eda_output_dir / "class_distribution.csv", index=False)
    size_df.to_csv(eda_output_dir / "image_sizes.csv", index=False)

    return {
        "dataset_name": "beans",
        "num_classes": len(class_names),
        "num_images": int(sum(split_sizes.values())),
        "output_dir": str(eda_output_dir),
    }
