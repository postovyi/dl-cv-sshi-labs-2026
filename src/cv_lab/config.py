"""Configuration helpers for experiments and filesystem paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(variable_name: str, default_value: Path) -> Path:
    value = os.getenv(variable_name)
    return Path(value).expanduser().resolve() if value else default_value.resolve()


@dataclass(slots=True, frozen=True)
class PathsConfig:
    """Paths used across the project."""

    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    checkpoints_dir: Path
    tensorboard_dir: Path
    plots_dir: Path
    gradcam_dir: Path

    def ensure_directories(self) -> None:
        """Create all managed directories if they do not already exist."""
        for path in (
            self.data_dir,
            self.artifacts_dir,
            self.checkpoints_dir,
            self.tensorboard_dir,
            self.plots_dir,
            self.gradcam_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True, frozen=True)
class PhaseConfig:
    """Hyperparameters for a single training phase."""

    name: str
    epochs: int
    learning_rate: float
    batch_size: int = 8
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    lr_patience: int = 2
    min_lr: float = 1e-6


@dataclass(slots=True, frozen=True)
class ExperimentConfig:
    """Global experiment settings for a two-phase transfer-learning run."""

    model_name: str
    dataset_name: str
    image_size: int
    device: str
    num_workers: int
    seed: int
    head_phase: PhaseConfig
    finetune_phase: PhaseConfig


def build_paths(project_root: Path | None = None) -> PathsConfig:
    """Create the default path configuration with optional environment overrides."""
    root = (project_root or PROJECT_ROOT).resolve()
    data_dir = _env_path("CV_LAB_DATA_DIR", root / "data")
    artifacts_dir = _env_path("CV_LAB_ARTIFACTS_DIR", root / "artifacts")

    return PathsConfig(
        project_root=root,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        checkpoints_dir=artifacts_dir / "checkpoints",
        tensorboard_dir=artifacts_dir / "tensorboard",
        plots_dir=artifacts_dir / "plots",
        gradcam_dir=artifacts_dir / "gradcam",
    )


def build_experiment_config(
    model_name: str,
    *,
    dataset_name: str = "beans",
    image_size: int = 224,
    device: str = "cpu",
    num_workers: int = 0,
    seed: int = 42,
    batch_size: int = 8,
    head_epochs: int = 5,
    finetune_epochs: int = 4,
    head_learning_rate: float = 1e-3,
    finetune_learning_rate: float = 1e-4,
) -> ExperimentConfig:
    """Create a default experiment configuration for a selected model."""
    return ExperimentConfig(
        model_name=model_name,
        dataset_name=dataset_name,
        image_size=image_size,
        device=device,
        num_workers=num_workers,
        seed=seed,
        head_phase=PhaseConfig(
            name="head_training",
            epochs=head_epochs,
            learning_rate=head_learning_rate,
            batch_size=batch_size,
        ),
        finetune_phase=PhaseConfig(
            name="fine_tuning",
            epochs=finetune_epochs,
            learning_rate=finetune_learning_rate,
            batch_size=batch_size,
        ),
    )
