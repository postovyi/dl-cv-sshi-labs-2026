"""Training utilities for two-phase transfer learning."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from cv_lab.config import ExperimentConfig, PathsConfig, PhaseConfig
from cv_lab.data import DataBundle, build_dataloaders, set_seed
from cv_lab.models import (
    count_parameters,
    create_model,
    freeze_backbone,
    unfreeze_top_layers,
)


@dataclass(slots=True)
class PhaseResult:
    """Outputs produced by a completed training phase."""

    phase_name: str
    history_path: Path
    curve_path: Path
    checkpoint_path: Path
    best_val_loss: float
    test_loss: float
    test_accuracy: float
    test_macro_f1: float
    duration_seconds: float


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_value = float("inf")
        self.counter = 0

    def step(self, current_value: float) -> bool:
        if current_value < self.best_value:
            self.best_value = current_value
            self.counter = 0
            return False

        self.counter += 1
        return self.counter >= self.patience


def run_experiment(config: ExperimentConfig, paths: PathsConfig) -> dict[str, object]:
    """Train a selected model in two phases and save all artifacts."""
    paths.ensure_directories()
    set_seed(config.seed)
    data_bundle = build_dataloaders(config, paths)
    device = torch.device(config.device)

    model = create_model(config.model_name, data_bundle.metadata.num_classes).to(device)
    model_dir = paths.checkpoints_dir / config.model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    freeze_backbone(model, config.model_name)
    phase1 = run_training_phase(
        model=model,
        data_bundle=data_bundle,
        model_name=config.model_name,
        phase_config=config.head_phase,
        device=device,
        model_dir=model_dir,
        tensorboard_root=paths.tensorboard_dir,
        plot_root=paths.plots_dir,
    )

    phase1_checkpoint = torch.load(phase1.checkpoint_path, map_location=device)
    model.load_state_dict(phase1_checkpoint["model_state_dict"])
    unfrozen_layers = unfreeze_top_layers(model, config.model_name)

    phase2 = run_training_phase(
        model=model,
        data_bundle=data_bundle,
        model_name=config.model_name,
        phase_config=config.finetune_phase,
        device=device,
        model_dir=model_dir,
        tensorboard_root=paths.tensorboard_dir,
        plot_root=paths.plots_dir,
    )

    summary = {
        "model_name": config.model_name,
        "dataset_name": data_bundle.metadata.dataset_name,
        "class_names": data_bundle.metadata.class_names,
        "split_sizes": data_bundle.metadata.split_sizes,
        "image_size": data_bundle.metadata.image_size,
        "parameter_counts": count_parameters(model),
        "unfrozen_layers": unfrozen_layers,
        "head_phase": _phase_result_to_dict(phase1),
        "fine_tuning_phase": _phase_result_to_dict(phase2),
    }

    summary_path = model_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_training_phase(
    *,
    model: nn.Module,
    data_bundle: DataBundle,
    model_name: str,
    phase_config: PhaseConfig,
    device: torch.device,
    model_dir: Path,
    tensorboard_root: Path,
    plot_root: Path,
) -> PhaseResult:
    """Train a single phase and save metrics, plots, and checkpoints."""
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=phase_config.learning_rate,
        weight_decay=phase_config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=phase_config.lr_patience,
        min_lr=phase_config.min_lr,
    )
    early_stopping = EarlyStopping(patience=phase_config.early_stopping_patience)

    writer = SummaryWriter(log_dir=str(tensorboard_root / model_name / phase_config.name))
    history_records: list[dict[str, float | int]] = []
    checkpoint_path = model_dir / f"{phase_config.name}_best.pt"
    best_val_loss = float("inf")
    start_time = time.perf_counter()

    for epoch in range(1, phase_config.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            data_bundle.train_loader,
            criterion,
            optimizer,
            device,
        )
        val_metrics = evaluate_model(model, data_bundle.val_loader, criterion, device)
        scheduler.step(val_metrics["loss"])

        current_lr = optimizer.param_groups[0]["lr"]
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": current_lr,
        }
        history_records.append(record)

        for metric_name, metric_value in record.items():
            if metric_name == "epoch":
                continue
            writer.add_scalar(metric_name, metric_value, epoch)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "phase_name": phase_config.name,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                },
                checkpoint_path,
            )

        if early_stopping.step(val_metrics["loss"]):
            break

    writer.close()
    duration_seconds = time.perf_counter() - start_time
    best_checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_metrics = evaluate_model(model, data_bundle.test_loader, criterion, device)

    history_df = pd.DataFrame(history_records)
    history_path = model_dir / f"{phase_config.name}_history.csv"
    history_df.to_csv(history_path, index=False)

    curve_path = plot_root / "training" / f"{model_name}_{phase_config.name}.png"
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    plot_training_curves(
        history_df,
        curve_path,
        model_name=model_name,
        phase_name=phase_config.name,
    )

    return PhaseResult(
        phase_name=phase_config.name,
        history_path=history_path,
        curve_path=curve_path,
        checkpoint_path=checkpoint_path,
        best_val_loss=best_val_loss,
        test_loss=test_metrics["loss"],
        test_accuracy=test_metrics["accuracy"],
        test_macro_f1=test_metrics["macro_f1"],
        duration_seconds=duration_seconds,
    )


def train_one_epoch(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Run one training epoch and return aggregate metrics."""
    model.train()
    running_loss = 0.0
    predictions: list[int] = []
    targets: list[int] = []

    for inputs, labels in data_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

    return _build_metric_dict(running_loss, len(data_loader.dataset), predictions, targets)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a model on a validation or test split."""
    model.eval()
    running_loss = 0.0
    predictions: list[int] = []
    targets: list[int] = []

    for inputs, labels in data_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        logits = model(inputs)
        loss = criterion(logits, labels)

        running_loss += loss.item() * inputs.size(0)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    return _build_metric_dict(running_loss, len(data_loader.dataset), predictions, targets)


def predict_dataset(
    model: nn.Module,
    dataset,
    device: torch.device,
) -> list[dict[str, int | Tensor]]:
    """Run inference on a dataset item by item for Grad-CAM selection."""
    model.eval()
    predictions: list[dict[str, int | Tensor]] = []

    for index in range(len(dataset)):
        tensor, label = dataset[index]
        logits = model(tensor.unsqueeze(0).to(device))
        prediction = int(logits.argmax(dim=1).item())
        predictions.append(
            {
                "index": index,
                "label": label,
                "prediction": prediction,
                "tensor": tensor.cpu(),
            }
        )

    return predictions


def plot_training_curves(
    history_df: pd.DataFrame,
    output_path: Path,
    *,
    model_name: str,
    phase_name: str,
) -> None:
    """Save side-by-side loss and accuracy curves."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation loss")
    axes[0].set_title(f"{model_name} - {phase_name} loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_accuracy"], label="Train accuracy")
    axes[1].plot(history_df["epoch"], history_df["val_accuracy"], label="Validation accuracy")
    axes[1].set_title(f"{model_name} - {phase_name} accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def _build_metric_dict(
    running_loss: float,
    dataset_size: int,
    predictions: list[int],
    targets: list[int],
) -> dict[str, float]:
    accuracy = sum(int(pred == target) for pred, target in zip(predictions, targets, strict=False))
    macro_f1 = f1_score(targets, predictions, average="macro")
    return {
        "loss": running_loss / dataset_size,
        "accuracy": accuracy / dataset_size,
        "macro_f1": float(macro_f1),
    }


def _phase_result_to_dict(phase_result: PhaseResult) -> dict[str, float | str]:
    payload = asdict(phase_result)
    return {key: str(value) if isinstance(value, Path) else value for key, value in payload.items()}
