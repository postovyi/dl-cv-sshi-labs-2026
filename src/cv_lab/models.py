"""Model factory and transfer-learning helpers."""

from __future__ import annotations

from typing import Literal

import torch.nn as nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)

SupportedModel = Literal["resnet50", "efficientnet_b0"]


def create_model(
    model_name: SupportedModel,
    num_classes: int,
    *,
    pretrained: bool = True,
) -> nn.Module:
    """Create a pretrained backbone with a new classification head."""
    if model_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(model.classifier[1].in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported model name: {model_name}")


def freeze_backbone(model: nn.Module, model_name: SupportedModel) -> None:
    """Freeze the backbone while keeping the classification head trainable."""
    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in get_classifier_parameters(model, model_name):
        parameter.requires_grad = True


def unfreeze_top_layers(model: nn.Module, model_name: SupportedModel) -> list[str]:
    """Unfreeze the most task-specific feature blocks for fine-tuning."""
    unfrozen_layers: list[str] = []

    if model_name == "resnet50":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
        unfrozen_layers.append("layer4")

    elif model_name == "efficientnet_b0":
        for block_name in ("features.6", "features.7", "features.8"):
            block = _resolve_module(model, block_name)
            for parameter in block.parameters():
                parameter.requires_grad = True
            unfrozen_layers.append(block_name)

    else:  # pragma: no cover - guarded by argparse and tests
        raise ValueError(f"Unsupported model name: {model_name}")

    return unfrozen_layers


def get_classifier_parameters(model: nn.Module, model_name: SupportedModel):
    """Return an iterable over the task-specific head parameters."""
    if model_name == "resnet50":
        return model.fc.parameters()
    if model_name == "efficientnet_b0":
        return model.classifier.parameters()
    raise ValueError(f"Unsupported model name: {model_name}")


def get_gradcam_target_layer(model: nn.Module, model_name: SupportedModel) -> nn.Module:
    """Select the final convolutional block for Grad-CAM."""
    if model_name == "resnet50":
        return model.layer4[-1]
    if model_name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported model name: {model_name}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {"total": total, "trainable": trainable}


def _resolve_module(model: nn.Module, dotted_path: str) -> nn.Module:
    module: nn.Module = model
    for part in dotted_path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module
