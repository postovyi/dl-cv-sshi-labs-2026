"""Smoke tests for model creation and transfer-learning helpers."""

from __future__ import annotations

from cv_lab.models import (
    create_model,
    freeze_backbone,
    get_classifier_parameters,
    unfreeze_top_layers,
)


def test_resnet50_head_matches_num_classes() -> None:
    model = create_model("resnet50", num_classes=3, pretrained=False)
    assert model.fc.out_features == 3


def test_efficientnet_head_matches_num_classes() -> None:
    model = create_model("efficientnet_b0", num_classes=3, pretrained=False)
    assert model.classifier[1].out_features == 3


def test_freeze_backbone_keeps_only_classifier_trainable() -> None:
    model = create_model("resnet50", num_classes=3, pretrained=False)
    freeze_backbone(model, "resnet50")

    classifier_parameter_ids = {
        id(parameter) for parameter in get_classifier_parameters(model, "resnet50")
    }
    for parameter in model.parameters():
        expected_trainable = id(parameter) in classifier_parameter_ids
        assert parameter.requires_grad is expected_trainable


def test_unfreeze_top_layers_reenables_task_specific_blocks() -> None:
    model = create_model("efficientnet_b0", num_classes=3, pretrained=False)
    freeze_backbone(model, "efficientnet_b0")
    unfrozen_layers = unfreeze_top_layers(model, "efficientnet_b0")

    assert unfrozen_layers == ["features.6", "features.7", "features.8"]
    assert any(parameter.requires_grad for parameter in model.features[6].parameters())
