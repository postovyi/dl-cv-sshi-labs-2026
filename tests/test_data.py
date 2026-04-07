"""Smoke tests for dataset preprocessing utilities."""

from __future__ import annotations

import numpy as np
from PIL import Image

from cv_lab.data import build_eval_transform, build_train_transform


def _create_image(width: int = 500, height: int = 500) -> Image.Image:
    array = np.full((height, width, 3), 128, dtype=np.uint8)
    return Image.fromarray(array)


def test_train_transform_returns_expected_shape() -> None:
    transform = build_train_transform(image_size=224)
    tensor = transform(_create_image())
    assert tuple(tensor.shape) == (3, 224, 224)


def test_eval_transform_returns_expected_shape() -> None:
    transform = build_eval_transform(image_size=224)
    tensor = transform(_create_image())
    assert tuple(tensor.shape) == (3, 224, 224)
