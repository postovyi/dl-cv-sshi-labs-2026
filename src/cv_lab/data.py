"""Dataset loading and preprocessing utilities."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from torchvision import transforms

from cv_lab.config import ExperimentConfig, PathsConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    """Make data loading and training more reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(slots=True, frozen=True)
class DatasetMetadata:
    """Metadata describing the dataset and its splits."""

    dataset_name: str
    class_names: list[str]
    split_sizes: dict[str, int]
    image_size: int

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass(slots=True)
class DataBundle:
    """Dataloaders, wrapped datasets, and related metadata."""

    train_dataset: BeansTorchDataset
    val_dataset: BeansTorchDataset
    test_dataset: BeansTorchDataset
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    metadata: DatasetMetadata


class BeansTorchDataset(TorchDataset):
    """Torch wrapper around a Hugging Face image-classification split."""

    def __init__(self, split: Dataset, transform: transforms.Compose | None = None) -> None:
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image, label = self.get_raw_item(index)
        if self.transform is None:
            raise ValueError("A transform is required to convert images into tensors.")
        return self.transform(image), label

    def get_raw_item(self, index: int) -> tuple[Image.Image, int]:
        """Return the raw RGB image and integer label for an index."""
        sample = self.split[index]
        image = sample["image"].convert("RGB")
        label = int(sample["labels"])
        return image, label


def load_beans_dataset(data_dir: Path) -> DatasetDict:
    """Download or load the beans dataset into a local cache directory."""
    try:
        return load_dataset("beans", cache_dir=str(data_dir))
    except Exception as error:  # pragma: no cover - exercised in real runs
        message = (
            "Failed to load the 'beans' dataset. "
            f"Check the network connection and Hugging Face access. Original error: {error}"
        )
        raise RuntimeError(message) from error


def get_class_names(dataset_dict: DatasetDict) -> list[str]:
    """Extract the ordered class names from the dataset schema."""
    return list(dataset_dict["train"].features["labels"].names)


def build_train_transform(image_size: int) -> transforms.Compose:
    """Create a lightweight augmentation pipeline for small CPU-friendly runs."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int) -> transforms.Compose:
    """Create deterministic preprocessing for validation and testing."""
    resize_size = int(image_size * 1.14)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def denormalize_tensor(tensor: Tensor) -> Tensor:
    """Convert an ImageNet-normalized tensor back into display space."""
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    return torch.clamp(tensor * std + mean, 0.0, 1.0)


def build_dataloaders(config: ExperimentConfig, paths: PathsConfig) -> DataBundle:
    """Create dataloaders and metadata for the beans dataset."""
    paths.ensure_directories()
    set_seed(config.seed)

    dataset_dict = load_beans_dataset(paths.data_dir)
    class_names = get_class_names(dataset_dict)

    train_dataset = BeansTorchDataset(
        dataset_dict["train"],
        build_train_transform(config.image_size),
    )
    val_dataset = BeansTorchDataset(
        dataset_dict["validation"],
        build_eval_transform(config.image_size),
    )
    test_dataset = BeansTorchDataset(
        dataset_dict["test"],
        build_eval_transform(config.image_size),
    )

    generator = torch.Generator().manual_seed(config.seed)
    common_loader_kwargs = {
        "batch_size": config.head_phase.batch_size,
        "num_workers": config.num_workers,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **common_loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_loader_kwargs,
    )

    metadata = DatasetMetadata(
        dataset_name=config.dataset_name,
        class_names=class_names,
        split_sizes={
            split_name: len(split_data) for split_name, split_data in dataset_dict.items()
        },
        image_size=config.image_size,
    )

    return DataBundle(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        metadata=metadata,
    )
