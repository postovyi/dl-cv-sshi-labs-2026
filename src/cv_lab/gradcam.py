"""Grad-CAM utilities for pretrained image-classification models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch import Tensor, nn

from cv_lab.data import BeansTorchDataset
from cv_lab.models import SupportedModel, get_gradcam_target_layer
from cv_lab.trainer import predict_dataset


@dataclass(slots=True)
class GradCAMExample:
    """A sample selected for Grad-CAM visualization."""

    index: int
    label: int
    prediction: int
    tensor: Tensor
    image: Image.Image


class GradCAM:
    """Minimal Grad-CAM implementation based on forward and backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Tensor | None = None
        self.gradients: Tensor | None = None

        self.forward_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        self.activations = output.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_input: tuple[Tensor, ...],
        grad_output: tuple[Tensor, ...],
    ) -> None:
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: Tensor, class_index: int | None = None) -> np.ndarray:
        """Generate a normalized Grad-CAM heatmap for one image tensor."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        target_index = int(logits.argmax(dim=1).item()) if class_index is None else class_index
        score = logits[:, target_index].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = functional.relu(cam)
        cam = functional.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        heatmap = cam.squeeze().detach().cpu().numpy()
        heatmap -= heatmap.min()
        denominator = heatmap.max()
        if denominator > 0:
            heatmap /= denominator
        return heatmap

    def close(self) -> None:
        """Release hook handles."""
        self.forward_handle.remove()
        self.backward_handle.remove()


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.35) -> Image.Image:
    """Blend a normalized heatmap over the original image."""
    colored_heatmap = np.uint8(plt.cm.jet(heatmap)[..., :3] * 255)
    resized_heatmap = Image.fromarray(colored_heatmap).resize(image.size)
    return Image.blend(image.convert("RGB"), resized_heatmap, alpha=alpha)


def select_examples_for_gradcam(
    model: nn.Module,
    dataset: BeansTorchDataset,
    device: torch.device,
    *,
    max_correct: int = 3,
    max_incorrect: int = 3,
) -> list[GradCAMExample]:
    """Pick a balanced set of correct and incorrect predictions from the test split."""
    selected_examples: list[GradCAMExample] = []
    correct_count = 0
    incorrect_count = 0

    for prediction_record in predict_dataset(model, dataset, device):
        label = int(prediction_record["label"])
        prediction = int(prediction_record["prediction"])
        index = int(prediction_record["index"])

        is_correct = prediction == label
        if is_correct and correct_count >= max_correct:
            continue
        if (not is_correct) and incorrect_count >= max_incorrect:
            continue

        raw_image, _ = dataset.get_raw_item(index)
        selected_examples.append(
            GradCAMExample(
                index=index,
                label=label,
                prediction=prediction,
                tensor=prediction_record["tensor"],
                image=raw_image,
            )
        )

        if is_correct:
            correct_count += 1
        else:
            incorrect_count += 1

        if correct_count >= max_correct and incorrect_count >= max_incorrect:
            break

    return selected_examples


def save_gradcam_visualizations(
    model: nn.Module,
    model_name: SupportedModel,
    dataset: BeansTorchDataset,
    class_names: list[str],
    output_dir: Path,
    device: torch.device,
    *,
    max_correct: int = 3,
    max_incorrect: int = 3,
) -> list[Path]:
    """Generate Grad-CAM overlays and a compact gallery image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    target_layer = get_gradcam_target_layer(model, model_name)
    gradcam = GradCAM(model, target_layer)
    examples = select_examples_for_gradcam(
        model,
        dataset,
        device,
        max_correct=max_correct,
        max_incorrect=max_incorrect,
    )

    output_paths: list[Path] = []
    gallery_rows = []

    try:
        for example in examples:
            heatmap = gradcam.generate(
                example.tensor.unsqueeze(0).to(device),
                class_index=example.prediction,
            )
            overlay = overlay_heatmap(example.image, heatmap)

            output_path = output_dir / f"sample_{example.index}_pred_{example.prediction}.png"
            overlay.save(output_path)
            output_paths.append(output_path)

            gallery_rows.append(
                {
                    "title": (
                        f"Index {example.index} | true: {class_names[example.label]} | "
                        f"pred: {class_names[example.prediction]}"
                    ),
                    "image": overlay,
                }
            )

        if gallery_rows:
            gallery_path = output_dir / f"{model_name}_gradcam_gallery.png"
            _save_gallery(gallery_rows, gallery_path)
            output_paths.append(gallery_path)

    finally:
        gradcam.close()

    return output_paths


def _save_gallery(gallery_rows: list[dict[str, object]], output_path: Path) -> None:
    figure, axes = plt.subplots(len(gallery_rows), 1, figsize=(10, 4 * len(gallery_rows)))
    axes_array = np.atleast_1d(axes)

    for axis, row in zip(axes_array, gallery_rows, strict=False):
        axis.imshow(row["image"])
        axis.set_title(str(row["title"]))
        axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
