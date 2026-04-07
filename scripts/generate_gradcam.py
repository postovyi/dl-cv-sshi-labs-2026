"""Generate Grad-CAM visualizations for a trained model."""

from __future__ import annotations

import argparse
import json

import torch

from cv_lab.config import build_experiment_config, build_paths
from cv_lab.data import build_dataloaders
from cv_lab.gradcam import save_gradcam_visualizations
from cv_lab.models import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        choices=["resnet50", "efficientnet_b0"],
        required=True,
        help="Backbone used during training.",
    )
    parser.add_argument(
        "--phase-name",
        choices=["head_training", "fine_tuning"],
        default="fine_tuning",
        help="Checkpoint phase to visualize.",
    )
    parser.add_argument("--device", default="cpu", help="Execution device.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size used to rebuild loaders.",
    )
    parser.add_argument(
        "--max-correct",
        type=int,
        default=3,
        help="Maximum correct predictions to visualize.",
    )
    parser.add_argument(
        "--max-incorrect",
        type=int,
        default=3,
        help="Maximum incorrect predictions to visualize.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_paths()
    config = build_experiment_config(
        args.model_name,
        device=args.device,
        batch_size=args.batch_size,
    )
    data_bundle = build_dataloaders(config, paths)

    model = create_model(args.model_name, data_bundle.metadata.num_classes).to(args.device)
    checkpoint_path = paths.checkpoints_dir / args.model_name / f"{args.phase_name}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])

    output_dir = paths.gradcam_dir / args.model_name / args.phase_name
    output_paths = save_gradcam_visualizations(
        model=model,
        model_name=args.model_name,
        dataset=data_bundle.test_dataset,
        class_names=data_bundle.metadata.class_names,
        output_dir=output_dir,
        device=torch.device(args.device),
        max_correct=args.max_correct,
        max_incorrect=args.max_incorrect,
    )
    print(json.dumps({"output_paths": [str(path) for path in output_paths]}, indent=2))


if __name__ == "__main__":
    main()
