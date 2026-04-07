"""Train a selected transfer-learning model in two phases."""

from __future__ import annotations

import argparse
import json

from cv_lab.config import build_experiment_config, build_paths
from cv_lab.trainer import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        choices=["resnet50", "efficientnet_b0"],
        required=True,
        help="Backbone to train.",
    )
    parser.add_argument("--device", default="cpu", help="Training device. Use 'cpu' for this lab.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for both phases.")
    parser.add_argument("--head-epochs", type=int, default=5, help="Epochs for head-only training.")
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=4,
        help="Epochs for partial-unfreeze fine-tuning.",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_paths()
    config = build_experiment_config(
        args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    summary = run_experiment(config, paths)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
