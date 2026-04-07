"""Compare the saved results for both pretrained models."""

from __future__ import annotations

import argparse
import json

from cv_lab.compare import save_comparison_outputs
from cv_lab.config import build_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-names",
        nargs="+",
        default=["resnet50", "efficientnet_b0"],
        help="Models to include in the comparison.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = save_comparison_outputs(build_paths(), args.model_names)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
