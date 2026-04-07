"""Run exploratory data analysis for the beans dataset."""

from __future__ import annotations

import json

from cv_lab.config import build_paths
from cv_lab.eda import run_eda


def main() -> None:
    paths = build_paths()
    result = run_eda(paths)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
