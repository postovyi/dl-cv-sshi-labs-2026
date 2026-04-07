# CPU-Friendly CV Transfer Learning Lab

This project implements a compact computer-vision lab based on the public `beans` dataset and two pretrained backbones:

- `ResNet50`
- `EfficientNet_B0`

The workflow covers:

- exploratory data analysis (EDA)
- transfer learning with frozen backbones
- partial unfreezing for fine-tuning
- TensorBoard logging
- checkpoint and curve saving
- Grad-CAM interpretation
- result comparison across both models

## Project Structure

```text
.
├── artifacts/
├── notebooks/
├── scripts/
├── src/cv_lab/
└── tests/
```

## Setup

1. Create the environment and install dependencies:

```bash
uv sync
```

2. Run the EDA pipeline:

```bash
uv run python scripts/run_eda.py
```

3. Train the first model:

```bash
uv run python scripts/train_model.py --model-name resnet50 --device cpu
```

4. Train the second model:

```bash
uv run python scripts/train_model.py --model-name efficientnet_b0 --device cpu
```

5. Start TensorBoard:

```bash
uv run tensorboard --logdir artifacts/tensorboard
```

6. Generate Grad-CAM examples:

```bash
uv run python scripts/generate_gradcam.py --model-name resnet50 --phase-name fine_tuning
uv run python scripts/generate_gradcam.py --model-name efficientnet_b0 --phase-name fine_tuning
```

7. Compare both models:

```bash
uv run python scripts/compare_runs.py
```

## CPU-Friendly Notes

- Default batch size is `8`.
- Default DataLoader workers are `0`.
- The default number of epochs is intentionally modest to keep runtime manageable on CPU.
- You can lower training time further by passing smaller values to `--head-epochs` and `--finetune-epochs`.

## Artifacts

Generated outputs are stored under:

- `artifacts/plots/eda` for EDA figures and summary tables
- `artifacts/checkpoints/<model_name>` for saved weights, histories, and summaries
- `artifacts/tensorboard/<model_name>` for TensorBoard logs
- `artifacts/gradcam/<model_name>` for Grad-CAM visualizations
- `artifacts/plots/comparison` for model-comparison figures and reports

## Testing and Linting

```bash
uv run pytest
uv run ruff check .
```

## Notebook

The notebook report lives in `notebooks/cv_transfer_learning_report.ipynb`. It reuses the package modules and provides a submission-friendly walkthrough for EDA, training, comparison, and Grad-CAM analysis.
