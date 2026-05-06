# China Offshore SSS-AI code

This repository provides reproducible code for the dataset checks and baseline validation described in the manuscript **A cross-regional side-scan sonar image dataset from Chinese marginal seas for seafloor target recognition**.

The image dataset is not stored in this repository. The dataset is available from Zenodo under controlled access:

DOI: `10.5281/zenodo.19996530`

## Files

- `basic_dataset_check.py`: checks image readability, metadata-image path consistency, label counts and benchmark split counts.
- `train_baselines.py`: trains ResNet-18, EfficientNet-B0 and ViT-B/16 on the fixed benchmark split.
- `analyze_baseline_results.py`: reads saved predictions and logs, recomputes metrics, exports CSV summaries and produces TIFF figures.
- `requirements.txt`: Python package list.
- `environment.yml`: optional conda environment file.
- `CITATION.cff`: citation metadata.
- `LICENSE`: code license.

## Data expected by the code

The dataset root should contain:

- `images/`
- `metadata/image_manifest.csv`
- `metadata/train_val_test_split.csv`

No local machine path is stored in the code.

## Installation

Using pip:

```bash
pip install -r requirements.txt
```

Using conda:

```bash
conda env create -f environment.yml
conda activate sss-ai-code
```

## Basic dataset check

```bash
python basic_dataset_check.py --dataset-root <dataset_root> --output-dir <check_output_dir>
```

## Baseline training

```bash
python train_baselines.py --dataset-root <dataset_root> --output-dir <baseline_output_dir>
```

To train selected models:

```bash
python train_baselines.py --dataset-root <dataset_root> --output-dir <baseline_output_dir> --models resnet18 efficientnet_b0 vit_b_16
```

## Result analysis

```bash
python analyze_baseline_results.py --output-root <baseline_output_dir>
```

## Main outputs

Training outputs:

- `class_index_mapping.csv`
- `<model>/logs/epoch_metrics.csv`
- `<model>/checkpoints/best_model.pth`
- `<model>/predictions/test_predictions.csv`
- `<model>/metrics/final_metrics.csv`
- `<model>/metrics/per_class_metrics.csv`
- `<model>/metrics/confusion_matrix_counts.csv`
- `summary/model_comparison_metrics.csv`

Analysis outputs:

- `analysis_summary/model_comparison_metrics.csv`
- `analysis_summary/model_comparison_metrics_percent.csv`
- `analysis_summary/<model>_test_predictions_detailed.csv`
- `analysis_summary/<model>_test_errors.csv`
- `analysis_figures/*.tiff`

## Notes

The released code does not contain image data, model weights, trained outputs, local paths, raw sonar files, survey locations or project-specific directory information.

The code is released for academic, non-commercial research use. Users must follow the access conditions and citation requirements of the controlled-access dataset.
