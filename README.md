# SRNR: MRI Super-Resolution with Noisy High-Resolution References

This repository accompanies the manuscript **“SRNR: Deep learning-based MRI Super-Resolution using Noisy high-resolution Reference data.”**

**SRNR** is a training paradigm that extends the Noise2Noise principle to MRI super-resolution. Instead of requiring clean, high-SNR references, SRNR trains a super-resolution network using noisy high-resolution targets. Under the assumption that target noise is zero-mean and statistically independent of the low-resolution input, optimization with an L2 loss remains statistically equivalent to training against the underlying noise-free high-resolution image.

The study evaluates SRNR using controlled simulation experiments and clinically acquired pediatric brain MRI. In addition to image-similarity measurements, the evaluation includes downstream tissue segmentation and cortical surface reconstruction. Across the reported experiments, networks trained with noisy high-resolution references recover fine anatomical structure and produce super-resolved volumes that closely match high-resolution references.

This repository provides a compact, reproducible simulation demo configured for a training-target noise level of **σ = 0.4**, together with example data, a pretrained checkpoint, inference code, and evaluation scripts.

## Method and Manuscript Figures

### Figure 1. Modified 3D U-Net with Residual Learning

![Figure 1 — SRNR network architecture](docs/figures/figure1.png)

*Figure 1 (corresponding to manuscript Fig. 2). Neural network architecture. A modified 3D U-Net (MU-Net) composed of 3D convolutional layers, ReLU activations, and skip connections, with max-pooling and up-sampling layers removed to better preserve spatial details, is adopted. MU-Net predicts the residual between the up-sampled low-resolution image volume and the target high-resolution image volume. The final output is obtained by adding the predicted residual back to the input image volume.*

The SRNR paradigm is not tied to this particular architecture. The implementation in this repository uses MU-Net without resolution-altering operations, allowing the network to preserve spatial detail while learning the residual between the upsampled input and the high-resolution target.

### Figure 2. Robustness to Training-Target Noise

![Figure 2 — Simulation experiments across training-target noise levels](docs/figures/figure2.png)

*Figure 2 (corresponding to manuscript Fig. 3). Simulation experiments across training-target noise levels. Exemplar coronal slices from a representative participant in the independent test set from the publicly available Calgary Preschool MRI Dataset show the ground-truth high-resolution image volume (a, i), the up-sampled low-resolution input (a, ii), the super-resolved prediction from a neural network trained using noise-free high-resolution references (a, iii; 0.0σ), and SRNR predictions from networks trained using simulated noisy high-resolution references (a, iv–vii; noise standard deviations of 0.2σ, 0.4σ, 0.8σ, and 1.6σ, respectively, where σ denotes the standard deviation of voxel intensities within the brain mask). Enlarged views of the region of interest indicated by the red box are shown for clarity (b). Whole-brain difference maps (c) and corresponding enlarged views (d) depict the voxel-wise differences between the up-sampled or super-resolved image volumes and the ground truth. The whole-brain mean absolute error (MAE), peak signal-to-noise ratio (PSNR), and structural similarity index (SSIM) for the exemplar participant are reported to quantify image similarity.*

The simulation results illustrate that SRNR substantially improves the upsampled low-resolution input and remains robust as noise in the high-resolution training references increases. The predicted volumes retain sharper tissue boundaries and show little structured anatomical information in the residual maps relative to the ground truth.

## Highlights

- 3D modified U-Net–style architecture without pooling or spatial downsampling
- Residual learning from an upsampled low-resolution input
- Brain-mask-weighted mean squared error
- Patch-based training and inference with `96 × 96 × 96` voxel blocks
- NIfTI input and output support
- Evaluation with MAE, PSNR, and SSIM
- Pretrained example checkpoint for `σ = 0.4`

## Repository Structure

```text
SRNR/
├── train.py                         # Model training
├── apply.py                         # Inference and qualitative visualization
├── munet.py                         # 3D network definition
├── utils.py                         # Normalization, block handling, and masked losses
├── environment.yml                  # Recommended reproducible environment
├── environment-39tf.yml             # Full export of the original 39tf environment
├── docs/
│   └── figures/
│       ├── figure1.png               # MU-Net residual architecture
│       └── figure2.png               # Training-target noise simulation results
├── data/
│   ├── train/                       # Clean HR images and brain masks
│   └── test/
├── data_noise/
│   ├── train/                       # Noisy HR training targets
│   └── test/                        # Noisy HR test images
├── data_ups/
│   ├── train/                       # Upsampled LR training inputs
│   └── test/                        # Upsampled LR test inputs
├── srnoise/
│   ├── srnoise_0.4_ep50.h5.xz       # Losslessly compressed pretrained model
│   └── srnoise_0.4_ep50.mat         # Training and validation loss history
├── pred/
│   └── pred-srnoise-0.4/            # Reconstructed NIfTI volumes
└── plot/
    ├── 1_compute_metrics_new.py     # Quantitative evaluation
    └── 2_plot_box_colored.py        # Boxplot generation
```

## Installation

The recommended environment is derived from `/home/zmy/miniconda3/envs/39tf` and is provided in `environment.yml`. It uses Python 3.9, TensorFlow/Keras 2.6, CUDA Toolkit 11.3, and cuDNN 8.2. It also includes `scikit-image`, which is required by the evaluation script but was absent from the original environment.

Create and activate the environment with:

```bash
conda env create -f environment.yml
conda activate srnr
```

Verify the installation:

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

An NVIDIA driver compatible with CUDA 11.3 is required for GPU execution. TensorFlow can also run on CPU when no GPU is available, although training will be substantially slower.

### Original 39tf Environment Snapshot

`environment-39tf.yml` is the complete `conda env export --no-builds` snapshot of the source environment. The machine-specific `prefix` entry has been removed so that the file can be reused on another Linux system:

```bash
conda env create -f environment-39tf.yml
conda activate 39tf
```

Use `environment.yml` for a new installation. Use `environment-39tf.yml` when the full historical package set is needed for auditing or exact reproduction. The full snapshot is larger, may take longer to resolve, and does not include `scikit-image`.

## Data Organization

All images belonging to one scan must use the same subject/run prefix. For example:

```text
data/train/sub-10021_run-03_brain.nii.gz
data/train/sub-10021_run-03_brain_mask.nii.gz
data_noise/train/sub-10021_run-03_brain_0.4.nii.gz
data_ups/train/sub-10021_run-03_brain_ups.nii.gz
```

The same naming convention is used in the `test` directories.

| Location | Expected content |
| --- | --- |
| `data/{train,test}` | Clean high-resolution brain images and binary brain masks |
| `data_noise/{train,test}` | Noisy high-resolution images named with the noise level |
| `data_ups/{train,test}` | Low-resolution images resampled to the high-resolution grid |

Input images, targets, and masks must have matching array shapes and spatial alignment. The brain mask must contain at least one nonzero voxel.

## Quick Start

Run all commands from the repository root.

### Inference with the Included Checkpoint

The repository includes the losslessly compressed checkpoint `srnoise/srnoise_0.4_ep50.h5.xz`. `apply.py` automatically decompresses it to a temporary file before loading, so no manual extraction is required. To reconstruct the test images:

```bash
python apply.py --gpu 0
```

Use the physical GPU index available on your system. If `--gpu` is omitted, the script respects the existing `CUDA_VISIBLE_DEVICES` setting.

Predictions are written to:

```text
pred/pred-srnoise-0.4/
├── <subject>_srnoise_0.4.nii.gz
└── <subject>_srnoise_0.4.png
```

The NIfTI file contains the reconstructed volume. The PNG file compares the upsampled input, prediction, noisy high-resolution image, and prediction difference for a representative block.

### Train the Model

```bash
python train.py --gpu 0
```

The default configuration uses:

- noise level: `σ = 0.4`
- epochs: `50`
- batch size: `1`
- block size: `96 × 96 × 96`
- base filters: `64`
- validation fraction: `20%`
- random seed: `41`

The best checkpoint and the training history are saved under `srnoise/`.

For a quick end-to-end training smoke test:

```bash
python train.py \
  --gpu 0 \
  --epochs 1 \
  --block-size 32 \
  --filters 4 \
  --max-subjects 1 \
  --max-blocks 4 \
  --model-dir /tmp/srnr-smoke \
  --no-summary
```

This command performs real forward and backward passes while using much less memory than the full training configuration.

### Evaluate Predictions

Calculate MAE, PSNR, and SSIM for the upsampled inputs and model predictions:

```bash
python plot/1_compute_metrics_new.py
```

CSV files are written to `plot/results/`:

```text
metrics_pred_vs_gt.csv
metrics_pred_vs_pred0.csv
summary_pred_vs_gt.csv
summary_pred_vs_pred0.csv
```

Files related to `pred-srnoise-0.0` are generated only when a corresponding baseline prediction directory is present.

To generate the boxplot figure:

```bash
python plot/2_plot_box_colored.py
```

The figure is saved as `plot/results/fig2.svg`. Use `--add-significance` only when the manuscript-specific significance annotation is appropriate. The plotting ranges are figure-specific and should be adjusted when using a different dataset.

## Configuration

Training and inference options are available from the command line:

```bash
python train.py --help
python apply.py --help
python plot/2_plot_box_colored.py --help
```

- Use `--gpu INDEX` to expose one physical GPU.
- Use `CUDA_VISIBLE_DEVICES=-1 python apply.py` for CPU-only inference.
- Set `--noise-sigma` and `--epoch` to match the desired checkpoint.
- Set `--root`, `--model-dir`, or `--output-dir` when using a non-default directory layout.
- If the noise level changes, provide matching files in `data_noise/` and use the same value in checkpoint and prediction directory names.

## Method Overview

Each image is standardized using the mean and standard deviation inside its brain mask. The normalized volume is divided into overlapping 3D blocks covering the brain. The network predicts a residual image, which is added to the normalized upsampled input. During training, the loss is evaluated only inside the brain mask. During inference, overlapping predictions are averaged, masked, transformed back to the original intensity scale, and saved as a NIfTI volume.

## Notes

- The training validation split is performed at the extracted-block level, not at the subject level.
- The supplied model is specific to the included `σ = 0.4` configuration.
- Data preprocessing must preserve voxel-wise correspondence among the clean image, noisy image, upsampled input, and brain mask.
- No license file is currently included. Please obtain permission from the project owners before redistribution or reuse.
