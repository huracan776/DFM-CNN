# Nanoplastics Analysis, Simulation, and Classification

This repository contains two primary parts:

- Particle color simulation from scattering spectra, including Gaussian peak fitting and RGB color synthesis via tristimulus functions.
- A computer vision and deep learning pipeline for single-particle detection, dataset preparation, model training, and inference.

## Folder Structure

- `particle_color_simulation/`
  - `analyze_particle_spectra.py`: Fits Gaussian peaks to scattering spectra and converts them to RGB colors using tristimulus functions.
  - `scattering_spectrum_rgb.py`: Utilities to convert Gaussian spectra to RGB via tristimulus integration.
  - `peak_fitting_gui_simple.py`: GUI for manual double-peak fitting for the 300 nm spectrum when automatic single-peak fitting is insufficient.
- `crop_annotate.py`: Image preprocessing, contour detection, non-maximum suppression, single-particle extraction, and annotation.
- `error_rate_analyzer.py`: Computes the classification error rate for contour detection with configurable thresholds; saves analysis CSVs.
- `particle_concentration_converter.py`: Converts DFM particle counts to mass concentration, and mass concentration to particle concentration; includes PSNP size-specific log-linear relationships.
- `model_architecture.py`: A collection of model architectures (SmallerVGGNet, VGG16, ResNet50, ResNet18, MobileNetV2).
- `train.py`: Training script for classification on pre-saved numpy datasets (`traindata.npy`, `trainlabel.npy`).
- `test.py`: Inference script on test datasets (`testimg.npy`, `testimglabel.npy`).

## Particle Color Simulation

- The workflow fits Gaussian peaks to the experimental scattering spectrum and then maps these Gaussians to RGB colors via tristimulus functions (e.g., integrating against standard color matching functions).
- Use `analyze_particle_spectra.py` to:
  - Fit peaks (single or multiple, depending on spectrum).
  - Convert fitted Gaussians to RGB colors to visualize expected particle colors under visible light.

### Manual Double-Peak Fitting for 300 nm

- `particle_color_simulation/peak_fitting_gui_simple.py` provides a Tkinter GUI specifically for the 300 nm spectrum.
- The 300 nm scattering profile can be non-ideal and not well-fitted by a single Gaussian; this GUI lets you:
  - Adjust two Gaussian peaks (center, FWHM, relative amplitude).
  - Preview the original spectrum, individual peaks, and the fitted sum.
  - Save fitting results as JSON.
  - Apply chosen parameters back to `analyze_particle_spectra.py` for scripted analysis.

Notes:

- The GUI reads `spectrum_data/300.txt` (comma-separated wavelength and intensity).
- RGB color synthesis and brightness estimation leverage `scattering_spectrum_rgb.py`.

## Contour Detection Error Analysis

- `error_rate_analyzer.py` evaluates contour-based particle detection:
  - Scans a range of thresholds.
  - Measures shape metrics (area, circularity, aspect ratio, solidity, extent).
  - Classifies particles according to configurable criteria.
  - Reports error rates and saves detailed results to `classification_error_analysis.csv` and summary to `error_rate_summary.csv`.
- Intended to help tune segmentation thresholds and understand misclassification causes in contour detection.

## Particle–Concentration Converters

- `particle_concentration_converter.py` handles two conversions:
  1. Particle count → Mass concentration (`ng/mL`) via log-linear relations fitted for PSNP sizes:
     - 200 nm: `log(y) = 0.9833 * log(x) + 0.7723`
     - 300 nm: `log(y) = 0.9989 * log(x) + 0.4622`
     - 400 nm: `log(y) = 0.9993 * log(x) + 0.2414`
     - Where `y` is particle count and `x` is mass concentration.
  2. Mass concentration (`mg/mL`) → Particle concentration (`particles/mL`) based on spherical particle mass:
     - `m_single = (4/3) * π * r^3 * ρ`
     - `n = m_total / m_single`, with `r` in cm and `ρ` in g/cm³.
- Also provides verification routines to back-calculate and check consistency.

## Image Preprocessing and Dataset Creation

- `crop_annotate.py`:
  - Loads an image (e.g., `sample/1.tif`), applies CLAHE for contrast enhancement, then adaptive thresholding.
  - Detects contours, filters by area, and applies Non-Maximum Suppression to remove overlapping boxes.
  - Extracts per-particle images to `particle_images/` (default `96x96`) and saves:
    - Annotated image: `particle_images_annotated.png`.
    - Coordinates file: `particle_images_coordinates.txt` (normalized center/width/height per particle).
  - Useful for building the dataset for training downstream classifiers.

## Model Architectures

- `model_architecture.py` includes:
  - `SmallerVGGNet`: Compact CNN used by default in `train.py`.
  - `VGG16`: Classic deep CNN architecture.
  - `ResNet50`, `ResNet18`: Residual networks with bottleneck/basic blocks.
  - `MobileNetV2`: Efficient inverted residual network with depthwise separable convolutions.

## Training

- `train.py`:
  - Expects `traindata.npy` and `trainlabel.npy` (N x H x W x C and one-hot labels).
  - Uses data augmentation (`ImageDataGenerator`) and trains a `SmallerVGGNet` with `classes=3` and input size `96x96x3`.
  - Saves the model to `pokedex.model`.
  - Writes predictions on validation data to `validation_predictions.npy`.
  - Persists training curves to text files: `train_loss.txt`, `val_loss.txt`, `train_acc.txt`, `val_acc.txt`.
  - TensorBoard logs go to `logs/`.

Note:

- Ensure the `classes` value matches your label dimensionality. Adjust `classes` in `train.py` if your dataset uses more categories.

## Inference (Testing)

- `test.py`:
  - Loads `pokedex.model`, predicts `testimg.npy`, saves `testproba.npy`.
  - Computes simple predicted class counts and compares them to `testimglabel.npy`.
  - Optional confusion matrix plotting is present but commented out.

## Setup

Dependencies (Python 3.8+ recommended):

- `numpy`
- `opencv-python`
- `matplotlib`
- `scikit-learn`
- `pandas`
- `scikit-image`
- `imutils`
- `tensorflow` (2.x)
- `keras` (if using standalone Keras imports)
- `tkinter` (ships with most Python distributions on Windows)

Install (example):
