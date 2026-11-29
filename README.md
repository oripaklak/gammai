# HPGe Gamma Spectrum Processing & Generation Pipeline

## Introduction
Recent advances in data processing and machine learning have greatly improved the analysis of gamma-ray spectra. However, applying these methods directly to raw physical experiment files remains challenging. We propose this pipeline to parse raw high-purity germanium (HPGe) `.spe` files, convert them into clean `.txt` files, and compile them into a unified NumPy matrix. Finally, this project leverages deep generative models (1D Convolutional VAE and DiffWave) to learn the underlying physical distribution and generate highly realistic synthetic spectra.

## Table of Contents
- [Dataset Preparation](#dataset-preparation)
- [Requirements](#requirements)
- [Project Structure](#project-structure)
- [Data Processing Pipeline](#data-processing-pipeline)
- [Spectrum Analysis (Peaks & Isotopes)](#spectrum-analysis-peaks--isotopes)
- [Model Training](#model-training)
- [Model Inference](#model-inference)
- [Data Retrieval & Memorization Check](#data-retrieval--memorization-check)


## Dataset Preparation
The data used for this pipeline is sourced from the [IAEA Photonuclear Data Library](https://www-nds.iaea.org/idb/). 

To prepare the dataset:
1. Navigate to the link and select the **HPGe detector** option.
2. Download and unzip the provided archive.
3. Save the extracted `.spe` files under the matching folder name `IAEA_HPGe_spe` within your project's `data/` directory.

## Requirements
First, create an Anaconda environment with the required packages:
```bash
conda create --name gammai python=3.10.20 pyyaml=6.0.3 -y
conda activate gammai
```
Then, install the remaining dependencies using `pip`:
```bash
pip install -r requirements.txt
 ```

## Project Structure
Ensure your project follows this hierarchy before running the code:
```text
project_root/
+-- analyze_files/           <-- Scripts for parsing, converting, and visualizing raw experimental data (.cnf, .spe, .npy)
+-- checkpoints/             <-- Automatically generated model weights and training artifacts
+-- configs/                 <-- Centralized YAML configuration files (split into /experiments and /models)
+-- data/                    <-- Raw data folders (CTBT, IAEA, MCNP) and unified .npy matrix/scaling files
+-- models/                  <-- PyTorch model architectures (vae.py, diffwave.py)
+-- results/                 <-- Generated spectra arrays and plots organized by specific inference runs
+-- scripts/                 <-- Core execution scripts for training, inference, and latent space visualization
+-- utils/                   <-- Shared helper functions (helpers.py), metrics.py, and dataloaders (dataset.py)
|   +-- spectrum_analysis/   <-- Peak extraction, isotope identification, secondary-peak notes, intensity check
+-- wandb/                   <-- Weights & Biases local sync directories, debug logs, and crash reports
+-- README.md                <-- Project documentation
```
>**Note:** Directories like `checkpoints/`, `results/`, and `wandb/` will generate their own subfolders dynamically during training and inference).

## Data Processing Pipeline
**1. Extract and Standardize Data**
This unified script automatically detects and parses both IAEA (`.spe`) and Baq (`.cnf`) datasets. It creates standardized `spectra_txt/` (channels and counts) and `coeff_txt/` (calibration parameters) directories, while also generating a `global_calib_bounds.json` file for model normalization.

```bash
python analyze_files/extract_dataset.py
```

**2. Visualize the Dataset**
Once the data is extracted, use this script to generate both uncalibrated (channel) and calibrated (energy) plots for all valid files.

```bash
python analyze_files/plot_dataset.py
```

**3. Build and Save the Data Matrix**
Reads the standardized `.txt` files from the `spectra/` directory and compiles them into a single `.npy` matrix file for machine learning and downstream statistical analysis.

```bash
python analyze_files/create_save_data_matrix.py
```

## Spectrum Analysis (Peaks & Isotopes)
All spectrum-analysis code lives in `utils/spectrum_analysis/`:

| Module | Contents |
| --- | --- |
| `peak_extraction.py` | `extract_gamma_peaks` (Anscombe + Savitzky-Golay + `find_peaks`) and `extract_gamma_peaks_smoothed` (Mariscotti smoothed second difference + Gaussian fits) |
| `peak_io.py` | `save_extracted_peaks_to_files`, `save_extracted_peaks_to_files_smoothed` (one `.txt` report) and `load_peaks` (reads the `.txt`, or a legacy `.csv`) |
| `isotope_identification.py` | `extract_isotopes`, `load_isotope_dict` |
| `secondary_peaks.py` | One `check_*` function per phenomenon (escape, annihilation, X-ray escape, fluorescence, Compton edge, backscatter, true / gamma+X / random summing, LLD threshold, background & activation, statistical artefacts) |
| `intensity_check.py` | `check_intensity_consistency`: do peak areas follow the NuDat intensities after efficiency correction? |
| `calibration.py` | `compute_energies`, `normalize_coeffs`, `unnormalize_coeffs`, `resolve_calibration` |
| `assignment.py` | One peak -> one isotope: half-life prior (decay factor), weak lines of identified isotopes, decay-chain partners |
| `half_lives.json` | Half-life, supported half-life and decay-chain ancestors for every NuDat isotope (rebuild: `scripts/build_half_lives.py`) |
| `viewer.py` | Interactive zoomable HTML viewer (`make_spectrum_viewer`) |

**Extract peaks, identify isotopes and plot a single spectrum:**
```bash
# Savitzky-Golay version (default)
python scripts/extract_and_plot_peaks.py data/BAQ/spectra_txt/Y88-CMI2020-5cm-150321-50.txt --method savgol

# Mariscotti smoothing version
python scripts/extract_and_plot_peaks.py data/BAQ/spectra_txt/Y88-CMI2020-5cm-150321-50.txt --method smoothed --fwhm 8
```
Outputs are written to `results/extracted_peaks/<spectrum name>/<method>/`:
`<name>_peaks.txt`, `<name>_isotopes.json`, `<name>_spectrum.png` and `<name>_viewer.html`.

**Interactive viewer:** add `--gui` to open `<name>_viewer.html` in your browser (it is written on every run).
Drag or scroll to zoom, double-click to reset, hover a marker for details. Besides the located peaks it shows
*possible missed peaks* (relaxed search, >= 3 sigma in the raw counts; `--missed-sigma`) and *expected lines*
of identified isotopes that should be visible (predicted area above the detection limit) but were not located.
The file embeds plotly.js and works offline; `--viewer-cdn` makes it smaller but needs internet.

**One peak -> one isotope:** contested peaks are given to the most likely isotope, judged by how many peaks it
explains, the intensity check and its half-life. Weak NuDat lines (below the matching threshold) of an identified
isotope may claim peaks (e.g. 133Ba 160.6 keV, 0.64 %). Only decay-chain partners emitting the same line share a
peak (113Sn / 113mIn at 391.7 keV). The reasoning is written to `peak_assignment` in the JSON.
If you know the sample age, pass `--sample-age-days`; isotopes are then weighted by the decay factor
f = 2^(-t/T1/2) (the factor radprocalculator.com/Decay.aspx returns). Without it a soft prior with
`--typical-delay-days 1` is used. Use `--no-exclusive` for the old behaviour.

`<name>_isotopes.json` contains:
* `<isotope>`: matched peak energies.
* `secondary_peaks`: notes explaining peaks that are not emission lines, e.g.
  `"813.47": ["[supported] Double escape (DEP): of 1835.46 keV (88Y); expected 813.46 keV, delta = +0.01 keV."]`.
  `[supported]` = tight energy match with the expected shape; `[possible]` = looser match or needs a background / settings check.
* `peak_assignment`: for contested peaks, which isotope was chosen and why (half-lives of the rejected candidates).
* `doesn't belong to any isotopes`: peaks with no explanation at all.
* `intensity_consistency`: per isotope a `verdict`, a `consistency_score` (0-1, chi-square p-value) and a per-line table.
  Lines that NuDat says should be clearly visible but are missing lower the score.

>**Note:** The intensity check uses a generic HPGe efficiency curve by default. If you have a measured efficiency calibration, pass it as `extract_isotopes(..., efficiency=(energies_keV, efficiencies), rel_sys_unc=0.05)`.

>**Note:** Calibration coefficients are treated as raw keV coefficients unless `--bounds-path` is given, in which case they are un-normalised with that bounds file first.

## Model Training
Before training, you can calculate the baseline Fréchet Distance (FD) and Kernel Inception Distance (KID) scores to establish target metrics for your dataset.
```bash
python utils/metrics.py
```
>**Note:** Update the `data_path` variable inside `metrics.py` if your dataset is stored in a non-default location.

Both the VAE and DiffWave models are controlled entirely via their respective .yaml configuration files found in the configs/ directory.

**To train the VAE:**
```bash
python scripts/train_vae.py --exp configs/experiments/vae_base.yaml --model configs/models/vae.yaml
```

**To train the DiffWave model:**
```bash
python scripts/train_diffwave.py --exp configs/experiments/diffwave_base.yaml --model configs/models/diffwave.yaml
```

## Model Inference 
>**Important:** Before running inference, ensure the `model_path` inside your experiment YAML files points to the specific checkpoint you wish to generate from.
### VAE

**Generate synthetic spectra using:**
```bash
python scripts/inference_vae.py --exp configs/experiments/vae_base.yaml --model configs/models/vae.yaml
```

**Latent Space Visualization & Clustering:**

Generate a 2D PCA plot of the latent space with overlaid, color-coded miniature spectra. Run with default configurations (5 clusters) or customize via arguments:

```bash
# Run with default configurations and 5 clusters
python scripts/plot_latent_space.py \
    --exp configs/experiments/vae_base.yaml \
    --model configs/models/vae.yaml \
    --clusters 8
```

### Diffusion
**Generate synthetic spectra using the DiffWave model:**

```bash
python scripts/inference_diffwave.py \
    --exp configs/experiments/diffwave_Baq.yaml \
    --num_samples 200
    --sample_real_coeffs # to standard sample the coeff, omit this 
```

## Data Retrieval & Memorization Check

To verify the model generates novel data rather than memorizing the training set, `scripts/retrieval.py` calculates distance metrics between generated spectra and original `.txt` training samples to find the nearest real neighbor. It supports both standard Euclidean distance and structural 1D SIFT (Bag-of-Words with Chi-Square distance).

**Run Retrieval Analysis (Euclidean Metric):**

```bash
python scripts/retrieval.py \
  --dir results/YOUR_RUN_NAME/YOUR_TIMESTAMP_FOLDER \
  --metric euclidean \
  --calib_weight 5000

```

**Run Retrieval Analysis (1D SIFT Metric):**

```bash
python scripts/retrieval.py \
  --dir results/YOUR_RUN_NAME/YOUR_TIMESTAMP_FOLDER \
  --metric cosine \
  --n_clusters 64 \
  --calib_weight 0.02

```

> **Note:** When using `--metric sift`, trained codebooks are cached automatically in `data/codebooks/` based on your experiment's dataset name (e.g., `sift_codebook_<dataset_name>_k64.pkl`) to avoid redundant training on subsequent runs.

**Key Arguments:**

* `--dir`: Path to the inference output directory containing `all_*_samples.npy`.
* `--metric`: Distance metric to use (`euclidean` or `sift` or `cosine`). Default is `cosine`.
* `--n_clusters`: Number of visual words for the SIFT codebook (used only with `--metric sift`). Default is `64`.
* `--calib_weight`: Relative weight of calibration coefficient distance compared to shape distance. Default is `0`.