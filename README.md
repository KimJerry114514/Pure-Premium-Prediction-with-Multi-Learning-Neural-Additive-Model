````markdown
# Auto Insurance Pure Premium Prediction: Interpretable Neural Additive Models with Multi-Task Learning

This repository contains the cleaned and reorganized codebase for my undergraduate thesis, *Auto Insurance Pure Premium Prediction: Interpretable Neural Additive Models with Multi-Task Learning*.

The project uses the publicly available French motor insurance dataset `freMTPL` and compares the performance of GLM, GBM, single-task NAM, and multi-task MTL-NAM models for pure premium prediction. It also includes the code required for shape-function visualization and SHAP-based interpretability analysis.

## Project Objectives

- Model pure premium through the relationship:

  `Claim Frequency × Claim Severity = Pure Premium`

- Compare traditional actuarial models with interpretable deep learning models under a consistent data-processing framework.
- Produce auditable feature-level marginal effects, feature-importance measures, and SHAP-based explanations.

## Repository Contents

- Python implementations of NAM and MTL-NAM.
- R implementations of the GLM and GBM baseline models.
- The processed dataset required to run the models: `data/processed/freMTPL2_prepared.csv`.
- LaTeX/TikZ source files for figures used in the thesis.
- A small number of notebooks and scripts used for data preparation and experiment tracking.

Generated artifacts—including model weights, cross-validation outputs, the final thesis document, Excel summaries, IDE configuration files, and LaTeX compilation files—are excluded from the GitHub repository through `.gitignore`.

## Directory Structure

```text
pure_premium_mtl_nam/
├── data/
│   └── processed/
│       └── freMTPL2_prepared.csv
├── docs/
│   ├── continuous_feature_subnetwork.tex
│   ├── nam_architecture.tex
│   └── mtl_nam_architecture.tex
├── notebooks/
│   ├── freMTPLfreq_data.R
│   └── FreqSev_predict.ipynb
├── py_models/
│   ├── nam/
│   └── mtl-nam/
├── r_models/
│   ├── Functions.R
│   ├── glm.R
│   ├── GBM.R
│   └── GBM_fixed.R
├── requirements.txt
└── README.md
````

## Data Description

The main models read data directly from:

```text
data/processed/freMTPL2_prepared.csv
```

This file contains the core variables required for the experiments, including:

* `IDpol`
* `ClaimNb`
* `Exposure`
* `TotalClaimAmount`
* `Frequency`
* `Severity`
* `frac`: fold assignment for six-fold cross-validation

The current release includes the processed modeling dataset by default so that the experiments can be reproduced directly.

The original `freMTPL` data-extraction files are not included in the default GitHub release. Before publishing or redistributing the original data, please verify that redistribution is permitted under the dataset's license.

## Environment and Dependencies

### Python

Python 3.10 or later is recommended:

```bash
python -m pip install -r requirements.txt
```

The main dependencies include:

* `numpy`
* `pandas`
* `scikit-learn`
* `statsmodels`
* `xgboost`
* `torch`
* `matplotlib`
* `shap`

### R

The R baseline scripts use the following packages:

* `readr`
* `dplyr`
* `purrr`
* `tidyverse`
* `ggplot2`
* `progress`
* `gbm`

If these packages are not already installed, install them manually in R:

```r
install.packages(c("readr", "dplyr", "purrr", "tidyverse", "ggplot2", "progress", "gbm"))
```

## Quick Start

### 1. Run the NAM Baseline

For the first run, it is recommended to disable SHAP analysis and explicitly use the CPU to avoid errors caused by unavailable CUDA support or optional dependencies:

```bash
python py_models/nam/run_nam.py --device cpu --no_shap
```

### 2. Run MTL-NAM

```bash
python py_models/mtl-nam/run_mtl_nam.py --device cpu --no_shap
```

### 3. Run the R Baselines

GLM:

```bash
Rscript r_models/glm.R
```

GBM with fixed hyperparameters:

```bash
Rscript r_models/GBM_fixed.R
```

Full GBM version, intended for additional tuning and analysis:

```bash
Rscript r_models/GBM.R
```

## Output Directories

After the models are executed, results are automatically generated in the following directories:

* `py_models/outputs_nam/`
* `py_models/outputs_mtl-nam/`
* `r_models/outputs/`

The generated outputs may include:

* Out-of-fold predictions
* Cross-validation metrics
* Shape-function plots
* SHAP plots
* Model weights
* Run configurations

## License

The source code in this repository is released under the MIT License. See the `LICENSE` file in the repository root for details.

```
```
