# 车险纯保费预测：基于多任务学习的可解释神经可加模型

本仓库对应本科毕业论文《车险纯保费预测——基于多任务学习的可解释神经可加模型》的代码整理版。项目围绕法国车险公开数据 `freMTPL` 展开，比较了 GLM、GBM、单任务 NAM 与多任务 MTL-NAM 在纯保费预测中的表现，并保留了形状函数与 SHAP 可解释性分析所需的代码。

## 项目目标

- 以 `Claim Frequency × Claim Severity = Pure Premium` 为主线完成建模。
- 在相同数据框架下比较传统精算模型与可解释深度学习模型。
- 输出可审计的特征边际效应、特征重要性与 SHAP 解释结果。

## 仓库中保留的内容

- Python 版 NAM 与 MTL-NAM 源码。
- R 版 GLM 与 GBM 基线模型。
- 运行模型所需的处理后数据 `data/processed/freMTPL2_prepared.csv`。
- 论文插图的 LaTeX/TikZ 源码。
- 少量用于数据整理和实验记录的 notebook / 脚本。

生成型文件如模型权重、交叉验证输出、论文成稿、Excel 汇总、IDE 配置和 LaTeX 编译垃圾文件，不作为 GitHub 发布内容，已通过 `.gitignore` 排除。

## 目录结构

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
```

## 数据说明

主模型直接读取：

```text
data/processed/freMTPL2_prepared.csv
```

该文件已经包含本文实验需要的核心字段，例如：

- `IDpol`
- `ClaimNb`
- `Exposure`
- `TotalClaimAmount`
- `Frequency`
- `Severity`
- `frac`：6 折交叉验证折号

当前发布版本默认保留处理后的建模数据，方便直接复现实验；原始 `freMTPL` 数据提取文件不再作为 GitHub 默认上传内容。如果你后续想公开原始数据，请先确认原始数据的再分发许可。

## 环境依赖

### Python

建议使用 Python 3.10 及以上版本：

```bash
python -m pip install -r requirements.txt
```

主要依赖包括：

- `numpy`
- `pandas`
- `scikit-learn`
- `statsmodels`
- `xgboost`
- `torch`
- `matplotlib`
- `shap`

### R

R 基线脚本会按需调用以下包：

- `readr`
- `dplyr`
- `purrr`
- `tidyverse`
- `ggplot2`
- `progress`
- `gbm`

如果本机尚未安装，可在 R 中手动安装：

```r
install.packages(c("readr", "dplyr", "purrr", "tidyverse", "ggplot2", "progress", "gbm"))
```

## 快速开始

### 1. 运行 NAM 基线

首次运行建议跳过 SHAP，并显式指定 CPU，避免因为没有 CUDA 或没有额外依赖而报错：

```bash
python py_models/nam/run_nam.py --device cpu --no_shap
```

### 2. 运行 MTL-NAM

```bash
python py_models/mtl-nam/run_mtl_nam.py --device cpu --no_shap
```

### 3. 运行 R 基线

GLM：

```bash
Rscript r_models/glm.R
```

GBM 固定参数版：

```bash
Rscript r_models/GBM_fixed.R
```

GBM 完整版（更重，适合进一步调参与分析）：

```bash
Rscript r_models/GBM.R
```

## 输出位置

模型运行后会自动在以下目录生成结果：

- `py_models/outputs_nam/`
- `py_models/outputs_mtl-nam/`
- `r_models/outputs/`

这些目录中的内容包括：

- OOF 预测结果
- 交叉验证指标
- 形状函数图
- SHAP 图
- 模型权重与运行配置

它们默认不进入 Git 仓库。

## GitHub 发布建议

建议上传：

- `data/processed/freMTPL2_prepared.csv`
- `docs/*.tex`
- `notebooks/FreqSev_predict.ipynb`
- `notebooks/freMTPLfreq_data.R`
- `py_models/nam/*.py`
- `py_models/mtl-nam/*.py`
- `r_models/*.R`
- `requirements.txt`
- `README.md`

建议不上传：

- `.idea/`、`.vscode/`
- `output/`、`results/`
- `py_models/outputs_*`
- `r_models/outputs/`
- `r_models/gbm/*.RData`
- `r_models/glm/*.rds`
- `*.pt`
- `docs/*.log`、`docs/*.aux`、`docs/*.pdf`
- 论文成稿、Word 交付文件、Excel 汇总件

## 说明

- 本仓库更适合做“论文代码与实验复现仓库”，而不是“所有中间过程文件的大杂烩”。
- 若后续准备正式公开，建议在仓库首页附上论文题目、作者、年份和学校信息。
- 如果你后面希望把仓库进一步打磨成公开开源项目，下一步最值得做的是补一个真正的数据预处理脚本，把 `data/raw -> data/processed` 这一步也完全代码化。

## License

本仓库代码采用 `MIT License` 发布，详见根目录下的 `LICENSE` 文件。

注意：

- `LICENSE` 适用于本仓库中的代码与我整理后提交的文本说明。
- 数据文件，尤其是 `freMTPL` 相关数据及其处理版本，可能受到原始数据来源或再分发条款约束；如需进一步公开传播，请以原始数据许可为准。
