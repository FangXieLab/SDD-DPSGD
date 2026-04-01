
# Step-wise Dual Dynamic DPSGD (SDD-DPSGD)

This repository contains the official PyTorch implementation for the paper: "Step-wise Dual Dynamic DPSGD: Enhancing Performance on Imbalanced Medical Datasets with Differential Privacy" by Xiaobo Huang and Fang Xie.

## Abstract
The application of differential privacy in deep learning often leads to significant performance degradation on class-imbalanced medical datasets. Methods such as adding noise to gradients are effective on large, balanced datasets but perform poorly on small, imbalanced medical datasets like HAM10000 and ISIC2019. Standard DPSGD methods cause the fragile gradients from few-shot classes to be clipped excessively, while majority classes dominate the learning process, leading the model to fall into suboptimal solutions early.

To address this issue, we propose SDD-DPSGD, which uses a step-wise dynamic exponential scheduling mechanism for noise and clipping thresholds to preserve gradient information. Our approach relies on a dual-schedule:
Exponentially Increasing Steps for Noise Multiplier: Starts with low noise to protect fragile minority class gradients and establish unbiased features.
Exponentially Decaying Steps for Clipping Threshold: Starts with a high threshold that decays to track naturally shrinking gradients, avoiding excessive truncation.

## Requirements & Installation
Create a virtual environment and install the required dependencies. Our implementation utilizes PyTorch and the Opacus library for differential privacy.

```bash
# Create and activate a conda environment
conda create -n sdd-dpsgd python=3.8
conda activate sdd-dpsgd

# Install dependencies
pip install torch torchvision pandas scikit-learn opacus matplotlib Pillow
```

## 📂 Data Preparation

### 1. HAM10000 Dataset
Download the HAM10000 dataset and ensure the images and metadata CSV are placed in the following directory structure:
```text
./data/HAM10000/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/  # Put all .jpg files here or in subfolders
└── HAM10000_images_part_2/
```

### 2. ISIC 2019 Dataset
Download the ISIC 2019 dataset. You can specify the dataset paths via command-line arguments. By default, the script looks for:
* **Image Directory:** `--data_dir`
* **Ground Truth CSV:** `--ground_truth_path`
* **Metadata CSV:** `--metadata_path`

## Running the Code

Our code maps the theoretical variables from the paper to the following `argparse` arguments:
* $\epsilon$ **(Privacy Budget):** `--eps` (e.g., 3, 8, 16) 
* $\delta$ **(Relaxation Bound):** `--delta` (Default: $10^{-3}$) 
* $\beta$ **(Noise Step Ratio):** `--R` (Default: 0.8) 
* $\gamma$ **(Step Increment Parameter):** `--qR` (Default: 0.9) 
* $a$ **(Clipping Decay Parameter):** `--a` (Empirically Optimal: 0.6) 
* $n$ **(Total Scheduling Stages):** `--numOfstep` (Theoretically Optimal: 3)

---

### Experiments on HAM10000

**1. Proposed Method: SDD-DPSGD (Best Performance)**
Run our proposed method using the empirically optimal parameters derived in the paper ($\beta=0.8$, $\gamma=0.9$, $n=3$, $a=0.6$).
```bash
python DPHAM10000.py --dataset HAM10000 --Method SDD-DPSGD --eps 3 --delta 1e-3 --R 0.8 --qR 0.9 --numOfstep 3 --a 0.6
python DPHAM10000.py --dataset HAM10000 --Method SDD-DPSGD --eps 8 --delta 1e-3 --R 0.8 --qR 0.9 --numOfstep 3 --a 0.6
python DPHAM10000.py --dataset HAM10000 --Method SDD-DPSGD --eps 16 --delta 1e-3 --R 0.8 --qR 0.9 --numOfstep 3 --a 0.6
```

**2. Standard DP-SGD**
```bash
python DPHAM10000.py --dataset HAM10000 --Method DPSGD --eps 3 --delta 1e-3
```

**3. Auto-DPSGD-L**
```bash
python DPHAM10000.py --dataset HAM10000 --Method Auto-DPSGD-L --eps 3 --delta 1e-3
```

**4. Auto-DPSGD-S**
```bash
python DPHAM10000.py --dataset HAM10000 --Method Auto-DPSGD-S --eps 3 --delta 1e-3 --R 0.8
```

---

### Experiments on ISIC 2019
*(Note: Update the paths to point to your local ISIC 2019 dataset folder).*

**1. Proposed Method: SDD-DPSGD**
```bash
python DPISIC2019.py \
    --Method SDD-DPSGD \
    --eps 3 \
    --R 0.8 \
    --qR 0.9 \
    --numOfstep 3 \
    --a 0.6 \
    --data_dir /path/to/ISIC_2019_Training_Input \
    --ground_truth_path /path/to/ISIC_2019_Training_GroundTruth.csv \
    --metadata_path /path/to/ISIC_2019_Training_Metadata.csv
```

**2. Standard DP-SGD**
```bash
python DPISIC2019.py \
    --Method DPSGD \
    --eps 3 \
    --data_dir /path/to/ISIC_2019_Training_Input \
    --ground_truth_path /path/to/ISIC_2019_Training_GroundTruth.csv \
    --metadata_path /path/to/ISIC_2019_Training_Metadata.csv
```

## Logging in Background
For long-running experiments on remote servers, we recommend using `nohup`:
```bash
nohup python -u DPHAM10000.py --Method SDD-DPSGD --eps 3 --R 0.8 --qR 0.9 --a 0.6 --numOfstep 3 > logs/sdd_ham10000_eps3.log 2>&1 &
```

## Citation
If you find this code or our proposed SDD-DPSGD algorithm useful in your research, please consider citing our paper:
```bibtex
@article{huang2026sdd,
  title={Step-wise Dual Dynamic DPSGD: Enhancing Performance on Imbalanced Medical Datasets with Differential Privacy},
  author={Huang, Xiaobo and Xie, Fang},
  journal={arXiv},
  year={2026}
}
```
```