# SN-Fusion: A Semi-Smooth Newton-Based Multi-Focus Image Fusion Network

[![IEEE TCSVT](https://img.shields.io/badge/IEEE%20TCSVT-2026-00629B.svg)](https://doi.org/10.1109/TCSVT.2026.3760414)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **"SN-Fusion: A Semi-Smooth Newton-Based Multi-Focus Image Fusion Network"**, published in *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT)*, 2026.

**Authors:** Huangxing Lin, Rongrong Ma, Cheng Wang, Yingying Wang, Xinghao Ding  
**Paper:** [IEEE Xplore (DOI: 10.1109/TCSVT.2026.3760414)](https://doi.org/10.1109/TCSVT.2026.3760414)

## Abstract

Multi-focus image fusion (MFIF) aims to reconstruct an all-in-focus image from multiple source images acquired at different focal planes. However, existing deep learning methods predominantly rely on purely data-driven paradigms, which leads to limited interpretability and unstable fusion performance under complex defocus conditions. To resolve these challenges, we propose SN-Fusion, a second-order deep unfolding framework derived from a non-smooth variational formulation. Specifically, an improved semi-smooth Newton algorithm is developed to solve this multi-focus variational problem, enabling learnable modeling of defocus degradation within a physics-inspired framework. Furthermore, physics-inspired learnable edge operators are integrated as boundary-aware structural priors to preserve focused structures and suppress defocus artifacts during optimization. By unfolding the second-order scheme into a stage-wise network, SN-Fusion preserves the curvature-aware structure of the ISN update and achieves high reconstruction quality within six interpretable stages. Extensive experiments across the MFI-WHU, Real-MFF, Lytro, and Low-Light Multi-Focus benchmarks demonstrate that SN-Fusion achieves superior overall performance across most metrics and datasets, yielding peak signal-to-noise ratio gains of 1.59 dB on MFI-WHU and 2.10 dB on Real-MFF while outperforming existing approaches across diverse no-reference metrics.

## Installation

Requirements: Python >= 3.9, PyTorch >= 2.0.1, CUDA >= 11.8 (NCCL is required for multi-GPU DDP training).

```bash
git clone https://github.com/dingyunzheng/SN-Fusion.git
cd SN-Fusion

conda create -n sn-fusion python=3.10 -y
conda activate sn-fusion

# Install PyTorch matching your CUDA version: https://pytorch.org/get-started/locally/
pip install torch torchvision
pip install -r requirements.txt
```

## Dataset Preparation

Prepare each dataset split with paired source folders (`focus1/` & `focus2/`, or `source_1/` & `source_2/`). A `target/` folder is required for training and optional for validation/testing (when present, PSNR and SSIM are computed automatically). Supported image formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`.

```text
data/
├── train/
│   ├── focus1/       # or source_1/
│   ├── focus2/       # or source_2/
│   └── target/
├── val/
│   ├── focus1/
│   ├── focus2/
│   └── target/       # optional
└── test/
    ├── focus1/
    ├── focus2/
    └── target/       # optional
```

Before running training or evaluation, set `datasets.train.path`, `datasets.val.path`, and `datasets.test.path` in `configs/default.yml` to your local dataset paths. Network hyperparameters are defined in `configs/model/deepsn_net_s.yml`.

## Training

**Single-GPU training:**

```bash
python main.py --config configs/default.yml -c 0 -m train -r
```

**Multi-GPU DDP training** (e.g., GPUs 0 and 1):

```bash
python main.py --config configs/default.yml -c 0,1 -m train -r
```

**Resume from a checkpoint:**

```bash
python main.py --config configs/default.yml -c 0 -m train -r -p path/to/checkpoint.pth
```

With `-r` enabled, training logs, TensorBoard events, and checkpoints (`model_current.pth`, `model<iter>.pth`) are saved to `Recode/Train-<Version>-<MMDD-HHMMSS>/`. You can also launch training via `scripts/train.sh`.

## Testing & Inference

**Evaluate on a test dataset:**

```bash
python main.py --config configs/default.yml -c 0 -m test -r -p path/to/checkpoint.pth
```

Fused test images are saved to `Recode/Test-<Version>-<iter>/Test/` when `-r` is enabled. A reference launch script is also available in `scripts/test.sh`.

**Fuse a single image pair:**

```bash
python main.py --config configs/default.yml -c 0 -m single_test -p path/to/checkpoint.pth -i path/to/focus1.png,path/to/focus2.png
```

The fused image is saved next to the first input image as `<focus1>_<focus2>_fused.png`.

### Arguments

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--config` | `configs/default.yml` | Path to the YAML configuration file |
| `-c`, `--cuda` | `0` | GPU ID(s), comma-separated for multi-GPU DDP |
| `-m`, `--mode` | `train` | Run mode: `train`, `test`, or `single_test` |
| `-p`, `--path` | `None` | Checkpoint path (`.pth`) for resuming or testing |
| `-i`, `--image` | `None` | Two comma-separated image paths (`img1,img2`) for `single_test` |
| `-r`, `--recode` | `False` | Save logs, checkpoints, and fused outputs under `Recode/` |

## Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@article{lin2026snfusion,
  author  = {Lin, Huangxing and Ma, Rongrong and Wang, Cheng and Wang, Yingying and Ding, Xinghao},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  title   = {SN-Fusion: A Semi-Smooth Newton-Based Multi-Focus Image Fusion Network},
  year    = {2026},
  doi     = {10.1109/TCSVT.2026.3760414}
}
```

## Acknowledgements

This codebase builds upon [DeepSN-Net](https://github.com/pandazcx/DeepSN-Net) and [BasicSR](https://github.com/XPixelGroup/BasicSR).

## License

This project is licensed under the [MIT License](LICENSE).