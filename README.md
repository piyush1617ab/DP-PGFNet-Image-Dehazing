# DP-PGFNet: Dual-Prior Physics-Guided Fusion Network for Single-Image Dehazing

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official implementation, mathematical audit, and research paper for:

> **Joint deep learning and dual-prior atmospheric light scattering for fast image dehazing: resolving circular cancellation via DP-PGFNet**  
> **Author:** Piyush

---

## Overview

1. **Mathematical Audit of Circular Cancellation (Springer SIVP 2025):**  
   We formally prove that estimating pixel-wise atmospheric light via $A(x) = \frac{H(x) - I_{\text{enh}}(x)T(x)}{1 - T(x)}$ and reconstructing via $I_{\text{out}}(x) = \frac{H(x) - A(x)(1 - T(x))}{T(x)}$ collapses algebraically to $I_{\text{out}}(x) \equiv I_{\text{enh}}(x)$ (`cv2.detailEnhance`), rendering the monocular depth network and physical scattering model non-operational ($\max |I_{\text{out}} - I_{\text{enh}}| = 0$).

2. **DP-PGFNet (Dual-Prior Physics-Guided Fusion Network):**  
   A **4.28M-parameter** dual-stream architecture coupling a pretrained `MobileNetV3-Large` RGB encoder with a 5-stage physical prior CNN (monocular depth + dark-channel reflectance) via multi-scale cross-modal gated attention and a dilated context bottleneck ($r \in \{1,2,4\}$). Its decoder predicts:
   - Refined optical transmission $\hat{T}(x) \in [0.12, 0.98]$
   - Anchored spatially varying airlight $\hat{A}(x) \in [0.15, 1.0]$
   - Spatial confidence gate $\gamma(x) \in (0, 1)^3$ blending neural-physical inversion with the dark-channel physical anchor
   - Bounded multiple-scattering residual $\Delta I(x) \in [-0.15, 0.15]^3$

---

## Quantitative Benchmark (Dense-Haze, 11 Unseen Test Scenes)

Evaluated on 11 unseen test scenes (`12`, `46–55`) of the official **Dense-Haze** dataset (trained on the remaining 44 scenes):

| Method | PSNR (dB) ↑ | SSIM ↑ | VSI ↑ | DISTS ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Hazy Input | 9.96 | 0.3131 | 0.7904 | 0.5674 |
| Cimtay et al. (SIVP 2025, `detailEnhance`) | 10.07 | 0.3693 | 0.8381 | 0.4911 |
| Classical DCP (He et al.) | 11.82 | 0.3460 | 0.8206 | 0.4760 |
| **DP-PGFNet (Proposed)** | **13.45** | **0.3738** | **0.8446** | **0.3995** |

---

## Repository Structure

```text
├── models/
│   ├── ds_pfnet.py                  # DP-PGFNet architecture (4.28M params)
│   ├── ds_glan.py                   # DS-GLAN global-local airlight network
│   └── baseline_airlight.py         # MobileNetV3-Small U-Net baseline
├── utils/
│   ├── dcp.py                       # Dark Channel Prior estimator & physical inversion
│   ├── losses.py                    # Compound physics + differentiable SSIM losses
│   ├── metrics.py                   # PSNR, SSIM, VSI, DISTS evaluation suite
│   └── haze_synthesizer.py          # Synthetic haze & dataset utilities
├── train_ds_pfnet.py                # End-to-end training & 11-scene Dense-Haze evaluation
├── evaluate_test_scenes.py          # Multi-scene evaluation script
├── checkpoints/
│   └── ds_pfnet_dense_haze_best.pth # Trained DP-PGFNet weights
├── benchmark_results_dense_haze_new.json
├── benchmark_visuals/               # Side-by-side qualitative comparisons
├── springer_sivp_overleaf_package/  # LaTeX source (main.tex, references.bib, figures/)
├── Piyush_DP_PGFNet_Research_Paper.pdf
├── DS_GLAN_Research_Presentation.pptx
└── Dehazing_DS_GLAN_Proposed_Model.ipynb
```

---

## Quick Start

```bash
pip install -r requirements.txt
python train_ds_pfnet.py
```

Place the Dense-Haze dataset under `data/Dense-Haze/{hazy,GT}` before running training or evaluation.
