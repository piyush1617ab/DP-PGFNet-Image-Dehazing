# Single-image dehazing with DP-PGFNet and DS-GLAN

The manuscript by Piyush, *Joint deep learning and dual-prior atmospheric light scattering for fast image dehazing: resolving circular cancellation via DP-PGFNet*, describes DP-PGFNet. This repository also contains a separate DS-GLAN experiment. The models have different inputs, outputs and checkpoints.

## Repository map

| Experiment | Source and entry points | Archived evidence |
| --- | --- | --- |
| DP-PGFNet (Dual-Prior Physics-Guided Fusion Network) | `models/ds_pfnet.py` defines `DualPriorPhysicsNet`. `train_ds_pfnet.py` trains and evaluates it. | `benchmark_results_dense_haze_new.json` uses `Ours`. The tracked `checkpoints/ds_pfnet_dense_haze_best.pth` has no verified link to that run. |
| DS-GLAN (Dual-Stream Global-Local Atmospheric-Light Network) | `models/ds_glan.py` defines `DS_GLAN`. `run_full_benchmark.py` trains and evaluates it. `evaluate_test_scenes.py` evaluates DS-GLAN only. | `benchmark_results_dense_haze.json` uses `DS-GLAN (Ours)`. No corresponding checkpoint is tracked. |

Shared code lives in `utils/` (DCP, losses, metrics and protocol). The manuscript sources are `ieee_overleaf_package/main.tex` and `springer_sivp_overleaf_package/main.tex`. Historical notebooks, slides and `benchmark_visuals/` require separate provenance checks. Earlier scripts wrote both models' comparisons to the same filenames.

## What the scores support

These are arithmetic means of the 11 archived per-scene rows (12 and 46-55), rounded for display. They are **not independent benchmark reproductions**. The newer file's key is mapped by the training script's output schema and agreement with both manuscript tables. Neither archive identifies an exact code revision, seed or checkpoint hash.

| Archived method | PSNR dB (higher) | SSIM (higher) | VSI (higher) | DISTS (lower) |
| --- | ---: | ---: | ---: | ---: |
| Hazy input | 9.96 | 0.3131 | 0.7904 | 0.5674 |
| OpenCV detailEnhance (Paper) | 10.07 | 0.3693 | 0.8381 | 0.4911 |
| DCP-based baseline | 11.82 | 0.3460 | 0.8206 | 0.4760 |
| DS-GLAN | 9.47 | 0.2891 | 0.8148 | 0.5405 |
| DP-PGFNet | 13.45 | 0.3738 | 0.8446 | 0.3995 |

The Springer ablation table reports DS-GLAN at **12.65 dB / 0.4610 DISTS**. The archived DS-GLAN row falls below even the hazy input on mean PSNR. The difference remains unresolved. The **12.88 / 0.4320** no-residual ablation also lacks a matching table of scene scores here. A controlled comparison needs the exact model configuration, split, preprocessing, weights and per-scene results for each variant. The archived means alone cannot isolate the effect of a gate or residual.

### DS-GLAN evidence trail

Both values appear in the initial commit `14ec87f`. The next commit `a00fd96` changed neither source.

- `springer_sivp_overleaf_package/main.tex:222` lists 12.65 dB and 0.4610 DISTS as an ablation. Local, Git-ignored manuscript builders also contain these numbers as literals. This establishes how the table is written, but provides no measurement record.
- `benchmark_results_dense_haze.json:333-337` records 9.465501449696477 dB and 0.5405105244029652 DISTS for `DS-GLAN (Ours)`. Both means can be checked against the 11 scene rows.
- At `a00fd96`, both DS-GLAN scripts target that same JSON path. The training script calls a missing `MetricSuite.evaluate_all` method. The standalone evaluator uses `compute` and requires a DS-GLAN checkpoint absent from the tracked history. The filename alone cannot identify which code or weights produced the archive.

The available history does not establish whether the ablation and archive describe the same run or explain the gap. The metric API error blocks that historical training script's evaluation and does not explain a numerical difference.

## Implementation and interview notes

- **Scattering and cancellation.** For hazy RGB H, clear RGB J, airlight A and transmission T, H = JT + A(1-T). Substituting A = (H - ET)/(1-T) into the inverse returns the enhancement E wherever 0 < T < 1 and the same T is used. Clamps, rounding and singular endpoints matter. The scripts score OpenCV detailEnhance directly. They do not measure a zero-error identity for an external pipeline.
- **Priors.** Both scripts estimate global airlight from bright dark-channel candidates and use a per-pixel RGB minimum for approximate transmission. DP-PGFNet uses `clip(1 - 0.95*T, 0, 1)` as its depth input. This carries no independent geometric information. Manuscript references to monocular depth need separate implementation and evidence.
- **Fusion.** DS-GLAN combines global and local airlight logits and uses fixed transmission for inversion. It has feature gates but no final confidence blend. DP-PGFNet (4,282,429 parameters in the current class) fuses MobileNetV3-Large features with seven prior channels, refines transmission and airlight, then blends two inversions per RGB channel and adds a bounded residual. Small T amplifies error through division. A floor limits amplification but can bias dense-haze recovery.
- **Evaluation.** PSNR measures pixel error on a logarithmic scale. Averaging scene PSNR differs from computing PSNR on pooled errors. SSIM emphasizes structure. VSI and DISTS add perceptual comparisons. Mean improvements do not imply gains on every scene.

## Offline checks

With existing Python 3.10+ dependencies from `requirements.txt`, run from the repository root.

```sh
python -B -m unittest discover -s tests -v
```

The tests use CPU tensors, random initialization without pretrained weights, synthetic images and local score JSON. They check split integrity, arithmetic, missing metrics, inversion, image metrics, model outputs and disabled perceptual loss. They do not exercise training, checkpoints, PIQ or real images.

## Experiment protocol

The three entry points are separate from the offline tests. They auto-select a device and may fetch pretrained or metric weights. Training expects paired `data/Dense-Haze/hazy/NN_hazy.png` and `data/Dense-Haze/GT/NN_GT.png` with two-digit IDs 01-55. The project split reserves 12 and 46-55, leaving 44 training scenes. Both trainers resize to 320 x 240 for 25 epochs and evaluate at 400 x 300 (width x height). Torch starts at seed 42 and NumPy uses 42 plus the zero-based epoch. This does not guarantee deterministic kernels or reproduce the historical initialization.

New runs use unique ignored `runs/` subdirectories for comparisons, final state dictionaries and `results.json`. No validation-based selection is implemented. For standalone DS-GLAN evaluation supply `--checkpoint` pointing to a run's `ds_glan_final.pth`. The legacy default still looks for `checkpoints/ds_glan_dense_haze_best.pth`. Reports record model, device, Torch version and scene IDs. Nonfinite scores (including unavailable metrics and infinite perfect-match PSNR) become JSON null, as does the corresponding mean if any scene is affected.
