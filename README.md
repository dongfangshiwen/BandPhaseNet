# BandPhaseNet

**BandPhaseNet for Surface Crack Segmentation in Civil Infrastructure Using Band-Wise Fusion and Four-Phase Refinement**

Wenyan Liu, Lei Zhao, Qiang Gao and Yufeng Li

Corresponding authors · Qiang Gao and Yufeng Li

BandPhaseNet is a PyTorch model for tracing surface cracks in photographs. A shared transformer locates the crack region, and a directional convolutional decoder follows fine lines. The model adjusts the four pixels in each 2 × 2 decoder cell separately, so a thin crack and its immediate background can receive different corrections.

[Quick start](#quick-start) · [Checkpoints](#checkpoints) · [Road results](#road-results) · [Architecture](#architecture) · [Data and splits](DATA.md) · [Code release](https://github.com/dongfangshiwen/BandPhaseNet/releases/tag/v1.0.1)

## Quick start

Use Python 3.13 to match the reference environment. The pinned NumPy and SciPy versions require at least Python 3.12. The commands below install the CUDA 12.8 wheels.

```shell
git clone https://github.com/dongfangshiwen/BandPhaseNet.git
cd BandPhaseNet
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux.

```shell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints.txt -e .
```

Download the [road checkpoint for seed 17](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-road-s17.pt) into a new `weights/` directory. Replace `photograph.jpg` with the path to your image.

```shell
python -m bandphasenet.predict photograph.jpg --weights weights/bandphasenet-road-s17.pt --out runs/prediction
```

The command converts the image to grayscale, processes a 256 × 256 field and writes two files at the original image dimensions.

| Output | Contents |
| --- | --- |
| `runs/prediction/photograph_probability.png` | Crack probabilities rounded to 8-bit values from 0 to 255 |
| `runs/prediction/photograph_mask.png` | Binary mask with white crack pixels and black background |

For a large inspection photograph, download the [spatial checkpoint for seed 17](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-spatial-s17.pt) and enable overlapping windows.

```shell
python -m bandphasenet.predict bridge.jpg --weights weights/bandphasenet-spatial-s17.pt --tiles --out runs/bridge
```

Each window covers up to 512 × 512 original pixels. The stride is 384 pixels, with the final windows aligned to the image edges. The model averages overlapping probabilities before thresholding. Add `--device cpu` to run on the CPU.

## Checkpoints

**Click a cutoff to download its checkpoint.** Each column gives the inclusive validation cutoff on the 0–255 probability scale for one training seed.

| Model | Parameters | Seed 17 | Seed 29 | Seed 47 |
| --- | ---: | ---: | ---: | ---: |
| Road · trained from scratch | 9,104,190 | [100](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-road-s17.pt) | [46](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-road-s29.pt) | [62](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-road-s47.pt) |
| Industrial · fine-tuned base | 9,104,190 | [188](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-industrial-s17.pt) | [240](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-industrial-s29.pt) | [238](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-industrial-s47.pt) |
| Industrial · spatial correction | 9,105,599 | [135](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-spatial-s17.pt) | [191](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-spatial-s29.pt) | [189](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/bandphasenet-spatial-s47.pt) |

The [v1.0.1 release](https://github.com/dongfangshiwen/BandPhaseNet/releases/tag/v1.0.1) indexes the nine weights hosted under [v1.0.0](https://github.com/dongfangshiwen/BandPhaseNet/releases/tag/v1.0.0). The loader matches each file's SHA-256 digest to the [checkpoint manifest](bandphasenet/protocol/checkpoints.json) and selects its cutoff. For a new checkpoint, pass the validation cutoff explicitly with `--cut`.

## Road results

The road model was trained on DeepCrack alone. The same validation-selected checkpoint and cutoff for each seed were used on all three test sets. We pooled pixel counts at the native annotation resolution within each seed, then averaged the three seed scores.

| Test set | Images | Foreground Dice (%) | Foreground IoU (%) |
| --- | ---: | ---: | ---: |
| DeepCrack | 236 | 85.36 | 74.46 |
| Processed CRACK500 | 200 | 62.88 | 45.86 |
| CrackForest (CFD) | 118 | 61.76 | 44.71 |

These are the results of the **9.104M-parameter base model** with its original 1,224-parameter refinement head. The processed CRACK500 evaluation uses 200 registered image–mask pairs and differs from the original crop protocol. See the [per-seed scores](bandphasenet/protocol/road_scores.csv) and [overlap exclusions](bandphasenet/protocol/test_overlap.json).

All 554 test images contain cracks. Pixel overlap on these images cannot establish how often a system would flag intact photographs. Check thresholds on local images with and without cracks before using the model at a new site or camera distance.

## Architecture

```mermaid
flowchart LR
    I["Grayscale field"] --> V["Shared ViT"]
    V --> S["Semantic decoder"]
    V --> N["Directional CNN"]
    I -->|Line cues| N
    S --> B["Band-wise fusion"]
    N -->|Native logits| B
    B --> P["Four-phase refinement"]
    N -->|Fine features| P
    I -->|Image cues| P
    P --> M["Crack probability"]
```

1. **Shared encoder.** A single vision transformer processes a 448 × 448 local view and a 224 × 224 reflected context view derived from the same input. The encoder aligns their features on a 28 × 28 grid.
2. **Band-wise fusion.** The semantic decoder provides a logit map `S`. The directional decoder produces `N`, which is split into smooth support `L` and detail `H = N − L`. Two pixelwise gates combine them as `Z = S + a(L − S) + bH`. A sharp line can retain a high detail weight even when the surrounding region receives a low weight.
3. **Four-phase refinement.** The head predicts neighbor weights and a bounded offset for each of four pixel positions. Pixel shuffle returns the residuals to the 256 × 256 grid before the sigmoid. A shared residual would preserve the score difference between any two pixels in a cell. Separate residuals can change their order.

The optional industrial model adds **1,409 parameters**. Three crack prototypes and three background prototypes produce a bounded spatial correction before the final sigmoid.

The released implementation covers the base model and industrial adaptation. The manuscript also studies an experimental 1,207-parameter head with within-cell supervision. The factorial, head-replacement and frozen-backbone experiments are outside this release.

## Reproduce the road benchmark

Prepare the three ZIP archives as described in [DATA.md](DATA.md). With the seed 17 road checkpoint in `weights/`, run the following commands from the repository root.

```shell
python -m bandphasenet.evaluate --archive data/deepcrack.zip --cohort deep --weights weights/bandphasenet-road-s17.pt
python -m bandphasenet.evaluate --archive data/crack500_processed.zip --cohort crack500 --weights weights/bandphasenet-road-s17.pt
python -m bandphasenet.evaluate --archive data/cfd.zip --cohort cfd --weights weights/bandphasenet-road-s17.pt
```

For the three-seed means, repeat with `s29` and `s47`. To check the operating-point and boundary analyses without running inference, extract [road-reanalysis.zip](https://github.com/dongfangshiwen/BandPhaseNet/releases/download/v1.0.0/road-reanalysis.zip) and follow the [reanalysis instructions](DATA.md#rechecking-published-road-diagnostics).

### Train from scratch

```shell
python -m bandphasenet.train --archive data/deepcrack.zip --seed 17 --out runs/road17
```

Use an empty output directory for each seed. The default run uses 239 training images, 49 validation images, 200 epochs and a batch size of six. The loss weights binary cross-entropy and soft Dice equally. Every five epochs, validation selects the highest pooled foreground Dice, preferring the earlier checkpoint and the higher cutoff in a tie.

Training writes `best.pt`, `choice.json` and `curve.json`. Use the `cut` value from `choice.json` when evaluating a newly trained checkpoint. The [industrial adaptation protocol](DATA.md#industrial-fine-tuning) describes the crop schedules and fine-tuning commands.

### Reproducibility notes

The reference runs used PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and Transformers 4.57.1. CUDA inference used BF16. CPU inference uses float32, which can change predictions near a cutoff.

On the recorded hardware and software stack, the released road weights reproduced the archived 8-bit foreground and total-pixel histograms for all 554 test fields at each seed. For industrial seed 17, the reconstructed input arrays matched all four archived digests. A fresh 240-update spatial fine-tune followed the same crop schedule but produced a different optimization trajectory. Use the released checkpoints when comparing against the reported predictions.

## Code map

| Module | Purpose |
| --- | --- |
| [features.py](bandphasenet/features.py) and [native.py](bandphasenet/native.py) | Shared transformer, local contrast and directional decoding |
| [refinement.py](bandphasenet/refinement.py) | Band gates, neighborhood weighting and pixel shuffle |
| [model.py](bandphasenet/model.py) | Base network and optional prototype correction |
| [train.py](bandphasenet/train.py) and [adapt.py](bandphasenet/adapt.py) | Road training and industrial fine-tuning |
| [inference.py](bandphasenet/inference.py) and [metrics.py](bandphasenet/metrics.py) | Probability reconstruction, threshold selection and scoring |
| [protocol/](bandphasenet/protocol/) | Splits, exclusions, crop schedules, scores and weight checksums |

Dataset images, labels and third-party implementations remain available from their original providers.
