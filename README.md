# BandPhaseNet

**BandPhaseNet for Surface Crack Segmentation in Civil Infrastructure Using Band-Wise Fusion and Dynamic Neighborhood Refinement**

Wenyan Liu, Lei Zhao, Qiang Gao and Yufeng Li

Corresponding authors · Qiang Gao and Yufeng Li

BandPhaseNet traces surface cracks in photographs. The 9,104,190-parameter road model achieved the highest three-seed mean foreground Dice among seven networks on DeepCrack (85.36%), processed CRACK500 (62.88%) and CFD (61.76%). Each model used its own DeepCrack validation cutoff.

**What can the experiments establish?** With the backbone frozen, the dynamic head recovered 1.64 and 1.85 percentage points more narrow crack segments than a parameter-matched convolutional head on the two transfer sets. Both heads predict four corrections. A different experiment asks whether the four corrections must be distinct. The five-seed comparison leaves that question open.

[Quick start](#quick-start) · [Checkpoints](#checkpoints) · [Road results](#road-results) · [Experiments](#decoder-and-transfer-experiments) · [Tables 1–14](experiments/results/paper/README.md) · [Architecture](#architecture) · [Data and splits](DATA.md)

[Reproduce the comparisons](experiments/paired/README.md) with the public code, per-image counts, 5,600 epoch records and checkpoint selections for 28 full-network fits. The ten follow-up fits extend the paired-seed experiment and separate scale supervision from exposure to additional views during batch normalization.

## Narrow-segment recovery at matched error budgets

The [Table 9 follow-up](experiments/budget/README.md) uses 12 existing frozen fits, three background-pixel FPR budgets and three road datasets. Transferring cutoffs calibrated on DeepCrack validation improved mean recovery by 1.09–2.05 percentage points across the nine comparisons. Seven simultaneous intervals excluded zero. Actual test FPR also rose in every comparison.

Matching the actual test FPR reduced the differences to +0.26 to +1.29 points. On CFD at 0.25% FPR, recovery rose from 48.91% to 49.91% (difference +1.00 point, adjusted 95% interval 0.14 to 1.79). This was the only matched interval excluding zero in a post hoc sensitivity analysis. The test-rank diagnostic cannot select thresholds for deployment.

[Per-head results](experiments/budget/results/summary.csv) · [Matched intervals](experiments/budget/results/sensitivity.csv) · [Recompute both analyses](experiments/budget/README.md#reproduce-the-analysis-without-a-gpu)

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

BandPhaseNet had the highest mean foreground Dice and IoU of the seven models on all three road sets. Each cell reports **Dice / IoU** in percent. All models used a 200-epoch budget. The three test sets contain 236, 200 and 118 images, respectively.

| Model | Parameters (M) ↓ | DeepCrack | Processed CRACK500 | CFD |
| --- | ---: | ---: | ---: | ---: |
| CrackSnakeNet | 9.138 | 83.16 / 71.18 | 56.84 / 39.72 | 57.36 / 40.23 |
| DMSRCrack | 11.662 | 82.62 / 70.39 | 60.35 / 43.22 | 56.34 / 39.25 |
| HrSegNet-B64 | 9.716 | 82.69 / 70.49 | 54.45 / 37.46 | 53.25 / 36.30 |
| LinkNet-18 | 11.664 | 84.48 / 73.12 | 61.23 / 44.15 | 60.56 / 43.44 |
| DeepLabV3 | 11.020 | 68.39 / 51.97 | 44.49 / 28.61 | 32.43 / 19.36 |
| SegFormer-B0 | **3.714** | 81.42 / 68.67 | 57.86 / 40.70 | 52.30 / 35.41 |
| **BandPhaseNet** | 9.104 | **85.36 / 74.46** | **62.88 / 45.86** | **61.76 / 44.71** |

BandPhaseNet used about 22% fewer parameters than LinkNet-18. The adjusted Dice intervals against LinkNet-18 included zero on all three sets. On processed CRACK500, BandPhaseNet exceeded CrackSnakeNet by 6.04 Dice points and DMSRCrack by 2.53 points. Both adjusted intervals excluded zero. Compared with CrackSnakeNet, the gain came with 18.66 points higher precision and 16.02 points lower recall. See [per-seed metrics](experiments/results/road_seeds.csv), [paired comparisons](experiments/results/road_paired.csv) and [Table 3](experiments/results/paper/table_03.csv).

The benchmark uses the **9,104,190-parameter end-to-end model** with its original 1,224-parameter head. Processed CRACK500 uses 200 registered image–mask pairs and differs from the original crop protocol. See the [overlap exclusions](bandphasenet/protocol/test_overlap.json).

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
    B --> P["Dynamic neighborhood refinement"]
    N -->|Fine features| P
    I -->|Image cues| P
    P --> M["Crack probability"]
```

1. **Shared encoder.** A single vision transformer processes a 448 × 448 local view and a 224 × 224 reflected context view derived from the same input. The encoder aligns their features on a 28 × 28 grid.
2. **Band-wise fusion.** The semantic decoder provides a logit map `S`. The directional decoder produces `N`, which is split into smooth support `L` and detail `H = N − L`. Two pixelwise gates combine them as `Z = S + a(L − S) + bH`. A sharp line can retain a high detail weight even when the surrounding region receives a low weight.
3. **Dynamic neighborhood refinement.** Each cell predicts weights on the center and four axial neighbors for each of its four pixel positions. Subtracting 1/5 from each softmax weight gives a zero-sum filter. The weighted term vanishes in a uniform neighborhood. A bounded offset can still adjust the logit. Pixel shuffle routes the corrections to the original grid. The head has 1,224 parameters, compared with 1,230 in the fixed control.

**Training experiment.** Foreground-weighted scale consistency compares a reduced view with the detached average probability of the four original pixels. This optional loss adds no inference parameters. The road benchmark uses region supervision alone.

The optional industrial model adds **1,409 parameters**. Three crack prototypes and three background prototypes produce a bounded spatial correction before the final sigmoid.

## Decoder and transfer experiments

The [experiment guide](experiments/README.md) maps each run to the manuscript. The [14 tables](experiments/results/paper/README.md) include the main comparisons, controls, inference cost and industrial results. To check the reported scores from a clone, use Python and NumPy. The command reads the committed counts and writes new CSVs to a fresh directory.

```shell
python -m pip install numpy==2.5.4
python -m experiments.replay --out runs/replay
```

**What does the refinement head add?** The five-seed end-to-end experiment in [Table 5](experiments/results/paper/table_05.csv) found no consistent gate-by-head interaction. We then froze the same parent within each seed to isolate the final head. Six frozen-head fits completed a 2 × 2 comparison with six existing fits. Both heads produce four residuals. They differ in hidden width and how they mix neighboring logits.

| Dynamic minus fixed convolution, averaged over loss settings | DeepCrack | Processed CRACK500 | CFD |
| --- | ---: | ---: | ---: |
| Dice (pp) | +0.01 | **+0.31** | **+0.60** |
| Narrow-segment recovery (pp) | +0.85 | **+1.64** | **+1.85** |
| Within-cell ordering (pp) | +0.02 | **−0.64** | −0.25 |

Here bold marks simultaneous 95% intervals excluding zero, including the adverse result. The centered loss improved ordering by 2.36 and 1.58 points on the two transfer sets. In a separate 56-input comparison, allowing distinct corrections improved ordering on both transfer sets, with all three Dice intervals spanning zero. See [Tables 7](experiments/results/paper/table_07.csv), [8](experiments/results/paper/table_08.csv) and [9](experiments/results/paper/table_09.csv).

### Paired training and transfer

[Table 10](experiments/results/paper/table_10.csv) compares eight BandPhaseNet configurations with two reference networks. Each entry is the mean foreground Dice (%) across three seeds, using each fit's DeepCrack validation cutoff. Bold marks the highest displayed mean per column. CRACK500* is the processed split.

| Model | DeepCrack | CRACK500* | CFD | Edmonton (593) | CrackTrans (312) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CrackSnakeNet | 83.16 | 56.84 | 57.36 | 8.47 | 23.50 |
| LinkNet-18 | 84.48 | 61.23 | 60.56 | 9.22 | 25.46 |
| Original | 85.36 | 62.88 | **61.76** | 8.17 | 24.95 |
| Shared | 85.65 | 63.02 | 61.42 | **9.47** | **29.20** |
| Mixed cells | 85.17 | 61.47 | 60.01 | 6.54 | 23.63 |
| Views only | 84.68 | 61.60 | 61.27 | 6.92 | 21.31 |
| Scale | **85.91** | 62.93 | 61.60 | 8.11 | 28.36 |
| Mixed + views | 84.78 | 62.67 | 61.06 | 7.55 | 26.96 |
| Joint | 85.33 | **63.04** | 61.59 | 9.41 | 27.20 |
| Joint, shared | 84.97 | 62.86 | 61.69 | 7.50 | 26.68 |

**Do the four corrections need to differ?** [Table 7](experiments/results/paper/table_07.csv) compares Joint with Joint, shared across five paired seeds. The respective road Dice differences were +0.29, +0.38 and +0.11 percentage points. Narrow-segment recovery changed by +0.95, −1.22 and +0.91 points. All 11 adjusted intervals included zero. Table 10 above uses only the three seeds common to all variants.

**What transfers?** At fixed batch composition, adding the scale loss changed Dice by +1.53 points in Edmonton (adjusted 95% interval −1.52 to 5.80) and +3.65 on CrackTrans (−0.49 to 9.57). Adding reduced views alone changed Dice by −0.12 and −0.16 points. These contrasts average over mixed-cell supervision on and off. Shared led both surveys. Both surveys had been inspected before this follow-up and contain only positive fields. See the [adjusted contrasts](experiments/results/paired/followup/effects.csv), [sensitivity to seed omission](experiments/results/paired/followup/loo.csv) and [image blocks](experiments/results/paired/followup/blocks.csv).

### Other transfer checks

**Does changing input scale improve transfer?** On 593 positive Edmonton frames, the original road model scored 8.17% Dice with direct resizing, 5.67% with aspect-preserving padding and 7.20% with native tiles. The last two settings were explored after the direct test. No threshold was tuned on Edmonton. LinkNet-18 and CrackSnakeNet both had higher direct-resize Dice. These positive frames cannot measure alarms on intact images. See the [Edmonton scale diagnostic](experiments/results/edmonton_modes.csv) and the [27 individual runs](experiments/results/canada_seeds.csv).

**Industrial adaptation.** With spatial correction, BandPhaseNet exceeded the seven public comparators in mean Dice on BCL, BAM, A12 and UK masonry. The base variant scored higher than the spatial variant on BCL. Results vary substantially by domain. See [Table 11](experiments/results/paper/table_11.csv) and [Table 13](experiments/results/paper/table_13.csv).

**Version scope.** [v1.0.1](https://github.com/dongfangshiwen/BandPhaseNet/releases/tag/v1.0.1) links nine earlier road and industrial checkpoints. The [paired experiment directory](experiments/paired/) contains the new trainer, scoring code, statistical replay and Figure 8 script. [Training histories](experiments/results/paired/training.csv) and [checkpoint hashes, epochs and cutoffs](experiments/results/paired/fits.csv) cover all 28 BandPhaseNet fits. The 22 additional checkpoint binaries are not distributed. The count-based analysis runs without those files or the original images.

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
| [paired/](experiments/paired/README.md) | End-to-end controls, scale consistency, external tests and Figure 8 |
| [experiments/](experiments/README.md) | Frozen-head fits, transfer diagnostics and statistical replay |

Dataset images, labels and third-party implementations remain available from their original providers.
