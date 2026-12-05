# BandPhaseNet

PyTorch implementation accompanying *BandPhaseNet for visual crack inspection using band-wise fusion and four-phase refinement*, by Lei Zhao, Wenyan Liu and Qiang Gao. A shared transformer encodes two views of one grayscale field. Two decoders produce semantic and native crack scores. Separate pixelwise gates weight smooth support and fine detail. A four-phase head estimates one correction for each original pixel position. The industrial extension adds a bounded spatial correction from six learned prototypes.

## Models and checkpoints

Download the weights and the road reanalysis archive from the [v1.0.0 release](https://github.com/dongfangshiwen/BandPhaseNet/releases/tag/v1.0.0). Each checkpoint contains a tensor state dictionary. The package identifies released files by SHA-256 and selects the corresponding validation cutoff. Cutoffs are inclusive on an 8-bit probability scale.

| Checkpoint family | Parameters | Seed 17 cutoff | Seed 29 | Seed 47 |
| --- | ---: | ---: | ---: | ---: |
| Road, trained from scratch | 9,104,190 | 100 | 46 | 62 |
| Industrial, base model after fine-tuning | 9,104,190 | 188 | 240 | 238 |
| Industrial, bounded spatial correction | 9,105,599 | 135 | 191 | 189 |

## Install

The release was tested with Python 3.13, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and Transformers 4.57.1. Install the matching PyTorch and torchvision wheels for your accelerator, then install the package in an isolated environment from the repository root. The commands below use the CUDA 12.8 wheels.

```shell
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# On Linux, use: source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -c constraints.txt -e .
```

The published evaluations used CUDA BF16. CPU inference uses float32 and can change individual pixels close to a cutoff.

The v1.0.1 implementation restores the archived CUDA training settings. On the recorded GPU/software stack the released road weights reproduce the 8-bit foreground and total-pixel histograms for all 554 test fields at each of three seeds. For industrial seed 17 the four reconstructed input arrays match the archived SHA-256 digests. A fresh 240-update spatial fine-tune followed the same crop schedule but gave a different optimization trajectory from the archived fit. Use the released checkpoints to reproduce the paper's predictions.

## Predict

```shell
python -m bandphasenet.predict photograph.jpg --weights weights/bandphasenet-road-s17.pt --out runs/prediction
python -m bandphasenet.predict bridge.jpg --weights weights/bandphasenet-spatial-s17.pt --tiles --out runs/bridge
```

The field command resizes the photograph to 256 × 256. The tiled command uses 512-pixel windows with stride 384, upsamples probabilities to each original window and averages overlaps before thresholding. Output PNGs contain the 8-bit probabilities and the binary mask. For a newly trained checkpoint, pass its validation threshold with `--cut`. These are segmentation thresholds. The separate image-alarm experiments in the article used different decision rules.

## Road training and evaluation

```shell
python -m bandphasenet.train --archive data/deepcrack.zip --seed 17 --out runs/road17
python -m bandphasenet.evaluate --archive data/deepcrack.zip --cohort deep --weights weights/bandphasenet-road-s17.pt
python -m bandphasenet.evaluate --archive data/crack500_processed.zip --cohort crack500 --weights weights/bandphasenet-road-s17.pt
python -m bandphasenet.evaluate --archive data/cfd.zip --cohort cfd --weights weights/bandphasenet-road-s17.pt
```

Train all three seeds using 17, 29 and 47 with separate output directories. Training uses 239 whole DeepCrack images, 49 validation fields, 200 epochs and a batch of six. The region loss gives equal weight to binary cross-entropy and soft Dice. The selected checkpoint maximizes pooled foreground Dice at native annotation size. Validation runs every five epochs. Ties select the earlier checkpoint and the higher threshold on its curve. The paper reports mean test Dice of 85.36%, 62.88% and 61.76% on 236 DeepCrack, 200 processed CRACK500 and 118 CFD fields. See the [data layout and adaptation protocol](DATA.md).

## Inspect the implementation

| File | Operation |
| --- | --- |
| `bandphasenet/features.py` | Two transformer views, aligned token features, local contrast and directional evidence |
| `bandphasenet/native.py` | Residual encoder and directional convolutional decoder |
| `bandphasenet/refinement.py` | Band-wise output fusion and four-phase reconstruction |
| `bandphasenet/model.py` | Trainable base and six-prototype spatial correction |
| `bandphasenet/train.py`, `adapt.py` | Road training and industrial fine-tuning |
| `bandphasenet/inference.py`, `metrics.py` | Native-resolution probabilities, threshold selection and pixel-level scoring |
| `bandphasenet/protocol/` | Split manifests, duplicate exclusions, crop schedules, cutoffs and weight checksums |

The release includes the main BandPhaseNet checkpoints and archived road counts for the operating-point and boundary comparisons. Dataset photographs and third-party model implementations remain available from their original providers.
