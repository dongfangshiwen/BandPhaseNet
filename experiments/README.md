# Reproducing the manuscript experiments

Run these commands from the root of a Git checkout. The experiment scripts and archived counts live in this checkout. The installable package contains the network and its baseline protocols.

The [paired experiment guide](paired/README.md) covers the 22 additional full-network fits, six archived controls, external cohorts, Tables 7 and 10 and Figure 8.

## Check the paper without a GPU

Use Python 3.13 and NumPy 2.5.4 to match the analysis environment.

```shell
python -m pip install numpy==2.5.4
python -m experiments.replay
python -m experiments.replay --out runs/replay
```

The first replay only checks the results. The second also writes head metrics, per-seed scale metrics, end-to-end comparisons, paired effects and ID-block sensitivity estimates to a new directory. Both check the SHA-256 values in [checksums.json](checksums.json) before reading the counts.

| Paper | Inputs included here | Verification |
| --- | --- | --- |
| [Tables 2–3](results/paper/table_02.csv) | [Seven road models](results/road_seeds.csv), [means](results/road_means.csv), [paired Dice intervals](results/road_paired.csv) | Recompute three-seed means and compare against the printed score rows |
| [Table 5](results/paper/table_05.csv) | [Five-seed factorial](results/gate_seeds.csv), [effects](results/gate_effects.csv) | Recompute mean Dice, segment recovery and interpolated pixel recall at 1% pixel FPR |
| [Table 6](results/paper/table_06.csv) | [Matched heads](results/replacement_seeds.csv), [effects](results/replacement_effects.csv) | Recompute three-seed Dice means for five end-to-end models |
| [Table 7 (frozen rows) and Tables 8–9](results/paper/table_07.csv) | [Image counts](results/counts/), [training curves](results/training_curves.csv), [selections](results/head_fits.csv) | Recompute the eight head rows and both families of paired bootstrap intervals |
| [Table 7 (end-to-end rows)](results/paper/table_07.csv) and [Table 10](results/paper/table_10.csv) | [Paired fits and counts](results/paired/), [protocol](protocol/paired.json) | Verify 28 fits, 188 count sets, the original and [expanded analyses](protocol/followup.json) and the printed values |
| [Edmonton scale diagnostic](results/edmonton_modes.csv) | [Scale counts](results/counts/scale.csv), [cutoffs](protocol/scale.json), [individual runs](results/canada_seeds.csv) | Recompute all 27 overlap, precision and recall results and verify their three-seed means |

The [complete table index](results/paper/README.md) also includes Tables 1, 4 and 11–14 as transcriptions. Raw runs for those tables and the earlier end-to-end ablation trainers are outside this update. The main [road model and industrial protocols](../README.md#reproduce-the-road-benchmark) remain available. The original [v1.0.1](https://github.com/dongfangshiwen/BandPhaseNet/releases/tag/v1.0.1) links to nine checkpoints. This checkout adds no new pretrained weights.

## Which model produced each number?

The original network in Table 2 is trained end to end. It has 9,104,190 parameters. The five-seed experiment in Table 5 uses seeds 17, 29, 47, 71 and 89. The frozen rows of Table 7 and Tables 8–9 use a separately trained parent with 9,102,966 parameters and a frozen encoder, both decoders, the first native correction and the fusion gates. Only the final replacement head is trainable. The end-to-end rows of Table 7 compare two fully trained models. Table 10 includes eight end-to-end variants and two reference networks with locked source cutoffs.

| Table 8 row | Run key | Head parameters | Inputs | Centered term |
| --- | --- | ---: | ---: | --- |
| Conv, off | `plain_off` | 1,230 | 40 | off |
| Conv, on | `plain` | 1,230 | 40 | on |
| Dynamic, off | `classic` | 1,224 | 40 | off |
| Dynamic, on | `classic_on` | 1,224 | 40 | on |
| Masked, on | `no_dir` | 1,207 | 56, last 16 zeroed | on |
| Extended, off | `no_rank` | 1,207 | 56 | off |
| Shared, on | `shared` | 1,207 | 56 | on |
| Extended, on | `phase` | 1,207 | 56 | on |

The six additional fits were `plain_off` and `classic_on`, each at seeds 17, 29 and 47. Their matched controls were rescored. All 6,882 previously archived image records agreed with that [replay](results/replay.csv). [Fit checks](results/fits_check.csv) record initializations, training draws, parent digests and selections. The combined [training log](results/training_curves.csv) gives loss averaged over the preceding 100 updates. Validation entries occur every 300 updates. The selected step and inclusive cutoff appear in [head_fits.csv](results/head_fits.csv).

The 40 inputs comprise 16 fine features, four fused logits and five image cues for each of four positions. The 56-input variants add four signed line contrasts at every position. The fixed head learns a spatially constant linear map of neighboring differences. The dynamic head predicts five centered weights for each position. Both predict four bounded offsets. Their widths differ, so Table 9 measures the design as a whole. Only the shared variant broadcasts the mean correction to all four positions.

## Train and score a replacement head

Install the PyTorch wheels in the [quick start](../README.md#quick-start), then install the evaluation dependency. Prepare the archives described in [DATA.md](../DATA.md). The example below creates a new neutral parent and all four 40-input heads for one seed.

```shell
python -m pip install -c constraints.txt -e ".[experiments]"
python -m unittest experiments.test_protocol -v
python -m bandphasenet.train --archive data/deepcrack.zip --no-head --seed 17 --out runs/parent17
python -m experiments.fit --parent runs/parent17/best.pt --archive data/deepcrack.zip --seed 17 --out runs/heads --arms plain_off plain classic classic_on
python -m experiments.fit --parent runs/parent17/best.pt --archive data/deepcrack.zip --seed 17 --out runs/heads --arms no_dir no_rank shared phase
python -m experiments.evaluate --parent runs/parent17/best.pt --fit runs/heads/classic_on/s17 --archive data/crack500_processed.zip --cohort crack500 --out runs/scores
```

Repeat for seeds 29 and 47, changing the parent directory, seed and fit path together. For each head, pair `deep`, `crack500`, `cfd` or `edm` with the corresponding archive. The scorer reads the chosen cutoff from the fit directory. Its output has one record per image. The committed files in [counts](results/counts/) combine runs with the added keys `arm` and `seed`.

Each parent was trained for 200 epochs without the final head. Loading an existing full road checkpoint as the neutral parent will fail strict loading. The [training schedule](protocol/training.csv) contains 239 full images followed by one transformed 256 × 256 native crop per training image. Each batch draws four of each with replacement. The crop coordinates are zero-based. Apply the recorded quarter turns modulo four, then flip horizontally if the transform is at least four.

Fits use the same 1,200 AdamW steps, cosine learning rate from 0.003 toward 0.0003, decay 0.0001 and gradient norm cap 3. Initialization uses 69000 + seed and sampling uses 692100 + seed. CUDA caches features in FP16 and phase logits in FP32, with BF16 autocast. The CPU path uses FP32 and can produce different scores. The base loss averages BCE and per-image soft Dice loss. The optional term adds 0.15 times BCE on logits centered within mixed 2 × 2 cells. Among validation checkpoints, the earliest maximum pooled Dice on the 49 DeepCrack validation fields wins. A cutoff tie favors the higher code. Retraining can change the optimization trajectory. The archived counts provide the reference for exact statistical replay.

## Edmonton scale diagnostic

Obtain the [EdmCrack600 archive](https://github.com/mqp2259/EdmCrack600) from its authors. Keep the numbered PNG pairs in `images/` and `annotations/` inside the ZIP. [edmonton.csv](protocol/edmonton.csv) records all 600 frames, grayscale SHA-256 digests, maximum prior and within-set thumbnail correlations, foreground counts and the 593 retained IDs. The original screen excluded exact repeats and correlations of at least 0.985 across rotations and reflections of normalized 32 × 32 thumbnails. The loader uses the archived split and checks each retained input and foreground count.

```shell
python -m experiments.edmonton --archive data/edm.zip --weights weights/bandphasenet-road-s17.pt --out runs/edmonton
```

Run once per released road checkpoint. Add `--modes direct` for the original external test only. The two additional input scales were examined after seeing the direct result.

- **Direct** resizes the 1,920 × 1,080 image to 256 × 256 using area interpolation.
- **Aspect preserved** resizes to 256 × 144, reflects 56 rows at each end, then removes the padding from the probability map before bilinear restoration.
- **Native tiles** averages probabilities on 40 overlapping 256 × 256 windows using the [recorded grid](protocol/scale.json). This differs from the 512-pixel industrial windows in the regular prediction CLI.

The scoring function in [edmonton.py](edmonton.py) also accepts a caller-provided LinkNet-18 or CrackSnakeNet wrapper returning single-channel logits on raw grayscale batches. Their implementations and checkpoints remain with their respective sources. The original runs used the archived batches and CUDA graph acceleration for tiling. This portable evaluator uses eager inference. Runtime observations in [canada_seeds.csv](results/canada_seeds.csv) refer to the original runs and exclude disk access and mask scoring. The [batch check](results/batch_check.csv) records sensitivity to alternative batch sizes. [Spot checks](results/visual_check.csv) contain counts only.

## Reading the counts

Predictions are rounded to 8-bit codes after native probability reconstruction. Pixels at or above the validation cutoff are positive. For each seed, pool counts before computing the metric, then average the three seed scores equally. All rates below are percentages.

- Dice is `200 × tp / (gt + pred)`. Precision and recall use `100 × tp / pred` and `100 × tp / gt`.
- Order is `50 × correct2 / pairs` across all foreground–background pairs in mixed cells. A correct ranking scores two units and a tie scores one.
- Recovery is `100 × recovered / segments`. Keep nonbranching eight-connected skeleton components of at least five pixels at twice the foreground distance transform ≤ 2 pixels. A segment is recovered when at least half its pixels are covered.
- Edmonton FPR is a background **pixel** rate. No-overlap counts positive frames with zero true-positive pixels. All retained frames contain cracks, so neither quantity estimates false alarms on intact photographs.

[Frozen-backbone estimates in Table 7](results/order_effects.csv) compare extended and shared heads across three roads and two outcomes. [Table 9 estimates](results/effects.csv) use head, centered loss and interaction across three roads and three outcomes. The interaction is the loss effect for the dynamic head minus the loss effect for the fixed head. The paired bootstrap samples image groups and seeds jointly across arms, with 102,400 draws per cohort and Bonferroni-adjusted two-sided intervals over 6 or 27 contrasts, respectively.

## Operating-point follow-up for Table 9

The [budget experiment](budget/README.md) reuses 12 of the 24 frozen fits. It adds no training epochs. The patch projection in the frozen ViT stays contiguous to reproduce the original BF16 scores. All 6,648 original image predictions were checked against archived counts at the validation Dice cutoffs. This check covers positive pixel counts, true positives, eligible segments and recovered segments. The full replay includes the nine transferred contrasts and both sets of point estimates. A separate rank-based check refits all nine diagnostic cutoffs in each bootstrap draw.
