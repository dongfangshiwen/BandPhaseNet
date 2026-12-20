# Paired full-network experiments

The end-to-end rows of [Table 7](../results/paper/table_07.csv) compare separate and shared final residuals on the same architecture. [Table 10](../results/paper/table_10.csv) compares the same networks on three road sets and two external surveys. Figure 8 shows the validation histories and external Dice contrasts. All commands below run from the repository root.

## Check the reported results without retraining

Use Python 3.13 with NumPy 2.5.4 for replay. Choose a new directory for each output.

```shell
python -m pip install numpy==2.5.4
python -m experiments.replay --out runs/replay
```

The replay checks the [file digests](../checksums.json), recomputes results from per-image counts, and checks the manuscript values at their printed precision. It needs no GPU, original images, network weights or PyTorch. It does not repeat inference. To redraw Figure 8 from the checked histories and estimates, install Matplotlib and use Times New Roman to match the paper's typography.

```shell
python -m pip install matplotlib==3.11.2
python -m experiments.paired.figure --out runs/figure8
```

## Training design

The initial design included 6 archived controls and 12 fits. The [follow-up](../protocol/followup.json) added 10 fits. Four extended the Joint and Joint, shared comparison to seeds 71 and 89. Six introduced reduced views without the corresponding loss. All eight variants use seeds 17, 29 and 47. Only the two Joint variants also use 71 and 89. Each fit uses 9,104,190 parameters, including 1,224 in the dynamic head.

| Paper label | Argument | Mixed-cell loss | Reduced views | Scale loss | Final residuals |
| --- | --- | --- | --- | --- | --- |
| Original | `own` | Off | No | Off | Separate |
| Shared | `shared` | Off | No | Off | Mean |
| Mixed cells | `mixed` | On | No | Off | Separate |
| Views only | `view` | Off | Yes | Off | Separate |
| Scale | `scale` | Off | Yes | On | Separate |
| Mixed + views | `mixedview` | On | Yes | Off | Separate |
| Joint | `joint` | On | Yes | On | Separate |
| Joint, shared | `broadcast` | On | Yes | On | Mean |

- All runs use the same [DeepCrack split](../../DATA.md#road-images), 239 training and 49 validation fields, batches of six, 200 epochs and 8,000 updates. Select the checkpoint and inclusive 8-bit cutoff on validation every five epochs. Keep them fixed on every test set.
- [Training](train.py) adds 0.08 times the mean binary cross-entropy in cells containing both classes and/or 0.25 times the foreground-weighted scale consistency error to the region loss. The first floor(batch size / 3) images supply the second view. Average each 2 × 2 block, round and reflect-pad by 64. Compare its central 128 × 128 probability map with pooled, detached full-view probabilities. This extra view is used during training only.
- [The shared control](../../bandphasenet/refinement.py) assigns the mean of the four residuals to all four pixels during both training and inference. The four-value condition uses pixel shuffle. Both have identical parameter shapes. Load them through the paired evaluator so that a shared checkpoint uses the correct forward rule.
- The frozen-backbone comparisons in Tables 7–9 use a different protocol, detailed [here](../README.md). The label `shared` is local to each protocol.

## Train and evaluate

Follow the [environment setup](../../README.md#quick-start) for PyTorch, then install the experiment dependencies and run the tests.

```shell
python -m pip install -c constraints.txt -e ".[experiments]"
python -m unittest experiments.test_protocol experiments.paired.test_paired -v
```

Use PowerShell to run the 22 additional fits sequentially. Each output directory must be empty.

```powershell
foreach ($arm in 'mixed','scale','joint','broadcast','view','mixedview') {
    $seeds = @(17,29,47)
    if ($arm -in 'joint','broadcast') { $seeds += @(71,89) }
    foreach ($seed in $seeds) {
        python -u -m experiments.paired.train --archive data/deepcrack.zip --out "runs/paired/$arm/s$seed" --arm $arm --seed $seed --epochs 200 --device cuda
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $arm, seed $seed" }
    }
}
```

Keep `best.pt`, `choice.json` and `curve.json` together. The [evaluator](evaluate.py) looks up known checkpoints by SHA-256 in [fits.csv](../results/paired/fits.csv). Fresh fits use the adjacent choice file. The paired evaluator reads your own locked cutoff. Retraining on a different stack can produce a different trajectory.

```shell
python -m experiments.paired.evaluate --archive data/CrackTrans.zip --cohort trans --weights runs/paired/joint/s17/best.pt --out runs/scores/trans_joint_17.csv
python -m experiments.paired.evaluate --archive data/edm.zip --cohort edm --weights runs/paired/joint/s17/best.pt --out runs/scores/edm_joint_17.csv
python -m experiments.paired.evaluate --archive data/cfd.zip --cohort cfd --weights runs/paired/joint/s17/best.pt --out runs/scores/cfd_joint_17.csv
```

For DeepCrack and processed CRACK500 use `deep` and `crack500` with the [corresponding archives](../../DATA.md). On the three road sets only, `--mean-only` replaces the four residuals of an already trained Original or Joint model with their mean at the same cutoff. This separate diagnostic differs from training Shared or Joint, shared from initialization.

## External surveys and statistical interpretation

[Edmonton](../protocol/edmonton.csv) retains 593 of 600 fields. The earlier [input-scale check](../results/edmonton_modes.csv) used the same images. [CrackTrans](../protocol/cracktrans.csv) retains 312 of 455 fields. Use the authors' [original ZIP](https://github.com/JzhongUTK/Pavement-crack-dataset) with `Img/0001.jpg` and `GT/0001.png` at the archive root. Its digest is in the [protocol](../protocol/paired.json). Screening removed exact grayscale matches and pairs with normalized thumbnail correlation at least 0.985 across rotations and reflections. It used 32 × 32 thumbnails of prior cohorts and earlier retained fields. No external labels were used for threshold selection. Both surveys contain positive fields only.

The [follow-up replay](followup.py) sums pixel counts per seed before averaging metrics. It draws paired groups and seeds 102,400 times. Five-seed Joint minus Joint, shared covers three road endpoints across three sets and two survey Dice differences. Simultaneous intervals use a family of 11. This extension was exploratory after inspecting the original three seeds.

In a separate family of four contrasts, each survey contributes two estimates at three seeds.

- Additional views alone = ((view − own) + (mixedview − mixed)) / 2.
- Loss at fixed views = ((scale − view) + (joint − mixedview)) / 2.

These add to the original combined effect. The matched batches have six original images and two reduced views, or five and one in the final batch. Matching the inputs to batch normalization does not fix subsequent running statistics. Blocks of 5, 10 and 20 consecutive field IDs assess sensitivity to neighboring images. Their boundaries have no known relation to sites.

## Archived records

- [Training histories](../results/paired/training.csv) and [checkpoint metadata](../results/paired/fits.csv) include 28 fits. The [adapter check](../results/paired/adapter.csv) covers the initial 12 new fits.
- [Counts](../results/paired/counts/) include 140 BandPhaseNet, 30 public-model and 18 mean-only diagnostic combinations across seeds and datasets. Some comparator files include only fields needed for overlap and pixel rates.
- [Current analysis](../results/paired/followup/) contains the two contrast families, seed and condition estimates, leave-one-seed-out checks, ID blocks and all 90 numeric entries of Table 10. [Effects](../results/paired/effects.csv), [means](../results/paired/means.csv) and [ID blocks](../results/paired/id_blocks.csv) at the parent level retain the [earlier three-seed design](../protocol/paired.json). Use the follow-up contrasts for Table 7 and Figure 8.
- [Validation examples](../results/paired/validation.json) and [cell counts](../results/paired/validation_pairs.csv) document the mechanism illustration.

The 22 additional checkpoint binaries, third-party model distributions and dataset images are excluded. [v1.0.1](https://github.com/dongfangshiwen/BandPhaseNet/releases/tag/v1.0.1) links nine earlier checkpoints. The counts permit verification without repeating inference.
