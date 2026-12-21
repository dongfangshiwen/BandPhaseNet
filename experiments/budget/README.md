# Narrow segments at a common false-positive budget

[Table 9](../results/paper/table_09.csv) compares two frozen-backbone heads, using the three existing seeds and two centering settings. Both heads return four corrections per cell. The fixed head has a 22-channel projection and a spatially shared mixing matrix (1,230 parameters). The dynamic head uses 16 channels and predicts five weights for each position (1,224 parameters). The contrast covers the entire head. It cannot isolate the value of four distinct residuals or of weighting alone.

## Results

Each cell gives the change in narrow-segment recovery in percentage points, dynamic minus fixed, followed by the simultaneous 95% interval. Each set of nine contrasts is adjusted separately. Values come from the same 554 positive test fields, not new external validation. CRACK500 denotes the processed split.

| Calibration | Background pixel budget | DeepCrack | CRACK500 | CFD |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.25% | +1.09 [−0.80, 3.34] | +1.70 [0.14, 4.88] | +1.93 [−0.32, 5.84] |
| Validation | 0.50% | +1.51 [0.32, 3.06] | +1.86 [0.18, 4.28] | +2.05 [0.70, 4.14] |
| Validation | 1.00% | +1.53 [0.26, 3.08] | +1.84 [0.34, 4.21] | +1.76 [0.22, 3.67] |
| Matched on test | 0.25% | +1.03 [−1.07, 2.37] | +0.26 [−0.97, 1.27] | +1.00 [0.14, 1.79] |
| Matched on test | 0.50% | +0.88 [−0.43, 2.74] | +0.52 [−0.50, 1.63] | +0.96 [−0.23, 2.37] |
| Matched on test | 1.00% | +1.29 [−0.12, 3.10] | +0.77 [−0.11, 2.25] | +0.51 [−0.42, 1.39] |

**Transferred cutoffs.** Calibration uses the 49 DeepCrack validation images and is fixed before testing. With the 0.50% validation cap on CRACK500, recovery rose from 34.88% to 36.75%. The achieved FPR rose from 0.498% to 0.540%, and precision fell from 72.09% to 71.02%. Higher FPR accompanied all nine gains. Seven adjusted intervals excluded zero.

**Test-rank diagnostic.** Matching the pixel FPR on each test set reduced the gains to 0.26–1.29 points. Only the interval for CFD at 0.25% excluded zero in an additional post hoc sensitivity analysis. Recovery there rose from 48.91% to 49.91%. These estimates describe discrimination using the test labels. Never deploy the diagnostic cutoffs. No intact-image alarm rate can be inferred.

## Reproduce the analysis without a GPU

Run from the repository root with the pinned NumPy release. The first command checks file hashes, recomputes point estimates and transferred-cut intervals and verifies all six new rows of Table 9. The second also recomputes the diagnostic intervals by recalibrating inside each paired draw. Limit BLAS to a few threads if needed. The second command may take several minutes.

```sh
python -m experiments.replay
python -m experiments.budget.sensitivity
```

* [Validation](results/validation.csv) has 36 cutoffs and checkpoint hashes. [Original-count checks](results/checks.csv) cover 6,648 predictions at the original 8-bit Dice cut. The frozen ViT patch projection keeps its original contiguous layout to reproduce BF16 inference.
* [Summary](results/summary.csv) reports both heads, actual FPR, precision and recovery. Diagnostic intervals are separate in [sensitivity.csv](results/sensitivity.csv). [Settings](results/settings.csv) and [individual fits](results/individual.csv) include pixel recall, Dice, loss settings and per-seed results. Rates are percentages. The bp field uses basis points, so 25 means 0.25%.
* The three compressed CSVs in [results](results) contain 39,888 image-level count records across two modes and three caps. Records are repeated observations, not independent samples. [Rank summaries](results/ranks) contain group-level counts ordered by the critical score of each segment. They contain no photographs, masks or model weights.
* The [plan](protocol.md) defines the transferred analysis and the descriptive matched comparison. The matched intervals were added after examining the point estimates. Conditional on the selected checkpoints, both analyses jointly resample seeds and 59 DeepCrack parents, 200 CRACK500 fields or 118 CFD fields, with 102,400 paired draws. Within each seed and loss, aggregate counts before taking ratios, then average over the two losses and three seeds. The transferred intervals condition on the original calibration. Diagnostic draws re-estimate the cut separately for each head, seed and loss.

## Check the operating rule

We resize the double-precision score P−1 to the native annotation grid. For B true background pixels and a budget of b basis points, accept scores strictly above the (floor(B × b / 10,000) + 1)-th largest background score. A tied score at the boundary is excluded. A segment is recovered when at least half its skeleton pixels are covered. Its critical score is its ceil(length / 2)-th largest score. A segment qualifies when no more than the false-positive allowance of background pixels meet or exceed this score. [Tests](test_budget.py) compare rank-based recalibration with direct selection for odd and even lengths, ties and resampled groups.

## Recompute from weights on CUDA

Follow the [parent and frozen fitting instructions](../README.md) for seeds 17, 29 and 47. Keep the original archive filenames under data. Use runs/parent17/best.pt and runs/heads/ARM/s17/weights.pt with complete.json, repeating the pattern for all seeds. The exact original frozen weights are not bundled. A new fit can produce different estimates. Use a new directory, preserving the reference files.

```sh
python -m experiments.budget.config --data data --runs runs --out runs/budget.json
python -m experiments.budget.infer runs/budget.json runs/rescored
python -m experiments.budget.analysis --from-run runs/rescored
python -m experiments.budget.sensitivity --from-run runs/rescored
python -m unittest experiments.budget.test_budget
```

The optional --verify-original switch is intended only for the original weight files. It checks each original head digest and compares the counts of predicted pixels, true positives, eligible and recovered segments at the archived cutoff against the earlier records.
