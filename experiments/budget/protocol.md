# Paired operating points for narrow segments

This follow-up was specified after the original Table 9 results were known. It uses those existing checkpoints, test sets and narrow segment definitions. It is an exploratory analysis. No refitting, ensemble, morphology, image trigger or new split.

* Include both loss settings, three matched seeds (17, 29, 47), a frozen no-head parent per seed and its two 40-input heads per loss. Contrast dynamic minus fixed. Use all 49 validation fields to calibrate each fit separately. Primary estimates transfer the locked thresholds to all three cohorts.
* At 25, 50 and 100 basis points of background pixels, choose a strict cutoff from the pooled negative scores to allow at most floor(B × budget / 10000) false positives among B true background pixels. Exclude ties crossing the cap. Resize P−1 in float64. Check archival 8-bit predictions separately at the original Dice cut.
* Report achieved FPR, precision, recall, Dice and recovery at native label resolution. Average paired ratios over losses and seeds, not predictions. Use 102400 paired bootstrap draws over groups and seeds for recovery differences conditional on calibration, with simultaneous two-sided 95% intervals across all nine transferred contrasts (Bonferroni).
* For discrimination only, repeat the rank cut on each test cohort to match actual FPR between heads. These descriptive diagnostic thresholds use test labels, never inform transfer and do not define a deployable policy. Report all cells, including unfavorable results.
