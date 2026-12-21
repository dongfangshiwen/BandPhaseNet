# Manuscript tables

Each CSV preserves the values shown in the English manuscript. Two-level column headings are joined. Section labels span a row in the paper. Asterisks on CRACK500 denote the processed split. Confidence intervals and differences use unrounded estimates.

- [Table 1. Image sources, training sets, and evaluation units](table_01.csv)
- [Table 2. Road segmentation with validation-selected checkpoints under a 200-epoch budget](table_02.csv)
- [Table 3. Pixel precision, recall, and centerline coverage on road transfer sets (%)](table_03.csv)
- [Table 4. Three-seed decoder controls for Dice and narrow-segment recovery](table_04.csv)
- [Table 5. Paired gate and refinement experiment with five seeds per combination](table_05.csv)
- [Table 6. Matched heads on a common backbone, three seeds](table_06.csv)
- [Table 7. Separate minus shared corrections with frozen features or five-seed joint training](table_07.csv)
- [Table 8. Frozen-backbone performance by head and centered loss, three-seed means (%)](table_08.csv)
- [Table 9. Frozen-head effects and narrow-segment recovery at three background FPR budgets](table_09.csv)
- [Table 10. Road and survey results at source cutoffs, three-seed means (%)](table_10.csv)
- [Table 11. Foreground overlap after industrial adaptation on 1,440 crops per seed](table_11.csv)
- [Table 12. Inference cost per field and variation in road Dice across seeds](table_12.csv)
- [Table 13. Effect of spatial and uniform corrections on foreground Dice](table_13.csv)
- [Table 14. Foreground Dice and recovery of segments with diameter proxy D ≤ 2 pixels](table_14.csv)

The final six rows of Table 9 are dynamic minus fixed differences in narrow-segment recovery (percentage points). Validation transfers each source cutoff. Matched fits a separate cutoff on each test set for a diagnostic only. [Paired counts, intervals and definitions](../../budget/README.md).
