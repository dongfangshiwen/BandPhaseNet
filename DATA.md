# Data and protocols

## Road images

Obtain the original files from the records below. Each ZIP must use the member paths in the matching `bandphasenet/protocol/*/manifest.csv`. Repack a publisher's download under those relative paths if it includes an extra top-level folder. The loader checks image dimensions against the mask and checks its foreground pixel count. Raw photographs and labels remain under the terms of their providers.

| Cohort | Data source | Archive and mask convention |
| --- | --- | --- |
| DeepCrack | [Liu et al. release](https://github.com/yhlleo/DeepCrack) | `deepcrack.zip` containing `train_img/`, `train_lab/`, `test_img/`, `test_lab/`. Foreground is brighter than 127. |
| Processed CRACK500 | [Exact dataset revision](https://huggingface.co/datasets/xcll/CRACK500_testdata/tree/843dba4a265c45091bdecd87d7a5434547fe33d4) | `crack500_processed.zip` with images and registered masks. These are the 200 processed views used in the paper. |
| CFD | [CrackForest Dataset](https://github.com/cuilimeng/CrackForest-dataset) | `cfd.zip`; the foreground label in the MATLAB segmentation array is 2. |

The supplied splits remove 12 training views with overlapping parent identifiers and one near-duplicate test view. Grayscale photographs use area resampling, training masks use nearest-exact interpolation, and bilinear interpolation returns predicted probabilities to the native annotation grid before rounding.

## External road surveys

Table 10 uses direct resizing and the source validation cutoff. The [EdmCrack600](https://github.com/mqp2259/EdmCrack600) and [CrackTrans](https://github.com/JzhongUTK/Pavement-crack-dataset) images and labels must be obtained from the providers. Keep the original CrackTrans ZIP intact. The [paired protocol](experiments/protocol/paired.json) records its SHA-256. The [Edmonton](experiments/protocol/edmonton.csv) and [CrackTrans](experiments/protocol/cracktrans.csv) manifests retain 593 of 600 and 312 of 455 pairs, respectively. No image from these two sets was used for fitting or selecting a threshold. Edmonton also served in an earlier input-scale analysis.

The [paired guide](experiments/paired/README.md) describes scoring and duplicate screening. Only the numerical results, manifests and code for these extensions are included here. Consult each provider for terms governing the source images and masks.

## Industrial fine-tuning

Each seed has a recorded schedule of 1,440 crops in 240 batches, with pixel coordinates, crop span, rotation, reflection and foreground count. The schedule selects 440 CSB, 480 CiF, 320 BAM and 200 dacl crops. The industrial base starts from the road checkpoint for the same seed. The spatial extension starts from that same road checkpoint with an initially zero correction. Its loss adds a balanced coarse foreground/background term with coefficient 0.1.

1. Obtain images and crack labels from [CSB v3](https://doi.org/10.4121/6162a9b6-2a20-4600-8207-e9dcd53a264a.v3), [Cracks in the Foundation](https://ibm.github.io/cracks-in-the-foundation-dataset/), [BAM hot cracking](https://doi.org/10.5281/zenodo.16919145) and [dacl10k](https://huggingface.co/datasets/Voxel51/dacl10k). Match the original photograph names, dataset rows or wire/field identifiers in `bandphasenet/protocol/industrial/source_keys.csv`. Prepare the native crack mask as a lossless raster aligned to each photograph, zero for background and nonzero for target cracks. CiF and dacl annotations should include the target crack class only.
2. Create `sources.csv` with columns `domain,id,image,mask`. Use the IDs from the crosswalk and paths relative to your CSV.
3. Reconstruct a seed's crop bank and fine-tune. The preparation step checks the four arrays against their original hashes.

```shell
python -m bandphasenet.prepare_bank --sources data/sources.csv --seed 17 --out data/bank17
python -m bandphasenet.adapt --bank data/bank17 --seed 17 --weights weights/bandphasenet-road-s17.pt --stage spatial --out runs/spatial17
```

Select `--stage industrial` for the base architecture or `--stage blockwise` for the same-size tile-wide control. The released checkpoints include the validated mask cutoffs for the published industrial base and spatial models. A newly fitted model requires calibration on development data before testing. BCL contributed no industrial training crops.

## Rechecking published road diagnostics

Extract `road-reanalysis.zip` from the release into its own directory. Install NumPy and threadpoolctl. Run `python recheck.py` and `python bootstrap.py` there to recompute the fixed-FPR, boundary and paired ROC diagnostics from the recorded counts. These scripts use the original native-grid histograms, selection rules and seeds.
