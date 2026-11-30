# Stage12 frozen CPU evaluation after targeted RGB24 recovery

Generated 2026-11-30T16:22:36.515843+05:30. Six previously selected Stage11 checkpoints evaluated with the frozen0.5 classification threshold and matched original19/enhanced51-channel inputs. No training, tuning, checkpoint selection, calibration or new eligibility criteria.

Metrics below are conditional on eligible recordings. Coverage and abstentions remain separate. Means and sample standard deviations summarize three fixed model seeds on the same subjects; seed predictions are not independent subjects.

## Portuguese held-out

Registered20 recordings; predicted18; abstentions2; coverage90.00%. Registered subjects10; eligible subjects9; complete eligible pairs9. Class coverage: nonscripted9/10, scripted9/10.

| Metric | Original mean ± sample SD | Enhanced mean ± sample SD |
|---|---:|---:|
| accuracy | 79.63% ± 6.42% | 83.33% ± 5.56% |
| balanced_accuracy | 79.63% ± 6.42% | 83.33% ± 5.56% |
| precision | 81.11% ± 1.92% | 80.68% ± 7.45% |
| recall | 77.78% ± 19.25% | 88.89% ± 11.11% |
| f1 | 78.36% ± 10.13% | 84.12% ± 5.23% |
| auroc | 0.8807 ± 0.0071 | 0.9053 ± 0.0189 |
| log_loss | 0.555400 ± 0.165273 | 0.739436 ± 0.496899 |


| Seed | Arm | BA | AUROC | Log loss | TN / FP / FN / TP |
|---|---|---:|---:|---:|---|
| 1729 | reference | 83.33% | 0.8765 | 0.710642 | 7 / 2 / 1 / 8 |
| 1729 | enhanced | 83.33% | 0.9012 | 0.493657 | 8 / 1 / 2 / 7 |
| 2718 | reference | 83.33% | 0.8889 | 0.381653 | 7 / 2 / 1 / 8 |
| 2718 | enhanced | 77.78% | 0.9259 | 1.311328 | 6 / 3 / 1 / 8 |
| 31415 | reference | 72.22% | 0.8765 | 0.573904 | 8 / 1 / 4 / 5 |
| 31415 | enhanced | 88.89% | 0.8889 | 0.413324 | 7 / 2 / 0 / 9 |


| Paired enhanced − original | Three-seed mean | Sample SD |
|---|---:|---:|
| accuracy | 3.70% | 11.56% |
| balanced_accuracy | 3.70% | 11.56% |
| precision | -0.43% | 7.45% |
| recall | 11.11% | 29.40% |
| f1 | 5.76% | 15.27% |
| auroc | 0.0247 | 0.0123 |
| log_loss | 0.184037 | 0.646357 |

Percentage metric differences are percentage points. No best seed is selected.

| Subject-bootstrap quantity | Metric | 95% percentile interval | Valid / undefined draws |
|---|---|---|---|
| reference | balanced_accuracy | 68.75% to 89.58% | 10000 / 0 |
| reference | auroc | 0.7860 to 0.9728 | 10000 / 0 |
| reference | log_loss | 0.298866 to 0.817024 | 10000 / 0 |
| enhanced | balanced_accuracy | 66.67% to 96.30% | 10000 / 0 |
| enhanced | auroc | 0.7552 to 1.0000 | 10000 / 0 |
| enhanced | log_loss | 0.224204 to 1.309685 | 10000 / 0 |
| enhanced_minus_reference | balanced_accuracy | -11.67% to 20.37% | 10000 / 0 |
| enhanced_minus_reference | auroc | -0.1198 to 0.1433 | 10000 / 0 |
| enhanced_minus_reference | log_loss | -0.426027 to 0.789211 | 10000 / 0 |


## Hindi model-level zero-shot

Registered120 recordings; predicted93; abstentions27; coverage77.50%. Registered subjects60; eligible subjects60; complete eligible pairs33. Class coverage: nonscripted59/60, scripted34/60.

| Metric | Original mean ± sample SD | Enhanced mean ± sample SD |
|---|---:|---:|
| accuracy | 79.93% ± 3.78% | 78.14% ± 4.97% |
| balanced_accuracy | 82.93% ± 2.36% | 81.52% ± 3.96% |
| precision | 66.17% ± 5.54% | 63.97% ± 6.20% |
| recall | 94.12% ± 2.94% | 94.12% ± 2.94% |
| f1 | 77.54% ± 2.79% | 76.04% ± 4.35% |
| auroc | 0.9463 ± 0.0167 | 0.9005 ± 0.0307 |
| log_loss | 0.548481 ± 0.225747 | 0.766390 ± 0.083013 |


| Seed | Arm | BA | AUROC | Log loss | TN / FP / FN / TP |
|---|---|---:|---:|---:|---|
| 1729 | reference | 80.73% | 0.9292 | 0.802506 | 38 / 21 / 1 / 33 |
| 1729 | enhanced | 78.64% | 0.8993 | 0.671769 | 39 / 20 / 3 / 31 |
| 2718 | reference | 82.65% | 0.9472 | 0.472113 | 42 / 17 / 2 / 32 |
| 2718 | enhanced | 86.04% | 0.8704 | 0.826977 | 46 / 13 / 2 / 32 |
| 31415 | reference | 85.42% | 0.9626 | 0.370823 | 47 / 12 / 3 / 31 |
| 31415 | enhanced | 79.89% | 0.9317 | 0.800425 | 37 / 22 / 1 / 33 |


| Paired enhanced − original | Three-seed mean | Sample SD |
|---|---:|---:|
| accuracy | -1.79% | 6.48% |
| balanced_accuracy | -1.41% | 4.50% |
| precision | -2.20% | 9.10% |
| recall | 0.00% | 5.88% |
| f1 | -1.51% | 5.16% |
| auroc | -0.0459 | 0.0268 |
| log_loss | 0.217909 | 0.304240 |

Percentage metric differences are percentage points. No best seed is selected.

| Subject-bootstrap quantity | Metric | 95% percentile interval | Valid / undefined draws |
|---|---|---|---|
| reference | balanced_accuracy | 76.67% to 88.63% | 10000 / 0 |
| reference | auroc | 0.9059 to 0.9766 | 10000 / 0 |
| reference | log_loss | 0.373012 to 0.747446 | 10000 / 0 |
| enhanced | balanced_accuracy | 74.72% to 87.50% | 10000 / 0 |
| enhanced | auroc | 0.8446 to 0.9461 | 10000 / 0 |
| enhanced | log_loss | 0.524696 to 1.045203 | 10000 / 0 |
| enhanced_minus_reference | balanced_accuracy | -6.41% to 3.33% | 10000 / 0 |
| enhanced_minus_reference | auroc | -0.0913 to -0.0050 | 10000 / 0 |
| enhanced_minus_reference | log_loss | 0.039849 to 0.415223 | 10000 / 0 |


## RGB24 conversion and HDR/color-space limitations

The original extraction failed on3227_hindi_nonscripted_1.mp4: H.264 High10,yuv420p10le(10-bit),BT.2020/HLG. Automatic PPM output selected rgb48be(16-bit components),maximum65535; the intended uint8 RGB reader requires255. Recovery explicitly requests -pix_fmt rgb24 and validates maximum255. This is a uniform transport/bit-depth policy independent of labels or classifier performance.

All89 completed original artifacts were preserved after full hash/temporal/mask/reaggregation verification. Five representative8-bit controls gave byte-identical pixels/dimensions/PTS, and Portuguese/Hindi feature controls matched archived values exactly. Only22 unfinished Hindi records were recovered. The final111-record gate verifies original and recovered artifacts with their genuine distinct provenance. Actual timestamps, real-observation cap, four frozen windows,25-bin aggregation, eye/head geometry, historical Hindi crop, feature definitions, original19 channels and training-derived normalizers remain unchanged.

RGB24 is not HDR-to-SDR tone mapping or a calibrated BT.2020/HLG-to-sRGB gamut/transfer conversion. Output color metadata can remain BT.2020/HLG; capture/HDR differences may affect landmarks. No new tone/gamut mapping was introduced. Bit-depth compatibility does not establish colorimetric equivalence, validated blink detection or causal behavioral attribution.

## Interpretation and scope

Compare the matched frozen Stage11 reference with the enhanced checkpoints. These Portuguese and Hindi cohorts were previously examined; this is not untouched independent confirmation. Hindi is model-level zero-shot, with historical target-domain crop preprocessing adaptation. Report eligible-only scores together with coverage, class abstention, eligible-subject and complete-pair counts.

Subject intervals use10000 shared paired-subject draws per cohort and average metrics across the fixed seeds before arm comparisons. Undefined draws are reported. Intervals are descriptive, may degenerate for perfect empirical scores, and omit development, cohort-selection and training uncertainty. No claim of perfect generalization or state-of-the-art superiority follows.

The prior CPU/GPU probability-equivalence failures remain preserved. The qualified CPU backend reproduced validation decisions/rankings and archived CPU probabilities; small cross-device probability/log-loss differences were documented. New-cohort CPU/GPU equivalence is not guaranteed. Near-threshold annotations are retained without changing the threshold or excluding recordings. Duration,FPS,missingness,capture differences and motion-proxy limitations remain relevant.

## Evidence

Per-record predictions and per-seed/summary/paired/subject-uncertainty CSVs, BACKEND_SENSITIVITY_FLAGS.csv, EXTRACTION_VERIFICATION.json, EVALUATION_VERIFICATION.json, ROOT_CAUSE.md and RECOVERY_PLAN.md are alongside this report.
