# Experimental results

All values below come from archived aggregate outputs. No new prediction-based metric estimation, tuning or model selection was performed. Probability threshold is0.5; class1 is scripted. Means and sample SD use all fixed seeds1729,2718,31415. Metrics are conditional on eligible recordings unless marked coverage-adjusted.

## Historical Transformer: separate protocol

| Cohort | BA mean ± seed SD | BA subject95% interval | AUROC mean ± SD | Log loss mean ± SD | Coverage / abstention |
|---|---:|---:|---:|---:|---:|
| Portuguese held-out | 85.19% ± 3.21pp | [77.08%, 93.33%] | 0.9383 ± 0.0214 | 0.348759 ± 0.069797 | 18/20 (90%);2/20 (10%) |
| Hindi model-level zero-shot | 85.04% ± 3.03pp | [78.82%, 90.70%] | 0.9339 ± 0.0089 | 0.445846 ± 0.068736 | 93/120 (77.5%);27/120 (22.5%) |

Historical F1 is not present in the supplied historical aggregate tables; it is not reconstructed here from private predictions. Full historical aggregate evidence includes controls in `results/historical_portuguese_summary.csv` and `results/historical_hindi_summary.json`. These scores do not belong in a controlled historical-versus-enhanced delta: historical training has epoch-varying windows; matched Stage11 uses fixed original windows throughout.

## Stage11: controlled Portuguese validation

| Arm | BA mean ± seed SD | F1 mean ± SD | AUROC mean ± SD | Log loss mean ± SD | Coverage / abstention |
|---|---:|---:|---:|---:|---:|
| reference | 92.50% ± 8.20pp | 91.90% ± 8.91pp | 0.975000 ± 0.025000 | 0.193729 ± 0.167587 | 18/20 (90%);2/20 (10%) |
| enhanced | 100.00% ± 0.00pp | 100.00% ± 0.00pp | 1.000000 ± 0.000000 | 0.042688 ± 0.052445 | 18/20 (90%);2/20 (10%) |

All three enhanced seeds classify all18 eligible validation records correctly; they reuse the same ten subjects. Class coverage is10/10 nonscripted and8/10 scripted (two scripted abstentions). Enhanced coverage-adjusted accuracy is90%, not100%. Reference seed1729 also has perfect decisions and lower log loss than enhanced1729. Do not infer calibrated probabilities or uniform seed improvement. Per-seed values, selected epochs and all three seeds are in `results/stage11_validation_metrics.csv`.

## Stage12: frozen matched evaluation

| Cohort | Arm | BA mean ± seed SD | F1 mean ± SD | AUROC mean ± SD | Log loss mean ± SD |
|---|---|---:|---:|---:|---:|
| portuguese | reference | 79.63% ± 6.42pp | 78.36% ± 10.13pp | 0.880658 ± 0.007128 | 0.555400 ± 0.165273 |
| portuguese | enhanced | 83.33% ± 5.56pp | 84.12% ± 5.23pp | 0.905350 ± 0.018858 | 0.739436 ± 0.496899 |
| hindi | reference | 82.93% ± 2.36pp | 77.54% ± 2.79pp | 0.946328 ± 0.016715 | 0.548481 ± 0.225747 |
| hindi | enhanced | 81.52% ± 3.96pp | 76.04% ± 4.35pp | 0.900465 ± 0.030675 | 0.766390 ± 0.083013 |

Portuguese:20 registered recordings/10 subjects;18 predictions/9 contributing subjects/9 complete eligible pairs;90% coverage,10% abstention. Each class is9/10 covered. Hindi:120 recordings/60 subjects;93 predictions/60 contributing subjects/33 complete pairs;77.5% coverage,22.5% abstention. Hindi nonscripted coverage59/60 (98.33%;1 abstention); scripted34/60 (56.67%;26 abstentions). Coverage is identical between matched arms. See `results/stage12_metrics.csv` for all per-seed confusion counts, accuracy/precision/recall/F1/AUROC/log loss, class coverage and coverage-adjusted accuracy.

| Cohort | Quantity | BA subject95% interval | AUROC subject95% interval | Log loss subject95% interval |
|---|---|---:|---:|---:|
| portuguese | reference | [68.75, 89.58] % | [0.786008, 0.972789] | [0.298866, 0.817024] |
| portuguese | enhanced | [66.67, 96.30] % | [0.755208, 1.000000] | [0.224204, 1.309685] |
| portuguese | enhanced_minus_reference | [-11.67, 20.37] pp | [-0.119792, 0.143333] | [-0.426027, 0.789211] |
| hindi | reference | [76.67, 88.63] % | [0.905926, 0.976571] | [0.373012, 0.747446] |
| hindi | enhanced | [74.72, 87.50] % | [0.844632, 0.946129] | [0.524696, 1.045203] |
| hindi | enhanced_minus_reference | [-6.41, 3.33] pp | [-0.091338, -0.005027] | [0.039849, 0.415223] |

Intervals resample registered paired subjects10,000 times, use shared draws between arms, and average metrics across the fixed three seeds per draw. All shown intervals have10,000 valid/zero undefined draws. Detailed metric intervals including F1 and coverage are in `results/stage12_subject_uncertainty.csv`. They describe subject resampling conditional on fixed fitted models; seed SD is a different quantity.

Enhanced minus reference mean BA is+3.70pp Portuguese and−1.41pp Hindi. Both BA difference intervals include zero. Enhanced improves validation and modestly improves Portuguese held-out BA, but does not improve Hindi zero-shot performance. Portuguese mean log loss worsens by0.184037; Hindi AUROC decreases by0.045862. The descriptive Hindi AUROC difference interval is negative; neither this nor a validation ceiling is proof of a causal feature mechanism.

The authoritative final report is `results/STAGE12_REPORT.md`, derived from `stage12_frozen_evaluation_v1/cpu_only_v1/recovery_rgb24_v1/`. Stale preparation/early evaluation summaries do not supersede it. No perfect-generalization, statistically established BA improvement, causal-behavioral or state-of-the-art claim is made.

## Temporal experiments

Stage10A/B original versus distributed four-window selection and Stage10C matched four-versus-six windows are documented in `docs/METHODOLOGY.md` and aggregate tables in `results/temporal/`. Those are development-only comparisons with different campaign cohorts; do not treat them as Stage12 held-out evidence.

## Literature

The audio study by Elisha et al. is a separate related-work reference in `docs/RELATED_WORK.md`. Its published scores are not directly comparable to these visual-only CCv2 results. Our implemented GRU is a local visual baseline, not that published system.
