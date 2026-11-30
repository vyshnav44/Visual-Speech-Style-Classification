# Selected research implementation inventory

| Role | Preserved reference location | Portable inference reuse |
|---|---|---|
| Original GRU window classifier | `research/experiments/gru_training40_protocol_v1/model.py` | Research baseline only |
| GRU recording adapter and shortcut controls | `research/stage8l_real_training_v1/adapters.py` | Baseline documented separately |
| Original Hierarchical Transformer | `research/stage8l_real_training_v1/model.py` | `ccv2/models/historical.py` |
| Raw-window eligibility/hash selection, normalization, training | `research/stage8l_real_training_v1/` | `ccv2/selection.py`, frozen score adapter |
| Bilingual pooled ingestion/sampling/normalization/training | `research/stage8n_pooled_training_v1/` | Numerical frozen exports, not refitting |
| Historical full training and seed/control campaigns | `research/stage8o_multilingual_run_v1/`, `research/stage8p_replication_controls_v1/` | Historical checkpoint family |
| Historical Portuguese/Hindi frozen evaluation | `research/stage8q_portuguese_test_v1/`, `research/stage9b_hindi_frozen_inference_v1/`, `research/stage9c_hindi_final_analysis_v1/` | Aggregate evidence, private archival replay |
| Stage10 temporal selection/replication/window count | `research/stage10a_temporal_selection_v1/`, `research/stage10b_temporal_replication_v1/`, `research/stage10c_four_vs_six_v1/` | Original four-window rule retained |
| Stage11 matched reference/enhanced extraction/model/training | `research/stage11_high_frequency_motion_v1/` | `ccv2/models/motion.py`, `ccv2/features/motion.py`, `native.py` |
| Stage12 frozen evaluation/subject statistics/Hindi crop | `research/stage12_frozen_evaluation_v1/` | `ccv2/features/hindi_native.py`, `crop.py` |
| RGB24 final-recovery decoder | Original relative path in `SOURCE_MAP.json` | `ccv2/features/decoder.py` |
| Eye-v1/v2 and ArmC geometry/solver | `research/scripts/`, `research/experiments/head_pose_v2_v1/` | `ccv2/features/eyes_v1.py`, `eyes_v2.py`, `geometry.py`, `solver.py` |
| Configurations/channel contract | `configs/model.json`, `configs/training.json`, `configs/demo.json` | Frozen inference settings |
| Results and experiment evidence | `results/`, `provenance/`, `verification/` | Aggregates only |

The portable CLI did not already exist as a single video-path-to-result interface. Existing research entry points depended on sealed source registries, cached original19-channel tensors and HPC paths. The minimal `ccv2` adapter reuses their numerical functions and adds local-video IO/asset validation/result formatting. No model/web service is implemented.

Exact source paths, inclusion hashes and transformations are recorded in `provenance/SOURCE_MAP.json`. Full historical code and raw evidence remain in the private verified archive. Historical training40 experiments, synthetic smoke checkpoints, intermediate optimizer states, prepared-but-unexecuted reports, logs, scheduler records and duplicate screenshot/export bundles are not indiscriminately copied. The selected final aggregate reports take precedence over historical preparation text.
