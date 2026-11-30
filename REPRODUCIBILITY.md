# Reproducibility and provenance

The original research archive remains the immutable authority. `provenance/ARCHIVE.json` records SHA-256 `043de19d5e308a7de88c32e653ee1ee9dcf3150afe541ea4e2dff4a498a1cffc` and the verified 5,676-file inventory. This repository is a deliberately selected export. It does not copy historical `.git`, raw videos, landmarks, per-recording predictions or the full archive.

`provenance/SOURCE_MAP.json` binds each selected source/evidence file to its original relative path/hash and staged hash, identifying modifications. Core Transformer, eye/head geometry, motion aggregation, selection and native decoding are reused. The `ccv2/` package changes imports/IO and strips unused campaign entry points; it does not redefine the scientific formulas. Extracted native observation function bodies are preserved with import routing only. `research/` keeps original versioned directory names and execution gates; absolute data/tool constants become configured bindings and explicit recording literals are withheld. AST formatting differs. Rebound source hashes must never be presented as original extraction seals.

`research/_paths.py` uses `CCV2_DATA_ROOT` for formerly external research-data paths and `CCV2_<TOOL>` for executable names. `tools/reference.py` adds the repository/module import paths, for example:

```bash
.venv-score/bin/python -B -m tools.reference stage11_high_frequency_motion_v1/train.py --help
```

This does not authorize or launch training. Full historical reruns require the **private** original split registries, feature-source bindings/checksum manifests, preparation seals, subject ownership and licensed CCv2 assets. The public source intentionally retains integrity checks and will stop if those bindings are unavailable or no longer match. Do not disable checks or replace fit cohorts to make a run start. Restoring the original private archive provides the exact originals; a relocated rerun needs a reviewed binding translation with original and translated hashes, labels/subjects/windows preserved, and new output directories. Full training replay was not performed and is not claimed one-command reproducible from a public clone.

Required private inputs include Indonesian compact training features, the registered Portuguese source-feature publications, subject split/recording manifests, base selected-tensor caches and motion artifacts, original face task, and per-checkpoint selection/evaluation evidence. These were inventoried in the preserved backup. The final Stage 12 base cache/native artifacts suffice for qualified frozen-feature replay, but do not replace every historical ingestion dependency. This handover's private runtime bundle alone suffices for new video inference; it does not contain those research datasets.

Historical training/GRU/temporal code, aggregate source tables, configurations and the source map preserve the development chain. The matched inference models use fixed original/motion normalization. Runtime exports remove fit identities and checkpoint metadata while retaining bit-identical tensor values; source and export SHA-256 values differ because serialization/metadata differ. `assets/MANIFEST.json` records both lineage and runtime hashes. Original checkpoint/normalizer files remain owner-only in `_private_handover/original_assets/`. Stage 12 frozen copies are checked against Stage 11 selected checkpoints.

Lightweight verification uses synthetic contracts and replay of existing predictions, without new model selection, training, refitting or comparative experiments. `verification/ARCHIVED_REPLAY.json` records tensor parity and probability tolerance. See `verification/VIDEO_SMOKE.json` for decoder/landmarker replay and any acquisition mismatch; full video equivalence is claimed only where that evidence passes. Existing archived CPU/GPU differences are not erased by CPU smoke checks.

To reproduce figures from aggregate evidence only:

```bash
.venv-score/bin/python -m pip install matplotlib
.venv-score/bin/python -B -m tools.plot_results
```

A public audit and file inventory are in `verification/`. The private source-preservation check compares before/after file metadata and hashes selected source/checkpoint inputs. No source/backup writes, Git history changes, new Slurm jobs or remote publication are part of this preparation.
