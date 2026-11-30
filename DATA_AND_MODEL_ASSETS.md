# Data and model assets

| Asset | Public repository | Prepared owner-only handover |
|---|---|---|
| Research source/configuration, aggregate metrics/figures | Included | Same source |
| Historical 19-channel Transformers, seeds1729/2718/31415 | Hash/lineage manifest only | Original checkpoints plus tensor-only runtime exports |
| Stage11 matched 19-channel reference, same seeds | Hash/lineage manifest only | Frozen Stage12 checkpoint copies plus tensor-only runtime exports |
| Enhanced51-channel Transformers, same seeds | Hash/lineage manifest only | Frozen Stage12 checkpoint copies plus tensor-only runtime exports |
| Original pooled/historical numerical normalization | Hash/feature contract only | Numerical-only runtime exports; original provenance-bearing state kept private |
| Motion numerical normalization | Hash/feature contract only | Numerical-only runtime export and original private state |
| Face-landmarker task | Required hash/official retrieval URL only | Pinned task inside private runtime bundle |
| Pooled GRU baseline checkpoints, same seeds | Source implementation only | Original private checkpoints for research traceability |
| Raw CCv2 videos/frames, landmarks, selected tensors, per-record probabilities | Excluded | Remain in licensed source/archive, not bundled for teammates |

No available checkpoint seed is retrospectively selected by held-out performance. The nine Transformer entries, selected epochs, original checkpoint hashes, tensor-only runtime file hashes and sizes are in `assets/MANIFEST.json`. Demonstration selection is enhanced1729, first predeclared seed. These are selected trained checkpoints, not synthetic warmup/test fixtures.

The local ignored `_private_handover/` is owner-only and **must never be committed or uploaded**. It includes original checkpoints that can embed paths, IDs, optimizer states and saved predictions. `runtime_assets/` instead contains only state dictionaries, feature/mean/scale JSONs and the required face task. A private compressed runtime bundle is prepared there for a later permitted transfer; no recipient access, link or sharing permission has been created.

After the owner/institution determines that checkpoint/normalizer and task sharing is permitted, transfer only the runtime bundle through an approved private channel. Teammates unpack outside public content and import:

```bash
tar -xzf /path/to/approved/ccv2_runtime_assets_v1.tar.gz -C /private/handover
.venv-score/bin/python -B -m tools.import_assets \
  --from-dir /private/handover/runtime_assets
```

The importer checks every file against the public manifest and refuses mismatched files. It does not contact the HPC host or require credentials. There is no public model download endpoint at preparation time; configuring an allowed delivery route is a remaining owner action. A private GitHub repository alone does not resolve dataset/model redistribution rights.

For independent face-task retrieval, the official versioned URL is:

```bash
mkdir -p assets/imported
curl --fail --location \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  --output assets/imported/face_landmarker.task
.venv-score/bin/python -c 'import hashlib; from pathlib import Path; p=Path("assets/imported/face_landmarker.task"); assert hashlib.sha256(p.read_bytes()).hexdigest()=="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"'
```

Check upstream model terms before use/redistribution. Canonical geometry additionally verifies internal `geometry_pipeline_metadata_landmarks.binarypb` SHA-256 `bdbcda96dfcb7da883da124aaa2c55dee49770d934f0fcc71747f8c21bdc75b4`. Alternate face assets may change geometry and are rejected. Third-party task binaries are not relicensed by this project.

Meta's [CCv2 agreement](https://ai.meta.com/datasets/casual-conversations-v2-downloads/) restricts dataset transfers and specifies particular uses. Its section2 addresses rights in participant-developed models. That supports a separate analysis of trained model assets; it is not automatic confirmation of this project's authorship, purpose compliance, feature/statistic export or application deployment rights. The owner must review the accepted agreement and institutional requirements. No legal permission is inferred from the dataset being downloadable.

Obtain raw CCv2 directly through Meta under the applicable agreement for any licensed research replay. Never use this repository to distribute raw/derived subject-level payloads. The original research archive remains private and is not a model download package.
