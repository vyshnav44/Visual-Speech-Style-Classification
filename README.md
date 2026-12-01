# Visual Speech Style Classification

Visual-only classification of **scripted versus nonscripted speech** from facial movement in Casual Conversations v2 (CCv2). The research implementation includes an implemented GRU baseline, a Hierarchical Temporal Transformer, and an enhanced Transformer with high-frequency motion features. Audio and transcripts are not classifier inputs.

Research is complete. This repository supplies research source, aggregate evidence and an offline video inference interface for a separately developed webcam application. Apart from the minimal upload page in `web/`, it contains no frontend, API service, recorder or deployment.

| Experiment | Cohort | Reference / historical BA | Enhanced BA |
|---|---|---:|---:|
| Historical Transformer | Portuguese held-out | 85.19% | — |
| Historical Transformer | Hindi model-level zero-shot | 85.04% | — |
| Stage 11 matched comparison | Portuguese validation | 92.50% | 100.00% |
| Stage 12 frozen matched comparison | Portuguese held-out | 79.63% | 83.33% |
| Stage 12 frozen matched comparison | Hindi model-level zero-shot | 82.93% | 81.52% |

BA is conditional balanced accuracy, averaged across three fixed seeds. Historical and matched models use different training/temporal protocols. Enhanced features improve validation and modestly improve Portuguese held-out BA, but do not improve Hindi transfer. The paired subject intervals do not establish a BA improvement. See [full results](EXPERIMENTAL_RESULTS.md), [methodology](docs/METHODOLOGY.md) and [limitations](LIMITATIONS.md).

![Matched results; seed standard deviations](results/figures/matched_balanced_accuracy.png)

Start with [installation](INSTALLATION.md), [asset permissions and retrieval](DATA_AND_MODEL_ASSETS.md), [inference](MODEL_INFERENCE.md) and [team handover](TEAM_HANDOVER.md). Model weights and numerical normalization are supplied through a hash-verified **private runtime bundle pending owner permission review**. A public clone alone cannot predict until those assets are obtained. No dataset media or subject-level outputs are distributed.

```bash
# From the repository root, after setup and permitted asset import:
.venv-score/bin/python -B -m ccv2.inference \
  --video /path/to/consented_clip.mp4 \
  --subject-key demo-person --recording-key demo-take-001 \
  --extract-python .venv-video/bin/python
```

A minimal upload web page for videos up to 120 seconds is in [`web/`](web/README.md).

The default demonstration configuration is enhanced seed **1729**, fixed because it is the first predeclared development seed. It is not a best-held-out-seed choice. Probability is the model's scripted-class score, not calibrated certainty. A clip needs four eligible five-second windows; failed eligibility produces an explicit abstention.

See [reproducibility](REPRODUCIBILITY.md), [implementation inventory](docs/IMPLEMENTATION_INVENTORY.md), [publication readiness](PUBLICATION_READINESS.md) and [third-party notices](THIRD_PARTY_NOTICES.md). A project license has deliberately not been assigned; ownership and redistribution decisions remain open.
