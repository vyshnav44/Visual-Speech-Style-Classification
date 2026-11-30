# Limitations

The enhanced model improves matched Portuguese validation and modestly improves Portuguese held-out conditional balanced accuracy, while Hindi zero-shot balanced accuracy and AUROC decline. Portuguese held-out log loss also becomes worse despite a BA increase. This is not evidence of uniformly superior probability estimation or calibration.

Portuguese validation has only ten subjects and is repeatedly used for development/checkpoint selection. Perfect classification of eighteen eligible validation recordings does not imply perfect population generalization. Stage 12 cohorts were previously examined. Seed means/SDs reuse the same subjects; seeds are not independent cohorts. Subject-bootstrap intervals are descriptive and omit model-development and cohort-selection uncertainty. Paired balanced-accuracy difference intervals include zero.

Eligibility is conditional: Portuguese held-out coverage is90%, Hindi77.5%. Hindi coverage is asymmetric (59/60 nonscripted versus34/60 scripted); missing predictions can change the evaluated population. Coverage-adjusted accuracy counts abstentions in the denominator and must not be confused with eligible-only accuracy. Validity masks encode acquisition/detection/QC as well as possible movement information.

Scripted versus nonscripted recordings differ in duration, capture conditions, FPS and missingness. Historical duration-only/missingness controls are strong. Equal four-window budgets do not remove duration-correlated candidate pools or capture/domain confounding. No behavioral causality, language independence, fairness conclusion or state-of-the-art superiority is established.

Hindi is zero-shot at the classifier level: it does not train weights, normalization, threshold or select checkpoints. Its detection/crop preprocessing was adapted with prior Hindi inspection. It is not a wholly untouched target domain. New webcam capture is another domain and has no prospective generalization study here.

Eye-relative iris motion is not clinical gaze measurement, and EAR-derived dynamics are not annotated or validated blink-event/saccade detection. Pose derivatives are Euler-rate proxies contaminated by solver jitter; eye aperture and head motion can contaminate iris velocity. The combined enhanced representation has not isolated the causal contribution of each feature group.

The RGB24 recovery handles bit-depth transport, not HDR/HLG tone/gamut conversion. Historical base JPEG observations and appended native RGB observations have different acquisition/encoding histories. Runtime, decoder, device and tracker state can alter scores; exact CPU/GPU probability equivalence is not guaranteed. Probability is not calibrated certainty.

Inference requires a completed recording and four valid windows. It is not a frame-by-frame streaming classifier, speech-presence detector, lie detector or webcam recorder. No identity/emotion/health inference is supported. A technically eligible silent or acted clip can still be outside the intended research task. Current format/OS coverage is documented in `MODEL_INFERENCE.md`.

Public model release, project code license and private collaborator asset transfer remain owner decisions. A source-only clone lacks model weights/normalizers; full scientific replay also requires licensed datasets and restricted provenance artifacts.
