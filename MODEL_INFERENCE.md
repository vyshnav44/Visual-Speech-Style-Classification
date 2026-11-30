# Model inference

`ccv2.inference.predict_video` accepts an existing local video and returns a JSON-compatible dictionary. It launches feature extraction in a child Python process, then loads verified weights with `weights_only=True`, applies frozen numerical normalization, uses CPU FP32 evaluation/inference mode and returns a thresholded scripted probability. No fitting, calibration or threshold selection occurs.

```bash
.venv-score/bin/python -B -m ccv2.inference \
  --video /path/to/clip.mp4 \
  --asset-dir assets/imported \
  --family enhanced --seed 1729 \
  --subject-key demo-person --recording-key demo-take-001 \
  --extract-python "$PWD/.venv-video/bin/python" \
  --preprocessing native_full_frame
```

```python
from ccv2.inference import predict_video
result = predict_video(
    '/path/to/clip.mp4', asset_dir='assets/imported',
    family='enhanced', seed=1729,
    subject_key='demo-person', recording_key='demo-take-001',
    extract_python='/path/to/repo/.venv-video/bin/python',
    preprocessing='native_full_frame',
)
```

A successful result has `classification` (`scripted` or `nonscripted`), `model_probability` (P(scripted)), `eligible=true`, `reason=null`, `status=predicted`, `model_family`, `seed`, `selected_windows`, `preprocessing`, `threshold=0.5`, `probability_label=scripted` and `probability_is_calibrated=false`. Probability ≥0.5 maps to scripted (label 1); below 0.5 maps to nonscripted (label 0).

Insufficient eligible windows produces `status=abstained`, `eligible=false`, null classification/probability and `reason=insufficient_eligible_windows`. Technical failures produce `status=error` with an explanatory error category, also null outputs. In an error, `eligible=false` means inference was not established; it does not diagnose the person's recording quality. CLI exits 0 for predictions and scientific abstentions, 2 for errors. Invalid CLI arguments also exit 2. Do not turn a missing probability into zero or display an abstention as nonscripted.

## Exact feature and temporal contract

Original numerical features, in order: right EAR, right iris x, right iris y, left EAR, left iris x, left iris y, pitch, yaw and roll. The 19-channel layout is nine normalized values, nine binary validity masks and one binary temporal-support value. `configs/model.json` enumerates all 51 enhanced channels. Appended channels are sixteen normalized motion values followed by their sixteen masks. Invalid numerical values become zero **after** normalization; masks/support are not standardized. The base loader couples each eye's two iris masks and rejects both on any same-eye rejection flag, using its frozen `eye_valid` function. Native motion retains its original component validity rule. Missing detections remain supported timestamps, with false component validity. Padding has no support. No smoothing, interpolation, forward-fill or prediction on absent data is allowed.

The historical base stream uses full-video FFmpeg `fps=5`, default JPEG encoding, default autorotation, no resizing, `-start_number 0`, and one continuous VIDEO-mode face tracker. Timestamp is sampled-frame-index ×200 ms, including the original zero-based grid. Frozen eye-v2 gates and canonical 33-point Arm C head fitting are reused. Frames are grouped into nonoverlapping five-second windows. A candidate requires all 25 supported positions and ≥20 positions where **all nine** features are valid. Partial tails are excluded. Fewer than four candidates causes abstention.

Choose four candidates by the original SHA-256 rank:

```
stage8b-window-v1|1729|subject_key|recording_key|window_index
```

Select the four smallest `(hash, window_index)` pairs and restore chronological order. No label, probability or quality ranking chooses a seed/window. For archived replay, use exact original subject text and filename, including padding conventions. For new clips, stable opaque keys are a documented deployment input: changing keys may change selected windows. This is the unavoidable identity adaptation for recordings absent from the research registry; selection mathematics is unchanged. Record keys and selected indices privately for reproducibility. No archive ID is automatically assigned to a webcam user.

For enhanced inputs, each selected window starts a fresh native VIDEO-mode tracker. Reuse the Stage 12 RGB24 decoder: first actual frame in each 1/30-second slot, ≤150 unique observations/window, preserved PTS/timebase, no interpolation/duplication, no observation outside `[5w,5w+5)`. Motion uses actual elapsed time and within-window median cadence for gap QC, then 25 aligned 200-ms bins. Its nineteen-channel prefix is the original JPEG-derived stream, not a replacement extracted from native frames. This two-stream acquisition distinction is deliberate.

`native_full_frame` is the default deployment mode and Portuguese mode. The optional `historical_native_first_crop` mode preserves the target-domain Hindi fallback: native full frame first, then the historical central ROI if detection fails, mapped back to original image coordinates. Choose mode explicitly; it is not inferred from a label or score. New webcam crops, mirrors, face resizing, browser-landmark replacements and sliding-window approximations would require separate qualification and are not silently applied.

## Video and webcam recording requirements

Inference processes a **completed recording**, not a live stream. At least 20 seconds of usable data are necessary; exactly 20 seconds can still fail because of missing/invalid frames. A practical demonstration recording target is 30–60 seconds, a deployment suggestion rather than an experimentally validated duration. The adapter accepts up to 180 seconds to bound demo workload, aborts extraction after ten minutes, and does not extend a recording or repeat windows. The 180-second cap/timeout is a deployment resource policy; archived frozen-feature scoring has no such duration cap.

MP4/H.264 was exercised locally. MOV, WebM and MKV can be attempted if the installed FFmpeg supports their codec and reports usable duration/FPS/PTS; these formats have not all been qualified. Use an upright, unmirrored, stationary view with one visible face, both eyes and sufficient facial pixel detail, steady lighting, no heavy occlusion and no intentional frame dropping. Prefer ordinary SDR video. No minimum resolution or FPS beyond the frozen geometry/eligibility gates has been experimentally established; low FPS, HDR/HLG, variable cadence and compression can affect validity. The sampler does not repair VFR gaps. RGB24 fixes transport bit depth and does not implement HDR tone/gamut mapping.

Eye-openness dynamics are not validated blink-event detection. No speech-presence detector is implemented; a face-containing silent clip is not automatically rejected as nonspeech. The webcam team must describe this task limitation without inventing a new research gate.

## Feature-only replay

For authorized private archived features:

```bash
.venv-score/bin/python -B -m ccv2.inference \
  --features /private/frozen_features.json --asset-dir assets/imported \
  --family reference --seed 1729
```

`predict_features(record, asset_dir, family, seed)` is the equivalent Python entry point. JSON requires `selected` (four chronological original indices or empty), `values [4,25,9]`, `validity [4,25,9]`, `support [4,25]`; enhanced records additionally require `motion_features` in exact order, `motion_values [4,25,16]` and `motion_validity [4,25,16]`. Values are unnormalized. Empty selections abstain without loading a checkpoint. This raw feature format is private derived data, not a public example dataset.

The `historical` family uses the original Transformer class and historical checkpoint normalizer; `reference` uses the matched Stage 11 class/checkpoint; `enhanced` uses 51 channels. All three available seeds are listed in `assets/MANIFEST.json`. Never retrospectively choose a seed based on evaluation results. Exact CPU/GPU probability equivalence and calibrated certainty are not claimed.
