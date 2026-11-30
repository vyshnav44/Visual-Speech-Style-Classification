# Stage 11 representation

There are **25 numerical features, 25 masks and one original support channel**.
Both arms use exactly four original fixed hash-selected five-second windows and
25 positions per window. Reference input is `[B,4,25,19]`; enhanced input is
`[B,4,25,51]`. No temporal attention dimensions change.

## Exact channel ordering

Channels 0–8: `right_ear, right_iris_x, right_iris_y, left_ear, left_iris_x,
left_iris_y, pitch_deg, yaw_deg, roll_deg`, normalized with the exact saved
Stage8N training-only normalizer. Channels 9–17 are their original validity
masks; channel 18 is the original temporal-support mask. This 19-channel prefix
is identical between arms, including the original missingness and support.

Channels 19–34 append the measurements below in order. Channels 35–50 append
their respective validity masks in that same order. `MODEL_CONFIGURATION.json`
contains the full expanded ordering. Metadata is never included as features.

| Added offset | Feature | Units and interpretation |
|---|---|---|
| 0 | pitch_rate | signed Euler pitch difference / actual elapsed seconds; deg/s |
| 1 | yaw_rate | signed Euler yaw difference / actual elapsed seconds; deg/s |
| 2 | roll_rate | signed Euler roll difference / actual elapsed seconds; deg/s |
| 3 | euler_rate_norm | Euclidean norm of the three Euler rates; deg/s proxy |
| 4 | right_iris_vx | right iris x-coordinate change/s |
| 5 | right_iris_vy | right iris y-coordinate change/s |
| 6 | right_iris_speed | hypot(vx,vy) in the original eye-relative coordinates/s |
| 7 | left_iris_vx | left iris x-coordinate change/s |
| 8 | left_iris_vy | left iris y-coordinate change/s |
| 9 | left_iris_speed | hypot(vx,vy) in the original eye-relative coordinates/s |
| 10 | right_ear_rate | signed right EAR change/s |
| 11 | right_ear_abs_rate | absolute right EAR change/s before bin averaging |
| 12 | right_ear_min | minimum valid right EAR inside the bin; dimensionless |
| 13 | left_ear_rate | signed left EAR change/s |
| 14 | left_ear_abs_rate | absolute left EAR change/s before bin averaging |
| 15 | left_ear_min | minimum valid left EAR inside the bin; dimensionless |

## Native observations and alignment

For original window index `w`, its interval is `[5w,5w+5)` seconds relative to
the video's stream start. New bin `j` is `[5w+0.2j,5w+0.2(j+1))`, aligned to
the original 5-FPS slot's nominal timestamp `5w+0.2j`. The original nine values
remain the saved 5-FPS extraction, not replacements recomputed from these bins.
They came from the historical FFmpeg `fps=5` sampling grid. No claim is made
that a native frame coincides exactly with that resampled historical observation.
New landmark estimates use decoded RGB frames directly, while the original
saved measurements came from sampled JPEGs. This avoids a new lossy image
encoding step but is another acquisition difference in the appended channels;
the original nine measurements themselves remain unchanged.

FFmpeg seeks to each window; codec keyframe pre-roll can be decoded internally.
`trim` excludes all out-of-window PTS before landmark detection. A `select`
filter keeps the first actual native frame in each 1/30-second slot, at most
150 unique frames per selected window. Slots with no native frame stay empty.
There is no `fps` conversion, interpolation, frame duplication or invented PTS.
Adjacent selected-frame spacings may be irregular; the cap is a sampling budget
of one actual observation per target slot, not an assertion of exactly 30-FPS
instantaneous spacing. Actual integer decoded PTS/time-base are retained.
Stream start is subtracted only for alignment and is never a classifier input.

## Derivatives, gaps and aggregation

Each window starts a fresh detector and an empty derivative state. Use only
adjacent retained observations in that window; never join a filtered list of
valid detections. Both endpoints must be valid for each differentiated feature.
The pair must not have a declared observation/pose break. A missing observation
breaks that feature's derivative chain. No pair crosses windows or recordings.

The maximum accepted gap is 1.5 times the median actual retained-frame interval
in that window. This is an explicit sampling-contiguity rule: one cadence plus
half a cadence of timestamp tolerance, rejecting a skipped-cadence gap. It is
not a fitted motion/blink threshold. Irregular VFR pauses can therefore lose
derivative validity; the raw observations and gap counts remain available for
review. Native FPS, observation counts, cadence and timestamps are QC metadata
only. No interpolation or extrapolation crosses a rejected gap.

Euler differences wrap into `[-180,180)` degrees. Exact half-turns have ambiguous
sign and are invalid. The inherited Arm C per-frame solver rejects ambiguous
pose candidates, implausible orientation, poor geometry and excessive common-six
reprojection error using its previously frozen gates. Invalid estimates break
derivative continuity. Remaining finite accepted jumps are retained and exposed
in quality summaries: no unvalidated speed cutoff, clipping or smoothing is
introduced. Accepted pose-solver jitter/discontinuities remain a limitation;
these derivatives are **Euler rates, not exact physical 3D angular velocity**.

Rates use actual endpoint time differences. A valid pair's interval is split
at bin boundaries; each overlapped bin receives its rate weighted by overlap
duration. A derivative mask requires at least one valid adjacent pair with
positive overlap; it does not require both endpoints to lie inside that bin.
Magnitude/absolute-rate features average per-pair magnitudes before temporal
pooling, preserving movement that a signed average could cancel. EAR minima
require at least two valid native observations strictly inside the bin.
No smoothing, rate clipping, missing-value imputation or class-fitted threshold
is used. Invalid new values are represented as zero with a false feature mask.

## Eye coordinate conventions and blink limitation

The original anatomical MediaPipe eye conventions and v2 feature gates are
reused unchanged. Right x-axis: landmarks 33→133; left x-axis: 362→263.
Horizontal coordinates are in eye-width units. The perpendicular axis points
image-down; vertical iris position is measured from the mean upper lid in
projected eyelid-gap units. Iris centers are 468 and 473. These axes have
different denominators: the speed is an eye-coordinate movement proxy, not a
physical gaze-vector speed. Aperture changes, landmark noise and head movement
can contaminate especially vertical iris dynamics. Closed/invalid apertures
invalidate iris coordinates under the original v2 gates while valid EAR is
retained, including closure-like low EAR. Missing face/eye detections are not
reclassified as eye closure.

There is **no blink-event detector, onset count, closure threshold or saccade
detector**. The eight-window pilot has no annotated blink ground truth, and
many recordings have less than 25 native FPS. EAR rate, absolute rate and
within-bin minimum capture openness dynamics without an accuracy claim for
individual blink events. No clinical gaze accuracy is claimed.

## Training-only normalization and missingness

Original normalization is byte-identical to the saved Stage8N 149-recording
training-only state. Added features fit means/variances on the fixed selected
windows of the 149 eligible training recordings only, with equal language/class
cell weights and equal recording weights within cells. A feature's unobserved
records contribute no observations; observed weights are renormalized for that
feature. Constant training features use scale 1; wholly unobserved features use
mean 0, scale 1 and are explicitly reported. Validation contributes no fitting
statistics. New invalid entries stay zero after normalization; masks are not
normalized. No other preprocessing parameter is fitted.

Full extraction must report validity by feature, recording, class and split
before model training. New feature invalidity never removes an otherwise
eligible recording. A technical decode failure leaves no success marker and
blocks readiness for the complete matched cohort. Mask correlations with FPS,
class and duration remain potential indirect shortcuts, even though no such
metadata is explicitly added to the model.
