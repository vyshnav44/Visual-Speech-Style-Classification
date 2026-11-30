from research._paths import resolve as _ccv2_path
"""Timestamped within-window motion; pure Python, no scientific IO.

Pairs are split by time overlap across 200-ms bins. No pair crosses an invalid
observation, a declared break, an unsupported gap, window, or recording.
"""
import math
from common import NEW_FEATURES

def wrap_degrees(delta):
    return (delta + 180.0) % 360.0 - 180.0

def aggregate(observations, start, native_cadence, window_seconds=5.0):
    if native_cadence <= 0 or not math.isfinite(native_cadence):
        raise ValueError('Cadence')
    if not math.isclose(window_seconds, 5.0):
        raise ValueError('Only five-second windows')
    sums = [[0.0] * 16 for _ in range(25)]
    weights = [[0.0] * 16 for _ in range(25)]
    ear_samples = [[[], []] for _ in range(25)]
    previous = None
    pair_counts = [0] * 25
    discontinuities = 0
    for obs in observations:
        t = obs['t']
        v = obs['values']
        m = obs['valid']
        if not math.isfinite(t) or not start <= t < start + 5.0:
            raise ValueError('Observation outside selected window')
        if len(v) != 9 or len(m) != 9:
            raise ValueError('Base feature order/dimensions')
        if any((m[j] and (not math.isfinite(v[j])) for j in range(9))):
            raise ValueError('Nonfinite valid observation')
        if previous and t <= previous['t']:
            raise ValueError('Non-increasing PTS; never duplicate/interpolate frames')
        bin_index = min(24, int(math.floor((t - start) * 5.0 + 1e-09)))
        for (eye, j) in enumerate((0, 3)):
            if m[j]:
                ear_samples[bin_index][eye].append(v[j])
        if previous:
            dt = t - previous['t']
            a = previous['values']
            am = previous['valid']
            continuous = dt <= 1.5 * native_cadence + 1e-09 and (not obs.get('break_before', False))
            rates = {}
            if continuous:
                head = []
                pose_ok = not obs.get('pose_break_before', False)
                for (axis, j) in enumerate((6, 7, 8)):
                    delta = wrap_degrees(v[j] - a[j]) if m[j] and am[j] and pose_ok else None
                    if delta is not None and (not math.isclose(abs(delta), 180.0, abs_tol=1e-08)):
                        rates[axis] = delta / dt
                        head.append(rates[axis])
                if len(head) == 3:
                    rates[3] = math.sqrt(sum((x * x for x in head)))
                for (eye, base) in enumerate((1, 4)):
                    offset = 4 + eye * 3
                    for axis in (0, 1):
                        j = base + axis
                        if am[j] and m[j]:
                            rates[offset + axis] = (v[j] - a[j]) / dt
                    if offset in rates and offset + 1 in rates:
                        rates[offset + 2] = math.hypot(rates[offset], rates[offset + 1])
                for (eye, j) in enumerate((0, 3)):
                    if am[j] and m[j]:
                        offset = 10 + eye * 3
                        rates[offset] = (v[j] - a[j]) / dt
                        rates[offset + 1] = abs(rates[offset])
            else:
                discontinuities += 1
            for b in range(25):
                overlap = min(t, start + (b + 1) / 5.0) - max(previous['t'], start + b / 5.0)
                if overlap > 1e-12 and rates:
                    pair_counts[b] += 1
                    for (j, rate) in rates.items():
                        sums[b][j] += rate * overlap
                        weights[b][j] += overlap
        previous = obs
    values = [[0.0] * 16 for _ in range(25)]
    mask = [[False] * 16 for _ in range(25)]
    for b in range(25):
        for j in range(16):
            if weights[b][j] > 0:
                values[b][j] = sums[b][j] / weights[b][j]
                mask[b][j] = True
        for eye in (0, 1):
            if len(ear_samples[b][eye]) >= 2:
                j = 12 + 3 * eye
                values[b][j] = min(ear_samples[b][eye])
                mask[b][j] = True
    return dict(features=list(NEW_FEATURES), values=values, validity=mask, diagnostics=dict(observations=len(observations), valid_pair_intervals_by_bin=pair_counts, unsupported_gap_or_break_pairs=discontinuities))
