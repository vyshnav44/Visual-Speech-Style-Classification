"""Exact historical base-stream validity semantics, separate from native motion."""

import math

GLOBAL_FLAGS = {'missing_detection', 'invalid_landmarks', 'image_dimensions_unavailable',
                'eye_landmarks_out_of_image'}

def boolean(value):
    if value not in ('True', 'False'):
        raise ValueError(f'Invalid Boolean {value!r}')
    return value == 'True'

def flags(value):
    parts = value.split(';') if value else []
    if len(parts) != len(set(parts)) or any(not p for p in parts):
        raise ValueError('Duplicate/empty quality flags')
    return frozenset(parts)

def eye_valid(row, eye, signal):
    """Exact extract_temporal_features.valid policy, copied to avoid imports/side effects."""
    fs = flags(row['quality_flags'])
    if not boolean(row['detected']) or fs & (GLOBAL_FLAGS | {eye+'_invalid_corner_geometry'}):
        return False
    if signal == 'iris':
        if any(f.startswith(eye+'_') for f in fs):
            return False
        names = (eye+'_iris_x', eye+'_iris_y')
    elif signal == 'ear':
        if fs & {eye+'_ear_nonfinite', eye+'_ear_out_of_range'}:
            return False
        names = (eye+'_ear',)
    else:
        raise ValueError('Unknown eye signal')
    return all(math.isfinite(float(row[n])) and 0 <= float(row[n]) <= 1 for n in names)
