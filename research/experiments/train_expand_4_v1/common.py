from research._paths import resolve as _ccv2_path
"""Pinned helper imports and deterministic artifact serialization; no processing."""
import csv
import gzip
import io
import json
import math
from pathlib import Path
import sys
from contextlib import contextmanager
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
for path in ('scripts', 'experiments/head_pose_v2_v1', 'experiments/pilot_sequence_loader_v1'):
    sys.path.insert(0, str(ROOT / path))
import extract_eye_features as eye_v1
import extract_eye_features_v2 as eye
import extract_temporal_features as temporal
import geometry
import solver
import comparison
import loader as sequences
HEAD_META = (*comparison.IDENTITY, 'landmark_file', 'frame', 'frame_index', 'timestamp_ms', 'detected', 'width', 'height', 'experiment_version')
HEAD_FIELDS = (*HEAD_META, *solver.new_result('C'))

def sanitize(value):
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, np.generic):
        return sanitize(value.item())
    if isinstance(value, float) and (not math.isfinite(value)):
        return str(value)
    if isinstance(value, dict):
        return {k: sanitize(v) for (k, v) in value.items()}
    if isinstance(value, (tuple, list)):
        return [sanitize(v) for v in value]
    return value

def restore(value):
    if isinstance(value, str) and value in ('nan', 'inf', '-inf'):
        return float(value)
    if isinstance(value, dict):
        return {k: restore(v) for (k, v) in value.items()}
    if isinstance(value, list):
        return [restore(v) for v in value]
    return value

@contextmanager
def gzip_jsonl(path):
    with Path(path).open('xb') as f:
        with gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf-8', newline='\n') as text:
                yield (lambda row: text.write(json.dumps(sanitize(row), sort_keys=True, allow_nan=False) + '\n'))

def write_csv(path, rows, fields):
    with Path(path).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def equivalent(a, b):
    if str(a) == str(b):
        return True
    try:
        (x, y) = (float(a), float(b))
        return math.isnan(x) and math.isnan(y) or math.isclose(x, y, abs_tol=1e-09, rel_tol=1e-09)
    except (TypeError, ValueError):
        return False

def compare_tables(actual, expected):
    if len(actual) != len(expected):
        raise ValueError('Table row count mismatch')
    for (a, b) in zip(actual, expected):
        if set(a) != set(b) or any((not equivalent(a[k], b[k]) for k in a)):
            raise ValueError('Table content/schema mismatch')
