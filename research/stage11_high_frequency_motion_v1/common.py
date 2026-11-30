from research._paths import resolve as _ccv2_path
"""Stage 11 file contracts. All writes are confined to this new directory."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import os
import tempfile
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXTRACT_PYTHON = _ccv2_path('data', 'envs/ccv2_gaze/bin/python')
TRAIN_PYTHON = _ccv2_path('tool', 'python3')
FFMPEG = _ccv2_path('data', 'envs/ccv2_gaze/bin/ffmpeg')
FFPROBE = _ccv2_path('data', 'envs/ccv2_gaze/bin/ffprobe')
BASE_FEATURES = ('right_ear', 'right_iris_x', 'right_iris_y', 'left_ear', 'left_iris_x', 'left_iris_y', 'pitch_deg', 'yaw_deg', 'roll_deg')
NEW_FEATURES = ('pitch_rate', 'yaw_rate', 'roll_rate', 'euler_rate_norm', 'right_iris_vx', 'right_iris_vy', 'right_iris_speed', 'left_iris_vx', 'left_iris_vy', 'left_iris_speed', 'right_ear_rate', 'right_ear_abs_rate', 'right_ear_min', 'left_ear_rate', 'left_ear_abs_rate', 'left_ear_min')
CHANNELS = (*BASE_FEATURES, *('valid_' + x for x in BASE_FEATURES), 'temporal_support', *NEW_FEATURES, *('valid_' + x for x in NEW_FEATURES))
VERSION = 'stage11-fixed-four-native-motion-v1'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda : f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def atomic(path, raw):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise PermissionError('Stage 11 writes only')
    path.parent.mkdir(parents=True, exist_ok=True)
    (fd, tmp) = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def save(path, value):
    atomic(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())

def save_gz(path, value):
    atomic(path, gzip.compress(json.dumps(value, allow_nan=False, separators=(',', ':')).encode(), mtime=0))

def load(path):
    path = Path(path)
    if path.suffix == '.gz':
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text())

def csv_write(path, rows, fields=None):
    import io
    rows = list(rows)
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=fields or list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    atomic(path, buf.getvalue().encode())

def require_compute():
    import socket
    if not os.environ.get('SLURM_JOB_ID') or socket.gethostname().startswith(('master', 'login')):
        raise PermissionError('Video decoding/detection/training requires a compute-node Slurm allocation')

def implementation_hash():
    return hashlib.sha256(json.dumps({name: sha(HERE / name) for name in ('common.py', 'motion.py', 'extract.py')}, sort_keys=True).encode()).hexdigest()
