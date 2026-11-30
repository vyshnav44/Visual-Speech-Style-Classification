from research._paths import resolve as _ccv2_path
"""Scientific freeze and input integrity; no model fitting or selection interfaces."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'stage8p_replication_controls_v1'))
from trainers import MaskOnlyTransformer, DurationLogistic, masks_only
from shared import HierarchicalTemporalTransformer, RecordingGRU, WindowPolicy, collate
from pooled_normalization import PooledNormalizer

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda : f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, data):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE):
        raise PermissionError('New Stage8Q outputs only')
    with path.open('x') as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())

def require_freeze():
    seal_path = HERE / 'FREEZE_SEAL.json'
    if not seal_path.is_file():
        raise PermissionError('Test payloads cannot open before durable Phase A freeze')
    seal = json.loads(seal_path.read_text())
    for (name, expected) in seal['phase_a_files'].items():
        if sha(HERE / name) != expected:
            raise ValueError('Frozen evaluation artifact changed: ' + name)
    for (name, expected) in json.loads((HERE / 'PROVENANCE.json').read_text())['input_hashes'].items():
        if sha(name) != expected:
            raise ValueError('Frozen input changed: ' + name)
    return seal
