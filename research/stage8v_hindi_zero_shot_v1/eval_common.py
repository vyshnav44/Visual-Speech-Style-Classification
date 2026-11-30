from research._paths import resolve as _ccv2_path
"""Reuse preserved model/normalizer implementations; no fitting is called here."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from contracts import HERE, ROOT, require_freeze, sha, save
sys.path.insert(0, str(ROOT / 'stage8p_replication_controls_v1'))
from trainers import MaskOnlyTransformer, DurationLogistic, masks_only
from shared import HierarchicalTemporalTransformer, RecordingGRU, WindowPolicy, collate
from pooled_normalization import PooledNormalizer

def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, data):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE / 'inference_results'):
        raise PermissionError('Isolated Hindi inference output only')
    save(path, data)
