from research._paths import resolve as _ccv2_path
"""Explicit access to preserved implementations; no historical file is written."""
import hashlib
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STAGE8L = ROOT / 'stage8l_real_training_v1'
sys.path.insert(0, str(STAGE8L))
sys.path.insert(0, str(ROOT))
from data import Recording, FEATURES, WindowPolicy, collate, fingerprint, validate
from training import Config, StepBudget, seed_all, rng_state, restore_rng, Trainer as LegacyTrainer
from model import HierarchicalTemporalTransformer
from adapters import RecordingGRU, MissingnessOnly, DurationOnly as LegacyDuration
from metrics import evaluate as recording_metrics

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda : f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def check_sources():
    pins = json.loads((HERE / 'SOURCE_BINDINGS.json').read_text())
    for (name, expected) in pins.items():
        if sha(ROOT / name) != expected:
            raise ValueError('Preserved source changed: ' + name)
    return pins

def write_new(path, content):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE):
        raise PermissionError('Write only new Stage8N artifacts')
    with path.open('xb') as f:
        f.write(content)

def write_json(path, value):
    write_new(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode())
