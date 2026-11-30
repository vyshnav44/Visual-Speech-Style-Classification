from research._paths import resolve as _ccv2_path
"""Read-only access to the preserved Stage8 implementations and saved state."""
import hashlib
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
POOL = ROOT / 'stage8n_pooled_training_v1'
sys.path.insert(0, str(POOL))
from shared import Config, StepBudget, WindowPolicy, HierarchicalTemporalTransformer, FEATURES, fingerprint, seed_all, rng_state, restore_rng, sha
from pooled_data import PooledInventory, check, epoch_indices
from pooled_normalization import PooledNormalizer
from pooled_training import PooledTrainer
from pooled_metrics import evaluate
import torch
NORMALIZER = POOL / 'verification_v1/POOLED_NORMALIZATION.json'
TRAIN_MANIFEST = POOL / 'verification_v1/TRAIN_INVENTORY.json'
VALIDATION_MANIFEST = POOL / 'verification_v1/VALIDATION_INVENTORY.json'

def write_json(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE) or path.is_symlink():
        raise PermissionError('Writes must stay in the new Stage10A directory')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def verify_bindings():
    pins = json.loads((HERE / 'INPUT_BINDINGS.json').read_text())
    for (name, expected) in pins.items():
        if sha(ROOT / name) != expected:
            raise ValueError('Experiment source/state binding changed: ' + name)
    return pins

def verify_preparation():
    verify_bindings()
    seal = json.loads((HERE / 'PREPARATION_SEAL.json').read_text())
    for (name, expected) in seal.items():
        if sha(HERE / name) != expected:
            raise ValueError('Prepared implementation/check evidence changed: ' + name)
    report = json.loads((HERE / 'CHECK_RESULTS.json').read_text())
    if report['status'] != 'PASS' or report['real_optimizer_calls'] != 0:
        raise PermissionError('Passing check-only preparation required')

def load_development():
    """The existing inventory rejects test/Hindi payloads before loading."""
    verify_bindings()
    inventory = PooledInventory()
    train = inventory.load('train')
    validation = inventory.load('validation')
    validate_cohorts(train, validation, inventory.ownership)
    return (train, validation, inventory.ownership, inventory.loads)

def validate_cohorts(train, validation, ownership):
    check(train, ownership, 'train')
    check(validation, ownership, 'validation')
    check(train + validation, ownership)
    for (records, manifest) in ((train, TRAIN_MANIFEST), (validation, VALIDATION_MANIFEST)):
        reference = json.loads(manifest.read_text())
        if [(r.language, r.recording) for r in records] != sorted(((r.language, r.recording) for r in records)):
            raise ValueError('Canonical sampler order changed')
        if len(records) != len(reference):
            raise ValueError('Registered cohort size changed')
        by_name = {r['recording']: r for r in reference}
        policy = WindowPolicy()
        for r in records:
            m = by_name[r.recording]
            if (r.subject, r.language, r.split, r.label, r.source, r.duration) != (m['subject'], m['language'], m['split'], m['label'], m['source'], m['duration']):
                raise ValueError('Registered recording identity changed')
            if list(r.window_indices) != m['window_indices'] or len(policy.eligible(r)) != m['eligible_windows'] or [r.window_indices[i] for i in policy.select(r)] != m['fixed_window_indices']:
                raise ValueError('Registered windows/eligibility changed')
    if len(train) != 160 or len(validation) != 20 or any((r.language != 'portuguese' for r in validation)):
        raise ValueError('Only registered bilingual training and Portuguese validation permitted')
    if sum((bool(WindowPolicy().select(r)) for r in train)) != 149 or sum((bool(WindowPolicy().select(r)) for r in validation)) != 18:
        raise ValueError('Fixed eligible cohort changed')

def model_digest(model):
    return hashlib.sha256(b''.join((p.detach().cpu().numpy().tobytes() for p in model.parameters()))).hexdigest()
