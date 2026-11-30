from research._paths import resolve as _ccv2_path
"""Metadata-only registration and integrity checks; no participant payload loading."""
import csv
import hashlib
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda : f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        import os
        os.fsync(f.fileno())

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def verify_bindings():
    bindings = load(HERE / 'CHECKPOINTS.json')
    require(len(bindings) == 12 and {(b['model'], b['seed']) for b in bindings} == {(m, s) for m in ('transformer', 'gru', 'duration', 'missingness') for s in (1729, 2718, 31415)}, 'Checkpoint set')
    ids = {r['subject_id'] for r in rows(HERE / 'subjects.csv')}
    names = {r['video_name'] for r in rows(HERE / 'recordings.csv')}
    for b in bindings:
        require(sha(b['checkpoint']) == b['checkpoint_sha256'], 'Checkpoint changed')
        require(sha(b['normalizer']) == b['normalizer_sha256'], 'Normalizer changed')
        normal = load(b['normalizer'])
        require(not ids & set(normal['fit_subjects']) and (not names & set(normal['fit_recordings'])), 'Target fitting overlap')
    return bindings

def require_freeze():
    seal = load(HERE / 'FREEZE_SEAL.json')
    for (name, digest) in seal['files'].items():
        require(sha(HERE / name) == digest, 'Frozen registration changed: ' + name)
    for (name, digest) in load(HERE / 'SOURCE_BINDINGS.json').items():
        require(sha(name) == digest, 'Preserved source changed: ' + name)
    for (name, digest) in load(HERE / 'SCIENTIFIC_SOURCE_PINS.json').items():
        require(sha(ROOT / name) == digest, 'Scientific source changed: ' + name)
    verify_bindings()
    return seal
