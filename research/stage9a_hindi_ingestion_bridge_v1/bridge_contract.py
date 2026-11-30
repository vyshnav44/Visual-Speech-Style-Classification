from research._paths import resolve as _ccv2_path
"""Narrow source authorization; all historical paths are opened read-only."""
import hashlib
import importlib.util
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Z = ROOT / 'stage8z_hindi_readiness_v1'
V = ROOT / 'stage8v_hindi_zero_shot_v1'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda : f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def checked_sources(sources=None):
    config = load(HERE / 'BINDINGS.json')
    require(sha(Z / 'SHA256SUMS.json') == config['stage8z_seal_sha256'], 'Stage8Z seal changed')
    for (name, digest) in load(Z / 'SHA256SUMS.json').items():
        require(sha(Z / name) == digest, 'Stage8Z artifact changed: ' + name)
    expected = load(Z / 'INFERENCE_SOURCES.json')
    require(config['sources'] == expected and len(expected) == 13, 'Stage8Z source set')
    if sources is not None:
        require(sources == expected, 'Only the exact ordered Stage8Z bindings are accepted')
    for b in expected:
        p = Path(b['root'])
        require(p.is_absolute() and p.resolve() == p and (not any((x.is_symlink() for x in (p, *p.parents)))), 'Redirected publication')
    return expected

def registration():
    spec = importlib.util.spec_from_file_location('_9a_frozen_registration', V / 'contracts.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def require_freeze():
    return registration().require_freeze()
