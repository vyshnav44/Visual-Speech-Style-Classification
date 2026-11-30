from research._paths import resolve as _ccv2_path
"""Static scientific bindings and post-extraction training gate; no inference."""
import argparse
from common import HERE, ROOT, load, save, sha, implementation_hash

def verify_static():
    if load(HERE / 'TEST_RESULTS.json')['status'] != 'PASS':
        raise PermissionError('Passing focused tests required')
    pilot = load(HERE / 'pilot/PILOT_VERIFICATION.json')
    if pilot['status'] != 'PASS' or pilot['extraction_scoped_sha256'] != implementation_hash():
        raise PermissionError('Passing current extraction pilot required')
    for (name, expected) in load(HERE / 'SOURCE_BINDINGS.json').items():
        if sha(ROOT / name) != expected:
            raise ValueError('Historical scientific source changed: ' + name)
    for (name, expected) in load(HERE / 'PREPARATION_SEAL.json').items():
        if sha(HERE / name) != expected:
            raise ValueError('Prepared Stage 11 input changed: ' + name)

def verify_ready():
    verify_static()
    if load(HERE / 'EXTRACTION_VERIFICATION.json')['status'] != 'PASS':
        raise PermissionError('Full extraction verification required')
    gate = load(HERE / 'FULL_COHORT_VERIFICATION.json')
    if gate['status'] != 'PASS':
        raise PermissionError('Actual full-cohort tensor verification required')
    for (name, digest) in gate['input_sha256'].items():
        if sha(HERE / name) != digest:
            raise ValueError('Full-cohort verification input changed: ' + name)
    from dataset import load_original, motion_artifacts
    payload = load_original()
    artifacts = motion_artifacts(payload['records'])
    if len(artifacts) != 167:
        raise ValueError('Full matched eligible cohort required')
    normal = load(HERE / 'motion_normalizer.json')
    train = [r for r in payload['records'] if r['split'] == 'train' and r['selected']]
    if not normal['training_only'] or normal['fit_recordings'] != sorted((r['recording'] for r in train)):
        raise ValueError('Normalizer fitting cohort changed')
    if normal['fit_subjects'] != sorted({r['subject'] for r in train}):
        raise ValueError('Normalizer fitting subject mismatch')
    if normal['original_cache_sha256'] != sha(HERE / 'original_records.json.gz'):
        raise ValueError('Normalizer original cache mismatch')
    for (recording, digest) in normal['feature_hashes'].items():
        from pathlib import Path
        if sha(HERE / 'features' / (Path(recording).stem + '.json.gz')) != digest:
            raise ValueError('Normalizer source motion changed')
    if set(normal['feature_hashes']) != set(normal['fit_recordings']):
        raise ValueError('Incomplete normalizer source binding')
    if set(gate['feature_sha256']) != set(artifacts):
        raise ValueError('Full-cohort verification artifact inventory mismatch')
    for (recording, digest) in gate['feature_sha256'].items():
        from pathlib import Path
        if sha(HERE / 'features' / (Path(recording).stem + '.json.gz')) != digest:
            raise ValueError('Verified feature changed')
    return True
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ready', action='store_true')
    p.add_argument('--static', action='store_true')
    a = p.parse_args()
    verify_ready() if a.ready else verify_static()
    print('PREFLIGHT PASS')
