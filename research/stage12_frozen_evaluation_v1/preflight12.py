from research._paths import resolve as _ccv2_path
"""Static readiness; does not decode video, call classifiers or submit jobs."""
import argparse, shutil
from contracts12 import *
from extract12 import eval_sources, extraction_hash

def verify(full=False):
    eval_sources()
    implementation()
    for (name, h) in load(HERE / 'FROZEN_FILES_SHA256.json').items():
        require(sha(HERE / name) == h, 'Preserved frozen file changed: ' + name)
    for (p, h) in load(HERE / 'REVIEW_INPUT_SHA256.json').items():
        require(sha(p) == h, 'Review source changed: ' + p)
    for (name, h) in load(STAGE / 'SOURCE_BINDINGS.json').items():
        require(sha(ROOT / name) == h, 'Stage11 source binding changed: ' + name)
    if (HERE / 'PREPARATION_DATA_SHA256.json').exists():
        for (name, h) in load(HERE / 'PREPARATION_DATA_SHA256.json').items():
            require(sha(HERE / name) == h, 'Prepared contract changed: ' + name)
    c = load(HERE / 'COHORT_VERIFICATION.json')
    require(c['status'] == 'PASS', 'Cohort verification')
    for lang in ('portuguese', 'hindi'):
        require(c['cohorts'][lang]['videos_available'] == c['cohorts'][lang]['registered'], 'Missing source video')
    require(load(HERE / 'NORMALIZATION_VERIFICATION.json')['status'] == 'PASS', 'Training-only normalizers')
    for (lang, a) in load(HERE / 'REGISTRATION.json')['archives'].items():
        p = Path(a['path'])
        require((p.stat().st_size, p.stat().st_mtime_ns) == (a['bytes'], a['mtime_ns']), 'Archive identity changed')
    require(all((Path(p).is_file() for p in (EXTRACT_PYTHON, TORCH_PYTHON))), 'Runtime interpreters')
    require(shutil.disk_usage(HERE).free > 512 * 2 ** 20, 'Output filesystem headroom')
    if full:
        p = load(HERE / 'pilot/PILOT_VERIFICATION.json')
        require(p['status'] == 'PASS' and p['extraction_sha256'] == extraction_hash(), 'Pilot required before full extraction')
        require(load(HERE / 'TEST_RESULTS.json')['status'] == 'PASS', 'Focused tests')
    print('Static frozen preparation PASS' + ('; pilot gate PASS' if full else ''))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--full-ready', action='store_true')
    a = p.parse_args()
    verify(a.full_ready)
