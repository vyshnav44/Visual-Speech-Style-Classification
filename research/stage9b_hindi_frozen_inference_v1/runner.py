from research._paths import resolve as _ccv2_path
"""Isolated frozen Hindi runner. --check-only never calls a classifier.

--execute is prepared for separate authorization; no automatic retries or resume.
"""
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V = ROOT / 'stage8v_hindi_zero_shot_v1'
A = ROOT / 'stage9a_hindi_ingestion_bridge_v1'
sys.path[:0] = [str(A), str(V), str(ROOT / 'stage8n_pooled_training_v1')]
from bridge_contract import sha, load, require, checked_sources, require_freeze, registration
from bridge import Inventory, rows
import torch
from data import WindowPolicy, fingerprint
from inference import summaries
from bootstrap_stats import interval

def utc():
    return datetime.now(timezone.utc).isoformat()

def save(path, obj):
    require(Path(path).resolve().is_relative_to(HERE), 'New Stage9B output only')
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())

def claim_output(path):
    require(path == HERE / 'outputs/frozen_hindi_v1', 'Fixed versioned output required')
    require(path.parent.resolve() == path.parent and (not path.parent.is_symlink()), 'Redirected output parent')
    path.mkdir(mode=448)

def integrity():
    plan = load(HERE / 'PLAN.json')
    for (p, digest) in plan['pins'].items():
        require(sha(p) == digest, 'Prepared binding changed: ' + p)
    for (name, digest) in load(A / 'SHA256SUMS.json').items():
        require(sha(A / name) == digest, 'Stage9A artifact changed: ' + name)
    for (name, digest) in load(HERE / 'IMPLEMENTATION.json').items():
        require(sha(HERE / name) == digest, 'Stage9B implementation changed: ' + name)
    require_freeze()
    require(plan['checkpoints'] == registration().verify_bindings(), 'Exact frozen checkpoint bindings')
    require(plan['device'] == 'cpu' and plan['threads'] == 2 and (plan['passes_per_checkpoint'] == 1), 'Frozen execution configuration')
    return plan

def coverage(expected, people, draws):
    """Outcome-free coverage and pair reconciliation, including bootstrap CIs."""
    by = defaultdict(list)
    for r in expected.values():
        by[r['subject']].append(r)
    require(set(by) == set(people), 'Subject roster')
    pairs = []
    for subject in people:
        rr = sorted(by[subject], key=lambda r: r['label'])
        require(len(rr) == 2 and [r['label'] for r in rr] == [0, 1], 'Both conditions per subject')
        pairs.append(dict(subject=subject, recordings=[r['recording'] for r in rr], eligible_recordings=sum((r['eligible'] for r in rr)), complete_eligible_pair=all((r['eligible'] for r in rr)), abstaining_recordings=[r['recording'] for r in rr if not r['eligible']]))
    complete = {p['subject']: p['complete_eligible_pair'] for p in pairs}
    any_eligible = {p['subject']: p['eligible_recordings'] > 0 for p in pairs}
    eligible = sum((r['eligible'] for r in expected.values()))
    return dict(recordings=len(expected), eligible=eligible, abstentions=len(expected) - eligible, recording_coverage=eligible / len(expected), registered_subjects=len(people), complete_eligible_pairs=sum(complete.values()), incomplete_eligible_pairs=sum((not x for x in complete.values())), complete_pair_coverage=sum(complete.values()) / len(people), subjects_with_any_prediction=sum(any_eligible.values()), any_subject_coverage=sum(any_eligible.values()) / len(people), complete_pair_coverage_ci=interval([sum((complete[s] for s in draw)) / len(draw) for draw in draws]), any_subject_coverage_ci=interval([sum((any_eligible[s] for s in draw)) / len(draw) for draw in draws]), by_class={str(c): dict(registered=sum((r['label'] == c for r in expected.values())), eligible=sum((r['label'] == c and r['eligible'] for r in expected.values())), coverage=sum((r['label'] == c and r['eligible'] for r in expected.values())) / sum((r['label'] == c for r in expected.values()))) for c in (0, 1)}, pairs=pairs)

def preflight():
    plan = integrity()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    inv = Inventory()
    records = inv.load('test')
    people = load(V / 'PROTOCOL.json')['subject_ids']
    draws = load(V / 'BOOTSTRAP_DRAWS.json')
    require(len(draws) == 10000 and all((len(d) == 60 and set(d) <= set(people) for d in draws)), 'Registered bootstrap draws')
    reference = {r['recording']: r for r in load(A / 'RECORDINGS.json')}
    require(len(records) == len({r.recording for r in records}) == 120, '120 unique recordings')
    require({r.recording for r in records} == set(reference), 'Exact Stage9A recording set')
    policy = WindowPolicy()
    expected = {}
    for r in records:
        ref = reference[r.recording]
        selected = [r.window_indices[i] for i in policy.select(r)]
        require((r.subject, r.label, r.source, selected) == (ref['subject'], ref['label'], ref['source'], ref['selected_window_indices']), 'Frozen recording/selection binding')
        require(bool(selected) == ref['eligible'] and r.split == 'test' and (r.language == 'hindi'), 'Frozen eligibility/role')
        expected[r.recording] = dict(recording=r.recording, subject=r.subject, label=r.label, language=r.language, split=r.split, eligible=bool(selected), windows=selected)
    cov = coverage(expected, people, draws)
    require((cov['eligible'], cov['abstentions'], cov['complete_eligible_pairs'], cov['incomplete_eligible_pairs']) == (93, 27, 33, 27), 'Registered full-cohort coverage')
    require(cov['by_class']['0']['eligible'] == 59 and cov['by_class']['1']['eligible'] == 34, 'Class coverage')
    checks = load(A / 'CHECKPOINT_COMPATIBILITY.json')
    require(len(checks) == 12 and all((c['status'] == 'PASS' and c['strict_state_dict_load'] for c in checks)), 'Stage9A compatibility evidence')
    for (binding, check) in zip(plan['checkpoints'], checks):
        require(all((check[k] == v for (k, v) in binding.items())), 'Stage9A checkpoint evidence binding')
        n = load(binding['normalizer'])
        require(not set(n['fit_subjects']) & set(people) and (not set(n['fit_recordings']) & set(expected)), 'No target normalization fit')
    return (plan, inv, records, expected, people, draws, cov)
PREDICTION_FIELDS = {'model', 'seed', 'recording', 'subject', 'language', 'split', 'label', 'probability', 'prediction', 'abstained', 'abstention_reason', 'windows'}

def validate_predictions(rr, binding, expected):
    require(len(rr) == len(expected) and len({r['recording'] for r in rr}) == len(expected), 'Prediction completeness')
    require({r['recording'] for r in rr} == set(expected), 'Prediction recording set')
    for r in rr:
        require(set(r) == PREDICTION_FIELDS, 'Prediction schema')
        ref = expected[r['recording']]
        require(r['model'] == binding['model'] and r['seed'] == binding['seed'], 'Prediction checkpoint')
        require(all((r[k] == ref[k] for k in ('recording', 'subject', 'language', 'split', 'label', 'windows'))), 'Prediction metadata/windows')
        require(type(r['abstained']) is bool and r['abstained'] == (not ref['eligible']), 'Prediction abstention')
        if ref['eligible']:
            p = r['probability']
            require(type(p) in (int, float) and math.isfinite(p) and (0 <= p <= 1), 'Eligible probability')
            require(type(r['prediction']) is int and r['prediction'] == int(p >= 0.5) and (r['abstention_reason'] is None), 'Frozen threshold')
        else:
            require(r['probability'] is None and r['prediction'] is None and (r['abstention_reason'] == 'insufficient_eligible_windows'), 'Null abstention')

def check_only():
    from check_reporting import run_tests
    forbidden = []

    def guard(frame, event, arg):
        if event == 'call' and frame.f_code.co_name in ('forward', 'predict', 'execute', 'fit', 'fit_standardizer'):
            forbidden.append(frame.f_code.co_name)
            raise RuntimeError('Forbidden during check-only: ' + frame.f_code.co_name)
    sys.setprofile(guard)
    try:
        (plan, inv, records, expected, people, draws, cov) = preflight()
        before = fingerprint(records, inv.registry)
        tests = run_tests()
        require(fingerprint(records, inv.registry) == before, 'Load-only records mutated')
        integrity()
        require(not Path(plan['output']).exists(), 'Execution already claimed')
        require(not (V / 'inference_results').exists(), 'Original inference path unexpectedly used')
        require(not forbidden, 'Classifier/fitting call during check-only')
        result = dict(status='PASS', stage='9B_PREPARATION', checked_utc=utc(), decision='GO_FOR_SEPARATELY_AUTHORIZED_EXECUTION', coverage=cov, implementation_sha256=sha(HERE / 'IMPLEMENTATION.json'), plan_sha256=sha(HERE / 'PLAN.json'), checkpoints=plan['checkpoints'], reporting_tests=tests, classifier_forward_calls=0, hindi_predictions_generated=0, registered_bootstrap_draws=len(draws), registered_bootstrap_sha256=sha(V / 'BOOTSTRAP_DRAWS.json'), source_feature_fingerprint=before, execution_output_created=False, relaxed15='DEFERRED')
        target = HERE / 'checks' / ('CHECK_ONLY_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.json')
        save(target, result)
        print(json.dumps(dict(status=result['status'], coverage={k: v for (k, v) in cov.items() if k != 'pairs'}, tests=tests, report=str(target), classifier_forward_calls=0, hindi_predictions_generated=0), indent=2))
    finally:
        sys.setprofile(None)

def execute():
    (plan, inv, records, expected, people, draws, cov) = preflight()
    checks = sorted((HERE / 'checks').glob('CHECK_ONLY_*.json'))
    require(checks, 'Passing preparation report required')
    prepared = load(checks[-1])
    require(prepared['status'] == 'PASS' and prepared['implementation_sha256'] == sha(HERE / 'IMPLEMENTATION.json') and (prepared['plan_sha256'] == sha(HERE / 'PLAN.json')), 'Passing check must bind this prepared implementation')
    before = fingerprint(records, inv.registry)
    output = Path(plan['output'])
    claim_output(output)
    save(output / 'ACCESS_RECEIPT.json', dict(started_utc=utc(), source_bindings=checked_sources(), plan_sha256=sha(HERE / 'PLAN.json'), implementation_sha256=sha(HERE / 'IMPLEMENTATION.json'), protocol_sha256=sha(V / 'PROTOCOL.json'), registered_bootstrap_sha256=sha(V / 'BOOTSTRAP_DRAWS.json'), loaded_recordings=120, eligible=93, abstentions=27, passes_per_checkpoint=1, automatic_retry=False, cohort_loaded_before_receipt=True))
    try:
        from predict import predict
        predictions = {}
        ledger = []
        save(output / 'COVERAGE.json', cov)
        with torch.inference_mode():
            for b in plan['checkpoints']:
                key = f"{b['model']}_seed{b['seed']}"
                save(output / (key + '_STARTED.json'), dict(binding=b, started_utc=utc(), pass_number=1))
                c = torch.load(b['checkpoint'], map_location='cpu', weights_only=True)
                import hashlib
                require(hashlib.sha256(c['normalizer'].encode()).hexdigest() == b['normalizer_sha256'], 'Embedded normalizer')
                (rr, digest) = predict(c, b, records, inv.registry)
                validate_predictions(rr, b, expected)
                save(output / (key + '.json'), rr)
                ledger.append(dict(model=key, state_sha256_before_and_after=digest, recordings=len(rr), predictions=93, abstentions=27, pass_number=1))
                save(output / (key + '_COMPLETED.json'), ledger[-1])
                predictions[key] = rr
                del c
        result = summaries(predictions, people, draws)
        result.update(subjects=60, recordings=120, checkpoints=12, coverage=cov, training_or_normalizer_fit=False, primary_model='transformer', primary_endpoint='balanced_accuracy', interpretation=load(HERE / 'DISCLOSURES.json'))
        require(fingerprint(records, inv.registry) == before, 'Records changed during execution')
        integrity()
        save(output / 'RESULTS.json', result)
        save(output / 'LEDGER.json', ledger)
        save(output / 'COMPLETE.json', dict(completed_utc=utc(), checkpoints=12, passes_per_checkpoint=1, results_sha256=sha(output / 'RESULTS.json'), ledger_sha256=sha(output / 'LEDGER.json')))
    except BaseException as error:
        save(output / 'FAILED.json', dict(failed_utc=utc(), error_type=type(error).__name__, error=str(error), automatic_retry=False, action='Stop; preserve this directory. Never automatically resume or rerun.'))
        raise
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check-only', action='store_true')
    group.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.check_only:
        check_only()
    else:
        execute()
