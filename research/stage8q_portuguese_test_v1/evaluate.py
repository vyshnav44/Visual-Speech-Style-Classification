from research._paths import resolve as _ccv2_path
"""Single frozen Portuguese test pass. No optimizer, fitting, tuning or selection."""
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from common import HERE, ROOT, require_freeze, write_json, sha, utc, text_sha, HierarchicalTemporalTransformer, RecordingGRU, MaskOnlyTransformer, DurationLogistic, PooledNormalizer, masks_only, WindowPolicy, collate
from bootstrap_stats import point, bootstrap_values, interval, METRICS

def weights_digest(model):
    import hashlib
    h = hashlib.sha256()
    for (key, value) in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

@dataclass(frozen=True, slots=True)
class DurationInput:
    recording: str
    duration: float
    eligible: bool

def predict(checkpoint, binding, records, registry):
    name = binding['model']
    seed = binding['seed']
    torch.manual_seed(seed)
    state = checkpoint['model']
    normalizer_state = json.loads(checkpoint['normalizer'])
    if name == 'duration':
        model = DurationLogistic(normalizer_state['mean'], normalizer_state['scale'])
    else:
        model = {'transformer': HierarchicalTemporalTransformer, 'gru': RecordingGRU, 'missingness': MaskOnlyTransformer}[name]()
    model.load_state_dict(state, strict=True)
    model.eval()
    model.requires_grad_(False)
    before = weights_digest(model)
    policy = WindowPolicy()
    output = []
    projected = masks_only(records) if name == 'missingness' else records
    normalizer = None if name == 'duration' else PooledNormalizer.loads(checkpoint['normalizer'])
    for start in range(0, len(records), 8):
        rr = records[start:start + 8]
        if name == 'duration':
            inputs = [DurationInput(r.recording, r.duration, bool(policy.select(r))) for r in rr]
            durations = torch.tensor([r.duration for r in inputs])
            eligible = torch.tensor([r.eligible for r in inputs])
            (logits, abstain) = model(durations, eligible)
            selected = [[r.window_indices[i] for i in policy.select(r)] for r in rr]
        else:
            batch = collate(projected[start:start + 8], registry, policy, normalizer, None, 'missingness_only' if name == 'missingness' else 'primary')
            (logits, abstain) = model(batch['values'], batch['validity'], batch['support'])
            selected = batch['selected']
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite held-out logits; stop, no retry')
        for (i, r) in enumerate(rr):
            active = bool(policy.select(r))
            if bool(abstain[i]) != (not active):
                raise ValueError('Prediction coverage disagrees with frozen eligibility')
            p = float(logits[i].sigmoid()) if active else None
            output.append(dict(model=name, seed=seed, recording=r.recording, subject=r.subject, language=r.language, split=r.split, label=r.label, probability=p, prediction=int(p >= 0.5) if active else None, abstained=not active, abstention_reason=None if active else 'insufficient_eligible_windows', windows=selected[i]))
    if len(output) != 20 or len({r['recording'] for r in output}) != 20:
        raise ValueError('Duplicate or missing test predictions')
    if before != weights_digest(model):
        raise ValueError('Model state mutated during test inference')
    return (output, before)

def summarize(predictions, bindings, people, draws):
    runs = []
    distributions = {}
    groups = defaultdict(list)
    validation = json.loads((ROOT / 'stage8p_replication_controls_v1/SUMMARY.json').read_text())
    for binding in bindings:
        key = f"{binding['model']}_seed{binding['seed']}"
        rows = predictions[key]
        metric = point(rows)
        boot = bootstrap_values(rows, people, draws)
        distributions[key] = boot
        val = next((r for r in validation['runs'] if r['model'] == binding['model'] and r['seed'] == binding['seed']))
        runs.append(dict(model=binding['model'], seed=binding['seed'], metrics=metric, confidence_intervals={k: interval(boot[k]) for k in METRICS}, test_minus_validation={k: metric[k] - val[k] for k in ('balanced_accuracy', 'auroc', 'log_loss', 'nonscripted_recall', 'scripted_recall', 'coverage')}, checkpoint=binding['checkpoint'], checkpoint_sha256=binding['checkpoint_sha256']))
        groups[binding['model']].append(key)
    group_summary = {}
    group_distributions = {}
    for (name, keys) in groups.items():
        block = {}
        dists = {}
        for k in METRICS:
            values = np.array([next((r['metrics'][k] for r in runs if f"{r['model']}_seed{r['seed']}" == key)) for key in keys])
            boot_mean = np.mean(np.stack([distributions[key][k] for key in keys]), axis=0)
            dists[k] = boot_mean
            block[k] = dict(mean=float(values.mean()), sample_sd=float(values.std(ddof=1)), minimum=float(values.min()), maximum=float(values.max()), subject_bootstrap_ci_for_fixed_seed_mean=interval(boot_mean))
        group_summary[name] = block
        group_distributions[name] = dists
    comparisons = {}
    ordered = ('transformer', 'gru', 'duration', 'missingness')
    for (i, a) in enumerate(ordered):
        for b in ordered[i + 1:]:
            comparisons[f'{a}_minus_{b}'] = {k: dict(difference=group_summary[a][k]['mean'] - group_summary[b][k]['mean'], paired_subject_bootstrap_ci=interval(group_distributions[a][k] - group_distributions[b][k])) for k in METRICS}
    return dict(runs=runs, groups=group_summary, comparisons=comparisons)

def main():
    seal = require_freeze()
    started = time.monotonic()
    write_json(HERE / 'TEST_ACCESS_RECEIPT.json', dict(started_utc=utc(), freeze_sha256=sha(HERE / 'FREEZE_SEAL.json'), payloads_opened_before_receipt=False, inference_plan='one pass per 12 frozen checkpoints; no retries'))
    from test_ingest import Inventory
    inventory = Inventory()
    records = inventory.load('test')
    protocol = json.loads((HERE / 'PROTOCOL.json').read_text())
    expected = {r['video_name']: r for r in protocol['test_recordings']}
    policy = WindowPolicy()
    assert set(expected) == {r.recording for r in records}
    assert len(records) == 20 and len({r.subject for r in records}) == 10
    assert sum((bool(policy.select(r)) for r in records)) == 18
    assert all((sum((r.label == label and bool(policy.select(r)) for r in records)) == 9 for label in (0, 1)))
    assert all((r.split == 'test' and r.language == 'portuguese' for r in records))
    assert len({r.subject for r in records if policy.select(r)}) == 9
    write_json(HERE / 'TEST_WINDOW_SELECTION.json', [dict(recording=r.recording, subject=r.subject, label=r.label, source=r.source, eligible_windows=len(policy.eligible(r)), windows=[r.window_indices[i] for i in policy.select(r)], abstained=not bool(policy.select(r))) for r in records])
    confounds = []
    for r in records:
        ids = list(policy.select(r))
        confounds.append(dict(recording=r.recording, subject=r.subject, label=r.label, duration=r.duration, capture_environment=expected[r.recording]['capture_environment'], eligible=bool(ids), raw_validity_fraction=float(r.validity.sum() / (r.support.sum() * 9)), selected_missingness_fraction=float((~r.validity[ids]).float().mean()) if ids else None))
    write_json(HERE / 'CONFOUND_DESCRIPTIVES.json', confounds)
    bindings = json.loads((HERE / 'CHECKPOINTS.json').read_text())
    predictions = {}
    ledger = []
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode():
        for b in bindings:
            key = f"{b['model']}_seed{b['seed']}"
            if sha(b['checkpoint']) != b['checkpoint_sha256']:
                raise ValueError('Checkpoint changed after freeze')
            checkpoint = torch.load(b['checkpoint'], map_location='cpu', weights_only=True)
            if text_sha(checkpoint['normalizer']) != b['normalizer_sha256']:
                raise ValueError('Normalizer changed after freeze')
            (rows, digest) = predict(checkpoint, b, records, inventory.registry)
            predictions[key] = rows
            write_json(HERE / 'predictions' / f'{key}.json', rows)
            ledger.append(dict(model=b['model'], seed=b['seed'], forward_recording_identities=len(rows), prediction_passes=1, checkpoint_sha256=b['checkpoint_sha256'], model_state_sha256_before_and_after=digest, completed_utc=utc()))
    write_json(HERE / 'INFERENCE_LEDGER.json', ledger)
    with (HERE / 'recording_predictions.csv').open('x') as f:
        rows = [r for records_ in predictions.values() for r in records_]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draws = json.loads((HERE / 'BOOTSTRAP_DRAWS.json').read_text())
    result = summarize(predictions, bindings, protocol['test_subjects'], draws)
    result.update(status='PASS', protocol_sha256=sha(HERE / 'PROTOCOL.json'), freeze_sha256=sha(HERE / 'FREEZE_SEAL.json'), access_receipt_sha256=sha(HERE / 'TEST_ACCESS_RECEIPT.json'), registered_recordings=20, registered_subjects=10, predicted_per_checkpoint=18, abstentions_per_checkpoint=2, fixed_seed_count=3, resamples=10000, bootstrap_seed=1729, device='cpu', precision='FP32', optimizer_calls=0, normalization_fits=0, test_based_selection=False, completed_utc=utc(), elapsed_seconds=time.monotonic() - started)
    require_freeze()
    write_json(HERE / 'RESULTS.json', result)
    print(json.dumps(dict(status='PASS', checkpoints=12, prediction_rows=240, coverage='18/20 each', groups={name: {k: block[k] for k in ('balanced_accuracy', 'auroc', 'log_loss')} for (name, block) in result['groups'].items()}), indent=2))
if __name__ == '__main__':
    main()
