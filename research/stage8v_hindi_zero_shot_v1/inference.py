from research._paths import resolve as _ccv2_path
"""Prepared frozen evaluation. Stage8V does not execute this program's --execute arm."""
import argparse
import collections
import json
import math
from pathlib import Path
from contracts import HERE, load, require_freeze, save, sha, verify_bindings, require

def summaries(predictions, people, draws):
    import numpy as np
    from bootstrap_stats import point, bootstrap_values, interval, METRICS
    per_seed = []
    groups = collections.defaultdict(list)
    for (key, rr) in predictions.items():
        (model, seed) = key.split('_seed')
        values = bootstrap_values(rr, people, draws)
        row = dict(model=model, seed=int(seed), metrics=point(rr), confidence_intervals={m: interval(values[m]) for m in METRICS})
        per_seed.append(row)
        groups[model].append((row, values))

    def numeric(values):
        a = np.asarray([np.nan if v is None else v for v in values], dtype=float)
        return a
    result = {}
    dist = {}
    for (model, ss) in groups.items():
        result[model] = {}
        dist[model] = {}
        for metric in METRICS:
            a = numeric([r['metrics'][metric] for (r, _) in ss])
            finite = a[np.isfinite(a)]
            boot = np.mean(np.stack([d[metric] for (_, d) in ss]), axis=0)
            dist[model][metric] = boot
            result[model][metric] = dict(mean=float(finite.mean()) if len(finite) == 3 else None, sample_sd=float(finite.std(ddof=1)) if len(finite) == 3 else None, minimum=float(finite.min()) if len(finite) == 3 else None, maximum=float(finite.max()) if len(finite) == 3 else None, fixed_three_seed_mean_subject_ci=interval(boot))
    comparisons = {}
    ordered = ['transformer', 'gru', 'duration', 'missingness']
    for (i, a) in enumerate(ordered):
        for b in ordered[i + 1:]:
            comparisons[a + '_minus_' + b] = {}
            for metric in METRICS:
                (x, y) = (result[a][metric]['mean'], result[b][metric]['mean'])
                comparisons[a + '_minus_' + b][metric] = dict(difference=x - y if x is not None and y is not None else None, paired_subject_ci=interval(dist[a][metric] - dist[b][metric]))
    return dict(per_seed=per_seed, groups=result, paired_comparisons=comparisons)

def execute(source_path):
    seal = require_freeze()
    sources = load(source_path)
    require(isinstance(sources, list) and sources, 'Explicit completed feature-source bindings required')
    require(len({b['root'] for b in sources}) == len(sources), 'Duplicate feature roots')
    expected = {r['video_name'] for r in __import__('contracts').rows(HERE / 'recordings.csv')}
    names = []
    for b in sources:
        require(sha(Path(b['root']) / 'provenance.json') == b['provenance_sha256'], 'Feature provenance binding')
        require(sha(Path(b['root']) / 'SHA256SUMS') == b['manifest_sha256'], 'Feature manifest binding')
        names.extend((r['video_name'] for r in load(Path(b['root']) / 'provenance.json')['selection']))
    require(len(names) == 120 and set(names) == expected, 'All 120 registered records required before inference')
    output = HERE / 'inference_results'
    output.mkdir(mode=448)
    save(output / 'ACCESS_RECEIPT.json', dict(protocol_sha256=sha(HERE / 'PROTOCOL.json'), freeze_sha256=sha(HERE / 'FREEZE_SEAL.json'), source_bindings=sources, passes_per_checkpoint=1, automatic_retry=False, feature_payloads_opened=False))
    import torch
    from hindi_ingest import Inventory
    from predict import predict
    from eval_common import text_sha
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    inv = Inventory(sources)
    records = inv.load('test')
    people = load(HERE / 'PROTOCOL.json')['subject_ids']
    require(len(records) == 120 and {r.subject for r in records} == set(people), 'Registered cohort completeness')
    predictions = {}
    ledger = []
    with torch.inference_mode():
        for binding in verify_bindings():
            key = f"{binding['model']}_seed{binding['seed']}"
            checkpoint = torch.load(binding['checkpoint'], map_location='cpu', weights_only=True)
            require(text_sha(checkpoint['normalizer']) == binding['normalizer_sha256'], 'Checkpoint normalizer mismatch')
            (rr, digest) = predict(checkpoint, binding, records, inv.registry)
            predictions[key] = rr
            save(output / (key + '.json'), rr)
            ledger.append(dict(model=key, recordings=len(rr), state_sha256_before_and_after=digest))
    result = summaries(predictions, people, load(HERE / 'BOOTSTRAP_DRAWS.json'))
    result.update(subjects=60, recordings=120, checkpoints=12, training_or_normalizer_fit=False)
    save(output / 'RESULTS.json', result)
    save(output / 'LEDGER.json', ledger)
    require_freeze()
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check-only', action='store_true')
    g.add_argument('--execute', action='store_true')
    p.add_argument('--sources', type=Path)
    a = p.parse_args()
    if a.check_only:
        require_freeze()
        print('PREPARED: 60 Hindi subjects, 120 records, 12 bound checkpoints; no feature reads or inference.')
    elif a.sources is None:
        p.error('--execute requires explicit completed --sources bindings')
    else:
        execute(a.sources)
