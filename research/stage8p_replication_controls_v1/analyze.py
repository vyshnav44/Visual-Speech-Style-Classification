from research._paths import resolve as _ccv2_path
"""Independent saved-output audit and descriptive three-seed validation summary."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics
import torch
from controller import HERE, ROOT, preservation, sha, equal, write_json
from pooled_metrics import evaluate
METRICS = ('balanced_accuracy', 'auroc', 'log_loss', 'nonscripted_recall', 'scripted_recall', 'coverage')

def audit_run(path, model, seed):
    result = json.loads((path / 'RESULTS.json').read_text())
    execution = json.loads((path / 'EXECUTION.json').read_text())
    assert result['status'] == 'PASS'
    metadata = {r['recording']: r for r in json.loads((ROOT / 'stage8n_pooled_training_v1/verification_v1/VALIDATION_INVENTORY.json').read_text())}
    stop_reference = best_score = None
    bad = 0
    for epoch in range(1, result['epochs'] + 1):
        row = json.loads((path / f'epoch_{epoch:03d}.json').read_text())
        assert sha(path / f'epoch_{epoch:03d}.pt') == row['checkpoint_sha256']
        assert len(row['steps']) == 20 and sum((s['predicted'] for s in row['steps'])) == 156
        assert all((s['updated'] and s['abstentions'] == 0 and math.isfinite(s['loss']) and math.isfinite(s['gradient_norm']) for s in row['steps']))
        assert math.fsum((s['loss'] * s['predicted'] for s in row['steps'])) / 156 == row['summary']['train_loss']
        assert evaluate(row['predictions'], 0, seed) == row['validation']
        assert len(row['predictions']) == len({r['recording'] for r in row['predictions']}) == 20
        for r in row['predictions']:
            m = metadata[r['recording']]
            assert all((r[k] == m[k] for k in ('subject', 'language', 'label')))
            assert (r['probability'] is not None) == m['eligible'] and r['windows'] == m['fixed_window_indices']
        metric = row['validation']['overall']
        assert metric['predicted'] == 18 and metric['abstentions'] == 2
        score = metric['log_loss']
        if best_score is None or score < best_score:
            (best_score, best_epoch) = (score, epoch)
        if stop_reference is None or score < stop_reference - 0.0001:
            (stop_reference, bad) = (score, 0)
        else:
            bad += 1
        assert row['summary']['bad_epochs'] == bad
        assert row['summary']['best_epoch'] == best_epoch
        if bad >= 15:
            assert epoch == result['epochs']
    assert result['updates'] == result['epochs'] * 20 and result['best_epoch'] == best_epoch
    assert bad >= 15 or result['epochs'] == 100
    assert result['best_validation_loss'] == best_score
    selected = json.loads((path / f'epoch_{best_epoch:03d}.json').read_text())
    best = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    last = torch.load(path / f"epoch_{result['epochs']:03d}.pt", map_location='cpu', weights_only=True)
    assert sha(path / 'best.pt') == sha(path / f'epoch_{best_epoch:03d}.pt') == result['best_checkpoint_sha256']
    assert equal(best['model'], last['best_state'])
    for (state, epoch) in [(best, best_epoch), (last, result['epochs'])]:
        assert state['epoch'] == epoch and state['updates'] == epoch * 20 and (state['cursor'] == 0)
        for v in state['model'].values():
            assert torch.isfinite(v).all()
        for opt in state['optimizer']['state'].values():
            assert int(opt['step']) == epoch * 20
            assert all((torch.isfinite(v).all() for v in opt.values() if isinstance(v, torch.Tensor)))
        assert state['rng']['cuda'] is not None
    return dict(model=model, seed=seed, job_id=execution['job_id'], epochs=result['epochs'], updates=result['updates'], selected_epoch=best_epoch, **{m: selected['validation']['overall'][m] for m in METRICS}, nonscripted_correct=round(selected['validation']['overall']['nonscripted_recall'] * 10), scripted_correct=round(selected['validation']['overall']['scripted_recall'] * 8), predictions=18, abstentions=2, best_checkpoint=str(path / 'best.pt'), best_checkpoint_sha256=result['best_checkpoint_sha256'], stopping_reason=result['stopping_reason'], runtime_seconds=execution['total_process_seconds'], peak_gpu_allocated_bytes=execution['peak_gpu_allocated_bytes'], run_path=str(path))

def main():
    campaign = json.loads((HERE / 'CAMPAIGN_RESULT.json').read_text())
    assert campaign['status'] == 'PASS' and campaign['research_runs'] == 11 and (len(campaign['completed']) == 11)
    rows = [audit_run(ROOT / 'stage8o_multilingual_run_v1/runs/transformer_seed1729_13747', 'transformer', 1729)]
    experiments = json.loads((HERE / 'RUN_CONFIG.json').read_text())['experiments']
    for exp in experiments:
        rows.append(audit_run(HERE / 'runs' / f"{exp['model']}_seed{exp['seed']}", exp['model'], exp['seed']))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['model']].append(row)
    summaries = {}
    for (model, runs) in grouped.items():
        assert {r['seed'] for r in runs} == {1729, 2718, 31415}
        summaries[model] = {metric: dict(mean=statistics.mean((r[metric] for r in runs)), sd=statistics.stdev((r[metric] for r in runs)), minimum=min((r[metric] for r in runs)), maximum=max((r[metric] for r in runs))) for metric in METRICS}
    matched = []
    for seed in (1729, 2718, 31415):
        t = next((r for r in grouped['transformer'] if r['seed'] == seed))
        g = next((r for r in grouped['gru'] if r['seed'] == seed))
        matched.append(dict(seed=seed, **{m: t[m] - g[m] for m in ('balanced_accuracy', 'auroc', 'log_loss')}))
    old = ROOT / 'stage8o_multilingual_run_v1'
    old_seal = json.loads((old / 'SHA256.json').read_text())
    assert all((sha(old / n) == h for (n, h) in old_seal.items()))
    implementation = json.loads((HERE / 'IMPLEMENTATION_SHA256.json').read_text())
    assert all((sha(HERE / n) == h for (n, h) in implementation.items()))
    write_json(HERE / 'SUMMARY.json', dict(status='VERIFIED_PASS', runs=rows, summaries=summaries, matched_transformer_minus_gru=matched, sd_definition='sample SD across three registered seeds, ddof=1', source_bindings_preserved=preservation(), entire_stage8o_seal_verified=len(old_seal), numerical_failures=0, checkpoint_failures=0, research_runs_new=11, historical_runs_reused_without_retraining=1, sealed_test_inference=False))
    with (HERE / 'per_seed_metrics.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(summaries=summaries, matched=matched, runs=[{k: r[k] for k in ('model', 'seed', 'job_id', 'epochs', 'selected_epoch', 'balanced_accuracy', 'auroc', 'log_loss')} for r in rows]), indent=2))
if __name__ == '__main__':
    main()
