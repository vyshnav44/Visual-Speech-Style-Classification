from research._paths import resolve as _ccv2_path
"""Focused historical checkpoint consistency and generated-data controller tests."""
import hashlib
import json
import math
from pathlib import Path
import torch
from controller import HERE, ROOT, Config, StepBudget, PooledTrainer, HierarchicalTemporalTransformer, preservation, equal, run, save_checkpoint, restore_checkpoint, write_json
from shared import seed_all, sha
from pooled_metrics import evaluate

def main():
    preservation()
    historical = ROOT / 'stage8n_pooled_training_v1/runs/transformer_seed1729_epoch1_13743'
    report = json.loads((historical / 'RESULTS.json').read_text())
    execution = json.loads((historical / 'EXECUTION.json').read_text())
    checkpoint = torch.load(historical / 'checkpoint.pt', map_location='cpu', weights_only=True)
    assert checkpoint['version'] == 'stage8n-checkpoint-v1'
    assert checkpoint['context'] == report['context']
    assert checkpoint['epoch'] == report['epoch'] == execution['epoch'] == 1
    assert checkpoint['updates'] == report['optimizer_updates'] == execution['invocation_optimizer_calls'] == 20
    assert checkpoint['cursor'] == 0 and checkpoint['best_epoch'] == 1
    assert checkpoint['bad_epochs'] == 0 and len(checkpoint['history']) == 1
    assert len(report['steps']) == 20 and sum((s['predicted'] for s in report['steps'])) == 156
    assert all((s['updated'] and s['abstentions'] == 0 and math.isfinite(s['loss']) and math.isfinite(s['gradient_norm']) for s in report['steps']))
    assert evaluate(report['predictions'], 0, 1729) == report['validation']
    metadata = json.loads((ROOT / 'stage8n_pooled_training_v1/verification_v1/VALIDATION_INVENTORY.json').read_text())
    by_name = {r['recording']: r for r in metadata}
    assert len(report['predictions']) == len(by_name) == 20
    for r in report['predictions']:
        m = by_name[r['recording']]
        assert all((r[k] == m[k] for k in ('subject', 'language', 'label')))
        assert (r['probability'] is not None) == m['eligible']
        assert r['windows'] == m['fixed_window_indices']
    metrics = report['validation']['overall']
    assert metrics['predicted'] == 18 and metrics['abstentions'] == 2
    assert metrics['log_loss'] == checkpoint['best_loss'] == checkpoint['history'][0]['validation_macro_log_loss']
    assert equal(checkpoint['model'], checkpoint['best_state'])
    for state in checkpoint['optimizer']['state'].values():
        assert int(state['step']) == 20
        assert all((torch.isfinite(v).all() for v in state.values() if isinstance(v, torch.Tensor)))
    assert checkpoint['rng']['cuda'] is not None
    seed_all(1729)
    model = HierarchicalTemporalTransformer()
    digest = hashlib.sha256(b''.join((p.detach().numpy().tobytes() for p in model.parameters()))).hexdigest()
    assert digest == report['context']['model_initialization']
    assert sum((p.numel() for p in model.parameters())) == 102017
    for (name, digest) in report['context']['code'].items():
        assert sha(ROOT / 'stage8n_pooled_training_v1' / name) == digest
    write_json(HERE / 'FIRST_EPOCH_VERIFICATION.json', dict(status='PASS', job_id='13743', checkpoint_sha256=sha(historical / 'checkpoint.pt'), epochs=1, updates=20, predicted=18, abstentions=2, validation=metrics, train_online_weighted_loss=sum((s['loss'] * s['predicted'] for s in report['steps'])) / 156, fresh_seed_initialization_hash_matches=True, optimizer_states_finite=True, metrics_recomputed_from_saved_predictions=True, heldout_payloads_opened=False))
    from verify import fixtures
    (train, validation, ownership) = fixtures()
    trainer = PooledTrainer(HierarchicalTemporalTransformer, train, validation, ownership, budget=StepBudget(10))
    context = dict(test='generated-only-controller')
    synthetic = run(trainer, HERE / 'synthetic_controller_check', context, max_epochs=3)
    assert trainer.epoch == 3 and trainer.updates == 6 and (len(trainer.history) == 3)
    restore_checkpoint(trainer, HERE / 'synthetic_controller_check/epoch_003.pt', context)
    trainer.next_step()
    expected = {k: v.clone() for (k, v) in trainer.model.state_dict().items()}
    fresh = PooledTrainer(HierarchicalTemporalTransformer, train, validation, ownership, budget=StepBudget(1))
    restore_checkpoint(fresh, HERE / 'synthetic_controller_check/epoch_003.pt', context)
    fresh.next_step()
    assert equal(expected, fresh.model.state_dict())
    (rows, _) = fresh.predict(validation, 'validation')
    for label in (0, 1):
        for row in rows:
            if row['label'] == label:
                row['probability'] = 0.5
    fresh.best_loss = fresh.stop_reference = None
    fresh.bad_epochs = 0
    fresh.history = []
    decisions = [fresh.update_stopping(rows, epoch) for epoch in range(1, 17)]
    assert not any(decisions[:15]) and decisions[15]
    assert fresh.best_epoch == 1 and fresh.bad_epochs == 15
    write_json(HERE / 'CONTROLLER_VERIFICATION.json', dict(status='PASS', generated_epochs=3, generated_epoch_updates=6, deterministic_next_epoch_restart=True, absolute_best_checkpoint_selected=True, patience15_constant_validation_stops_at_epoch16=True, preservation_bindings=preservation(), real_optimizer_calls=0))
if __name__ == '__main__':
    main()
