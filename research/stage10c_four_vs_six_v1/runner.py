from research._paths import resolve as _ccv2_path
"""Preserved Stage10A epoch controller on the common Stage10C cohort."""
import csv
import io
import json
import math
import os
from pathlib import Path
import time
from campaign import HERE, upstream, torch, write_json, verify_preparation
(fingerprint, rng_state, sha) = (upstream.fingerprint, upstream.rng_state, upstream.sha)
(epoch_indices, digest) = (upstream.epoch_indices, upstream.digest)
from campaign import original_spread
describe = original_spread.describe

def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all((equal(a[k], b[k]) for k in a))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all((equal(x, y) for (x, y) in zip(a, b)))
    return a == b
from campaign import validate_output

def inspect_checkpoint(path, context, expected_sha256=None):
    """Read-only checkpoint binding check; does not load weights into a model."""
    path = Path(path)
    if not path.resolve().is_relative_to(HERE / 'runs'):
        raise PermissionError('Only new Stage10C checkpoints may be inspected')
    if expected_sha256 is not None and sha(path) != expected_sha256:
        raise ValueError('Checkpoint hash mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['version'] != 'stage10c-checkpoint-v1' or state['context'] != context or state['normalizer'] != context['normalizer']:
        raise ValueError('Checkpoint context/window-count/normalizer mismatch')
    return state

def save_checkpoint(trainer, path):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE / 'runs'):
        raise PermissionError('Stage10C checkpoint output required')
    state = dict(version='stage10c-checkpoint-v1', context=trainer.context, model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(), normalizer=trainer.normalizer.dumps(), rng=rng_state(), **{k: getattr(trainer, k) for k in ('epoch', 'cursor', 'updates', 'best_loss', 'stop_reference', 'bad_epochs', 'best_epoch', 'best_state', 'history')})
    stream = io.BytesIO()
    torch.save(state, stream)
    with path.open('xb') as f:
        f.write(stream.getvalue())
        f.flush()
        os.fsync(f.fileno())
    if not equal(state, torch.load(path, map_location='cpu', weights_only=True)):
        raise ValueError('Checkpoint write/read inconsistency')
    return sha(path)

def check_optimizer(trainer):
    if any((not torch.isfinite(p).all() for p in trainer.model.parameters())):
        raise FloatingPointError('Nonfinite model parameters')
    for state in trainer.optimizer.state.values():
        if any((not torch.isfinite(v).all() for v in state.values() if isinstance(v, torch.Tensor))):
            raise FloatingPointError('Nonfinite optimizer state')
        if int(state['step']) != trainer.updates:
            raise ValueError('AdamW step count mismatch')

def run(trainer, output):
    verify_preparation()
    output = validate_output(output, trainer.arm, trainer.config.seed)
    if trainer.epoch or trainer.updates or trainer.cursor or trainer.optimizer.state:
        raise ValueError('Fresh independently initialized model and optimizer required')
    if trainer.budget.maximum != 2000 or trainer.budget.used:
        raise ValueError('Exact registered 2000-call cap required for execution')
    plan = json.loads((HERE / 'SAMPLER_PLAN.json').read_text())
    output.mkdir(parents=True)
    write_json(output / 'CONTEXT.json', trainer.context)
    write_json(output / 'NORMALIZATION.json', json.loads(trainer.normalizer.dumps()))
    write_json(output / 'VALIDATION_SELECTION.json', describe(trainer.validation, trainer.policy))
    started = time.monotonic()
    curves = []
    reason = 'maximum_epochs'
    for _ in range(trainer.config.max_epochs):
        epoch = trainer.epoch
        order = epoch_indices(trainer.train_records, trainer.ownership, epoch)
        names = [trainer.train_records[i].recording for i in order]
        if digest(names) != plan['epochs'][epoch]['sha256']:
            raise ValueError('Matched recording/batch schedule changed')
        selection = describe(trainer.train_records, trainer.policy, epoch)
        steps = trainer.train_epoch()
        if len(steps) != 20 or sum((s['predicted'] for s in steps)) != 156 or (not all((s['updated'] and s['abstentions'] == 0 and math.isfinite(s['loss']) for s in steps))):
            raise ValueError('Fitting steps/draws/coverage changed')
        if trainer.updates != trainer.epoch * 20 or trainer.cursor:
            raise ValueError('Epoch/update/cursor mismatch')
        check_optimizer(trainer)
        (rows, metrics) = trainer.predict(trainer.validation, 'validation')
        stop = trainer.update_stopping(rows, trainer.epoch)
        train_loss = math.fsum((s['loss'] * s['predicted'] for s in steps)) / 156
        score = metrics['overall']['log_loss']
        if not math.isfinite(train_loss) or score is None or (not math.isfinite(score)):
            raise FloatingPointError('Nonfinite epoch metrics')
        if metrics['overall']['predicted'] != 18 or metrics['overall']['abstentions'] != 2:
            raise ValueError('Validation coverage changed')
        checkpoint = output / f'epoch_{trainer.epoch:03d}.pt'
        checkpoint_hash = save_checkpoint(trainer, checkpoint)
        curve = dict(epoch=trainer.epoch, train_loss=train_loss, validation_loss=score, updates=trainer.updates, best_epoch=trainer.best_epoch, best_loss=trainer.best_loss, bad_epochs=trainer.bad_epochs, **{key: metrics['overall'][key] for key in ('balanced_accuracy', 'auroc', 'nonscripted_recall', 'scripted_recall', 'coverage', 'predicted', 'abstentions')})
        curves.append(curve)
        write_json(output / f'epoch_{trainer.epoch:03d}.json', dict(summary=curve, steps=steps, validation=metrics, predictions=rows, checkpoint_sha256=checkpoint_hash, training_selection=selection, recording_schedule_sha256=digest(names)))
        print(json.dumps(curve), flush=True)
        if stop:
            reason = 'early_stopping_patience_15_without_min_delta_improvement'
            break
    if fingerprint(trainer.train_records, trainer.registry) != trainer.context['train'] or fingerprint(trainer.validation, trainer.registry) != trainer.context['validation']:
        raise ValueError('In-memory data changed during execution')
    best_path = output / f'epoch_{trainer.best_epoch:03d}.pt'
    os.link(best_path, output / 'best.pt')
    best = json.loads((output / f'epoch_{trainer.best_epoch:03d}.json').read_text())
    with (output / 'curves.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    if trainer.config.device.startswith('cuda'):
        torch.cuda.synchronize()
    verify_preparation()
    result = dict(status='PASS', arm=trainer.arm, context=trainer.context, epochs=trainer.epoch, updates=trainer.updates, stopping_reason=reason, best_epoch=trainer.best_epoch, best_validation_loss=trainer.best_loss, best_validation=best['validation'], best_predictions=best['predictions'], best_checkpoint=str(output / 'best.pt'), best_checkpoint_sha256=sha(output / 'best.pt'), elapsed_training_seconds=time.monotonic() - started, portuguese_test_access=False, hindi_access=False, normalization_refitted=False, initialization=f'fresh matching seed {trainer.config.seed}; no checkpoint loaded')
    write_json(output / 'RESULTS.json', result)
    return result
