from research._paths import resolve as _ccv2_path
"""Isolated multi-epoch controller over unchanged Stage8N fitting/selection logic."""
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import hashlib
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'stage8n_pooled_training_v1'))
from shared import Config, StepBudget, HierarchicalTemporalTransformer, sha, rng_state, fingerprint
from pooled_training import PooledTrainer
from pooled_data import epoch_indices
import torch

def write_json(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE):
        raise PermissionError('Stage8O output required')
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')

def preservation():
    pins = json.loads((HERE / 'PRESERVATION.json').read_text())
    for (name, expected) in pins.items():
        if sha(ROOT / name) != expected:
            raise ValueError('Preserved artifact changed: ' + name)
    return len(pins)

def check_optimizer(trainer):
    for p in trainer.model.parameters():
        if not torch.isfinite(p).all():
            raise FloatingPointError('Nonfinite model parameter')
    for state in trainer.optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and (not torch.isfinite(value).all()):
                raise FloatingPointError('Nonfinite optimizer state')
        if int(state['step']) != trainer.updates:
            raise ValueError('Optimizer step counter inconsistency')

def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all((equal(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all((equal(x, y) for (x, y) in zip(a, b)))
    return a == b

def save_checkpoint(trainer, path, context):
    state = dict(version='stage8o-checkpoint-v1', context=context, pooled_context=trainer.context, model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(), normalizer=trainer.normalizer.dumps(), rng=rng_state(), **{k: getattr(trainer, k) for k in ('epoch', 'cursor', 'updates', 'best_loss', 'stop_reference', 'bad_epochs', 'best_epoch', 'best_state', 'history')})
    stream = io.BytesIO()
    torch.save(state, stream)
    with Path(path).open('xb') as f:
        f.write(stream.getvalue())
        f.flush()
        os.fsync(f.fileno())
    restored = torch.load(path, map_location='cpu', weights_only=True)
    if not equal(state, restored):
        raise ValueError('Checkpoint write/read inconsistency')
    return sha(path)

def restore_checkpoint(trainer, path, context):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE):
        raise PermissionError('Only Stage8O checkpoints')
    p = torch.load(path, map_location='cpu', weights_only=True)
    if p['version'] != 'stage8o-checkpoint-v1' or p['context'] != context or p['pooled_context'] != trainer.context:
        raise ValueError('Checkpoint context mismatch')
    if p['normalizer'] != trainer.normalizer.dumps():
        raise ValueError('Checkpoint normalization mismatch')
    trainer.model.load_state_dict(p['model'])
    trainer.optimizer.load_state_dict(p['optimizer'])
    for key in ('epoch', 'cursor', 'updates', 'best_loss', 'stop_reference', 'bad_epochs', 'best_epoch', 'best_state', 'history'):
        setattr(trainer, key, p[key])
    from shared import restore_rng
    restore_rng(p['rng'])
    check_optimizer(trainer)

def run(trainer, output, context, max_epochs=100, verify_historical_first=False):
    output = Path(output)
    if not output.resolve().is_relative_to(HERE) or output.exists():
        raise PermissionError('Fresh Stage8O run directory required')
    if trainer.epoch or trainer.updates or trainer.cursor or trainer.optimizer.state:
        raise ValueError('This run must start from registered seed with fresh optimizer')
    output.mkdir(parents=True)
    write_json(output / 'CONTEXT.json', context)
    write_json(output / 'NORMALIZATION.json', json.loads(trainer.normalizer.dumps()))
    curves = []
    started = time.monotonic()
    reason = 'maximum_epochs'
    for _ in range(max_epochs):
        preservation()
        if fingerprint(trainer.train_records, trainer.registry) != trainer.context['train'] or fingerprint(trainer.validation, trainer.registry) != trainer.context['validation']:
            raise ValueError('Unexpected in-memory dataset change')
        steps = trainer.train_epoch()
        if not steps or not all((s['updated'] and s['abstentions'] == 0 and math.isfinite(s['loss']) for s in steps)):
            raise ValueError('Unexpected fitting coverage/step loss')
        expected_updates = trainer.epoch * len(steps)
        if trainer.updates != expected_updates or trainer.cursor != 0:
            raise ValueError('Epoch/update/cursor inconsistency')
        check_optimizer(trainer)
        (rows, metrics) = trainer.predict(trainer.validation, 'validation')
        stop = trainer.update_stopping(rows, trainer.epoch)
        if verify_historical_first and trainer.epoch == 1:
            reference = json.loads((ROOT / 'stage8n_pooled_training_v1/runs/transformer_seed1729_epoch1_13743/RESULTS.json').read_text())
            if rows != reference['predictions'] or steps != reference['steps']:
                raise ValueError('Fresh first epoch differs from frozen GPU diagnostic epoch')
        predicted = sum((s['predicted'] for s in steps))
        train_loss = math.fsum((s['loss'] * s['predicted'] for s in steps)) / predicted
        score = metrics['overall']['log_loss']
        if not math.isfinite(train_loss) or score is None or (not math.isfinite(score)):
            raise FloatingPointError('Nonfinite epoch metric')
        checkpoint = output / f'epoch_{trainer.epoch:03d}.pt'
        digest = save_checkpoint(trainer, checkpoint, context)
        curve = dict(epoch=trainer.epoch, train_loss=train_loss, validation_loss=score, updates=trainer.updates, best_epoch=trainer.best_epoch, best_loss=trainer.best_loss, bad_epochs=trainer.bad_epochs, **{k: metrics['overall'][k] for k in ('balanced_accuracy', 'auroc', 'nonscripted_recall', 'scripted_recall', 'coverage', 'predicted', 'abstentions')})
        curves.append(curve)
        write_json(output / f'epoch_{trainer.epoch:03d}.json', dict(summary=curve, steps=steps, validation=metrics, predictions=rows, checkpoint_sha256=digest))
        print(json.dumps(curve), flush=True)
        if stop:
            reason = 'early_stopping_patience_15_without_min_delta_improvement'
            break
    best_path = output / f'epoch_{trainer.best_epoch:03d}.pt'
    os.link(best_path, output / 'best.pt')
    with (output / 'curves.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    if trainer.config.device.startswith('cuda'):
        torch.cuda.synchronize()
    result = dict(status='PASS', epochs=trainer.epoch, updates=trainer.updates, stopping_reason=reason, best_epoch=trainer.best_epoch, best_validation_loss=trainer.best_loss, best_checkpoint=str(output / 'best.pt'), best_checkpoint_sha256=sha(output / 'best.pt'), final_checkpoint=str(checkpoint), curves=curves, elapsed_training_seconds=time.monotonic() - started, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if trainer.config.device.startswith('cuda') else None, peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if trainer.config.device.startswith('cuda') else None, preserved_bindings=preservation(), job_id=os.environ.get('SLURM_JOB_ID'), initialization='fresh seed 1729; no historical checkpoint loaded into optimizer/model', validation_languages=['portuguese'], test_inference=False, historical_first_epoch_exactly_reproduced=verify_historical_first)
    write_json(output / 'RESULTS.json', result)
    return result
