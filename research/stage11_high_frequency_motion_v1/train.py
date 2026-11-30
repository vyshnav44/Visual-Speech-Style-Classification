from research._paths import resolve as _ccv2_path
"""Two-arm, three-seed development training, explicitly compute-node gated.

Uses identical fixed windows and original epoch recording schedules. Only latest
and best checkpoints are retained; historical project checkpoints are untouched.
"""
import argparse
from collections import defaultdict
import io
import math
import random
import time
import torch
from common import HERE, load, save, atomic, csv_write, sha, require_compute
from dataset import load_original, motion_artifacts, batch
from model import make_model
from metrics import evaluate
TASKS = [(seed, arm) for seed in (1729, 2718, 31415) for arm in ('reference', 'enhanced')]

def schedule(records, epoch):
    cells = defaultdict(list)
    for (index, r) in enumerate(records):
        if r['split'] != 'train':
            raise PermissionError('Training schedule on held-out records')
        if r['selected']:
            cells[r['language'], r['label']].append(index)
    maximum = max(map(len, cells.values()))
    order = []
    for ((language, label), indices) in sorted(cells.items()):
        rng = random.Random(f'stage8n-cycles-v1|1729|{epoch}|{language}|{label}')
        draw = []
        while len(draw) < maximum:
            cycle = sorted(indices, key=lambda i: records[i]['recording'])
            rng.shuffle(cycle)
            draw.extend(cycle[:maximum - len(draw)])
        order.extend(draw)
    random.Random(f'stage8n-order-v1|1729|{epoch}').shuffle(order)
    return order

def checkpoint(path, state):
    f = io.BytesIO()
    torch.save(state, f)
    atomic(path, f.getvalue())

def predict(model, records, artifacts, normalizer, enhanced, device):
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(records), 8):
            rr = records[start:start + 8]
            (x, _) = batch(rr, artifacts, normalizer, enhanced)
            (logits, abstain) = model(x.to(device))
            prob = logits.sigmoid().cpu().tolist()
            skip = abstain.cpu().tolist()
            for (r, p, a) in zip(rr, prob, skip):
                rows.append(dict(subject=r['subject'], recording=r['recording'], language=r['language'], label=r['label'], probability=None if a else p))
    return (rows, evaluate(rows))

def run(task, device):
    require_compute()
    if not 0 <= task < len(TASKS):
        raise ValueError('Task 0–5')
    from preflight import verify_ready
    verify_ready()
    (seed, arm) = TASKS[task]
    enhanced = arm == 'enhanced'
    payload = load_original()
    records = payload['records']
    train = sorted([r for r in records if r['split'] == 'train'], key=lambda r: (r['language'], r['recording']))
    validation = sorted([r for r in records if r['split'] == 'validation'], key=lambda r: (r['language'], r['recording']))
    artifacts = motion_artifacts(records)
    normalizer = load(HERE / 'motion_normalizer.json')
    folder = HERE / 'runs' / f'{arm}_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'COMPLETE.json').exists():
        print('Already complete; no model fitting performed:', folder)
        return
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = make_model(seed, enhanced).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001, betas=(0.9, 0.999), eps=1e-08)
    context = dict(seed=seed, arm=arm, device=device, parameters=sum((p.numel() for p in model.parameters())), original_sha256=sha(HERE / 'original_records.json.gz'), normalizer_sha256=sha(HERE / 'motion_normalizer.json'), preparation_seal_sha256=sha(HERE / 'PREPARATION_SEAL.json'), python=__import__('sys').version, pytorch=str(torch.__version__), gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None)
    history = []
    updates = 0
    best = None
    reference = None
    bad = 0
    best_epoch = None
    best_predictions = None
    if (folder / 'last.pt').exists():
        s = torch.load(folder / 'last.pt', map_location=device, weights_only=True)
        if s['context'] != context:
            raise ValueError('Resume context changed')
        model.load_state_dict(s['model'])
        optimizer.load_state_dict(s['optimizer'])
        history = s['history']
        updates = s['updates']
        best = s['best']
        reference = s['reference']
        bad = s['bad']
        best_epoch = s['best_epoch']
        best_predictions = s['best_predictions']
        torch.set_rng_state(s['torch_rng'].cpu())
        if device.startswith('cuda'):
            torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda_rng']])
        print('RESUME_FROM_COMPLETED_EPOCH', len(history), flush=True)
    else:
        save(folder / 'CONTEXT.json', context)
    began = time.monotonic()
    for epoch in range(len(history), 100):
        if bad >= 15:
            break
        model.train()
        order = schedule(train, epoch)
        if math.ceil(len(order) / 8) != 20:
            raise ValueError('Expected 20 optimizer updates per epoch')
        losses = []
        draws = []
        for start in range(0, len(order), 8):
            rr = [train[j] for j in order[start:start + 8]]
            (x, y) = batch(rr, artifacts, normalizer, enhanced)
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            (logits, abstain) = model(x)
            if abstain.any():
                raise ValueError('Eligible training draw unexpectedly abstained')
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            if any((not torch.isfinite(p).all() for p in model.parameters())):
                raise FloatingPointError('Nonfinite parameters')
            losses.append(float(loss.detach()))
            draws.append(len(rr))
        (predictions, scores) = predict(model, validation, artifacts, normalizer, enhanced, device)
        score = scores['log_loss']
        if score is None or not math.isfinite(score):
            raise ValueError('Invalid validation selection score')
        improved = best is None or score < best
        if improved:
            best = score
            best_epoch = epoch + 1
            best_predictions = predictions
        if reference is None or score < reference - 0.0001:
            reference = score
            bad = 0
        else:
            bad += 1
        row = dict(epoch=epoch + 1, train_loss=sum((a * b for (a, b) in zip(losses, draws))) / sum(draws), validation_loss=score, updates=updates, best_epoch=best_epoch, best_loss=best, bad_epochs=bad, **{k: scores[k] for k in ['accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'auroc', 'coverage']})
        history.append(row)
        csv_write(folder / 'curves.csv', history)
        state = dict(context=context, model=model.state_dict(), optimizer=optimizer.state_dict(), history=history, updates=updates, best=best, reference=reference, bad=bad, best_epoch=best_epoch, best_predictions=best_predictions, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.startswith('cuda') else [])
        checkpoint(folder / 'last.pt', state)
        if improved:
            checkpoint(folder / 'best.pt', state)
        print(__import__('json').dumps(row, sort_keys=True), flush=True)
    save(folder / 'RESULTS.json', dict(context=context, metrics=evaluate(best_predictions), predictions=best_predictions, selected_epoch=best_epoch, completed_epochs=len(history), retained_optimizer_updates=updates, note='Only Portuguese validation; checkpoint-selected, not held-out results'))
    save(folder / 'COMPLETE.json', dict(status='COMPLETE', epochs=len(history), retained_optimizer_updates=updates, selected_epoch=best_epoch, best_sha256=sha(folder / 'best.pt'), last_sha256=sha(folder / 'last.pt'), elapsed_this_process_seconds=time.monotonic() - began))
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=int, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda:0'], default='cuda:0')
    a = p.parse_args()
    run(a.task, a.device)
