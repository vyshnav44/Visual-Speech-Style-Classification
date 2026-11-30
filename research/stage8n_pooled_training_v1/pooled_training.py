from research._paths import resolve as _ccv2_path
"""Pooled recording BCE trainer; checkpointable sampler cursor and RNG state.

No real epochs start on import. Public epoch entry is bounded to one new epoch.
"""
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import torch
import numpy as np
from shared import HERE, Config, StepBudget, LegacyTrainer, WindowPolicy, collate, fingerprint, seed_all, rng_state, restore_rng, sha, check_sources, write_new, write_json
from pooled_data import check, epoch_indices, loader
from pooled_normalization import fit
from pooled_metrics import evaluate

class PooledTrainer(LegacyTrainer):

    def __init__(self, model_factory, train, validation, ownership, config=Config(), budget=None):
        check_sources()
        check(train, ownership, 'train')
        if validation:
            check(validation, ownership, 'validation')
            if any((r.language != 'portuguese' for r in validation)):
                raise PermissionError('Only Portuguese validation is designated for model selection')
            check(train + validation, ownership)
        if config.windows != 4 or config.selection_seed != 1729 or config.batch_size != 8:
            raise ValueError('Frozen window/sampling configuration')
        self.ownership = dict(ownership)
        self.registry = {sid: entry['split'] for (sid, entry) in ownership.items()}
        self.train_records = list(train)
        self.validation = list(validation)
        self.canonical = {r.recording: r for r in train}
        self.config = config
        self.policy = WindowPolicy()
        self.normalizer = fit(train, ownership, self.policy)
        seed_all(config.seed)
        self.model = model_factory().to(config.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, betas=(0.9, 0.999), eps=1e-08)
        self.budget = budget if budget is not None else StepBudget()
        self.epoch = self.cursor = self.updates = self.bad_epochs = 0
        self.best_loss = self.stop_reference = self.best_epoch = self.best_state = None
        self.history = []
        self.context = dict(version='stage8n-pooled-v1', study='exploratory', config=asdict(config), ownership=self.ownership, train=fingerprint(train, self.registry), validation=fingerprint(validation, self.registry) if validation else None, normalizer=self.normalizer.dumps(), selection_role='Portuguese-only validation log loss', code={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, protocol=sha(HERE / 'RUN_CONFIG.json'), sources=check_sources(), model_class=type(self.model).__module__ + '.' + type(self.model).__qualname__, model_initialization=__import__('hashlib').sha256(b''.join((p.detach().cpu().numpy().tobytes() for p in self.model.parameters()))).hexdigest(), python=__import__('platform').python_version(), torch=str(torch.__version__), numpy=np.__version__)

    def batch(self, records, epoch=None):
        check(records, self.ownership, 'train' if epoch is not None else None, repeats=epoch is not None)
        return super().batch(records, epoch)

    def train_step(self, batch):
        check(batch['records'], self.ownership, 'train', repeats=True)
        if any((self.canonical.get(r.recording) is not r for r in batch['records'])):
            raise ValueError('Optimizer accepts only canonical fitting recordings')
        if self.budget.used >= self.budget.maximum:
            raise PermissionError('Optimizer call budget exhausted before forward pass')
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        (logits, abstain) = self.model(batch['values'], batch['validity'], batch['support'])
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite logits')
        active = ~abstain
        if not active.any():
            return dict(loss=None, predicted=0, abstentions=len(active), updated=False)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[active], batch['targets'][active])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
        if not gradients or any((not torch.isfinite(g).all() for g in gradients)):
            raise FloatingPointError('Nonfinite/absent gradient')
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip, error_if_nonfinite=True)
        self.budget.consume()
        self.optimizer.step()
        self.updates += 1
        if any((not torch.isfinite(p).all() for p in self.model.parameters())):
            raise FloatingPointError('Nonfinite updated parameter')
        return dict(loss=float(loss.detach()), gradient_norm=float(norm), predicted=int(active.sum()), abstentions=int(abstain.sum()), updated=True)

    def next_step(self):
        """One restartable scheduled batch, with cursor advancement only after success."""
        order = epoch_indices(self.train_records, self.ownership, self.epoch)
        if self.cursor >= len(order):
            raise ValueError('Epoch exhausted; finalize through train_epoch')
        ids = order[self.cursor:self.cursor + self.config.batch_size]
        result = self.train_step(self.batch([self.train_records[i] for i in ids], self.epoch))
        self.cursor += len(ids)
        return result

    def train_epoch(self):
        order = epoch_indices(self.train_records, self.ownership, self.epoch)
        logs = []
        while self.cursor < len(order):
            logs.append(self.next_step())
        self.cursor = 0
        self.epoch += 1
        return logs

    def predict(self, records, split, bootstrap=0):
        if split != 'validation':
            raise PermissionError('Final test inference sealed in Stage8N')
        check(records, self.ownership, 'validation')
        expected = {r.recording for r in self.validation}
        if {r.recording for r in records} != expected or any((r.language != 'portuguese' for r in records)):
            raise PermissionError('Only exact designated Portuguese validation inventory')
        (rows, _) = super()._predict_current(records, split, 0)
        return (rows, evaluate(rows, bootstrap, self.config.seed))

    def save(self, path):
        payload = dict(version='stage8n-checkpoint-v1', context=self.context, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), normalizer=self.normalizer.dumps(), rng=rng_state(), **{key: getattr(self, key) for key in ('epoch', 'cursor', 'updates', 'best_loss', 'stop_reference', 'bad_epochs', 'best_epoch', 'best_state', 'history')})
        stream = io.BytesIO()
        torch.save(payload, stream)
        write_new(path, stream.getvalue())

    def restore(self, path):
        path = Path(path)
        if not path.resolve().is_relative_to(HERE):
            raise PermissionError('Only Stage8N checkpoints can be restored')
        p = torch.load(path, map_location='cpu', weights_only=True)
        if p['version'] != 'stage8n-checkpoint-v1' or p['context'] != self.context:
            raise ValueError('Checkpoint code/data/protocol/context mismatch')
        if p['normalizer'] != self.normalizer.dumps():
            raise ValueError('Checkpoint normalizer mismatch')
        order = epoch_indices(self.train_records, self.ownership, p['epoch'])
        if not 0 <= p['cursor'] <= len(order):
            raise ValueError('Invalid saved cursor')
        self.model.load_state_dict(p['model'])
        self.optimizer.load_state_dict(p['optimizer'])
        for key in ('epoch', 'cursor', 'updates', 'best_loss', 'stop_reference', 'bad_epochs', 'best_epoch', 'best_state', 'history'):
            setattr(self, key, p[key])
        restore_rng(p['rng'])

    def run_one_epoch(self, output):
        if not self.validation:
            raise ValueError('Epoch run requires designated validation')
        if self.epoch >= self.config.max_epochs:
            raise PermissionError('Registered epoch cap reached')
        output = Path(output)
        if not output.resolve().is_relative_to(HERE):
            raise PermissionError('Stage8N output required')
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        steps = self.train_epoch()
        (rows, metrics) = self.predict(self.validation, 'validation')
        stop = self.update_stopping(rows, self.epoch)
        self.save(output / 'checkpoint.pt')
        result = dict(epoch=self.epoch, optimizer_updates=self.updates, steps=steps, validation=metrics, predictions=rows, stopping_requested=stop, validation_languages=['portuguese'], indonesian_validation='excluded; no score', study='exploratory', context=self.context)
        write_json(output / 'RESULTS.json', result)
        return result

    def run(self, output):
        return self.run_one_epoch(output)
