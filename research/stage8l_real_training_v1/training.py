from research._paths import resolve as _ccv2_path
"""Versioned real/synthetic trainer; Stage8C checkpoint/RNG logic, fixed coverage policy.
No campaign starts on import; explicit step budget defaults to zero.
"""
from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
import random
import hashlib
import torch
import numpy as np
from data import validate, fingerprint, WindowPolicy, balanced_indices, collate
from normalization import fit, Normalizer
from metrics import evaluate
HERE = Path(__file__).resolve().parent

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(), numpy=[n[0], n[1].tolist(), n[2], n[3], n[4]], cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)

def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None:
        torch.cuda.set_rng_state_all(state['cuda'])
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))

@dataclass(frozen=True)
class Config:
    seed: int = 1729
    selection_seed: int = 1729
    windows: int = 4
    batch_size: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    max_epochs: int = 100
    patience: int = 15
    min_delta: float = 0.0001
    representation: str = 'primary'
    device: str = 'cpu'

    def __post_init__(self):
        if self.device not in ('cpu', 'cuda', 'cuda:0'):
            raise ValueError('Supported device')
        if self.windows < 1 or self.batch_size < 1 or self.max_epochs < 1 or (self.patience < 1):
            raise ValueError('Positive configuration counts required')
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip <= 0 or (self.min_delta < 0):
            raise ValueError('Invalid optimizer/stopping configuration')
        if self.representation not in ('primary', 'missingness_only'):
            raise ValueError('Representation')

class StepBudget:

    def __init__(self, maximum=0):
        if type(maximum) is not int or not maximum >= 0:
            raise PermissionError('Nonnegative explicit optimizer-step budget required')
        self.maximum = maximum
        self.used = 0

    def consume(self):
        if self.used >= self.maximum:
            raise PermissionError('Explicit optimizer-step budget exhausted')
        self.used += 1

def write_new(path, data):
    path = Path(path)
    if not path.parent.resolve().is_relative_to(HERE):
        raise PermissionError('Writes restricted to new Stage8L workspace')
    with path.open('xb') as f:
        f.write(data)

class Trainer:

    def __init__(self, model_factory, train, validation, registry, config=Config(), budget=None):
        validate(train, registry, 'train')
        if validation:
            validate(validation, registry, 'validation')
        if {r.subject for r in train} & {r.subject for r in validation}:
            raise ValueError('Subject leakage')
        if {r.recording for r in train} & {r.recording for r in validation}:
            raise ValueError('Recording leakage')
        self.registry = dict(registry)
        self.train_records = list(train)
        self.validation = list(validation)
        self.config = config
        self.policy = WindowPolicy(config.windows, 20, config.selection_seed)
        self.normalizer = fit(train, registry, self.policy)
        seed_all(config.seed)
        self.model = model_factory().to(config.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        self.budget = budget if budget is not None else StepBudget()
        self.epoch = 0
        self.cursor = 0
        self.updates = 0
        self.best_loss = None
        self.stop_reference = None
        self.bad_epochs = 0
        self.best_epoch = None
        self.best_state = None
        self.history = []
        code_hash = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / 'model.py', HERE / 'data.py', HERE / 'normalization.py', HERE / 'training.py', HERE / 'adapters.py', HERE / 'metrics.py']}
        model_hash = hashlib.sha256(b''.join((p.detach().cpu().numpy().tobytes() for p in self.model.parameters()))).hexdigest()
        self.context = dict(config=asdict(config), train=fingerprint(train, registry), validation=fingerprint(validation, registry) if validation else None, normalizer=self.normalizer.dumps(), model_class=type(self.model).__module__ + '.' + type(self.model).__qualname__, model_initialization=model_hash, code=code_hash, python=__import__('platform').python_version(), torch=str(torch.__version__), numpy=np.__version__)

    def batch(self, records, epoch=None):
        batch = collate(records, self.registry, self.policy, self.normalizer, epoch, self.config.representation)
        for name in ('values', 'validity', 'support', 'targets'):
            batch[name] = batch[name].to(self.config.device)
        return batch

    def train_step(self, batch):
        validate(batch['records'], self.registry, 'train', allow_repeats=True)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        (logits, abstain) = self.model(batch['values'], batch['validity'], batch['support'])
        active = ~abstain
        if not active.any():
            return dict(loss=None, predicted=0, abstentions=len(active), updated=False)
        counts = {label: sum((r.label == label and bool(self.policy.select(r)) for r in self.train_records)) for label in (0, 1)}
        if not all(counts.values()):
            raise ValueError('Both eligible classes required')
        n = sum(counts.values())
        weights = batch['targets'][active].new_tensor([n / (2 * counts[int(t)]) for t in batch['targets'][active]])
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits[active], batch['targets'][active], reduction='none') * weights).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        if any((p.grad is not None and (not torch.isfinite(p.grad).all()) for p in self.model.parameters())):
            raise FloatingPointError('Nonfinite gradients')
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip, error_if_nonfinite=True)
        self.budget.consume()
        self.optimizer.step()
        self.updates += 1
        return dict(loss=float(loss.detach()), predicted=int(active.sum()), abstentions=int(abstain.sum()), updated=True)

    def train_epoch(self):
        order = balanced_indices(self.train_records, self.registry, self.config.seed, self.epoch)
        totals = []
        while self.cursor < len(order):
            if self.budget.used >= self.budget.maximum:
                raise PermissionError('Explicit optimizer-step budget exhausted')
            ids = order[self.cursor:self.cursor + self.config.batch_size]
            result = self.train_step(self.batch([self.train_records[i] for i in ids], self.epoch))
            totals.append(result)
            self.cursor += len(ids)
        self.cursor = 0
        self.epoch += 1
        return totals

    def predict(self, records, split, bootstrap=0):
        if split == 'test':
            raise PermissionError('Confirmatory test inference sealed in Stage8L')
        return self._predict_current(records, split, bootstrap)

    def _predict_current(self, records, split, bootstrap=0):
        if split not in ('validation', 'test'):
            raise ValueError('Explicit held-out evaluation split required')
        validate(records, self.registry, split)
        self.model.eval()
        rows = []
        with torch.no_grad():
            for start in range(0, len(records), self.config.batch_size):
                subset = records[start:start + self.config.batch_size]
                b = self.batch(subset)
                (out, abstain) = self.model(b['values'], b['validity'], b['support'])
                if not torch.isfinite(out).all():
                    raise FloatingPointError('Nonfinite predictions')
                for (i, r) in enumerate(subset):
                    rows.append(dict(subject=r.subject, recording=r.recording, language=r.language, label=r.label, probability=None if abstain[i] else float(out[i].sigmoid()), abstention_reason=b['reasons'][i] if abstain[i] else None, windows=b['selected'][i]))
        return (rows, evaluate(rows, bootstrap, self.config.seed))

    def update_stopping(self, rows, epoch):
        expected = {r.recording: (r.subject, r.label, r.language) for r in self.validation}
        if len(rows) != len(expected) or {r['recording'] for r in rows} != set(expected):
            raise ValueError('Stopping accepts exact validation prediction set only')
        if any(((r['subject'], r['label'], r['language']) != expected[r['recording']] for r in rows)):
            raise ValueError('Validation prediction identity mismatch')
        score = evaluate(rows, 0, self.config.seed)['equal_language_macro']['log_loss']
        eligible = {r.recording: bool(self.policy.select(r)) for r in self.validation}
        if not self.validation or score is None or any(((r['probability'] is not None) != eligible[r['recording']] for r in rows)):
            raise ValueError('Validation prediction coverage disagrees with fixed eligibility')
        improved = self.best_loss is None or score < self.best_loss
        if improved:
            self.best_loss = score
            self.best_epoch = epoch
            self.best_state = {k: v.detach().cpu().clone() for (k, v) in self.model.state_dict().items()}
        significant = self.stop_reference is None or score < self.stop_reference - self.config.min_delta
        if significant:
            self.stop_reference = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        self.history.append(dict(epoch=epoch, validation_macro_log_loss=score, coverage=evaluate(rows, 0, self.config.seed)['overall']['coverage'], class_coverage=evaluate(rows, 0, self.config.seed)['overall']['class_coverage'], best=improved, bad_epochs=self.bad_epochs, updates=self.updates))
        return self.bad_epochs >= self.config.patience

    def save(self, path):
        payload = dict(version='stage8l-checkpoint-v1', context=self.context, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), normalizer=self.normalizer.dumps(), rng=rng_state(), epoch=self.epoch, cursor=self.cursor, updates=self.updates, best_loss=self.best_loss, stop_reference=self.stop_reference, bad_epochs=self.bad_epochs, best_epoch=self.best_epoch, best_state=self.best_state, history=self.history)
        stream = io.BytesIO()
        torch.save(payload, stream)
        write_new(path, stream.getvalue())

    def restore(self, path):
        path = Path(path)
        if not path.resolve().is_relative_to(HERE):
            raise PermissionError('Only new Stage8L checkpoints accepted')
        p = torch.load(path, map_location='cpu', weights_only=True)
        if p['version'] != 'stage8l-checkpoint-v1' or p['context'] != self.context:
            raise ValueError('Checkpoint context/data/protocol mismatch')
        if p['normalizer'] != self.normalizer.dumps():
            raise ValueError('Normalizer mismatch')
        self.model.load_state_dict(p['model'])
        self.optimizer.load_state_dict(p['optimizer'])
        for key in ('epoch', 'cursor', 'updates', 'best_loss', 'stop_reference', 'bad_epochs', 'best_epoch', 'best_state', 'history'):
            setattr(self, key, p[key])
        restore_rng(p['rng'])

    def run(self, output):
        """Epoch controller with explicit step budget, validation-only selection and new checkpoints."""
        if not self.validation:
            raise ValueError('Epoch training requires registered validation records')
        output = Path(output)
        if not output.parent.resolve().is_relative_to(HERE):
            raise PermissionError('Output root')
        output.mkdir(exist_ok=False)
        for _ in range(self.epoch, self.config.max_epochs):
            self.train_epoch()
            (rows, metrics) = self.predict(self.validation, 'validation')
            stop = self.update_stopping(rows, self.epoch)
            self.save(output / f'epoch_{self.epoch:04d}.pt')
            record = dict(history=self.history[-1], metrics=metrics, selected_predictions=rows)
            write_new(output / f'epoch_{self.epoch:04d}.json', (json.dumps(record, indent=2, sort_keys=True) + '\n').encode())
            if stop:
                break
        return self.history
