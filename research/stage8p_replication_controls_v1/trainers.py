from research._paths import resolve as _ccv2_path
"""Matched feature trainers and physically separate metadata-only duration path."""
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
import math
import torch
from controller import HERE, ROOT, Config, StepBudget
from shared import fingerprint, seed_all, HierarchicalTemporalTransformer, LegacyTrainer, sha, rng_state
from pooled_training import PooledTrainer
from pooled_metrics import evaluate

def masks_only(records):
    """Copy mask-only observations; no source value storage survives projection."""
    return [replace(r, values=torch.zeros_like(r.values).masked_fill(~r.validity, float('nan')), validity=r.validity.clone(), support=r.support.clone()) for r in records]

class MaskOnlyTransformer(HierarchicalTemporalTransformer):

    def forward(self, values, validity, support):
        if torch.count_nonzero(values):
            raise ValueError('Missingness control received nonzero value channels')
        return super().forward(values, validity, support)

class FeatureTrainer(PooledTrainer):

    def data_fingerprint(self, partition):
        return fingerprint(self.train_records if partition == 'train' else self.validation, self.registry)

@dataclass(frozen=True, slots=True)
class DurationRecord:
    subject: str
    recording: str
    language: str
    split: str
    label: int
    duration: float
    eligible: bool
    selected: tuple
    source: str

def duration_metadata():
    """Read registered metadata sidecars only; no feature loader is called."""
    base = ROOT / 'stage8n_pooled_training_v1/verification_v1'

    def records(name, split):
        rows = json.loads((base / name).read_text())
        result = []
        seen = set()
        ownership = json.loads((base / 'GLOBAL_OWNERSHIP.json').read_text())
        for r in rows:
            owner = ownership[r['subject']]
            if r['recording'] in seen or r['split'] != split or owner != dict(split=split, language=r['language']):
                raise ValueError('Duration metadata identity/ownership')
            if split == 'validation' and r['language'] != 'portuguese':
                raise PermissionError('Duration validation limited to Portuguese')
            if not math.isfinite(r['duration']) or r['duration'] <= 0:
                raise ValueError('Duration')
            selected = tuple(r['fixed_window_indices'])
            if r['eligible'] != (len(selected) == 4) or len(set(selected)) != len(selected):
                raise ValueError('Frozen eligibility sidecar')
            seen.add(r['recording'])
            result.append(DurationRecord(r['subject'], r['recording'], r['language'], r['split'], r['label'], r['duration'], r['eligible'], selected, r['source']))
        return sorted(result, key=lambda r: (r.language, r.recording))
    train = records('TRAIN_INVENTORY.json', 'train')
    validation = records('VALIDATION_INVENTORY.json', 'validation')
    if len(train) != 160 or sum((r.eligible for r in train)) != 149 or len(validation) != 20 or (sum((r.eligible for r in validation)) != 18):
        raise ValueError('Frozen duration inventory')
    if {r.subject for r in train} & {r.subject for r in validation}:
        raise ValueError('Duration partition overlap')
    return (train, validation)

def metadata_digest(records):
    from dataclasses import asdict
    return hashlib.sha256(json.dumps([asdict(r) for r in records], sort_keys=True).encode()).hexdigest()

class DurationNormalizer:

    def __init__(self, train):
        if any((r.split != 'train' for r in train)):
            raise ValueError('Training-only duration fit')
        eligible = [r for r in train if r.eligible]
        counts = Counter(((r.language, r.label) for r in eligible))
        if set(counts) != {(lang, c) for lang in ('indonesian', 'portuguese') for c in (0, 1)}:
            raise ValueError('Duration language/class cells')
        values = [(math.log(r.duration), 1 / (4 * counts[r.language, r.label])) for r in eligible]
        self.mean = math.fsum((x * w for (x, w) in values))
        sd = math.sqrt(math.fsum((w * (x - self.mean) ** 2 for (x, w) in values)))
        self.scale = sd if sd > 1e-08 else 1.0
        self.fit_recordings = tuple(sorted((r.recording for r in eligible)))
        self.fit_subjects = tuple(sorted({r.subject for r in eligible}))

    def dumps(self):
        return json.dumps(dict(version='stage8p-training-only-duration-v1', mean=self.mean, scale=self.scale, feature='log(duration_sec)', fit_recordings=self.fit_recordings, fit_subjects=self.fit_subjects), sort_keys=True, indent=2) + '\n'

class DurationLogistic(torch.nn.Module):
    """Only two tensor arguments: scalar seconds and a fixed eligibility flag."""

    def __init__(self, mean, scale):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)
        self.register_buffer('mean', torch.tensor(mean))
        self.register_buffer('scale', torch.tensor(scale))

    def forward(self, durations, eligible):
        if durations.ndim != 1 or durations.shape != eligible.shape or eligible.dtype != torch.bool:
            raise ValueError('Duration model accepts scalar metadata and eligibility only')
        if not torch.isfinite(durations).all() or (durations <= 0).any():
            raise ValueError('Invalid duration input')
        logits = self.linear(((durations.log() - self.mean) / self.scale)[:, None]).squeeze(-1)
        return (logits.masked_fill(~eligible, 0), ~eligible)

class FrozenEligibility:

    def select(self, record):
        return record.selected if record.eligible else ()

class DurationTrainer(LegacyTrainer):

    def __init__(self, train, validation, seed, device):
        (self.train_records, self.validation) = (train, validation)
        self.registry = {r.subject: r.split for r in train + validation}
        self.config = Config(seed=seed, device=device)
        self.policy = FrozenEligibility()
        self.normalizer = DurationNormalizer(train)
        seed_all(seed)
        self.model = DurationLogistic(self.normalizer.mean, self.normalizer.scale).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.0001, betas=(0.9, 0.999), eps=1e-08)
        self.budget = StepBudget(2000)
        self.epoch = self.cursor = self.updates = self.bad_epochs = 0
        self.best_loss = self.stop_reference = self.best_epoch = self.best_state = None
        self.history = []
        self.schedule = json.loads((HERE / 'SAMPLER_SCHEDULE.json').read_text())
        self.by_name = {r.recording: r for r in train}
        self.context = dict(version='stage8p-duration-metadata-only', train=self.data_fingerprint('train'), validation=self.data_fingerprint('validation'), normalizer=self.normalizer.dumps(), seed=seed, config=__import__('dataclasses').asdict(self.config), policy='frozen feature-derived eligibility sidecars; values/masks unavailable to duration trainer', sampler_sha256=sha(HERE / 'SAMPLER_SCHEDULE.json'))

    def data_fingerprint(self, split):
        return metadata_digest(self.train_records if split == 'train' else self.validation)

    def next_step(self):
        if self.budget.used >= self.budget.maximum:
            raise PermissionError('Duration optimizer budget exhausted')
        names = self.schedule[self.epoch][self.cursor:self.cursor + 8]
        records = [self.by_name[n] for n in names]
        if len(records) == 0 or any((r.split != 'train' or not r.eligible for r in records)):
            raise ValueError('Duration sampler fitting contract')
        durations = torch.tensor([r.duration for r in records], device=self.config.device)
        labels = torch.tensor([r.label for r in records], dtype=torch.float32, device=self.config.device)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        (out, abstain) = self.model(durations, torch.ones_like(labels, dtype=torch.bool))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, labels)
        if not torch.isfinite(loss) or abstain.any():
            raise FloatingPointError('Duration loss/coverage')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.budget.consume()
        self.optimizer.step()
        self.updates += 1
        self.cursor += len(records)
        return dict(loss=float(loss.detach()), gradient_norm=float(norm), predicted=len(records), abstentions=0, updated=True)

    def train_epoch(self):
        logs = []
        while self.cursor < len(self.schedule[self.epoch]):
            logs.append(self.next_step())
        self.cursor = 0
        self.epoch += 1
        return logs

    def predict(self, records, split):
        if split != 'validation' or records is not self.validation:
            raise PermissionError('Exact duration Portuguese validation only')
        self.model.eval()
        with torch.no_grad():
            durations = torch.tensor([r.duration for r in records], device=self.config.device)
            eligible = torch.tensor([r.eligible for r in records], device=self.config.device)
            (logits, abstain) = self.model(durations, eligible)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Duration predictions')
        rows = [dict(subject=r.subject, recording=r.recording, language=r.language, label=r.label, probability=None if abstain[i] else float(logits[i].sigmoid()), abstention_reason=None if r.eligible else 'insufficient_eligible_windows', windows=list(r.selected)) for (i, r) in enumerate(records)]
        return (rows, evaluate(rows, 0, self.config.seed))
