from research._paths import resolve as _ccv2_path
"""In-memory synthetic recording contracts, grouped sampling and common selection.

Real records come from the separate hash-verified ingest module; synthetic fixtures remain supported.
"""
from dataclasses import dataclass
import hashlib
import json
import random
from collections import defaultdict
import torch
FEATURES = ('right_ear', 'right_iris_x', 'right_iris_y', 'left_ear', 'left_iris_x', 'left_iris_y', 'pitch_deg', 'yaw_deg', 'roll_deg')

@dataclass
class Recording:
    subject: str
    recording: str
    language: str
    split: str
    label: int
    duration: float
    values: torch.Tensor
    validity: torch.Tensor
    support: torch.Tensor
    window_indices: tuple
    source: str = ''

def validate(records, registry, split=None, allow_repeats=False):
    if not records:
        raise ValueError('Empty recording list')
    seen = set()
    for r in records:
        if not r.source.startswith(('synthetic:', 'ccv2:verified:')):
            raise PermissionError('Verified ingestion provenance required')
        if r.subject not in registry or registry[r.subject] != r.split:
            raise ValueError('Subject split registry mismatch')
        if r.split not in ('train', 'validation', 'test') or (split and r.split != split):
            raise ValueError('Wrong fitting/evaluation split')
        if r.recording in seen and (not allow_repeats):
            raise ValueError('Duplicate recording')
        seen.add(r.recording)
        if r.label not in (0, 1) or not r.language:
            raise ValueError('Invalid metadata')
        if r.values.ndim != 3 or r.values.shape[1:] != (25, 9):
            raise ValueError('Recording [N,25,9]')
        if r.values.device.type != 'cpu' or r.validity.device.type != 'cpu' or r.support.device.type != 'cpu':
            raise ValueError('In-memory fixture inputs must be CPU tensors')
        if r.values.dtype != torch.float32 or r.validity.dtype != torch.bool or r.support.dtype != torch.bool:
            raise ValueError('Dtype contract')
        if r.validity.shape != r.values.shape or r.support.shape != r.values.shape[:-1]:
            raise ValueError('Mask shape')
        if (r.validity & ~r.support[..., None]).any() or not torch.isfinite(r.values[r.validity]).all():
            raise ValueError('Invalid feature mask/values')
        if (~r.support[:, :-1] & r.support[:, 1:]).any():
            raise ValueError('Support must be prefix')
        if len(r.window_indices) != len(r.values) or len(set(r.window_indices)) != len(r.values):
            raise ValueError('Window identity mismatch')
        if any((type(i) is not int or i < 0 for i in r.window_indices)):
            raise ValueError('Window index')

def fingerprint(records, registry):
    """Binds synthetic tensor bytes as well as identities; called on CPU fixtures."""
    validate(records, registry)
    h = hashlib.sha256(json.dumps(registry, sort_keys=True).encode())
    for r in sorted(records, key=lambda r: r.recording):
        h.update(json.dumps([r.subject, r.recording, r.language, r.split, r.label, r.duration, r.window_indices, r.source]).encode())
        for t in (r.values.masked_fill(~r.validity, 0), r.validity, r.support):
            h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()

@dataclass(frozen=True)
class WindowPolicy:
    count: int = 4
    minimum_complete: int = 20
    seed: int = 1729

    def __post_init__(self):
        if self.count < 1 or not 1 <= self.minimum_complete <= 25:
            raise ValueError('Window policy')

    def eligible(self, r):
        return torch.nonzero(r.support.all(1) & (r.validity.all(2).sum(1) >= self.minimum_complete)).flatten().tolist()

    def select(self, r, epoch=None):
        ids = self.eligible(r)
        if len(ids) < self.count:
            return ()

        def rank(i):
            domain = 'stage8b-window-v1' if epoch is None else f'stage8c-train-window-v1|{epoch}'
            return (hashlib.sha256(f'{domain}|{self.seed}|{r.subject}|{r.recording}|{r.window_indices[i]}'.encode()).hexdigest(), r.window_indices[i])
        return tuple(sorted(sorted(ids, key=rank)[:self.count], key=lambda i: r.window_indices[i]))

def balanced_indices(records, registry, seed, epoch):
    """Every eligible recording once per epoch; class weights are fixed in BCE."""
    validate(records, registry, 'train')
    policy = WindowPolicy()
    ids = [i for (i, r) in enumerate(records) if policy.select(r)]
    if not ids:
        raise ValueError('No eligible training records')
    rng = random.Random(f'{seed}|{epoch}|recordings')
    rng.shuffle(ids)
    return ids

def collate(records, registry, policy, normalizer, epoch=None, representation='primary'):
    validate(records, registry, allow_repeats=epoch is not None)
    if epoch is not None and any((r.split != 'train' for r in records)):
        raise ValueError('Training selection on held-out subjects')
    if representation not in ('primary', 'missingness_only'):
        raise ValueError('Unknown representation')
    b = len(records)
    w = policy.count
    values = torch.zeros(b, w, 25, 9)
    validity = torch.zeros_like(values, dtype=torch.bool)
    support = torch.zeros(b, w, 25, dtype=torch.bool)
    selected = []
    reasons = []
    for (n, r) in enumerate(records):
        ids = policy.select(r, epoch)
        selected.append([r.window_indices[i] for i in ids])
        reasons.append(None if ids else 'insufficient_eligible_windows')
        if ids:
            idx = list(ids)
            v = normalizer.transform(r.values[idx], r.validity[idx])
            values[n] = v if representation == 'primary' else torch.zeros_like(v)
            validity[n] = r.validity[idx]
            support[n] = r.support[idx]
    return dict(values=values, validity=validity, support=support, targets=torch.tensor([r.label for r in records], dtype=torch.float32), records=records, selected=selected, reasons=reasons)
