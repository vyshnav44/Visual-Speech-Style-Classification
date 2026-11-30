from research._paths import resolve as _ccv2_path
"""Eligible training-only normalization; valid supported cells, no paired-condition requirement."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from data import FEATURES, validate, fingerprint
import torch

@dataclass(frozen=True)
class Normalizer:
    mean: tuple
    scale: tuple
    fit_subjects: tuple
    source_digest: str
    features: tuple = FEATURES
    version: str = 'stage8l-eligible-class-balanced-v1'

    def __post_init__(self):
        if self.version != 'stage8l-eligible-class-balanced-v1':
            raise ValueError('Normalization version')
        if self.features != FEATURES or len(self.mean) != 9 or len(self.scale) != 9:
            raise ValueError('Normalizer schema')
        if not all((math.isfinite(x) for x in self.mean + self.scale)) or any((s <= 0 for s in self.scale)):
            raise ValueError('Invalid normalizer parameters')

    def transform(self, values, validity):
        mean = values.new_tensor(self.mean)
        scale = values.new_tensor(self.scale)
        clean = values.masked_fill(~validity, 0)
        return ((clean - mean) / scale).masked_fill(~validity, 0)

    def dumps(self):
        return json.dumps(asdict(self), sort_keys=True, indent=2) + '\n'

    @classmethod
    def loads(cls, text):
        a = json.loads(text)
        for k in ('mean', 'scale', 'fit_subjects', 'features'):
            a[k] = tuple(a[k])
        return cls(**a)

def fit(records, registry, policy):
    validate(records, registry, 'train')
    eligible = [r for r in records if policy.select(r)]
    counts = {c: sum((r.label == c for r in eligible)) for c in (0, 1)}
    if not all(counts.values()):
        raise ValueError('Both eligible classes required')
    means = []
    weights = []
    cells = []
    for r in eligible:
        ids = policy.eligible(r)
        v = r.values[ids].double()
        mask = r.validity[ids] & r.support[ids, :, None]
        x = [v[:, :, j][mask[:, :, j]] for j in range(9)]
        if any((not len(a) for a in x)):
            raise ValueError('Unobserved fitting feature')
        cells.append(x)
        means.append(torch.stack([a.mean() for a in x]))
        weights.append(0.5 / counts[r.label])
    w = torch.tensor(weights, dtype=torch.float64)[:, None]
    mean = (torch.stack(means) * w).sum(0)
    variance = (torch.stack([torch.stack([((a - mean[j]) ** 2).mean() for (j, a) in enumerate(x)]) for x in cells]) * w).sum(0)
    sd = variance.sqrt()
    scale = torch.where(sd <= 1e-08, torch.ones_like(sd), sd)
    return Normalizer(tuple(mean.tolist()), tuple(scale.tolist()), tuple(sorted({r.subject for r in eligible})), fingerprint(records, registry))
