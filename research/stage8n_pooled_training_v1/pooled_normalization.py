from research._paths import resolve as _ccv2_path
"""Training-only equal-language/class recording normalization, valid cells only."""
from dataclasses import asdict, dataclass
import json
import math
import torch
from shared import FEATURES, WindowPolicy, fingerprint
from pooled_data import cells, check

def weighted_records(records, ownership, policy=WindowPolicy()):
    grouped = cells(records, ownership, policy)
    languages = {r.language for r in records}
    return [(records[i], 1 / (2 * len(languages) * len(ids))) for (key, ids) in sorted(grouped.items()) for i in ids]

@dataclass(frozen=True)
class PooledNormalizer:
    mean: tuple
    scale: tuple
    fit_subjects: tuple
    fit_recordings: tuple
    source_digest: str
    features: tuple = FEATURES
    version: str = 'stage8n-equal-language-class-v1'

    def __post_init__(self):
        if self.version != 'stage8n-equal-language-class-v1' or self.features != FEATURES:
            raise ValueError('Normalizer representation/version')
        if len(self.mean) != 9 or len(self.scale) != 9:
            raise ValueError('Normalizer channels')
        if not all((math.isfinite(x) for x in self.mean + self.scale)) or any((x <= 0 for x in self.scale)):
            raise ValueError('Normalizer statistics')

    def transform(self, values, validity):
        clean = values.masked_fill(~validity, 0)
        return ((clean - values.new_tensor(self.mean)) / values.new_tensor(self.scale)).masked_fill(~validity, 0)

    def dumps(self):
        return json.dumps(asdict(self), indent=2, sort_keys=True) + '\n'

    @classmethod
    def loads(cls, text):
        state = json.loads(text)
        for key in ('mean', 'scale', 'fit_subjects', 'fit_recordings', 'features'):
            state[key] = tuple(state[key])
        return cls(**state)

def fit(records, ownership, policy=WindowPolicy()):
    check(records, ownership, 'train')
    weighted = weighted_records(records, ownership, policy)
    observations = []
    for (r, weight) in weighted:
        ids = policy.eligible(r)
        mask = r.validity[ids] & r.support[ids, :, None]
        values = r.values[ids].double()
        features = [values[:, :, j][mask[:, :, j]] for j in range(9)]
        if any((not len(x) for x in features)):
            raise ValueError('Unobserved normalization feature')
        observations.append((features, weight))
    mean = sum((weight * torch.stack([x.mean() for x in features]) for (features, weight) in observations))
    variance = sum((weight * torch.stack([((x - mean[j]) ** 2).mean() for (j, x) in enumerate(features)]) for (features, weight) in observations))
    sd = variance.sqrt()
    scale = torch.where(sd <= 1e-08, torch.ones_like(sd), sd)
    registry = {sid: entry['split'] for (sid, entry) in ownership.items()}
    return PooledNormalizer(tuple(mean.tolist()), tuple(scale.tolist()), tuple(sorted({r.subject for (r, _) in weighted})), tuple(sorted((r.recording for (r, _) in weighted))), fingerprint(records, registry))
