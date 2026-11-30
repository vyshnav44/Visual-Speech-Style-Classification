from research._paths import resolve as _ccv2_path
"""New comparison/control interfaces. No historical checkpoint is loaded."""
import hashlib
import importlib.util
import math
from pathlib import Path
import torch
from torch import nn
from data import validate
FROZEN_GRU = Path(__file__).resolve().parent.parent / 'experiments/gru_training40_protocol_v1/model.py'
FROZEN_GRU_SHA256 = hashlib.sha256(FROZEN_GRU.read_bytes()).hexdigest()

def frozen_gru():
    import json
    baseline = json.loads((Path(__file__).parent / 'PRESERVATION_BASELINE.json').read_text())
    if hashlib.sha256(FROZEN_GRU.read_bytes()).hexdigest() != baseline['experiments/gru_training40_protocol_v1/model.py']:
        raise ValueError('Frozen GRU source changed')
    spec = importlib.util.spec_from_file_location('stage8c_frozen_gru', FROZEN_GRU)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GRUClassifier()

class RecordingGRU(nn.Module):
    """Same 5,121-parameter GRU, mean window probabilities -> recording logit.

    CPU invokes unchanged forward. Device-portable equivalent readout is local
    to this adapter; no edit to the preserved CPU-only historical implementation.
    """

    def __init__(self):
        super().__init__()
        self.window = frozen_gru()

    def forward(self, values, validity, support):
        (b, w) = values.shape[:2]
        v = values.reshape(-1, 25, 9).masked_fill(~validity.reshape(-1, 25, 9), 0)
        m = validity.reshape(-1, 25, 9)
        s = support.reshape(-1, 25)
        active = m.any((1, 2))
        probs = values.new_zeros(b * w)
        if active.any():
            if values.device.type == 'cpu':
                (out, _) = self.window(v[active], m[active], s[active])
            else:
                x = torch.cat((v[active], m[active].float(), s[active, ..., None].float()), -1)
                (output, _) = self.window.gru(x)
                lengths = s[active].sum(1)
                hidden = output[torch.arange(len(output), device=values.device), lengths - 1]
                out = self.window.head(self.window.dropout(hidden)).squeeze(-1)
            probs[active] = out.sigmoid().to(probs.dtype)
        mask = active.reshape(b, w)
        abstain = ~mask.any(1)
        average = probs.reshape(b, w).sum(1) / mask.sum(1).clamp_min(1)
        logits = torch.logit(average.clamp(1e-07, 1 - 1e-07)).masked_fill(abstain, 0)
        return (logits, abstain)

class MissingnessOnly(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, values, validity, support):
        return self.model(torch.zeros_like(values), validity, support)

class DurationOnly(nn.Module):
    """Eligible training-only duration standardizer and logistic control."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer('mean', torch.tensor(0.0))
        self.register_buffer('scale', torch.tensor(1.0))
        self.fitted_subjects = ()

    def fit_standardizer(self, records, registry):
        validate(records, registry, 'train')
        from data import WindowPolicy
        records = [r for r in records if WindowPolicy().select(r)]
        counts = {c: sum((r.label == c for r in records)) for c in (0, 1)}
        if not all(counts.values()):
            raise ValueError('Both eligible duration classes required')
        weighted = []
        for r in records:
            if not math.isfinite(r.duration) or r.duration <= 0:
                raise ValueError('Duration')
            weighted.append((math.log(r.duration), 0.5 / counts[r.label]))
        mean = sum((x * w for (x, w) in weighted))
        sd = math.sqrt(sum((w * (x - mean) ** 2 for (x, w) in weighted)))
        self.mean.fill_(mean)
        self.scale.fill_(sd if sd > 1e-08 else 1.0)
        self.fitted_subjects = tuple(sorted({r.subject for r in records}))

    def get_extra_state(self):
        return {'fitted_subjects': self.fitted_subjects}

    def set_extra_state(self, state):
        self.fitted_subjects = tuple(state['fitted_subjects'])

    def forward(self, durations, eligible):
        if not self.fitted_subjects:
            raise ValueError('Duration standardizer not fitted')
        if not torch.isfinite(durations).all() or (durations <= 0).any():
            raise ValueError('Duration contract')
        logits = self.linear(((durations.log() - self.mean) / self.scale)[:, None]).squeeze(-1)
        return (logits.masked_fill(~eligible, 0), ~eligible)
