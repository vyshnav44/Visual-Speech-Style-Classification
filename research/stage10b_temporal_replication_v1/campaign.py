from research._paths import resolve as _ccv2_path
"""Stage10B seed extension over the preserved, validated Stage10A modules."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
STAGE10A = HERE.parent / 'stage10a_temporal_selection_v1'
sys.path.insert(0, str(STAGE10A))
import bindings as upstream
import trainer as upstream_trainer
import run as upstream_run
import selection as upstream_selection
import spread as upstream_spread
torch = upstream.torch
TASKS = ((2718, 'A'), (2718, 'B'), (31415, 'A'), (31415, 'B'))
MODEL_SEEDS = (2718, 31415)
SELECTION_SEED = SAMPLING_SEED = 1729

def write_json(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE) or path.is_symlink():
        raise PermissionError('New Stage10B output required')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')

def verify_sources():
    for (name, expected) in json.loads((HERE / 'SOURCE_BINDINGS.json').read_text()).items():
        if upstream.sha(HERE.parent / name) != expected:
            raise ValueError('Replication source/state binding changed: ' + name)

def verify_preparation():
    verify_sources()
    for (name, expected) in json.loads((HERE / 'PREPARATION_SEAL.json').read_text()).items():
        if upstream.sha(HERE / name) != expected:
            raise ValueError('Prepared replication source/evidence changed: ' + name)
    if json.loads((HERE / 'CHECK_RESULTS.json').read_text())['status'] != 'PASS':
        raise PermissionError('Passing preparation required')

def validate_output(output, arm, seed):
    output = Path(output)
    if seed not in MODEL_SEEDS or arm not in ('A', 'B'):
        raise ValueError('Only the four registered replication runs are permitted')
    if not output.is_absolute() or not output.resolve().is_relative_to(HERE / 'runs') or output.exists() or (not output.name.startswith(f'arm_{arm.lower()}_seed{seed}_')):
        raise PermissionError('Fresh absolute Stage10B/runs/arm_<a|b>_seed<seed>_* output required')
    return output

class ReplicationTrainer(upstream_trainer.MatchedTrainer):

    def __init__(self, train, validation, ownership, arm, seed, device='cpu', budget=None):
        if type(seed) is not int or seed not in (1729, *MODEL_SEEDS):
            raise ValueError('Registered model seed required; 1729 is check-only')
        verify_sources()
        super().__init__(train, validation, ownership, arm, device, budget)
        self.config = replace(self.config, seed=seed)
        upstream.seed_all(seed)
        self.model = upstream.HierarchicalTemporalTransformer().to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay, betas=(0.9, 0.999), eps=1e-08)
        self.context = dict(self.context, version='stage10b-replication-v1', config=asdict(self.config), initialization=upstream.model_digest(self.model), stage10a_protocol_sha256=self.context['protocol_sha256'], protocol_sha256=upstream.sha(HERE / 'PROTOCOL.json'), source_bindings_sha256=upstream.sha(HERE / 'SOURCE_BINDINGS.json'), replication_implementation={p.name: upstream.sha(p) for p in sorted(HERE.glob('*.py'))}, sampling_seed=SAMPLING_SEED, selection_seed=SELECTION_SEED)

    def save(self, path):
        from runner import save_checkpoint
        return save_checkpoint(self, path)

    def restore(self, path):
        raise PermissionError('Replication runs start from fresh seeded initialization')

def load_development():
    verify_sources()
    return upstream.load_development()
