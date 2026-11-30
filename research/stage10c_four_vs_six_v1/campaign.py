from research._paths import resolve as _ccv2_path
"""Common-cohort four/six-window experiment over preserved Stage10A code."""
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
STAGE10A = HERE.parent / 'stage10a_temporal_selection_v1'
sys.path.insert(0, str(STAGE10A))
import bindings as upstream
import trainer as original_trainer
import spread as original_spread
from data import collate
torch = upstream.torch
SEEDS = (1729, 2718, 31415)
TASKS = tuple(((seed, windows) for seed in SEEDS for windows in (4, 6)))
SELECTION_SEED = SAMPLING_SEED = 1729

def write_json(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE) or path.is_symlink():
        raise PermissionError('New Stage10C output required')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')

def verify_sources():
    for (name, expected) in json.loads((HERE / 'SOURCE_BINDINGS.json').read_text()).items():
        if upstream.sha(HERE.parent / name) != expected:
            raise ValueError('Preserved source/state binding changed: ' + name)

def verify_preparation():
    verify_sources()
    for (name, expected) in json.loads((HERE / 'PREPARATION_SEAL.json').read_text()).items():
        if upstream.sha(HERE / name) != expected:
            raise ValueError('Prepared implementation/evidence changed: ' + name)
    if json.loads((HERE / 'CHECK_RESULTS.json').read_text())['status'] != 'PASS':
        raise PermissionError('Passing Stage10C preparation required')

def validate_output(output, arm, seed):
    if arm not in ('w4', 'w6') or type(seed) is not int or seed not in SEEDS:
        raise ValueError('Registered window-count arm/model seed required')
    output = Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(HERE / 'runs') or output.exists() or (not output.name.startswith(f'windows{arm[1:]}_seed{seed}_')):
        raise PermissionError('Fresh absolute Stage10C/runs/windows<W>_seed<S>_* directory required')
    return output

def common_records(records):
    policy = upstream.WindowPolicy(count=6)
    return [r for r in records if policy.select(r)]

def coverage(records, eligible):
    counts = Counter((r.subject for r in eligible))
    return dict(registered=len(records), eligible=len(eligible), registered_subjects=len({r.subject for r in records}), contributing_subjects=len(counts), complete_eligible_pairs=sum((n == 2 for n in counts.values())), eligible_cells=dict(Counter((f'{r.language}:{r.label}' for r in eligible))))

def cohort_document(train, validation):
    fitting = common_records(train)
    validation_eligible = common_records(validation)
    rows = [dict(recording=r.recording, subject=r.subject, language=r.language, split=r.split, label=r.label, eligible_windows=len(upstream.WindowPolicy().eligible(r)), common_eligible=bool(upstream.WindowPolicy(count=6).select(r))) for r in train + validation]
    return dict(training=coverage(train, fitting), validation=coverage(validation, validation_eligible), optimizer_recordings=[r.recording for r in fitting], validation_recordings=[r.recording for r in validation], rows=rows, removed_from_old_four_window_cohort=[r.recording for r in train if upstream.WindowPolicy().select(r) and (not upstream.WindowPolicy(count=6).select(r))], normalizer_fit_recordings=149, normalizer_refitted=False, normalizer_note='Preserved fit on the original training cohort, including one training recording excluded from both Stage10C optimizers. No validation or test values were fitted.')

def load_development():
    verify_sources()
    return upstream.load_development()

class WindowCountTrainer(original_trainer.MatchedTrainer):

    def __init__(self, train, validation, ownership, seed, windows, device='cpu', budget=None):
        if type(seed) is not int or seed not in SEEDS or type(windows) is not int or (windows not in (4, 6)):
            raise ValueError('Registered model seed and four/six windows required')
        verify_sources()
        super().__init__(train, validation, ownership, 'A', device, budget)
        self.registered_training = list(train)
        self.train_records = common_records(train)
        self.canonical = {r.recording: r for r in self.train_records}
        if len(self.train_records) != 148 or len(common_records(validation)) != 18:
            raise ValueError('Registered common cohort changed')
        if {r.recording for r in common_records(validation)} != {r.recording for r in validation if upstream.WindowPolicy().select(r)}:
            raise ValueError('Validation eligibility differs between window counts')
        cohort = cohort_document(train, validation)
        if cohort['training']['complete_eligible_pairs'] != 70 or cohort['validation']['complete_eligible_pairs'] != 8:
            raise ValueError('Common pair coverage changed')
        self.arm = f'w{windows}'
        self.config = replace(self.config, seed=seed, windows=windows)
        self.policy = upstream.WindowPolicy(count=windows, minimum_complete=20, seed=1729)
        upstream.seed_all(seed)
        self.model = upstream.HierarchicalTemporalTransformer().to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay, betas=(0.9, 0.999), eps=1e-08)
        self.context = dict(self.context, version='stage10c-four-vs-six-v1', arm=self.arm, selection='original_hash', window_count=windows, config=asdict(self.config), registered_train=self.context['train'], train=upstream.fingerprint(self.train_records, self.registry), initialization=upstream.model_digest(self.model), stage10a_protocol_sha256=self.context['protocol_sha256'], protocol_sha256=upstream.sha(HERE / 'PROTOCOL.json'), source_bindings_sha256=upstream.sha(HERE / 'SOURCE_BINDINGS.json'), implementation_stage10c={p.name: upstream.sha(p) for p in sorted(HERE.glob('*.py'))}, common_cohort_sha256=upstream.digest(cohort), selection_seed=1729, sampling_seed=1729, normalization='unchanged saved 149-recording training fit; 148 common optimizer recordings')

    def batch(self, records, epoch=None):
        if epoch is not None and any((self.canonical.get(r.recording) is not r for r in records)):
            raise PermissionError('Only common-cohort canonical training recordings may be batched')
        return super().batch(records, epoch)

    def save(self, path):
        from runner import save_checkpoint
        return save_checkpoint(self, path)

    def restore(self, path):
        raise PermissionError('Stage10C models start from fresh matching initialization')
