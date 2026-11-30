from research._paths import resolve as _ccv2_path
"""Minimal trainer adapter: saved normalization and the chosen selection policy.

Training steps, recording schedules, batching, prediction metrics and stopping
are inherited unchanged. The historical constructor is bypassed to avoid fit().
"""
from dataclasses import asdict
import json
from bindings import HERE, NORMALIZER, Config, StepBudget, PooledTrainer, PooledNormalizer, HierarchicalTemporalTransformer, WindowPolicy, fingerprint, seed_all, sha, validate_cohorts, model_digest, verify_bindings, torch
from selection import policy_for

class MatchedTrainer(PooledTrainer):

    def __init__(self, train, validation, ownership, arm, device='cpu', budget=None):
        verify_bindings()
        validate_cohorts(train, validation, ownership)
        self.ownership = dict(ownership)
        self.registry = {sid: entry['split'] for (sid, entry) in ownership.items()}
        self.train_records = list(train)
        self.validation = list(validation)
        self.canonical = {r.recording: r for r in train}
        self.arm = arm
        self.config = Config(seed=1729, device=device)
        self.policy = policy_for(arm)
        self.normalizer = PooledNormalizer.loads(NORMALIZER.read_text())
        train_digest = fingerprint(train, self.registry)
        expected_ids = tuple(sorted((r.recording for r in train if WindowPolicy().select(r))))
        expected_subjects = tuple(sorted({r.subject for r in train if WindowPolicy().select(r)}))
        if self.normalizer.source_digest != train_digest or self.normalizer.fit_recordings != expected_ids or self.normalizer.fit_subjects != expected_subjects:
            raise ValueError('Saved training-only normalizer/cohort binding mismatch')
        if self.normalizer.dumps() != NORMALIZER.read_text():
            raise ValueError('Saved normalizer serialization changed')
        seed_all(self.config.seed)
        self.model = HierarchicalTemporalTransformer().to(device)
        if sum((p.numel() for p in self.model.parameters())) != 102017:
            raise ValueError('Model architecture changed')
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay, betas=(0.9, 0.999), eps=1e-08)
        self.budget = budget if budget is not None else StepBudget()
        self.epoch = self.cursor = self.updates = self.bad_epochs = 0
        self.best_loss = self.stop_reference = self.best_epoch = self.best_state = None
        self.history = []
        self.context = dict(version='stage10a-matched-v1', arm=arm, selection='original_hash' if arm == 'A' else 'four_candidate_rank_groups', config=asdict(self.config), ownership=self.ownership, train=train_digest, validation=fingerprint(validation, self.registry), normalizer_sha256=sha(NORMALIZER), normalizer=self.normalizer.dumps(), initialization=model_digest(self.model), parameters=102017, protocol_sha256=sha(HERE / 'PROTOCOL.json'), input_bindings_sha256=sha(HERE / 'INPUT_BINDINGS.json'), implementation={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, selection_role='Portuguese validation recording log loss only', python=__import__('platform').python_version(), torch=str(torch.__version__))

    def predict(self, records, split, bootstrap=0):
        if split != 'validation' or len(records) != len(self.validation) or any((a is not b for (a, b) in zip(records, self.validation))):
            raise PermissionError('Only the canonical Portuguese validation records are permitted')
        return super().predict(records, split, bootstrap)

    def save(self, path):
        from run import save_checkpoint
        return save_checkpoint(self, path)

    def restore(self, path):
        raise PermissionError('Stage10A arms must start independently from seeded initialization')

    def run_one_epoch(self, output):
        raise PermissionError('Use the isolated Stage10A execution entry point')

    def run(self, output):
        raise PermissionError('Use the isolated Stage10A execution entry point')
