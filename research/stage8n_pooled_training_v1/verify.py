from research._paths import resolve as _ccv2_path
"""Bounded training-only readiness checks; generated validation tests, sealed real tests.

Real execution: exactly three CPU Transformer optimizer calls (two updates and
replay), no real epoch and no real validation predictions. No GPU submission.
"""
from collections import Counter, defaultdict
from dataclasses import replace
import functools
import io
import json
import math
from pathlib import Path
import random
import socket
import sys
import unittest
from unittest.mock import patch
import numpy as np
import torch
from shared import HERE, ROOT, Config, StepBudget, HierarchicalTemporalTransformer, WindowPolicy, RecordingGRU, check_sources, write_json, write_new, sha, rng_state
from pooled_data import PooledInventory, check, merge_ownership, cells, epoch_indices, loader, inventory_rows
from pooled_normalization import fit, PooledNormalizer, weighted_records
from pooled_training import PooledTrainer
from pooled_controls import DurationOnly
from pooled_metrics import evaluate
OUTPUT = HERE / 'verification_v1'

def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all((equal(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all((equal(x, y) for (x, y) in zip(a, b)))
    return a == b

def state(trainer):
    stream = io.BytesIO()
    torch.save(dict(model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(), rng=rng_state(), normalizer=trainer.normalizer.dumps(), epoch=trainer.epoch, cursor=trainer.cursor, updates=trainer.updates, history=trainer.history, best_state=trainer.best_state), stream)
    stream.seek(0)
    return torch.load(stream, map_location='cpu', weights_only=True)

def fixtures():
    from fixtures import fixture
    (original, registry) = fixture()
    aliases = {'synthetic-alpha': 'indonesian', 'synthetic-beta': 'portuguese'}
    records = [replace(r, language=aliases[r.language]) for r in original if r.split == 'train' or (r.split == 'validation' and aliases[r.language] == 'portuguese')]
    ownership = {r.subject: dict(language=r.language, split=r.split) for r in records}
    train = [r for r in records if r.split == 'train']
    extra = replace(train[1], subject='synthetic:extra', recording='synthetic:extra:1')
    ownership[extra.subject] = dict(language=extra.language, split='train')
    missing = replace(train[0], subject='synthetic:missing', recording='synthetic:missing:0', values=torch.full_like(train[0].values, float('nan')), validity=torch.zeros_like(train[0].validity))
    ownership[missing.subject] = dict(language=missing.language, split='train')
    return (train + [extra, missing], [r for r in records if r.split == 'validation'], ownership)

def independent_normalization(records, ownership):
    """NumPy scalar feature loops and explicit per-cell mixture; no Torch fit helper."""
    policy = WindowPolicy()
    groups = defaultdict(list)
    for r in records:
        candidates = [i for i in range(len(r.values)) if bool(r.support[i].all()) and int(r.validity[i].all(1).sum()) >= 20]
        if len(candidates) >= 4:
            groups[r.language, r.label].append((r, candidates))
    (means, scales) = ([], [])
    for j in range(9):
        data = []
        for group in groups.values():
            weight = 1 / (len(groups) * len(group))
            for (r, indices) in group:
                mask = r.validity.numpy()[indices, :, j] & r.support.numpy()[indices]
                values = r.values.numpy()[indices, :, j].astype(np.float64)[mask]
                data.append((values, weight))
        mean = math.fsum((weight * float(values.mean()) for (values, weight) in data))
        variance = math.fsum((weight * float(np.mean(np.square(values - mean))) for (values, weight) in data))
        means.append(mean)
        scales.append(math.sqrt(variance) if math.sqrt(variance) > 1e-08 else 1.0)
    return (np.array(means), np.array(scales))

class Contracts(unittest.TestCase):

    def setUp(self):
        (self.train, self.validation, self.ownership) = fixtures()

    def test_identity_and_window_rejection(self):
        r = self.train[0]
        for altered in [replace(r, split='test'), replace(r, language='portuguese'), replace(r, window_indices=(0,) * len(r.values)), replace(r, window_indices=tuple(reversed(r.window_indices)))]:
            with self.assertRaises((ValueError, PermissionError)):
                check([altered], self.ownership, 'train')
        with self.assertRaises(ValueError):
            check(self.train + [r], self.ownership, 'train')
        with self.assertRaises(ValueError):
            merge_ownership([('indonesian', {'same': 'train'}), ('portuguese', {'same': 'test'})])

    def test_normalizer_independent_and_masks(self):
        norm = fit(self.train, self.ownership)
        (mean, sd) = independent_normalization(self.train, self.ownership)
        np.testing.assert_allclose(norm.mean, mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(norm.scale, sd, rtol=1e-12, atol=1e-12)
        self.assertEqual(norm.dumps(), PooledNormalizer.loads(norm.dumps()).dumps())
        altered = []
        for r in self.train:
            v = r.values.clone()
            v[~r.validity] = 1e+30
            altered.append(replace(r, values=v))
        self.assertEqual(norm.mean, fit(altered, self.ownership).mean)
        self.assertEqual(norm.scale, fit(altered, self.ownership).scale)
        with self.assertRaises(ValueError):
            fit(self.train + self.validation, self.ownership)
        extreme = [replace(r, values=r.values * 10000000000.0) for r in self.validation]
        self.assertEqual(norm.dumps(), fit(self.train, self.ownership).dumps())
        with self.assertRaises(ValueError):
            fit(extreme, self.ownership)

    def test_sampler_cycles_and_loader(self):
        normalizer = fit(self.train, self.ownership)
        order = epoch_indices(self.train, self.ownership, 0)
        self.assertEqual(order, epoch_indices(self.train, self.ownership, 0))
        self.assertNotEqual(order, epoch_indices(self.train, self.ownership, 1))
        counts = Counter(((self.train[i].language, self.train[i].label) for i in order))
        self.assertEqual(set(counts.values()), {3})
        eligible = {i for group in cells(self.train, self.ownership).values() for i in group}
        self.assertEqual(set(order), eligible)
        trainer = PooledTrainer(HierarchicalTemporalTransformer, self.train, [], self.ownership)
        batches = list(loader(self.train, self.ownership, functools.partial(trainer.batch, epoch=0), epoch=0))
        self.assertEqual(sum((len(b['records']) for b in batches)), 12)
        for b in batches:
            self.assertTrue(torch.isfinite(b['values']).all())
            for windows in b['selected']:
                self.assertEqual(len(windows), 4)
                self.assertEqual(sorted(set(windows)), windows)

    def test_empty_class_refusal_and_zero_scale(self):
        with self.assertRaises(ValueError):
            fit([r for r in self.train if r.label == 0], self.ownership)
        constant = [replace(r, values=r.values.masked_fill(r.validity, 4.0)) for r in self.train]
        norm = fit(constant, self.ownership)
        np.testing.assert_allclose(norm.mean, [4.0] * 9, atol=1e-12)
        self.assertEqual(norm.scale, (1.0,) * 9)

    def test_validation_selection_and_coverage(self):
        validation = self.validation[:]
        validation[0] = replace(validation[0], validity=torch.zeros_like(validation[0].validity))
        trainer = PooledTrainer(HierarchicalTemporalTransformer, self.train, validation, self.ownership)
        (rows, metrics) = trainer.predict(validation, 'validation', bootstrap=25)
        self.assertEqual(set(metrics['per_language']), {'portuguese'})
        self.assertEqual(metrics['overall']['abstentions'], 1)
        trainer.update_stopping(rows, 0)
        forged = [dict(r) for r in rows]
        next((r for r in forged if r['probability'] is None))['probability'] = 0.5
        with self.assertRaises(ValueError):
            trainer.update_stopping(forged, 1)
        with self.assertRaises(ValueError):
            trainer.update_stopping(rows[:-1], 1)
        for split in ('train', 'test'):
            with self.assertRaises(PermissionError):
                trainer.predict(validation, split)
        bad_owners = {s: dict(v) for (s, v) in self.ownership.items()}
        bad_owners[validation[0].subject]['language'] = 'indonesian'
        ind_validation = [replace(r, language='indonesian') if r.subject == validation[0].subject else r for r in validation]
        with self.assertRaises(PermissionError):
            PooledTrainer(HierarchicalTemporalTransformer, self.train, ind_validation, bad_owners)

    def test_optimizer_budget_before_update_and_train_identity(self):
        trainer = PooledTrainer(HierarchicalTemporalTransformer, self.train, [], self.ownership)
        before = state(trainer)
        with self.assertRaises(PermissionError):
            trainer.next_step()
        self.assertTrue(equal(before, state(trainer)))
        with self.assertRaises(ValueError):
            trainer.train_step(trainer.batch(self.validation))

    def test_synthetic_epoch_controller_restart(self):
        trainer = PooledTrainer(HierarchicalTemporalTransformer, self.train, self.validation, self.ownership, budget=StepBudget(2))
        trainer.run_one_epoch(OUTPUT / 'synthetic_epoch')
        self.assertEqual(trainer.epoch, 1)
        self.assertEqual(trainer.updates, 2)
        restored = PooledTrainer(HierarchicalTemporalTransformer, self.train, self.validation, self.ownership, budget=StepBudget(0))
        restored.restore(OUTPUT / 'synthetic_epoch/checkpoint.pt')
        self.assertTrue(equal(state(trainer), state(restored)))
        mismatch = PooledTrainer(HierarchicalTemporalTransformer, self.train, self.validation, self.ownership, config=Config(seed=2718))
        with self.assertRaises(ValueError):
            mismatch.restore(OUTPUT / 'synthetic_epoch/checkpoint.pt')

def real_checks():
    inventory = PooledInventory()
    train = inventory.load('train')
    loads_before_validation = list(inventory.loads)
    policy = WindowPolicy()
    normalizer = fit(train, inventory.ownership)
    assert len(train) == 160 and len(normalizer.fit_recordings) == 149 and (len(normalizer.fit_subjects) == 79)
    grouped = cells(train, inventory.ownership)
    counts = {f'{lang}:{label}': len(ids) for ((lang, label), ids) in grouped.items()}
    assert counts == {'indonesian:0': 38, 'indonesian:1': 39, 'portuguese:0': 36, 'portuguese:1': 36}
    (mean, scale) = independent_normalization(train, inventory.ownership)
    np.testing.assert_allclose(normalizer.mean, mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(normalizer.scale, scale, rtol=1e-12, atol=1e-12)
    write_new(OUTPUT / 'POOLED_NORMALIZATION.json', normalizer.dumps().encode())
    weights = weighted_records(train, inventory.ownership)
    cell_weights = defaultdict(float)
    for (r, weight) in weights:
        cell_weights[f'{r.language}:{r.label}'] += weight
    assert all((abs(weight - 0.25) < 1e-12 for weight in cell_weights.values()))
    write_json(OUTPUT / 'NORMALIZATION_PROVENANCE.json', dict(fit_only_payload_loads=loads_before_validation, fit_records=[dict(recording=r.recording, subject=r.subject, language=r.language, label=r.label, weight=w, eligible_windows=len(policy.eligible(r)), source=r.source) for (r, w) in weights], config_sha256=sha(HERE / 'RUN_CONFIG.json'), source_bindings=inventory.source_bindings, fit_tensor_fingerprint=normalizer.source_digest, per_cell_weight=dict(cell_weights), independent_numpy_max_mean_error=float(np.max(abs(np.array(normalizer.mean) - mean))), independent_numpy_max_scale_error=float(np.max(abs(np.array(normalizer.scale) - scale)))))
    order = epoch_indices(train, inventory.ownership, 0)
    assert len(order) == 156 and len(set(order)) == 149
    cell_draws = Counter((f'{train[i].language}:{train[i].label}' for i in order))
    assert set(cell_draws.values()) == {39}
    assert order == epoch_indices(train, inventory.ownership, 0)
    assert order != epoch_indices(train, inventory.ownership, 1)
    schedule = [dict(draw=i, recording=train[j].recording, subject=train[j].subject, language=train[j].language, label=train[j].label, window_indices=[train[j].window_indices[k] for k in policy.select(train[j], 0)]) for (i, j) in enumerate(order)]
    assert all((len(r['window_indices']) == len(set(r['window_indices'])) == 4 for r in schedule))
    write_json(OUTPUT / 'EPOCH0_SCHEDULE.json', schedule)
    write_json(OUTPUT / 'TRAIN_INVENTORY.json', inventory_rows(train))
    write_json(OUTPUT / 'GLOBAL_OWNERSHIP.json', inventory.ownership)
    trainer = PooledTrainer(HierarchicalTemporalTransformer, train, [], inventory.ownership, budget=StepBudget(3))
    assert sum((p.numel() for p in trainer.model.parameters())) == 102017
    initial = state(trainer)
    first = trainer.next_step()
    trainer.save(OUTPUT / 'real_after_one_update.pt')
    saved = state(trainer)
    assert not equal(initial['model'], saved['model'])
    second = trainer.next_step()
    reference = state(trainer)
    resumed = PooledTrainer(HierarchicalTemporalTransformer, train, [], inventory.ownership, budget=trainer.budget)
    resumed.restore(OUTPUT / 'real_after_one_update.pt')
    assert equal(saved, state(resumed))
    replay = resumed.next_step()
    assert second == replay and equal(reference, state(resumed))
    with unittest.TestCase().assertRaises(PermissionError):
        resumed.next_step()
    assert resumed.budget.used == 3 and resumed.cursor == 16 and (resumed.epoch == 0)
    for state_ in resumed.optimizer.state.values():
        assert all((torch.isfinite(v).all() for v in state_.values() if isinstance(v, torch.Tensor)))
    ineligible = [r for r in train if not policy.select(r)]
    both_languages = [train[grouped[lang, label][0]] for lang in ('indonesian', 'portuguese') for label in (0, 1)]
    mixed = resumed.batch(both_languages + ineligible[:2])
    interfaces = []
    for (name, model, values) in [('gru', RecordingGRU(), mixed['values']), ('missingness', HierarchicalTemporalTransformer(), torch.zeros_like(mixed['values']))]:
        model.train()
        (logits, abstain) = model(values, mixed['validity'], mixed['support'])
        assert torch.isfinite(logits).all() and int(abstain.sum()) == 2
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[~abstain], mixed['targets'][~abstain])
        loss.backward()
        assert all((torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        interfaces.append(dict(model=name, loss=float(loss.detach()), optimizer_calls=0, abstentions=2))
    duration = DurationOnly()
    duration.fit_standardizer(train, inventory.ownership)
    expected_log_mean = math.fsum((w * math.log(r.duration) for (r, w) in weights))
    assert abs(float(duration.mean) - expected_log_mean) < 1e-06
    (logits, abstain) = duration(torch.tensor([r.duration for r in both_languages + ineligible[:2]]), torch.tensor([True] * 4 + [False] * 2))
    assert int(abstain.sum()) == 2 and torch.isfinite(logits).all()
    logits[~abstain].sum().backward()
    write_json(OUTPUT / 'DURATION_STANDARDIZER.json', dict(mean=float(duration.mean), scale=float(duration.scale), fit_subjects=duration.fitted_subjects, expected_weighted_log_mean=expected_log_mean))
    validation = inventory.load('validation')
    assert len(validation) == 20 and sum((bool(policy.select(r)) for r in validation)) == 18
    assert not {r.subject for r in validation} & set(normalizer.fit_subjects)
    assert not {r.recording for r in validation} & set(normalizer.fit_recordings)
    assert normalizer.dumps() == fit(train, inventory.ownership).dumps()
    with unittest.TestCase().assertRaises(ValueError):
        fit(train + validation, inventory.ownership)
    for (language, split) in [('indonesian', 'validation'), ('indonesian', 'test'), ('portuguese', 'test')]:
        with unittest.TestCase().assertRaises(PermissionError):
            inventory.load_language(language, split)
    check(train + validation, inventory.ownership)
    write_json(OUTPUT / 'VALIDATION_INVENTORY.json', inventory_rows(validation))
    batches = list(loader(train, inventory.ownership, functools.partial(resumed.batch, epoch=0), epoch=0))
    assert [len(b['records']) for b in batches] == [8] * 19 + [4]
    assert all((torch.isfinite(b['values']).all() for b in batches))
    write_json(OUTPUT / 'SMOKE_RESULTS.json', dict(first=first, second=second, replay=replay, real_optimizer_calls=3, unique_trajectory_updates=2, exact_fresh_instance_replay=True, cursor=16, real_epochs=0, device='cpu', interfaces=interfaces, real_validation_predictions=0, input_shape=list(mixed['values'].shape)))
    return dict(train_registered=160, eligible=149, eligible_cells=counts, fitting_subjects=79, abstentions=len(ineligible), raw_windows=sum((len(r.values) for r in train)), candidate_windows=sum((len(policy.eligible(r)) for r in train)), fitting_windows=sum((len(policy.eligible(r)) for (r, _) in weights)), cell_draws=dict(cell_draws), draws=156, unique_epoch_records=149, repeated_draws=7, batch_sizes=[8] * 19 + [4], payload_loads=inventory.loads, real_validation_coverage='18/20 Portuguese; Indonesian excluded', validation_fit_overlap=0, real_optimizer_calls=3, unique_trajectory_updates=2, real_epochs=0, exact_checkpoint_replay=True, test_payloads_loaded=False, normalizer_mean=normalizer.mean, normalizer_scale=normalizer.scale, source_bindings_preserved=len(check_sources()))

def main():
    OUTPUT.mkdir(exist_ok=False)

    def denied(*args, **kwargs):
        raise RuntimeError('Network/CUDA initialization prohibited in CPU readiness checks')
    with patch.object(socket, 'socket', side_effect=denied), patch.object(socket, 'getaddrinfo', side_effect=denied), patch.object(torch.cuda, '_lazy_init', side_effect=denied):
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise RuntimeError('Contract checks failed; real optimizer checks not started')
        real = real_checks()
        write_json(OUTPUT / 'RESULTS.json', dict(status='PASS', contract_tests=result.testsRun, real=real, network_blocked=True, cuda_initialization_blocked=True, slurm_submissions=0, relaxed15='deferred'))
        print(json.dumps(real, indent=2))
if __name__ == '__main__':
    main()
