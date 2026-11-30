from research._paths import resolve as _ccv2_path
"""Unified raw recording inventory, ownership checks, and deterministic epoch draws."""
from collections import Counter, defaultdict
import csv
import math
import random
from torch.utils.data import Dataset, DataLoader
from shared import ROOT, WindowPolicy, validate, check_sources

def check(records, ownership, split=None, repeats=False):
    registry = {sid: entry['split'] for (sid, entry) in ownership.items()}
    validate(records, registry, split, allow_repeats=repeats)
    identities = {}
    pairs = set()
    for r in records:
        if ownership[r.subject]['language'] != r.language:
            raise ValueError('Cross-language subject ownership')
        if r.language not in ('indonesian', 'portuguese'):
            raise ValueError('Unsupported source language')
        if tuple(sorted(r.window_indices)) != r.window_indices:
            raise ValueError('Nonchronological raw window order')
        if not math.isfinite(r.duration) or r.duration <= 0:
            raise ValueError('Invalid recording duration')
        key = (r.subject, r.label)
        if key in pairs and (not repeats):
            raise ValueError('Duplicate subject/condition recording')
        pairs.add(key)
        if r.recording in identities and identities[r.recording] is not r:
            raise ValueError('Aliased recording payload')
        identities[r.recording] = r

def merge_ownership(groups):
    result = {}
    for (language, registry) in groups:
        for (sid, split) in registry.items():
            if sid in result:
                raise ValueError('Cross-language/partition subject overlap')
            result[sid] = dict(language=language, split=split)
    return result

class PooledInventory:

    def __init__(self):
        self.source_bindings = check_sources()
        from ingest import Inventory
        self.portuguese = Inventory()
        with (ROOT / 'indonesian_subject_splits.csv').open() as f:
            ind_registry = {r['subject_id']: r['split'] for r in csv.DictReader(f)}
        self.ownership = merge_ownership([('indonesian', ind_registry), ('portuguese', self.portuguese.registry)])
        self.registry = {sid: entry['split'] for (sid, entry) in self.ownership.items()}
        self.loads = []
        self._cache = {}
        self.indonesian_evidence = None

    def load(self, split):
        if split not in ('train', 'validation'):
            raise PermissionError('Stage8N test payloads are sealed')
        if split in self._cache:
            return self._cache[split]
        if split == 'train':
            from stage8m_multilingual_v1.indonesian_inventory import load
            (ind, registry, self.indonesian_evidence) = load()
            if any((self.registry[s] != t for (s, t) in registry.items())):
                raise ValueError('Indonesian registry changed')
            records = ind + self.portuguese.load('train')
            self.loads.extend(['indonesian:train', 'portuguese:train'])
        else:
            records = self.portuguese.load('validation')
            self.loads.append('portuguese:validation')
        records = sorted(records, key=lambda r: (r.language, r.recording))
        check(records, self.ownership, split)
        expected = 160 if split == 'train' else 20
        if len(records) != expected:
            raise ValueError('Incomplete registered inventory')
        self._cache[split] = records
        return records

    def load_language(self, language, split):
        if language == 'indonesian' and split != 'train':
            raise PermissionError('Original Indonesian held-outs excluded from Stage8N')
        if language not in ('indonesian', 'portuguese'):
            raise ValueError('Language')
        return [r for r in self.load(split) if r.language == language]

def cells(records, ownership, policy=WindowPolicy()):
    check(records, ownership, 'train')
    grouped = defaultdict(list)
    languages = {r.language for r in records}
    for (i, r) in enumerate(records):
        if policy.select(r):
            grouped[r.language, r.label].append(i)
    if any((not grouped[lang, label] for lang in languages for label in (0, 1))):
        raise ValueError('Every source language needs both eligible classes')
    return dict(grouped)

def epoch_indices(records, ownership, epoch, seed=1729, policy=WindowPolicy()):
    if type(epoch) is not int or epoch < 0:
        raise ValueError('Nonnegative epoch required')
    grouped = cells(records, ownership, policy)
    maximum = max(map(len, grouped.values()))
    order = []
    for ((lang, label), ids) in sorted(grouped.items()):
        rng = random.Random(f'stage8n-cycles-v1|{seed}|{epoch}|{lang}|{label}')
        draw = []
        while len(draw) < maximum:
            cycle = sorted(ids, key=lambda i: records[i].recording)
            rng.shuffle(cycle)
            draw.extend(cycle[:maximum - len(draw)])
        order.extend(draw)
    random.Random(f'stage8n-order-v1|{seed}|{epoch}').shuffle(order)
    return order

class RecordingDataset(Dataset):

    def __init__(self, records, ownership, split):
        check(records, ownership, split)
        self.records = tuple(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]

def loader(records, ownership, batch_fn, batch_size=8, epoch=None, start=0):
    split = 'train' if epoch is not None else records[0].split
    dataset = RecordingDataset(records, ownership, split)
    order = epoch_indices(records, ownership, epoch) if epoch is not None else list(range(len(records)))
    if not 0 <= start <= len(order):
        raise ValueError('Sampler cursor')
    return DataLoader(dataset, batch_size=batch_size, sampler=order[start:], collate_fn=batch_fn, num_workers=0)

def inventory_rows(records, policy=WindowPolicy()):
    return [dict(subject=r.subject, recording=r.recording, language=r.language, split=r.split, label=r.label, duration=r.duration, source=r.source, raw_windows=len(r.values), eligible_windows=len(policy.eligible(r)), eligible=bool(policy.select(r)), reason=None if policy.select(r) else 'insufficient_eligible_windows', window_indices=list(r.window_indices), fixed_window_indices=[r.window_indices[i] for i in policy.select(r)]) for r in records]
