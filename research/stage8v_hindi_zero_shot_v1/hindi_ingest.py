from research._paths import resolve as _ccv2_path
"""Registered Hindi-only ingestion; no historical feature partition access."""
import csv, hashlib, json, math
from pathlib import Path
import torch
from eval_common import WindowPolicy
from data import Recording, FEATURES, validate
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEGACY = ROOT / 'stage8l_real_training_v1'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda : f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def rows(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))

def boolean(s):
    if s not in ('True', 'False'):
        raise ValueError('Boolean schema')
    return s == 'True'

class Inventory:

    def __init__(self, sources):
        from contracts import require_freeze
        require_freeze()
        self.metadata = rows(HERE / 'recordings.csv')
        self.registry = {r['subject_id']: r['split'] for r in rows(HERE / 'subjects.csv')}
        assert len(self.metadata) == 120 and len(self.registry) == 60
        self.manifest = {r['video_name']: r for r in self.metadata}
        self.loaded_payload_partitions = []
        self.sources = sources

    def load(self, partition):
        from contracts import require_freeze
        require_freeze()
        if partition != 'test':
            raise PermissionError('Only registered Hindi test')
        result = []
        names = set()
        for binding in self.sources:
            out = Path(binding['root'])
            if sha(out / 'provenance.json') != binding['provenance_sha256'] or sha(out / 'SHA256SUMS') != binding['manifest_sha256']:
                raise ValueError('Published source binding changed')
            from contracts import require
            plan = json.loads((HERE / 'SCALE_PLAN.json').read_text())
            allowed_roots = {str(Path(p['scratch_root']) / 'results') for p in plan['batches']} | {str(Path(json.loads((HERE / 'PILOT_REQUEST.json').read_text())['output']))}
            require(str(out) in allowed_roots, 'Unregistered feature output root')
            success = json.loads((out.parent / 'SUCCESS.json').read_text())
            require(success['status'] == 'PASS' and success['output'] == str(out), 'Preprocessing not complete')
            prov = json.loads((out / 'provenance.json').read_text())
            require(prov['archive_sha256'] == json.loads((HERE / 'ARCHIVE.json').read_text())['sha256'], 'Wrong archive source')
            require(prov['normalization_fitted'] is False and prov['training_performed'] is False, 'Feature-only provenance')
            require(prov['scientific_source_pins'] == json.loads((HERE / 'SCIENTIFIC_SOURCE_PINS.json').read_text()), 'Wrong scientific method')
            expected = {n: h for (h, n) in (line.split('  ', 1) for line in (out / 'SHA256SUMS').read_text().splitlines())}
            needed = ['sequence_validation/raw_masked_slots.csv', 'sequence_validation/window_sidecars.jsonl', 'media/source_inventory.csv']
            for n in needed:
                if sha(out / n) != expected[n]:
                    raise ValueError('Payload checksum mismatch')
            selection = prov['selection']
            allowed = {r['video_name']: r for r in selection}
            for (name, r) in allowed.items():
                m = self.manifest[name]
                if r != m or r['split'] != partition or r['language'] != 'hindi':
                    raise ValueError('Source ownership/recording mismatch')
                if name in names:
                    raise ValueError('Duplicate published recording')
                names.add(name)
            for r in rows(out / 'media/source_inventory.csv'):
                m = allowed[r['video_name']]
                if r['verified'] != 'True' or int(r['bytes']) != int(m['zip_uncompressed_bytes']) or r['crc32'] != m['zip_crc32']:
                    raise ValueError('Source member proof')
            side = [json.loads(x) for x in (out / 'sequence_validation/window_sidecars.jsonl').read_text().splitlines()]
            slots = rows(out / 'sequence_validation/raw_masked_slots.csv')
            if len(slots) != len(side) * 25:
                raise ValueError('Slot count')
            grouped = {n: [] for n in allowed}
            for (i, m) in enumerate(side):
                name = m['video_name']
                meta = allowed[name]
                if any((m[k] != meta[k] for k in ['subject_id', 'condition', 'split'])):
                    raise ValueError('Window identity')
                if m['label'] != int(meta['condition'] == 'scripted') or m['start_ms'] != 5000 * m['window_index']:
                    raise ValueError('Label/window order')
                value = []
                mask = []
                support = []
                for (j, r) in enumerate(slots[i * 25:i * 25 + 25]):
                    if int(r['sequence_index']) != i or int(r['position']) != j:
                        raise ValueError('Slot order')
                    observed = boolean(r['support'])
                    support.append(observed)
                    if observed:
                        if m['frame_indices'][j] != m['window_index'] * 25 + j or m['timestamps_ms'][j] != m['frame_indices'][j] * 200:
                            raise ValueError('Timestamp/support grid')
                    elif m['frame_indices'][j] is not None or m['timestamps_ms'][j] is not None:
                        raise ValueError('Padding timestamp')
                    value.append([float(r['value_' + f]) for f in FEATURES])
                    mask.append([boolean(r['mask_' + f]) for f in FEATURES])
                grouped[name].append((m['window_index'], value, mask, support))
            for (name, ww) in grouped.items():
                ww.sort(key=lambda w: w[0])
                meta = allowed[name]
                if [x[0] for x in ww] != list(range(len(ww))):
                    raise ValueError('Missing/duplicate window')
                digest = hashlib.sha256((binding['provenance_sha256'] + expected[needed[0]] + expected[needed[1]]).encode()).hexdigest()
                result.append(Recording(meta['subject_id'], name, 'hindi', meta['split'], int(meta['condition'] == 'scripted'), float(meta['duration_sec']), torch.tensor([w[1] for w in ww], dtype=torch.float32), torch.tensor([w[2] for w in ww], dtype=torch.bool), torch.tensor([w[3] for w in ww], dtype=torch.bool), tuple((w[0] for w in ww)), 'ccv2:verified:' + digest))
        expected_names = {r['video_name'] for r in self.metadata if r['split'] == partition}
        if names != expected_names:
            raise ValueError('Partition completeness')
        validate(result, self.registry, partition)
        self.loaded_payload_partitions.append(partition)
        return sorted(result, key=lambda r: r.recording)
