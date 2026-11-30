from research._paths import resolve as _ccv2_path
"""Pinned four-video NumPy sequences. No detector, solver, framework or training.

Raw values remain NaN wherever their feature mask is false. Only a fitted
training-only normalizer may replace them by finite zero placeholders.
"""
from dataclasses import dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
VERSION = 'pilot_sequence_loader_v1'
ROOT = Path(__file__).resolve().parents[2]
FEATURES = ('right_ear', 'right_iris_x', 'right_iris_y', 'left_ear', 'left_iris_x', 'left_iris_y', 'pitch_deg', 'yaw_deg', 'roll_deg')
VIEWS = {'eye': tuple(range(6)), 'head': (6, 7, 8), 'combined': tuple(range(9))}
CONDITIONS = ('nonscripted', 'scripted')
IDENTITY = ('subject_id', 'video_name', 'condition', 'split')
PILOT_COUNTS = {'WITHHELD_RECORDING.mp4': 305, 'WITHHELD_RECORDING.mp4': 729, 'WITHHELD_RECORDING.mp4': 407, 'WITHHELD_RECORDING.mp4': 705}
GLOBAL_FLAGS = {'missing_detection', 'invalid_landmarks', 'image_dimensions_unavailable', 'eye_landmarks_out_of_image'}
KNOWN_EYE_FLAGS = GLOBAL_FLAGS | {f'{eye}_{part}' for eye in ('right', 'left') for part in ('invalid_corner_geometry', 'invalid_lid_geometry', 'inconsistent_lid_geometry', 'small_eye_aperture', 'small_lid_pair_gap', 'ear_nonfinite', 'ear_out_of_range', 'iris_x_nonfinite', 'iris_y_nonfinite', 'iris_x_out_of_range', 'iris_y_out_of_range')}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda : f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def boolean(value):
    if value not in ('True', 'False'):
        raise ValueError(f'Invalid Boolean {value!r}')
    return value == 'True'

def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite metadata')
    return result

def integer(value):
    result = number(value)
    if not result.is_integer():
        raise ValueError('Noninteger metadata')
    return int(result)

def flags(value):
    parts = value.split(';') if value else []
    if len(parts) != len(set(parts)) or any((not p for p in parts)):
        raise ValueError('Duplicate/empty quality flags')
    return frozenset(parts)

def key(row):
    return (row['subject_id'], row['video_name'], integer(row['frame_index']))

def unique(rows, key_function, name):
    result = {}
    for row in rows:
        k = key_function(row)
        if k in result:
            raise ValueError(f'Duplicate {name} key: {k}')
        result[k] = row
    return result

def readonly(array, dtype):
    result = np.array(array, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result

@dataclass(frozen=True)
class WindowMetadata:
    subject_id: str
    video_name: str
    condition: str
    split: str
    label: int
    window_index: int
    start_ms: int
    end_ms: int
    supported_span_ms: int
    width: int
    height: int
    frame_indices: tuple
    timestamps_ms: tuple
    eye_flags: tuple
    head_flags: tuple
    detected: tuple

@dataclass(frozen=True)
class View:
    values: np.ndarray
    feature_mask: np.ndarray
    support_mask: np.ndarray
    feature_names: tuple
    metadata: tuple

@dataclass(frozen=True)
class Sequences:
    values: np.ndarray
    feature_mask: np.ndarray
    support_mask: np.ndarray
    metadata: tuple
    subject_splits: tuple
    fingerprints: tuple = ()

    def __post_init__(self):
        values = readonly(self.values, np.float64)
        mask = readonly(self.feature_mask, bool)
        support = readonly(self.support_mask, bool)
        if values.shape != (len(self.metadata), 25, 9) or mask.shape != values.shape or support.shape != values.shape[:2]:
            raise ValueError('Expected canonical shapes (N,25,9), (N,25,9), (N,25)')
        if np.any(mask & ~support[..., None]):
            raise ValueError('Padding cannot have valid features')
        if not np.all(np.isfinite(values[mask])) or not np.all(np.isnan(values[~mask])):
            raise ValueError('Raw valid values must be finite; every invalid value must be NaN')
        registry = dict(self.subject_splits)
        if len(registry) != len(self.subject_splits) or any((s not in ('train', 'validation', 'test') for s in registry.values())):
            raise ValueError('Invalid subject split registry')
        (window_keys, frame_keys) = (set(), set())
        for (i, m) in enumerate(self.metadata):
            if registry.get(m.subject_id) != m.split or m.condition not in CONDITIONS or m.label != CONDITIONS.index(m.condition):
                raise ValueError('Metadata/subject split/label disagreement')
            if m.start_ms != m.window_index * 5000 or m.end_ms != m.start_ms + 5000:
                raise ValueError('Wrong five-second boundary')
            wk = (m.subject_id, m.video_name, m.window_index)
            if wk in window_keys:
                raise ValueError('Duplicate sequence window')
            window_keys.add(wk)
            if any((len(getattr(m, f)) != 25 for f in ('frame_indices', 'timestamps_ms', 'eye_flags', 'head_flags', 'detected'))):
                raise ValueError('Sidecar slot lengths must equal 25')
            if int(support[i].sum()) * 200 != m.supported_span_ms:
                raise ValueError('Support duration/mask mismatch')
            if not np.array_equal(support[i], np.arange(25) < support[i].sum()):
                raise ValueError('Support must be contiguous prefix; observed gaps are masked observations')
            for j in range(25):
                if support[i, j]:
                    index = m.window_index * 25 + j
                    if m.frame_indices[j] != index or m.timestamps_ms[j] != index * 200:
                        raise ValueError('Sidecar frame/time mismatch')
                    fk = (m.subject_id, m.video_name, index)
                    if fk in frame_keys:
                        raise ValueError('Duplicate/overlapping supported frame')
                    frame_keys.add(fk)
                elif any((getattr(m, f)[j] is not None for f in ('frame_indices', 'timestamps_ms', 'eye_flags', 'head_flags', 'detected'))):
                    raise ValueError('Padding sidecars must be None')
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'feature_mask', mask)
        object.__setattr__(self, 'support_mask', support)

    def view(self, name='combined'):
        if name not in VIEWS:
            raise ValueError(f'Unknown view: {name}')
        indices = VIEWS[name]
        return View(readonly(self.values[:, :, indices], np.float64), readonly(self.feature_mask[:, :, indices], bool), self.support_mask, tuple((FEATURES[i] for i in indices)), self.metadata)

    def subset(self, *, split=None, subject_ids=None):
        ids = set(subject_ids) if subject_ids is not None else None
        keep = [i for (i, m) in enumerate(self.metadata) if (split is None or m.split == split) and (ids is None or m.subject_id in ids)]
        return Sequences(self.values[keep], self.feature_mask[keep], self.support_mask[keep], tuple((self.metadata[i] for i in keep)), self.subject_splits, self.fingerprints)

    def statuses(self, name='combined'):
        view = self.view(name)
        return tuple((dict(subject_id=m.subject_id, video_name=m.video_name, window_index=m.window_index, split=m.split, condition=m.condition, observed_slots=int(view.support_mask[i].sum()), padding_slots=int((~view.support_mask[i]).sum()), valid_steps=int(view.feature_mask[i].any(axis=1).sum()), complete_steps=int(view.feature_mask[i].all(axis=1).sum()), all_missing=not bool(view.feature_mask[i].any()), partial_tail=m.supported_span_ms < 5000) for (i, m) in enumerate(view.metadata)))

def eye_valid(row, eye, signal):
    """Exact extract_temporal_features.valid policy, copied to avoid imports/side effects."""
    fs = flags(row['quality_flags'])
    if not boolean(row['detected']) or fs & (GLOBAL_FLAGS | {eye + '_invalid_corner_geometry'}):
        return False
    if signal == 'iris':
        if any((f.startswith(eye + '_') for f in fs)):
            return False
        names = (eye + '_iris_x', eye + '_iris_y')
    elif signal == 'ear':
        if fs & {eye + '_ear_nonfinite', eye + '_ear_out_of_range'}:
            return False
        names = (eye + '_ear',)
    else:
        raise ValueError('Unknown eye signal')
    return all((math.isfinite(float(row[n])) and 0 <= float(row[n]) <= 1 for n in names))

def _assemble(eye_rows, head_rows, eye_windows, head_windows, manifest, splits, fingerprints=()):
    """Pure table core for synthetic tests; public real-data entry is load_pilot only."""
    registry = unique(splits, lambda r: r['subject_id'], 'subject split')
    if any((r['split'] not in ('train', 'validation', 'test') for r in splits)):
        raise ValueError('Unknown split')
    records = unique(manifest, lambda r: r['video_name'], 'manifest video')
    for r in manifest:
        if r['condition'] not in CONDITIONS or r['language'] != 'indonesian' or r['split'] != registry.get(r['subject_id'], {}).get('split'):
            raise ValueError('Manifest condition/language/split disagreement')
    (eyes, heads) = (unique(eye_rows, key, 'eye frame'), unique(head_rows, key, 'head frame'))
    if not eyes or set(eyes) != set(heads):
        raise ValueError('Eye/head key mismatch or empty input')
    frames = {}
    for k in sorted(eyes):
        (e, h) = (eyes[k], heads[k])
        meta = records.get(e['video_name'])
        if meta is None or any((e[f] != meta[f] for f in IDENTITY)) or any((e[f] != h[f] for f in (*IDENTITY, 'frame', 'landmark_file', 'detected'))):
            raise ValueError('Frame metadata mismatch')
        index = k[2]
        if index < 0 or e['frame'] != f'frame_{index:06d}.jpg' or e['landmark_file'] != e['video_name'].removesuffix('.mp4') + '.jsonl.gz':
            raise ValueError('Frame filename/index/source mismatch')
        if number(e['timestamp_ms']) != index * 200 or number(h['timestamp_ms']) != index * 200:
            raise ValueError('Timestamp mismatch/off grid')
        dims = (integer(e['width']), integer(e['height']))
        if min(dims) <= 0 or dims != (integer(h['width']), integer(h['height'])):
            raise ValueError('Dimension mismatch')
        (ef, hf) = (flags(e['quality_flags']), flags(h['quality_flags']))
        detected = boolean(e['detected'])
        if not ef <= KNOWN_EYE_FLAGS or boolean(e['quality_ok']) != (not ef) or ('missing_detection' in ef) == detected:
            raise ValueError('Eye flag/quality/detection disagreement')
        if e['feature_version'] != '2' or h['arm'] != 'C' or h['experiment_version'] != 'head_pose_v2_v1':
            raise ValueError('Wrong source version/arm')
        valid_head = boolean(h['pose_valid'])
        if valid_head != (not hf) or boolean(h['geometry_qc_valid']) != valid_head or boolean(h['ambiguous']) or (('missing_detection' in hf) == detected):
            raise ValueError('Head QC/detection disagreement')
        raw_eye = np.array([float(e[f]) for f in FEATURES[:6]])
        raw_head = np.array([float(h[f]) for f in FEATURES[6:]])
        if np.any(np.isinf(raw_eye)) or np.any(np.isfinite(raw_eye) & ((raw_eye < 0) | (raw_eye > 1))):
            raise ValueError('Invalid eye source range')
        if not detected and (not np.all(np.isnan(raw_eye))):
            raise ValueError('Eye measurements present without a detection')
        if not (np.all(np.isfinite(raw_head)) if valid_head else np.all(np.isnan(raw_head))):
            raise ValueError('Head accepted/rejected NaN contract violated')
        mask = []
        for eye in ('right', 'left'):
            iris = eye_valid(e, eye, 'iris')
            mask.extend((eye_valid(e, eye, 'ear'), iris, iris))
        mask.extend((valid_head,) * 3)
        values = np.concatenate((raw_eye, raw_head))
        values[~np.asarray(mask)] = np.nan
        frames[k] = dict(e=e, h=h, values=values, mask=mask, detected=detected, dims=dims)
    grouped = {}
    for k in frames:
        grouped.setdefault((k[0], k[1]), []).append(k[2])
    expected_windows = {}
    for ((sid, video), indices) in sorted(grouped.items()):
        if indices != list(range(len(indices))):
            raise ValueError('Missing grid row or unordered frame index')
        if len({frames[sid, video, i]['dims'] for i in indices}) != 1:
            raise ValueError('Dimensions changed within recording')
        for wi in range((len(indices) + 24) // 25):
            expected_windows[sid, video, wi] = min(25, len(indices) - wi * 25)
    window_key = lambda r: (r['subject_id'], r['video_name'], integer(r['window_index']))
    (ew, hw) = (unique(eye_windows, window_key, 'eye window'), unique(head_windows, window_key, 'head window'))
    if set(ew) != set(expected_windows) or set(hw) != set(expected_windows):
        raise ValueError('Missing/extra temporal window')
    (all_values, all_masks, all_support, sidecars) = ([], [], [], [])

    def equal(row, name, expected):
        if not math.isclose(number(row[name]), expected, abs_tol=1e-09, rel_tol=0):
            raise ValueError(f'Window {name} mismatch')
    for ((sid, video, wi), observed) in sorted(expected_windows.items()):
        (er, hr) = (ew[sid, video, wi], hw[sid, video, wi])
        fs = [frames[sid, video, wi * 25 + j] for j in range(observed)]
        values = np.full((25, 9), np.nan)
        mask = np.zeros((25, 9), bool)
        support = np.arange(25) < observed
        values[:observed] = [f['values'] for f in fs]
        mask[:observed] = [f['mask'] for f in fs]
        for row in (er, hr):
            if any((row[f] != records[video][f] for f in IDENTITY)):
                raise ValueError('Window identity mismatch')
            for (name, v) in dict(start_ms=wi * 5000, end_ms=(wi + 1) * 5000, supported_span_ms=observed * 200, expected_samples=25, observed_samples=observed, sample_coverage=observed / 25, detected_samples=sum((f['detected'] for f in fs)), expected_internal_pairs=24).items():
                equal(row, name, v)
            if boolean(row['partial_tail']) != (observed < 25):
                raise ValueError('Wrong partial-tail status')
        if er['temporal_version'] != '1' or hr['arm'] != 'C':
            raise ValueError('Wrong temporal version/arm')
        equal(er, 'quality_approved_samples', sum((boolean(f['e']['quality_ok']) for f in fs)))
        for (eye, offset) in (('right', 0), ('left', 3)):
            for (signal, column) in (('ear', offset), ('iris', offset + 1)):
                n = int(mask[:, column].sum())
                equal(er, f'{eye}_{signal}_valid_samples', n)
                equal(er, f'{eye}_{signal}_coverage', n / 25)
            pairs = int((mask[:-1, offset + 1] & mask[1:, offset + 1]).sum())
            equal(er, eye + '_motion_valid_pairs', pairs)
            equal(er, eye + '_motion_pair_coverage', pairs / 24)
        equal(hr, 'pose_valid_samples', int(mask[:, 6].sum()))
        equal(hr, 'pose_coverage', int(mask[:, 6].sum()) / 25)
        pairs = int((mask[:-1, 6] & mask[1:, 6]).sum())
        equal(hr, 'motion_valid_pairs', pairs)
        equal(hr, 'motion_pair_coverage', pairs / 24)
        pad = (None,) * (25 - observed)
        meta = records[video]
        sidecars.append(WindowMetadata(sid, video, meta['condition'], meta['split'], CONDITIONS.index(meta['condition']), wi, wi * 5000, (wi + 1) * 5000, observed * 200, *fs[0]['dims'], tuple((wi * 25 + j for j in range(observed))) + pad, tuple(((wi * 25 + j) * 200 for j in range(observed))) + pad, tuple((f['e']['quality_flags'] for f in fs)) + pad, tuple((f['h']['quality_flags'] for f in fs)) + pad, tuple((f['detected'] for f in fs)) + pad))
        all_values.append(values)
        all_masks.append(mask)
        all_support.append(support)
    return Sequences(np.array(all_values), np.array(all_masks), np.array(all_support), tuple(sidecars), tuple(sorted(((s, r['split']) for (s, r) in registry.items()))), tuple(sorted(fingerprints)))

def load_pilot(base=ROOT):
    """Only authorized real-data entry: hash-pinned four-video input, never discovery."""
    spec = json.loads(Path(__file__).with_name('sources.json').read_text())
    if spec['version'] != VERSION:
        raise ValueError('Wrong source specification')
    base = Path(base).resolve()
    (tables, fp) = ({}, [])
    for (name, info) in spec['sources'].items():
        path = (base / info['path']).resolve()
        if not path.is_relative_to(base) or sha256(path) != info['sha256']:
            raise ValueError(f'Source fingerprint mismatch: {name}')
        fp.append((info['path'], info['sha256']))
        if 'columns' in info:
            with path.open(newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != info['columns']:
                    raise ValueError('Exact source schema mismatch')
                rows = list(reader)
            if any((None in r or any((v is None for v in r.values())) for r in rows)):
                raise ValueError('Malformed source row')
            tables[name] = rows
    counts = {}
    for r in tables['eye']:
        counts[r['video_name']] = counts.get(r['video_name'], 0) + 1
    if counts != PILOT_COUNTS or len(tables['head']) != 2146:
        raise ValueError('Only the four-video pilot is authorized')
    splits = tables['splits']
    manifest = tables['manifest']
    if len(splits) != 60 or {s: sum((r['split'] == s for r in splits)) for s in ('train', 'validation', 'test')} != {'train': 40, 'validation': 10, 'test': 10}:
        raise ValueError('Expected fixed 40/10/10 subject split')
    if len(manifest) != 120 or len({r['video_name'] for r in manifest}) != 120:
        raise ValueError('Expected selected 120 recording manifest')
    for sid in {r['subject_id'] for r in splits}:
        if sorted((r['condition'] for r in manifest if r['subject_id'] == sid)) != sorted(CONDITIONS):
            raise ValueError('Expected two paired conditions per subject')
    data = _assemble(tables['eye'], tables['head'], tables['eye_windows'], tables['head_windows'], manifest, splits, fp)
    if len(data.metadata) != 89 or {m.subject_id for m in data.metadata} != {'3566', '3569'} or any((m.split != 'train' for m in data.metadata)):
        raise ValueError('Wrong pilot subjects/splits/windows')
    for (name, info) in spec['sources'].items():
        if sha256(base / info['path']) != info['sha256']:
            raise ValueError('Input changed during loading')
    return data

@dataclass(frozen=True)
class NormalizedView:
    inputs: np.ndarray
    feature_mask: np.ndarray
    support_mask: np.ndarray
    feature_names: tuple
    metadata: tuple

@dataclass(frozen=True)
class BalancedNormalizer:
    mean: tuple
    scale: tuple
    standard_deviation: tuple
    constant: tuple
    fitted_subjects: tuple
    group_counts: tuple
    fingerprints: tuple
    min_scale: float = 1e-08

    def __post_init__(self):
        if any((len(v) != 9 for v in (self.mean, self.scale, self.standard_deviation, self.constant))):
            raise ValueError('Normalizer must have nine canonical channels')
        if not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or (not np.all(np.isfinite(self.standard_deviation))) or (min(self.scale) <= 0) or (min(self.standard_deviation) < 0) or (not math.isfinite(self.min_scale)) or (self.min_scale <= 0):
            raise ValueError('Invalid normalizer numeric state')
        if not self.fitted_subjects or len(set(self.fitted_subjects)) != len(self.fitted_subjects):
            raise ValueError('Invalid normalizer subjects')
        expected = {(s, c) for s in self.fitted_subjects for c in CONDITIONS}
        if {(s, c) for (s, c, _) in self.group_counts} != expected or len(self.group_counts) != len(expected):
            raise ValueError('Invalid normalization groups')
        if any((len(n) != 9 or any((type(v) is not int or v <= 0 for v in n)) for (_, _, n) in self.group_counts)):
            raise ValueError('Invalid normalization counts')
        for (sd, scale, constant) in zip(self.standard_deviation, self.scale, self.constant):
            if type(constant) is not bool or constant != (sd <= self.min_scale) or scale != (1.0 if constant else sd):
                raise ValueError('Inconsistent constant-feature scale')

    def to_json(self):
        return json.dumps(dict(version=VERSION, feature_names=FEATURES, fit_split='train', weighting='equal subjects; equal conditions within subject; equal valid cells within group/channel', mean=self.mean, scale=self.scale, standard_deviation=self.standard_deviation, constant=self.constant, fitted_subjects=self.fitted_subjects, group_counts=self.group_counts, fingerprints=self.fingerprints, min_scale=self.min_scale), sort_keys=True, indent=2, allow_nan=False) + '\n'

    @classmethod
    def from_json(cls, text):
        state = json.loads(text)
        if state.pop('version') != VERSION or tuple(state.pop('feature_names')) != FEATURES or state.pop('fit_split') != 'train':
            raise ValueError('Wrong normalizer policy/features/split')
        if state.pop('weighting') != 'equal subjects; equal conditions within subject; equal valid cells within group/channel':
            raise ValueError('Wrong normalization weighting')
        return cls(tuple(state['mean']), tuple(state['scale']), tuple(state['standard_deviation']), tuple(state['constant']), tuple(state['fitted_subjects']), tuple(((s, c, tuple(n)) for (s, c, n) in state['group_counts'])), tuple((tuple(p) for p in state['fingerprints'])), state['min_scale'])

    def transform(self, data, name='combined'):
        if any((dict(data.subject_splits).get(s) != 'train' for s in self.fitted_subjects)):
            raise ValueError('Normalizer state claims a non-training fitted subject')
        view = data.view(name)
        idx = VIEWS[name]
        z = np.zeros(view.values.shape, dtype=np.float64)
        np.subtract(view.values, np.array(self.mean)[list(idx)], out=z, where=view.feature_mask)
        np.divide(z, np.array(self.scale)[list(idx)], out=z, where=view.feature_mask)
        inputs = np.concatenate((z, view.feature_mask.astype(np.float64)), axis=2).astype(np.float32)
        if not np.all(np.isfinite(inputs)):
            raise ValueError('Nonfinite/overflowed normalized tensor')
        return NormalizedView(readonly(inputs, np.float32), view.feature_mask, view.support_mask, view.feature_names, view.metadata)

def fit_normalizer(train):
    """Reject any held-out row. Equal weight to each observed subject/condition.

    Every fitted subject must have both conditions and at least one valid cell
    in every channel in each condition. Otherwise balancing is undefined: fail
    explicitly rather than changing weights or learning arbitrary imputations.
    """
    if not train.metadata or any((m.split != 'train' for m in train.metadata)):
        raise ValueError('Fit requires a nonempty explicitly training-only subset')
    if any((dict(train.subject_splits).get(m.subject_id) != 'train' for m in train.metadata)):
        raise ValueError('Training subject registry disagreement')
    subjects = tuple(sorted({m.subject_id for m in train.metadata}))
    groups = []
    counts = []
    for sid in subjects:
        for condition in CONDITIONS:
            take = [i for (i, m) in enumerate(train.metadata) if m.subject_id == sid and m.condition == condition]
            if not take:
                raise ValueError('Every fitted subject needs both conditions')
            samples = [train.values[take, :, j][train.feature_mask[take, :, j]] for j in range(9)]
            if any((len(v) == 0 for v in samples)):
                raise ValueError('No valid training values in a subject/condition/channel')
            groups.append(samples)
            counts.append((sid, condition, tuple((len(v) for v in samples))))
    mean = np.mean([[v.mean() for v in group] for group in groups], axis=0)
    variance = np.mean([[np.mean((v - mean[j]) ** 2) for (j, v) in enumerate(group)] for group in groups], axis=0)
    sd = np.sqrt(variance)
    constant = sd <= 1e-08
    scale = np.where(constant, 1.0, sd)
    return BalancedNormalizer(tuple((float(v) for v in mean)), tuple((float(v) for v in scale)), tuple((float(v) for v in sd)), tuple((bool(v) for v in constant)), subjects, tuple(counts), train.fingerprints)
