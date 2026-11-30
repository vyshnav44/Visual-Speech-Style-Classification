from research._paths import resolve as _ccv2_path
"""Immutable raw audit data and finite model arrays. No preprocessing or fitting."""
from dataclasses import dataclass
import hashlib
import numpy as np
FEATURES = ('right_ear', 'right_iris_x', 'right_iris_y', 'left_ear', 'left_iris_x', 'left_iris_y', 'pitch_deg', 'yaw_deg', 'roll_deg')
CONDITIONS = ('nonscripted', 'scripted')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def immutable(value, dtype):
    a = np.asarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape)

@dataclass(frozen=True)
class Window:
    batch_id: str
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
    recording_qc_flags: tuple = ()

@dataclass(frozen=True)
class Eligibility:
    min_complete_frames: int = 20
    require_full_support: bool = True

    def __post_init__(self):
        require(type(self.min_complete_frames) is int and 0 <= self.min_complete_frames <= 25, 'Complete-frame threshold must be an integer in [0,25]')
        require(type(self.require_full_support) is bool, 'Full-support policy must be Boolean')

@dataclass(frozen=True)
class RawDataset:
    values: np.ndarray
    feature_mask: np.ndarray
    support_mask: np.ndarray
    metadata: tuple
    registry: tuple
    source_digest: str
    feature_order: tuple = FEATURES

    def __post_init__(self):
        require(self.feature_order == FEATURES, 'Unexpected feature order')
        require(np.asarray(self.feature_mask).dtype == bool and np.asarray(self.support_mask).dtype == bool, 'Masks must be Boolean, not numeric guesses')
        v = immutable(self.values, np.float64)
        m = immutable(self.feature_mask, bool)
        s = immutable(self.support_mask, bool)
        require(v.shape == m.shape == (len(self.metadata), 25, 9) and s.shape == v.shape[:2], 'Invalid shapes')
        require(not np.any(m & ~s[..., None]), 'Padding has valid features')
        require(np.isfinite(v[m]).all() and np.isnan(v[~m]).all(), 'Raw mask/NaN contract')
        registry = dict(self.registry)
        require(len(registry) == len(self.registry), 'Duplicated subject in registry')
        require(all((x in ('train', 'validation', 'test') for x in registry.values())), 'Unknown split')
        keys = set()
        recordings = {}
        for (i, w) in enumerate(self.metadata):
            require(isinstance(w, Window), 'Invalid sidecar type')
            require(registry.get(w.subject_id) == w.split == 'train', 'Split leakage')
            require(w.condition in CONDITIONS and w.label == CONDITIONS.index(w.condition), 'Condition/label mismatch')
            k = (w.video_name, w.window_index)
            require(k not in keys, 'Duplicated recording window')
            keys.add(k)
            r = (w.subject_id, w.condition, w.batch_id, w.width, w.height)
            require(recordings.setdefault(w.video_name, r) == r, 'Recording identity mismatch')
            require(type(w.window_index) is int and w.window_index >= 0 and (w.start_ms == w.window_index * 5000) and (w.end_ms == w.start_ms + 5000), 'Invalid five-second boundaries')
            require(w.width > 0 and w.height > 0, 'Invalid capture dimensions')
            n = int(s[i].sum())
            require(n > 0 and np.array_equal(s[i], np.arange(25) < n) and (w.supported_span_ms == n * 200), 'Support must preserve observed prefix and tail padding')
            require(all((isinstance(getattr(w, f), tuple) and len(getattr(w, f)) == 25 for f in ('frame_indices', 'timestamps_ms', 'eye_flags', 'head_flags', 'detected'))), 'Missing sidecars')
            for j in range(25):
                if s[i, j]:
                    require(w.frame_indices[j] == w.window_index * 25 + j and w.timestamps_ms[j] == (w.window_index * 25 + j) * 200, 'Timestamp/frame-index mismatch')
                    require(type(w.detected[j]) is bool and isinstance(w.eye_flags[j], str) and isinstance(w.head_flags[j], str), 'Invalid observed QC sidecars')
                else:
                    require(all((getattr(w, f)[j] is None for f in ('frame_indices', 'timestamps_ms', 'eye_flags', 'head_flags', 'detected'))), 'Padding sidecars must be None')
        for video in recordings:
            inds = sorted([i for (i, w) in enumerate(self.metadata) if w.video_name == video], key=lambda i: self.metadata[i].window_index)
            require([self.metadata[i].window_index for i in inds] == list(range(len(inds))), 'Window gap')
            require(all((s[i].all() for i in inds[:-1])), 'Interior support gap')
        for (name, value) in [('values', v), ('feature_mask', m), ('support_mask', s)]:
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'metadata', tuple(self.metadata))
        object.__setattr__(self, 'registry', tuple(((s, t) for (s, t) in self.registry)))

    def __reduce__(self):
        return (type(self), (self.values, self.feature_mask, self.support_mask, self.metadata, self.registry, self.source_digest, self.feature_order))

    def __len__(self):
        return len(self.metadata)

    def information(self, index, policy=Eligibility()):
        (m, s) = (self.feature_mask[index], self.support_mask[index])
        complete = int(m.all(axis=1).sum())
        any_steps = int(m.any(axis=1).sum())
        return dict(observed_slots=int(s.sum()), padding_slots=int((~s).sum()), valid_feature_values=int(m.sum()), valid_per_feature=tuple((int(x) for x in m.sum(axis=0))), any_feature_frames=any_steps, complete_nine_frames=complete, all_missing=not bool(m.any()), abstain=not bool(m.any()), eligible=bool(m.any()) and (not policy.require_full_support or bool(s.all())) and (complete >= policy.min_complete_frames), threshold_provisional=True)

    def model_arrays(self, index, normalizer=None):
        (m, s) = (self.feature_mask[index], self.support_mask[index])
        v = np.zeros((25, 9), np.float64)
        v[m] = self.values[index][m]
        if normalizer is not None:
            require(isinstance(normalizer, ExternalNormalizer), 'Unknown normalization interface')
            require(normalizer.scope.source_digest == self.source_digest, 'Normalization source mismatch')
            validate_fold(Fold(0, normalizer.scope.fit_subjects, normalizer.scope.tuning_subjects), self.registry)
            v = normalizer.transform(v, m)
        with np.errstate(over='ignore', invalid='ignore'):
            v = v.astype(np.float32)
        require(np.isfinite(v).all() and np.all(v[~m] == 0), 'Nonfinite model value or nonzero invalid placeholder')
        return (v, m.copy(), s.copy())

def subject_ids(ids, registry):
    ids = tuple(ids)
    r = dict(registry)
    require(bool(ids) and len(ids) == len(set(ids)), 'Empty or duplicated subject selection')
    require(all((r.get(s) == 'train' for s in ids)), 'Unknown or held-out subject')
    return tuple(sorted(ids))

@dataclass(frozen=True)
class Fold:
    index: int
    fit_subjects: tuple
    tuning_subjects: tuple

def validate_fold(fold, registry):
    fit = subject_ids(fold.fit_subjects, registry)
    tune = subject_ids(fold.tuning_subjects, registry)
    universe = {s for (s, t) in registry if t == 'train'}
    require(not set(fit) & set(tune) and set(fit) | set(tune) == universe, 'Fold leakage or omissions')

def make_folds(registry, n_folds=5, seed=1729):
    require(type(seed) is int and seed >= 0, 'Invalid seed')
    ids = subject_ids([s for (s, t) in registry if t == 'train'], registry)
    require(type(n_folds) is int and 2 <= n_folds <= len(ids), 'Invalid fold count')
    ranked = sorted(ids, key=lambda s: hashlib.sha256(f'{seed}:{s}'.encode()).digest())
    folds = []
    for k in range(n_folds):
        tune = tuple(sorted(ranked[k::n_folds]))
        fit = tuple(sorted(set(ids) - set(tune)))
        f = Fold(k, fit, tune)
        validate_fold(f, registry)
        folds.append(f)
    require(sorted((s for f in folds for s in f.tuning_subjects)) == list(ids), 'Fold coverage')
    return tuple(folds)

def pair_inventory(data, subjects, policy=Eligibility(), candidate_only=True):
    ids = subject_ids(subjects, data.registry)
    buckets = {(s, c): [] for s in ids for c in CONDITIONS}
    totals = {k: 0 for k in buckets}
    for (i, w) in enumerate(data.metadata):
        key = (w.subject_id, w.condition)
        if key not in buckets:
            continue
        totals[key] += 1
        info = data.information(i, policy)
        if not info['abstain'] and (not candidate_only or info['eligible']):
            buckets[key].append(i)
    report = [dict(subject_id=s, condition=c, total_windows=totals[s, c], candidate_windows=len(buckets[s, c]), ineligible_pair=not bool(buckets[s, c])) for (s, c) in buckets]
    return (buckets, report)

class IneligiblePairsError(ValueError):

    def __init__(self, report):
        self.report = report
        super().__init__('No eligible windows for subject/condition pairs: ' + str([r for r in report if r['ineligible_pair']]))

class BalancedPairSampler:
    """Map-style PyTorch sampler protocol. Indices refer to the canonical dataset.

    A deficient pair fails explicitly: no class substitution, subject exclusion,
    automatic replacement, or changes to the canonical data.
    """

    def __init__(self, data, subjects, per_pair=1, seed=1729, policy=Eligibility(), candidate_only=True, replacement=False):
        require(type(per_pair) is int and per_pair > 0 and (type(seed) is int) and (seed >= 0), 'Invalid sampling parameters')
        require(type(replacement) is bool and type(candidate_only) is bool, 'Explicit Boolean sampling policy required')
        (self.buckets, self.report) = pair_inventory(data, subjects, policy, candidate_only)
        if any((r['ineligible_pair'] for r in self.report)):
            raise IneligiblePairsError(self.report)
        require(replacement or all((len(v) >= per_pair for v in self.buckets.values())), 'Insufficient windows without replacement')
        (self.per_pair, self.seed, self.epoch, self.replacement) = (per_pair, seed, 0, replacement)

    def set_epoch(self, epoch):
        require(type(epoch) is int and epoch >= 0, 'Invalid epoch')
        self.epoch = epoch

    def __len__(self):
        return len(self.buckets) * self.per_pair

    def __iter__(self):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, self.epoch])))
        chosen = [int(i) for key in sorted(self.buckets) for i in rng.choice(self.buckets[key], self.per_pair, replace=self.replacement)]
        return iter([chosen[int(i)] for i in rng.permutation(len(chosen))])

@dataclass(frozen=True)
class NormalizationScope:
    fit_subjects: tuple
    tuning_subjects: tuple
    source_digest: str
    features: tuple = FEATURES
    missing_policy: str = 'fit valid observed training entries only; zero invalid entries after transform'

def normalization_scope(data, fold):
    validate_fold(fold, data.registry)
    require(set(fold.fit_subjects) <= {w.subject_id for w in data.metadata}, 'Missing fit subjects')
    return NormalizationScope(tuple(sorted(fold.fit_subjects)), tuple(sorted(fold.tuning_subjects)), data.source_digest)

@dataclass(frozen=True)
class ExternalNormalizer:
    """Future externally fitted parameters. This module contains NO fit operation.

    Constant channels require explicit scale=1. Unobserved fit channels are refused.
    Synthetic parameters may be used to test this interface, never estimated here.
    """
    scope: NormalizationScope
    mean: tuple
    scale: tuple
    counts: tuple
    constant_channels: tuple

    def __post_init__(self):
        require(self.scope.features == FEATURES, 'Normalization feature order')
        require(not set(self.scope.fit_subjects) & set(self.scope.tuning_subjects), 'Normalization subject leakage')
        require(all((len(x) == 9 for x in (self.mean, self.scale, self.counts, self.constant_channels))), 'Normalization shapes')
        require(np.isfinite(self.mean).all() and np.isfinite(self.scale).all() and all((x > 0 for x in self.scale)), 'Normalization must be finite with positive scales')
        require(all((type(n) is int and n > 0 for n in self.counts)), 'Unobserved normalization channels')
        require(all((type(x) is bool for x in self.constant_channels)), 'Constant-channel flags')
        require(all((not flag or scale == 1 for (flag, scale) in zip(self.constant_channels, self.scale))), 'Constant-channel scale must be 1')

    def transform(self, values, mask):
        result = np.zeros_like(values, dtype=np.float64)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            transformed = (values - np.asarray(self.mean)) / np.asarray(self.scale)
        result[mask] = transformed[mask]
        require(np.isfinite(result).all(), 'Nonfinite normalized values')
        return result
