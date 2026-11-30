from research._paths import resolve as _ccv2_path
"""Deterministic four-video temporal features; see TEMPORAL_FEATURES.md.

No fitting, interpolation, smoothing, or classification. Computation requires
a Slurm allocation. Stage all artifacts in /tmp, copy completed files into a
hidden scratch directory, then publish without replacing an existing run.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import tempfile
from extract_eye_features_v2 import FIELDS as SOURCE_FIELDS
from validate_eye_features import validate
BASE = Path(__file__).resolve().parents[1]
(STEP_MS, WINDOW_MS, LOW_EAR) = (200, 5000, 0.05)
EYES = ('right', 'left')
NAN = float('nan')
IDENTITY = ('subject_id', 'condition', 'video_name', 'split')
METRIC_NAMES = ('iris_valid_samples', 'iris_coverage', 'ear_valid_samples', 'ear_coverage', 'motion_valid_pairs', 'motion_pair_coverage', *(f'{signal}_{stat}' for signal in ('iris_x', 'iris_y', 'ear') for stat in ('mean', 'std', 'min', 'max')), 'displacement_mean', 'displacement_std', 'displacement_max', 'displacement_total', 'speed_mean', 'speed_max', 'low_ear_samples', 'low_ear_candidate_starts')
COMMON = (*IDENTITY, 'temporal_version', 'start_ms', 'end_ms', 'supported_span_ms', 'expected_samples', 'observed_samples', 'sample_coverage', 'detected_samples', 'quality_approved_samples', 'expected_internal_pairs', *(f'{eye}_{metric}' for eye in EYES for metric in METRIC_NAMES))
WINDOW_FIELDS = ('window_index', 'partial_tail', *COMMON)
VIDEO_FIELDS = ('window_count', *COMMON)
CANDIDATE_FIELDS = (*IDENTITY, 'eye', 'candidate_index', 'first_frame_index', 'last_frame_index', 'first_timestamp_ms', 'last_timestamp_ms', 'observed_span_ms', 'low_ear_samples', 'minimum_ear', 'left_censored', 'right_censored')
ARTIFACTS = {'windows.csv': WINDOW_FIELDS, 'video_summaries.csv': VIDEO_FIELDS, 'low_ear_candidates.csv': CANDIDATE_FIELDS}

def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if any((None in row or any((v is None for v in row.values())) for row in rows)):
        raise ValueError(f'Malformed CSV: {path}')
    return (fields, rows)

def load_source(base, source):
    (fields, rows) = read_csv(source)
    if fields != list(SOURCE_FIELDS):
        raise ValueError('Expected the exact v2 frame-feature schema')
    (_, manifest) = read_csv(base / 'indonesian_paired_manifest.csv')
    (_, splits) = read_csv(base / 'indonesian_subject_splits.csv')
    (parsed, errors, examples) = validate(rows, manifest, splits, version=2)
    if errors:
        raise ValueError(f'Source integrity failed: {dict(errors)}; {examples}')
    if any((row['feature_version'] != '2' for row in rows)):
        raise ValueError('Expected feature_version=2')
    return parsed

def consecutive(a, b):
    return all((a[k] == b[k] for k in IDENTITY)) and b['frame_index'] == a['frame_index'] + 1 and math.isclose(b['timestamp_ms'] - a['timestamp_ms'], STEP_MS, rel_tol=0, abs_tol=1e-06)

def valid(row, eye, signal):
    flags = set(row['flags'])
    if not row['detected'] or flags & {'missing_detection', 'invalid_landmarks', 'image_dimensions_unavailable', 'eye_landmarks_out_of_image', f'{eye}_invalid_corner_geometry'}:
        return False
    if signal == 'iris':
        if any((flag.startswith(eye + '_') for flag in flags)):
            return False
        keys = (f'{eye}_iris_x', f'{eye}_iris_y')
    else:
        if flags & {f'{eye}_ear_nonfinite', f'{eye}_ear_out_of_range'}:
            return False
        keys = (f'{eye}_ear',)
    return all((math.isfinite(row['values'][key]) and 0 <= row['values'][key] <= 1 for key in keys))

def describe(values):
    if not values:
        return dict(mean=NAN, std=NAN, min=NAN, max=NAN)
    return dict(mean=statistics.mean(values), std=statistics.pstdev(values) if len(values) >= 2 else NAN, min=min(values), max=max(values))

def low_ear_candidates(rows, eye):
    """Observed low-EAR runs only; never infer blink counts or durations."""
    runs = []
    current = []
    for (position, row) in enumerate(rows):
        low = valid(row, eye, 'ear') and row['values'][f'{eye}_ear'] <= LOW_EAR
        if current and (not low or not consecutive(rows[current[-1]], row)):
            runs.append(current)
            current = []
        if low:
            current.append(position)
    if current:
        runs.append(current)
    result = []
    for (index, positions) in enumerate(runs):
        (first, last) = (positions[0], positions[-1])
        (a, b) = (rows[first], rows[last])
        left_known = first > 0 and consecutive(rows[first - 1], a) and valid(rows[first - 1], eye, 'ear')
        right_known = last + 1 < len(rows) and consecutive(b, rows[last + 1]) and valid(rows[last + 1], eye, 'ear')
        result.append({**{k: a[k] for k in IDENTITY}, 'eye': eye, 'candidate_index': index, 'first_frame_index': a['frame_index'], 'last_frame_index': b['frame_index'], 'first_timestamp_ms': a['timestamp_ms'], 'last_timestamp_ms': b['timestamp_ms'], 'observed_span_ms': b['timestamp_ms'] - a['timestamp_ms'], 'low_ear_samples': len(positions), 'minimum_ear': min((rows[p]['values'][f'{eye}_ear'] for p in positions)), 'left_censored': not left_known, 'right_censored': not right_known})
    return result

def summarize(rows, identity, start, end, support_end, candidates):
    expected = round((end - start) / STEP_MS)
    pairs_expected = max(0, expected - 1)
    result = {**identity, 'temporal_version': '1', 'start_ms': start, 'end_ms': end, 'supported_span_ms': max(0, min(end, support_end) - start), 'expected_samples': expected, 'observed_samples': len(rows), 'sample_coverage': len(rows) / expected, 'detected_samples': sum((r['detected'] for r in rows)), 'quality_approved_samples': sum((r['quality_ok'] for r in rows)), 'expected_internal_pairs': pairs_expected}
    for eye in EYES:
        iris = [r for r in rows if valid(r, eye, 'iris')]
        ear = [r['values'][f'{eye}_ear'] for r in rows if valid(r, eye, 'ear')]
        (displacements, speeds) = ([], [])
        for (a, b) in zip(rows, rows[1:]):
            if consecutive(a, b) and valid(a, eye, 'iris') and valid(b, eye, 'iris'):
                displacement = math.hypot(b['values'][f'{eye}_iris_x'] - a['values'][f'{eye}_iris_x'], b['values'][f'{eye}_iris_y'] - a['values'][f'{eye}_iris_y'])
                dt_seconds = (b['timestamp_ms'] - a['timestamp_ms']) / 1000
                displacements.append(displacement)
                speeds.append(displacement / dt_seconds)
        values = dict(iris_valid_samples=len(iris), iris_coverage=len(iris) / expected, ear_valid_samples=len(ear), ear_coverage=len(ear) / expected, motion_valid_pairs=len(displacements), motion_pair_coverage=len(displacements) / pairs_expected if pairs_expected else NAN, displacement_mean=statistics.mean(displacements) if displacements else NAN, displacement_std=statistics.pstdev(displacements) if len(displacements) >= 2 else NAN, displacement_max=max(displacements) if displacements else NAN, displacement_total=math.fsum(displacements) if displacements else NAN, speed_mean=statistics.mean(speeds) if speeds else NAN, speed_max=max(speeds) if speeds else NAN, low_ear_samples=sum((v <= LOW_EAR for v in ear)), low_ear_candidate_starts=sum((c['eye'] == eye and start <= c['first_timestamp_ms'] < end for c in candidates)))
        for (signal, samples) in (('iris_x', [r['values'][f'{eye}_iris_x'] for r in iris]), ('iris_y', [r['values'][f'{eye}_iris_y'] for r in iris]), ('ear', ear)):
            values.update({f'{signal}_{stat}': value for (stat, value) in describe(samples).items()})
        result.update({f'{eye}_{key}': value for (key, value) in values.items()})
    return result

def build_tables(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row['frame_index'] < 0 or not math.isfinite(row['timestamp_ms']) or (not math.isclose(row['timestamp_ms'], row['frame_index'] * STEP_MS, abs_tol=1e-06, rel_tol=0)):
            raise ValueError('Invalid 5 FPS frame/timestamp grid')
        grouped[row['video_name']].append(row)
    (windows, summaries, candidates) = ([], [], [])
    for (video, group) in sorted(grouped.items()):
        identity = {k: group[0][k] for k in IDENTITY}
        if any((any((r[k] != identity[k] for k in IDENTITY)) for r in group)):
            raise ValueError(f'Mixed subject/condition/split within video: {video}')
        if any((b['frame_index'] <= a['frame_index'] or b['timestamp_ms'] <= a['timestamp_ms'] for (a, b) in zip(group, group[1:]))):
            raise ValueError(f'Duplicate or unordered frames: {video}')
        support_end = round(group[-1]['timestamp_ms']) + STEP_MS
        video_candidates = [c for eye in EYES for c in low_ear_candidates(group, eye)]
        candidates.extend(video_candidates)
        window_count = (support_end + WINDOW_MS - 1) // WINDOW_MS
        for index in range(window_count):
            (start, end) = (index * WINDOW_MS, (index + 1) * WINDOW_MS)
            subset = [r for r in group if start <= r['timestamp_ms'] < end]
            windows.append(dict(window_index=index, partial_tail=end > support_end, **summarize(subset, identity, start, end, support_end, video_candidates)))
        summaries.append(dict(window_count=window_count, **summarize(group, identity, 0, support_end, support_end, video_candidates)))
    return {'windows.csv': windows, 'video_summaries.csv': summaries, 'low_ear_candidates.csv': candidates}

def provenance(base, source):
    paths = {'source': source, 'manifest': base / 'indonesian_paired_manifest.csv', 'splits': base / 'indonesian_subject_splits.csv'}
    return {'temporal_version': '1', 'source_feature_version': '2', 'sampling_interval_ms': STEP_MS, 'window_ms': WINDOW_MS, 'low_ear_threshold': LOW_EAR, 'files': {key: {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for (key, path) in paths.items()}, 'unit_of_independence': 'subject; frames/windows/videos remain repeated measurements', 'motion_units': 'Euclidean normalized-feature-space displacement; speed per second; not gaze angles', 'low_ear_interpretation': 'sampled event candidates only; not validated blinks or durations', 'window_grid': 'non-overlapping [start,end); 25 nominal slots; final partial window retained', 'video_support': 'last sampled timestamp + 200ms, not measured recording duration'}

def write_tables(local, tables, metadata):
    for (name, fields) in ARTIFACTS.items():
        with (local / name).open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(tables[name])
    (local / 'provenance.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')

def publish(local, destination):
    """Copy completed artifacts, then rename the directory; never merge runs."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    hidden = Path(tempfile.mkdtemp(prefix='.temporal_copy_', dir=destination.parent))
    try:
        for source in sorted(local.iterdir()):
            with source.open('rb') as origin, (hidden / source.name).open('xb') as target:
                shutil.copyfileobj(origin, target)
                target.flush()
                os.fsync(target.fileno())
        destination.mkdir(exist_ok=False)
        hidden.rename(destination)
    except BaseException:
        print(f'Scratch staging retained at {hidden}', flush=True)
        raise

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--run-name', default='pilot_v2_temporal_v1')
    args = parser.parse_args()
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in {'.', '..'}:
        parser.error('--run-name must be a single directory name')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run extraction in a Slurm compute allocation')
    destination = args.base / 'pilot/temporal_features_5fps' / args.run_name
    if destination.exists():
        parser.error(f'Refusing to overwrite {destination}')
    source = args.base / 'pilot/features_5fps/eye_features_v2.csv'
    local = Path(tempfile.mkdtemp(prefix='ccv2_temporal_', dir='/tmp'))
    try:
        metadata = provenance(args.base, source)
        rows = load_source(args.base, source)
        tables = build_tables(rows)
        if metadata != provenance(args.base, source):
            raise ValueError('Input changed during extraction')
        write_tables(local, tables, metadata)
        from validate_temporal_features import validate_tables
        errors = validate_tables(tables)
        if errors:
            raise ValueError(f'Temporal output validation failed: {errors[:5]}')
        publish(local, destination)
        print(json.dumps({name: len(table) for (name, table) in tables.items()}, sort_keys=True))
        print(f'Saved: {destination}')
    except BaseException:
        print(f'Local staging retained at {local}', flush=True)
        raise
    else:
        shutil.rmtree(local)
if __name__ == '__main__':
    main()
