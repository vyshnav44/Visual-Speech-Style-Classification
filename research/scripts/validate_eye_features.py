from research._paths import resolve as _ccv2_path
"""Read-only, standard-library validation of the four-video 5 FPS pilot.

Prints to stdout only; never writes reports, modifies inputs, decodes video,
or reads landmark arrays. Expected frame counts are the completed pilot's
counts, independently recorded in Slurm job 12168's extraction log. Statistics
are descriptive only: no fitting, normalization, filtering, or split changes.
Exit 0 means structural/integrity checks passed, 1 means validation failed,
and 2 means an input could not be read. Quality flags and suspicious feature
values are reported for review and do not themselves fail validation when
consistent with the extractor's documented behavior.

--compare-v2 also audits v2's pixel-space geometry gates, iris rejection/NaN
contract, unchanged metadata and valid EAR, flag/missingness deltas, and the
expected frame-90 correction. It still prints only to stdout.
"""
import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import re
import statistics
import sys
BASE = Path(__file__).resolve().parents[1]
EXPECTED = {'WITHHELD_RECORDING.mp4': 305, 'WITHHELD_RECORDING.mp4': 729, 'WITHHELD_RECORDING.mp4': 407, 'WITHHELD_RECORDING.mp4': 705}
FEATURES = tuple((f'{eye}_{name}' for eye in ('right', 'left') for name in ('ear', 'iris_x', 'iris_y')))
FIELDS = ('subject_id', 'condition', 'video_name', 'split', 'landmark_file', 'frame', 'frame_index', 'timestamp_ms', 'detected', 'width', 'height', *FEATURES, 'quality_ok', 'quality_flags')
KNOWN_FLAGS = {'missing_detection', 'invalid_landmarks', 'image_dimensions_unavailable', 'eye_landmarks_out_of_image'}
KNOWN_FLAGS.update((f'{eye}_invalid_{part}_geometry' for eye in ('right', 'left') for part in ('corner', 'lid')))
KNOWN_FLAGS.update((f'{feature}_{suffix}' for feature in FEATURES for suffix in ('out_of_range', 'nonfinite')))

def read_table(path):
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        return (fields, list(reader))

def boolean(value):
    if value not in ('True', 'False'):
        raise ValueError(f'invalid boolean {value!r}')
    return value == 'True'

def validate(rows, manifest, splits, version=1):
    """Return parsed rows and bounded error examples; keep every input row."""
    errors = Counter()
    examples = []
    known_flags = set(KNOWN_FLAGS)
    if version == 2:
        known_flags.update((f'{eye}_{suffix}' for eye in ('right', 'left') for suffix in ('small_eye_aperture', 'small_lid_pair_gap', 'inconsistent_lid_geometry')))

    def check(ok, kind, location):
        if not ok:
            errors[kind] += 1
            if len(examples) < 12:
                examples.append(f'{location}: {kind}')
    split_map = {}
    for row in splits:
        (sid, split) = (row['subject_id'], row['split'])
        check(sid not in split_map, 'duplicate split subject', sid)
        check(split in {'train', 'validation', 'test'}, 'invalid split', sid)
        split_map[sid] = split
    meta = {}
    for row in manifest:
        name = row['video_name']
        check(name not in meta, 'duplicate manifest video', name)
        check(row['split'] == split_map.get(row['subject_id']), 'manifest/split disagreement', name)
        meta[name] = row
    for name in EXPECTED:
        check(name in meta, 'pilot missing from manifest', name)
    check(len(rows) == 2146, 'expected 2146 rows', 'CSV')
    counts = Counter((row.get('video_name') for row in rows))
    check(set(counts) == set(EXPECTED), 'expected exactly four pilot videos', 'CSV')
    for (name, count) in EXPECTED.items():
        check(counts[name] == count, f'expected {count} frames', name)
    parsed = []
    (seen_frames, seen_names, seen_times) = (set(), set(), set())
    previous = {}
    indices = defaultdict(set)
    dimensions = defaultdict(set)
    for (line, raw) in enumerate(rows, 2):
        location = f'CSV line {line}'
        check(None not in raw and all((v is not None for v in raw.values())), 'malformed CSV row', location)
        try:
            row = dict(raw)
            name = row['video_name']
            frame = int(row['frame_index'])
            timestamp = float(row['timestamp_ms'])
            (detected, approved) = (boolean(row['detected']), boolean(row['quality_ok']))
            flags = row['quality_flags'].split(';') if row['quality_flags'] else []
            flag_set = set(flags)
            values = {key: float(row[key]) for key in FEATURES}
            (width, height) = (float(row['width']), float(row['height']))
        except (KeyError, ValueError, TypeError) as exc:
            check(False, f'unparseable row ({exc})', location)
            continue
        match = re.fullmatch('frame_(\\d+)\\.jpg', row['frame'])
        check(bool(match) and int(match[1]) == frame, 'frame name/index mismatch', location)
        check(frame >= 0 and math.isfinite(timestamp) and (timestamp == frame * 200), 'invalid 5 FPS timestamp/index', location)
        check(row['landmark_file'] == name.removesuffix('.mp4') + '.jsonl.gz', 'landmark filename mismatch', location)
        if name in EXPECTED:
            (sid, language, condition, _) = name.removesuffix('.mp4').split('_')
            check((row['subject_id'], row['condition']) == (sid, condition), 'pilot identity mismatch', location)
            expected_meta = meta.get(name, {})
            check(all((row[key] == expected_meta.get(key) for key in ('subject_id', 'condition', 'split'))) and expected_meta.get('language') == language, 'feature/manifest disagreement', location)
        check(row['split'] == split_map.get(row['subject_id']), 'feature/subject split disagreement', location)
        for (seen, key, label) in ((seen_frames, (name, frame), 'duplicate frame index'), (seen_names, (name, row['frame']), 'duplicate frame filename'), (seen_times, (name, timestamp), 'duplicate timestamp')):
            check(key not in seen, label, location)
            seen.add(key)
        if name in previous:
            (last_frame, last_time) = previous[name]
            check(frame > last_frame and timestamp > last_time, 'non-increasing temporal order', location)
        previous[name] = (frame, timestamp)
        indices[name].add(frame)
        valid_dimensions = all((math.isfinite(v) and v > 0 and v.is_integer() for v in (width, height)))
        if valid_dimensions:
            dimensions[name].add((int(width), int(height)))
        check(valid_dimensions or (math.isnan(width) and math.isnan(height) and ('image_dimensions_unavailable' in flag_set)), 'invalid/unflagged image dimensions', location)
        check(approved == (not flags), 'quality_ok/flags disagreement', location)
        check(len(flags) == len(flag_set) and flag_set <= known_flags, 'unknown or duplicate quality flag', location)
        check(('missing_detection' in flag_set) == (not detected), 'detection/flag disagreement', location)
        check(detected or all((math.isnan(v) for v in values.values())), 'features present without detection', location)
        check(not approved or all((math.isfinite(v) for v in values.values())), 'approved row has unavailable features', location)
        for (key, value) in values.items():
            check(not math.isinf(value), 'infinite feature', f'{location} {key}')
            out_of_range = math.isfinite(value) and (not 0 <= value <= 1)
            range_flag = f'{key}_out_of_range' in flag_set
            range_ok = range_flag == out_of_range if version == 1 else not out_of_range and (not range_flag or math.isnan(value))
            check(range_ok, 'range/flag disagreement', f'{location} {key}')
            (eye, feature) = key.split('_', 1)
            unavailable = {'missing_detection', 'invalid_landmarks', 'image_dimensions_unavailable', f'{eye}_invalid_corner_geometry', f'{key}_nonfinite'}
            if feature == 'iris_y':
                unavailable.add(f'{eye}_invalid_lid_geometry')
            if version == 2:
                unavailable.add(f'{key}_out_of_range')
                if feature.startswith('iris_'):
                    unavailable.update((f'{eye}_{suffix}' for suffix in ('invalid_lid_geometry', 'inconsistent_lid_geometry', 'small_eye_aperture', 'small_lid_pair_gap')))
            check(not math.isnan(value) or bool(unavailable & flag_set), 'unexplained missing feature', f'{location} {key}')
            must_be_missing = {'missing_detection', 'invalid_landmarks', 'image_dimensions_unavailable', f'{eye}_invalid_corner_geometry'}
            if feature == 'iris_y':
                must_be_missing.add(f'{eye}_invalid_lid_geometry')
            if version == 2:
                must_be_missing.update((f'{key}_out_of_range', f'{key}_nonfinite'))
                if feature.startswith('iris_'):
                    must_be_missing.update((f'{eye}_{suffix}' for suffix in ('invalid_lid_geometry', 'inconsistent_lid_geometry', 'small_eye_aperture', 'small_lid_pair_gap')))
            check(not must_be_missing & flag_set or math.isnan(value), 'feature contradicts geometry flag', f'{location} {key}')
        row.update(frame_index=frame, timestamp_ms=timestamp, detected=detected, quality_ok=approved, flags=flags, values=values)
        parsed.append(row)
    for (name, count) in EXPECTED.items():
        check(indices[name] == set(range(count)), 'frame coverage/gaps mismatch', name)
        check(len(dimensions[name]) <= 1, 'changing image dimensions', name)
    return (parsed, errors, examples)

def compare_versions(v1_rows, v2_rows, manifest, splits):
    """Audit v2 gates and preservation against v1; prints only to stdout."""
    (parsed, errors, examples) = validate(v2_rows, manifest, splits, version=2)

    def require(ok, kind, location):
        if not ok:
            errors[kind] += 1
            if len(examples) < 12:
                examples.append(f'{location}: {kind}')
    require(len(v1_rows) == len(v2_rows), 'v1/v2 row count mismatch', 'CSV')
    metadata = FIELDS[:12]
    for (old, new) in zip(v1_rows, v2_rows):
        location = f"{new.get('video_name')}:{new.get('frame')}"
        require(all((old.get(key) == new.get(key) for key in metadata)), 'v1/v2 metadata/order mismatch', location)
        require(new.get('feature_version') == '2', 'incorrect feature version', location)
        try:
            flags = set(new['quality_flags'].split(';'))
            for eye in ('right', 'left'):
                for feature in ('ear', 'iris_x', 'iris_y'):
                    key = f'{eye}_{feature}'
                    (before, after) = (float(old[key]), float(new[key]))
                    require((f'{key}_out_of_range' in flags) == (math.isfinite(before) and (not 0 <= before <= 1)), 'v2 range rejection disagrees with v1 value', f'{location} {key}')
                    require(f'{key}_nonfinite' not in flags or not math.isfinite(before), 'v2 nonfinite rejection of finite v1 value', f'{location} {key}')
                    require(not math.isfinite(after) or after == before, 'changed/new finite feature', f'{location} {key}')
                    if feature == 'ear' and math.isfinite(before) and (0 <= before <= 1):
                        require(after == before, 'valid EAR was lost', location)
                keys = ('eye_width_px', 'lid_gap_1_px', 'lid_gap_2_px', 'lid_gap_3_px', 'aperture_px', 'aperture_threshold_px', 'pair_gap_threshold_px')
                geom = [float(new[f'{eye}_{key}']) for key in keys]
                no_geometry = bool(flags & {'missing_detection', 'invalid_landmarks', 'image_dimensions_unavailable', f'{eye}_invalid_corner_geometry'})
                if no_geometry:
                    require(all((math.isnan(v) for v in geom)), 'unexpected geometry values', location)
                    continue
                if not all((math.isfinite(v) for v in geom)):
                    require(False, 'missing/nonfinite v2 geometry', location)
                    continue
                (span, *rest) = geom
                (gaps, aperture, threshold, pair_threshold) = (rest[:3], rest[3], rest[4], rest[5])
                require(span > 1e-06, 'invalid v2 eye width', location)
                require(math.isclose(aperture, sum(gaps) / 3, abs_tol=1e-10), 'aperture/pair-gap disagreement', location)
                require(math.isclose(threshold, max(1.0, 0.02 * span), abs_tol=1e-10) and math.isclose(pair_threshold, max(0.5, 0.01 * span), abs_tol=1e-10), 'incorrect provisional thresholds', location)
                for (suffix, expected) in (('small_eye_aperture', aperture <= threshold), ('small_lid_pair_gap', min(gaps) <= pair_threshold), ('invalid_lid_geometry', min(gaps) <= 1e-06), ('inconsistent_lid_geometry', min(gaps) <= 0 < max(gaps))):
                    require((f'{eye}_{suffix}' in flags) == expected, f'{eye} {suffix}/geometry disagreement', location)
        except (KeyError, TypeError, ValueError) as exc:
            require(False, f'invalid comparison data ({exc})', location)
    print('V1 -> V2 comparison (missing counts are NaNs):')
    for key in FEATURES:
        old_missing = sum((math.isnan(float(row[key])) for row in v1_rows))
        new_missing = sum((math.isnan(float(row[key])) for row in v2_rows))
        print(f'  {key}: {old_missing} -> {new_missing} (delta {new_missing - old_missing:+d})')
    for (label, group) in (('v1', v1_rows), ('v2', v2_rows)):
        counts = Counter((flag for row in group for flag in row['quality_flags'].split(';') if flag))
        print(f'  {label} flags: ' + ', '.join((f'{k}={v}' for (k, v) in sorted(counts.items()))))
    (added, removed) = (Counter(), Counter())
    for (old, new) in zip(v1_rows, v2_rows):
        old_flags = set(filter(None, old['quality_flags'].split(';')))
        new_flags = set(filter(None, new['quality_flags'].split(';')))
        added.update(new_flags - old_flags)
        removed.update(old_flags - new_flags)
    print(f'  Flag additions: {dict(sorted(added.items()))}; removals: {dict(sorted(removed.items()))}')
    for name in EXPECTED:
        old = [r for r in v1_rows if r['video_name'] == name]
        new = [r for r in v2_rows if r['video_name'] == name]
        print(f"  {name}: rows {len(old)} -> {len(new)}; quality-approved {sum((r['quality_ok'] == 'True' for r in old))} -> {sum((r['quality_ok'] == 'True' for r in new))}")
    target = [r for r in parsed if r['video_name'] == 'WITHHELD_RECORDING.mp4' and r['frame_index'] == 90]
    expected_target = len(target) == 1 and 'left_small_eye_aperture' in target[0]['flags'] and math.isnan(target[0]['values']['left_iris_y']) and math.isnan(target[0]['values']['left_iris_x']) and math.isfinite(target[0]['values']['left_ear']) and (not target[0]['quality_ok'])
    require(expected_target, 'frame 90 not rejected as expected', 'frame90')
    print('  Frame 90: ' + ('PASS (iris X/Y NaN; small aperture flagged; EAR retained)' if expected_target else 'FAIL'))
    return (parsed, errors, examples)

def report(rows, errors, examples, max_examples):
    print(f"Parsed rows: {len(rows)}; detected: {sum((r['detected'] for r in rows))}; quality-approved: {sum((r['quality_ok'] for r in rows))}")
    print('Subjects/splits: ' + ', '.join((f'{sid}={split}' for (sid, split) in sorted({(r['subject_id'], r['split']) for r in rows}))))
    total_flags = Counter((flag for row in rows for flag in row['flags']))
    print('Overall flags: ' + (', '.join((f'{k}={v}' for (k, v) in sorted(total_flags.items()))) or 'none'))
    print('Per-video quality (flag counts may overlap):')
    for name in EXPECTED:
        group = [r for r in rows if r['video_name'] == name]
        n = len(group)
        flags = Counter((flag for row in group for flag in row['flags']))
        good = sum((r['quality_ok'] for r in group))
        missing = n - sum((r['detected'] for r in group))
        print(f'  {name}: {n}/{EXPECTED[name]} frames; missing face={missing}; approved={good}/{n} ({(100 * good / n if n else 0):.2f}%)')
        print('    flags: ' + (', '.join((f'{k}={v}' for (k, v) in sorted(flags.items()))) or 'none'))
    print('Feature statistics: finite values only; population SD (ddof=0).')
    print('Missing rates include preserved no-face rows. Near-closed EAR <=0.05 is a fixed review heuristic, not an error or rejection rule.')
    suspicious = []
    for (label, group) in [('ALL', rows)] + [(name, [r for r in rows if r['video_name'] == name]) for name in EXPECTED]:
        print(f'  {label}')
        print('    feature        finite missing(%)       min    median      mean       max        SD  outside[0,1]  near-closed')
        for key in FEATURES:
            values = [r['values'][key] for r in group if math.isfinite(r['values'][key])]
            missing = sum((math.isnan(r['values'][key]) for r in group))
            outside = sum((not 0 <= v <= 1 for v in values))
            closed = sum((v <= 0.05 for v in values)) if key.endswith('_ear') else 0
            stats = [min(values), statistics.median(values), statistics.mean(values), max(values), statistics.pstdev(values)] if values else [float('nan')] * 5
            print(f'    {key:14} {len(values):6} {missing:4}({(100 * missing / len(group) if group else 0):5.2f}) ' + ' '.join((f'{v:9.5f}' for v in stats)) + f' {outside:13} {closed:12}')
            if label == 'ALL' and values:
                finite_rows = [r for r in group if math.isfinite(r['values'][key])]
                lo = min(finite_rows, key=lambda r: r['values'][key])
                hi = max(finite_rows, key=lambda r: r['values'][key])
                print(f"      extrema: min {lo['video_name']}:{lo['frame']}; max {hi['video_name']}:{hi['frame']}")
    for row in rows:
        for (key, value) in row['values'].items():
            if math.isfinite(value) and (not 0 <= value <= 1 or (key.endswith('_ear') and value <= 0.05)):
                suspicious.append((row, key, value))
    suspicious.sort(key=lambda item: max(-item[2], item[2] - 1, 0.05 - item[2] if item[1].endswith('_ear') else 0), reverse=True)
    print(f'Suspicious feature occurrences: {len(suspicious)} (at most {max_examples} examples)')
    for (row, key, value) in suspicious[:max_examples]:
        print(f"  {row['video_name']}:{row['frame']} t={row['timestamp_ms']:g}ms {key}={value:.6g}; flags={row['quality_flags'] or 'none'}")
    print('Integrity: ' + ('FAIL' if errors else 'PASS'))
    for (key, count) in sorted(errors.items()):
        print(f'  {key}: {count}')
    for example in examples:
        print(f'  {example}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--csv', type=Path, help='Default: BASE/pilot/features_5fps/eye_features.csv')
    parser.add_argument('--max-examples', type=int, default=8)
    parser.add_argument('--compare-v2', action='store_true', help='Also validate v2 and compare with --csv (v1)')
    parser.add_argument('--v2-csv', type=Path, help='Default: BASE/pilot/features_5fps/eye_features_v2.csv')
    args = parser.parse_args()
    if args.max_examples < 0:
        parser.error('--max-examples must be nonnegative')
    try:
        (fields, rows) = read_table(args.csv or args.base / 'pilot/features_5fps/eye_features.csv')
        if fields != list(FIELDS):
            print(f'Integrity: FAIL; CSV schema mismatch\nExpected: {list(FIELDS)}\nActual: {fields}')
            return 1
        (_, manifest) = read_table(args.base / 'indonesian_paired_manifest.csv')
        (_, splits) = read_table(args.base / 'indonesian_subject_splits.csv')
        (parsed, errors, examples) = validate(rows, manifest, splits)
        if args.compare_v2:
            from extract_eye_features_v2 import FIELDS as V2_FIELDS
            (v2_fields, v2_rows) = read_table(args.v2_csv or args.base / 'pilot/features_5fps/eye_features_v2.csv')
            if v2_fields != list(V2_FIELDS):
                print(f'Integrity: FAIL; v2 CSV schema mismatch: {v2_fields}')
                return 1
            print('V1 integrity: ' + ('FAIL' if errors else 'PASS'))
            for example in examples:
                print(f'  {example}')
            (parsed, v2_errors, examples) = compare_versions(rows, v2_rows, manifest, splits)
            errors.update(v2_errors)
        report(parsed, errors, examples, args.max_examples)
        return int(bool(errors))
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        print(f'Validation input error: {exc}', file=sys.stderr)
        return 2
if __name__ == '__main__':
    sys.exit(main())
