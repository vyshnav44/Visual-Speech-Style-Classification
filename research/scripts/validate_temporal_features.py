from research._paths import resolve as _ccv2_path
"""Read-only temporal artifact validation; stdout only, no report writes.

Checks schema, numerical/count/coverage invariants, source SHA-256 provenance,
and every saved value against deterministic reconstruction from frame v2.
Exit codes: 0 passed, 1 validation failure, 2 input/usage error.
"""
import argparse
import json
import math
from pathlib import Path
import extract_temporal_features as temporal

def equivalent(a, b):
    if str(a) == str(b):
        return True
    try:
        (x, y) = (float(a), float(b))
        return math.isnan(x) and math.isnan(y) or math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10)
    except (ValueError, TypeError):
        return False

def validate_tables(tables, expected=None):
    errors = []

    def require(condition, message):
        if not condition:
            errors.append(message)
    for (name, fields) in temporal.ARTIFACTS.items():
        rows = tables[name]
        if expected is not None:
            require(len(rows) == len(expected[name]), f'{name}: wrong record count')
        seen = set()
        for (index, row) in enumerate(rows):
            location = f'{name}:{index + 2}'
            require(set(row) == set(fields), f'{location}: wrong fields')
            if set(row) != set(fields):
                continue
            keys = ('video_name', 'window_index') if name == 'windows.csv' else ('video_name',) if name == 'video_summaries.csv' else ('video_name', 'eye', 'candidate_index')
            identity = tuple((str(row[key]) for key in keys))
            require(identity not in seen, f'{location}: duplicate record')
            seen.add(identity)
            if expected is not None and index < len(expected[name]):
                for key in fields:
                    require(equivalent(row[key], expected[name][index][key]), f'{location}: {key} mismatch')
            try:
                if name == 'low_ear_candidates.csv':
                    n = float(row['low_ear_samples'])
                    require(n >= 1 and n.is_integer(), f'{location}: invalid candidate sample count')
                    span = float(row['last_timestamp_ms']) - float(row['first_timestamp_ms'])
                    require(equivalent(span, row['observed_span_ms']) and math.isclose(span, (n - 1) * temporal.STEP_MS, abs_tol=2e-06, rel_tol=0), f'{location}: candidate spans a gap')
                    require(0 <= float(row['minimum_ear']) <= temporal.LOW_EAR, f'{location}: not a low-EAR candidate')
                    require(row['eye'] in temporal.EYES, f'{location}: invalid eye')
                    continue
                (start, end) = (float(row['start_ms']), float(row['end_ms']))
                (slots, observed) = (float(row['expected_samples']), float(row['observed_samples']))
                pair_slots = float(row['expected_internal_pairs'])
                require(slots > 0 and slots.is_integer() and (0 <= observed <= slots) and observed.is_integer(), f'{location}: invalid sample counts')
                require(equivalent((end - start) / temporal.STEP_MS, slots), f'{location}: sample denominator')
                require(equivalent(row['sample_coverage'], observed / slots), f'{location}: sample coverage')
                require(equivalent(pair_slots, max(0, slots - 1)), f'{location}: pair denominator')
                require(0 <= float(row['quality_approved_samples']) <= float(row['detected_samples']) <= observed, f'{location}: detection/quality counts')
                require(0 <= float(row['supported_span_ms']) <= end - start, f'{location}: support span')
                if name == 'windows.csv':
                    require(end - start == temporal.WINDOW_MS and start == float(row['window_index']) * temporal.WINDOW_MS, f'{location}: not a fixed 5-second window')
                for eye in temporal.EYES:

                    def get(key):
                        return float(row[f'{eye}_{key}'])
                    (iris, ear, pairs) = (get('iris_valid_samples'), get('ear_valid_samples'), get('motion_valid_pairs'))
                    require(all((v.is_integer() for v in (iris, ear, pairs))) and 0 <= iris <= observed and (0 <= ear <= observed) and (0 <= pairs <= min(pair_slots, max(0, iris - 1))), f'{location}: {eye} valid-sample/pair counts')
                    require(equivalent(get('iris_coverage'), iris / slots) and equivalent(get('ear_coverage'), ear / slots) and equivalent(get('motion_pair_coverage'), pairs / pair_slots if pair_slots else float('nan')), f'{location}: {eye} coverage')
                    for (signal, n) in (('iris_x', iris), ('iris_y', iris), ('ear', ear)):
                        (mean, sd, minimum, maximum) = (get(f'{signal}_{s}') for s in ('mean', 'std', 'min', 'max'))
                        require(all((math.isnan(v) for v in (mean, sd, minimum, maximum))) if n == 0 else 0 <= minimum <= mean <= maximum <= 1 and (math.isnan(sd) if n < 2 else math.isfinite(sd) and sd >= 0), f'{location}: {eye} {signal} statistics')
                    motion_keys = ('displacement_mean', 'displacement_std', 'displacement_max', 'displacement_total', 'speed_mean', 'speed_max')
                    if pairs == 0:
                        require(all((math.isnan(get(k)) for k in motion_keys)), f'{location}: {eye} motion without pairs')
                    else:
                        require(0 <= get('displacement_mean') <= get('displacement_max') <= math.sqrt(2) + 1e-10, f'{location}: {eye} displacement bounds')
                        require(equivalent(get('displacement_total'), get('displacement_mean') * pairs), f'{location}: {eye} displacement total')
                        require(0 <= get('speed_mean') <= get('speed_max') <= math.sqrt(2) / 0.2 + 1e-07, f'{location}: {eye} speed bounds')
                        require(math.isnan(get('displacement_std')) if pairs == 1 else math.isfinite(get('displacement_std')) and get('displacement_std') >= 0, f'{location}: {eye} motion SD')
                    require(0 <= get('low_ear_candidate_starts') <= get('low_ear_samples') <= ear, f'{location}: {eye} low-EAR counts')
            except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
                errors.append(f'{location}: invalid data ({exc})')
    return errors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=temporal.BASE)
    parser.add_argument('--run-name', default='pilot_v2_temporal_v1')
    args = parser.parse_args()
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in {'.', '..'}:
        parser.error('--run-name must be a single directory name')
    directory = args.base / 'pilot/temporal_features_5fps' / args.run_name
    source = args.base / 'pilot/features_5fps/eye_features_v2.csv'
    try:
        recorded = json.loads((directory / 'provenance.json').read_text())
        errors = []
        if recorded != temporal.provenance(args.base, source):
            errors.append('Provenance/configuration/source fingerprint mismatch')
        tables = {}
        for (name, fields) in temporal.ARTIFACTS.items():
            (actual_fields, rows) = temporal.read_csv(directory / name)
            if actual_fields != list(fields):
                errors.append(f'{name}: schema mismatch')
            tables[name] = rows
        source_rows = temporal.load_source(args.base, source)
        errors.extend(validate_tables(tables, temporal.build_tables(source_rows)))
        print('Temporal validation: ' + ('FAIL' if errors else 'PASS'))
        print(f"Source: {len(source_rows)} frames; {len({r['subject_id'] for r in source_rows})} subjects; {len(tables['video_summaries.csv'])} video summaries; {len(tables['windows.csv'])} windows; {len(tables['low_ear_candidates.csv'])} low-EAR candidates")
        for row in tables['video_summaries.csv']:
            print(f"  {row['video_name']} subject={row['subject_id']} split={row['split']}: rows={row['observed_samples']}; right/left iris samples={row['right_iris_valid_samples']}/{row['left_iris_valid_samples']}; pairs={row['right_motion_valid_pairs']}/{row['left_motion_valid_pairs']}")
        for error in errors[:20]:
            print('  ' + error)
        print('Low-EAR candidates are not accurate blink counts or durations. Independence remains at subject level.')
        return int(bool(errors))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Validation input error: {exc}')
        return 2
if __name__ == '__main__':
    raise SystemExit(main())
