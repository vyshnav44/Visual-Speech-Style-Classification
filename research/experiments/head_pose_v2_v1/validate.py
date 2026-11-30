from research._paths import resolve as _ccv2_path
"""Read-only experimental validation; no optimizer calls or source writes."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import numpy as np
import comparison as cmp
import geometry as g
import pilot
import solver

def eq(a, b):
    if str(a) == str(b):
        return True
    try:
        (x, y) = (float(a), float(b))
        return math.isnan(x) and math.isnan(y) or math.isclose(x, y, abs_tol=1e-08, rel_tol=1e-08)
    except (TypeError, ValueError):
        return False

def parse_frame(row):
    text = {*cmp.IDENTITY, 'landmark_file', 'frame', 'arm', 'experiment_version', 'quality_flags', 'selected_seed'}
    booleans = {'detected', 'pose_valid', 'geometry_qc_valid', 'ambiguous'}
    integers = {'frame_index', 'width', 'height', 'candidate_attempts', 'successful_candidates', 'heldout_available', 'physical_candidate_count', 'cluster_count'}
    out = {}
    for (key, value) in row.items():
        if key in text:
            out[key] = str(value)
        elif key in booleans:
            if str(value) not in ('True', 'False'):
                raise ValueError(f'Invalid boolean {key}')
            out[key] = str(value) == 'True'
        elif key in integers:
            f = float(value)
            if not math.isfinite(f) or not f.is_integer():
                raise ValueError(f'Invalid integer {key}')
            out[key] = int(f)
        else:
            out[key] = float(value)
    return out

def validate_raw(raw, row, model, heldout):
    errors = []

    def require(ok, message):
        if not ok:
            errors.append(message)
    require(raw['arm'] == row['arm'], 'Raw arm mismatch')
    require(raw['frame_key'] == [row['video_name'], row['frame_index']], 'Raw frame key mismatch')
    require(row['pose_valid'] == (not row['quality_flags']), 'Validity/flags mismatch')
    require(all((math.isfinite(row[k]) for k in solver.POSE_FIELDS)) if row['pose_valid'] else all((math.isnan(row[k]) for k in solver.POSE_FIELDS)), 'Accepted/rejected pose availability')
    if row['arm'] == 'A':
        require(raw.get('historical') and (not raw['raw_before_qc_available']), 'Historical limitations not declared')
    else:
        require(row['candidate_attempts'] == len(raw['candidates']), 'Candidate attempts missing')
        require(tuple(raw['support_ids']) == (g.SIX if row['arm'] == 'B' else g.SUPPORT), 'Fitting support mismatch')
    for (key, value) in raw['selection'].items():
        require(key in row and eq(row[key], value), f'Selection/{key} mismatch')
    for candidate in raw['candidates']:
        if not candidate.get('finite'):
            continue
        residuals = candidate['residuals']
        fit = [r['residual_px'] for r in residuals if r['fit'] and r['available']]
        require(len(fit) == (6 if row['arm'] in ('A', 'B') else 33), 'Missing fitted point residuals')
        require(eq(solver.rmse(fit) ** 2 / row['eye_span_px'] ** 2, candidate['objective']), 'Objective/residual disagreement')
        require(all((not (r['fit'] or r['common6']) for r in residuals if r['heldout'])), 'Held-out leakage')
        if row['arm'] != 'A':
            xy = np.full((468, 2), np.nan)
            for residual in residuals:
                xy[residual['landmark_id']] = residual['observed_xy']
            support = g.SIX if row['arm'] == 'B' else g.SUPPORT
            expected = solver.evaluate(model, support, heldout, xy, g.camera(row['width'], row['height']), candidate['rvec'], candidate['tvec'], row['eye_span_px'])
            for key in ('objective', 'fit_rmse_px', 'common6_rmse_px', 'heldout_rmse_px', 'heldout_available', 'min_depth'):
                require(eq(expected[key], candidate[key]), f'Candidate {key} cannot be reproduced')
            require(expected['qc_flags'] == candidate['qc_flags'], 'Candidate QC flags cannot be reproduced')
            require(eq(np.linalg.norm(xy[33] - xy[263]), row['eye_span_px']), 'Eye-span diagnostic mismatch')
            require(eq(max(3.0, 0.08 * row['eye_span_px']), row['common6_threshold_px']), 'Shared QC threshold mismatch')
    old_clusters = {c['seed_id']: c.get('cluster_id') for c in raw['candidates']}
    expected_diagnostics = solver.candidate_diagnostics(raw['candidates'])
    require(all((old_clusters[c['seed_id']] == c.get('cluster_id') for c in raw['candidates'])), 'Stored cluster IDs mismatch')
    for (key, value) in expected_diagnostics.items():
        require(eq(row[key], value), f'Candidate diagnostics/{key} mismatch')
    selected = next((c for c in raw['candidates'] if c['seed_id'] == row['selected_seed']), None)
    if row['pose_valid']:
        require(selected is not None, 'Accepted pose has no raw selected candidate')
        if selected is not None:
            require(all((eq(row[f'rvec_{a}'], selected['rvec'][i]) and eq(row[f'tvec_{a}'], selected['tvec'][i]) for (i, a) in enumerate('xyz'))), 'Accepted pose changed selected raw optimizer output')
            require(all((eq(row[key], value) for (key, value) in zip(solver.POSE_FIELDS[:3], g.euler(cmp.rmatrix(row))))), 'Euler angles disagree with rotation')
    if row['arm'] != 'A' and selected is not None:
        expected_flags = list(selected['qc_flags'])
        if row['arm'] == 'D' and expected_diagnostics['ambiguous']:
            expected_flags.append('ambiguous_candidate_solutions')
        require(row['quality_flags'] == ';'.join(dict.fromkeys(expected_flags)), 'Selected-candidate/frame QC disagreement')
        require(row['geometry_qc_valid'] == (not selected['qc_flags']), 'Geometry QC mask mismatch')
        eligible = [c for c in raw['candidates'] if c.get('finite') and np.isfinite(c['objective'])]
        physical = [c for c in eligible if c['physical']]
        best = min(physical or eligible, key=lambda c: (c['objective'], c['seed_id']))
        require(selected['seed_id'] == best['seed_id'], 'Selected candidate was not the frozen objective minimum')
    if row['arm'] == 'D':
        require(('ambiguous_candidate_solutions' in row['quality_flags'].split(';')) == row['ambiguous'], 'Ambiguity flag mismatch')
    return errors

def compare_table(path, expected, errors):
    (fields, actual) = pilot.saved_temporal.read_csv(path)
    if len(actual) != len(expected):
        errors.append(f'{path.name}: count mismatch')
    if expected and fields != list(expected[0]):
        errors.append(f'{path.name}: schema mismatch')
    if not expected and path.name == 'common_pairs.csv' and (fields != list(pilot.PAIR_FIELDS)):
        errors.append('Empty common-pair schema mismatch')
    for (i, (a, b)) in enumerate(zip(actual, expected)):
        if any((not eq(a.get(key), value) for (key, value) in b.items())):
            errors.append(f'{path.name}:{i + 2}: cell mismatch')

def validate_directory(directory, reference, baseline, grid, model, heldout):
    (errors, arms) = ([], {})
    residual_groups = defaultdict(list)
    refs = {(r['video_name'], r['frame_index']): r for r in reference}
    old = {(r['video_name'], r['frame_index']): r for r in baseline}
    for arm in cmp.ARMS:
        (fields, raw_rows) = pilot.saved_temporal.read_csv(directory / arm / 'frames.csv')
        if fields != list(pilot.FRAME_FIELDS):
            errors.append(f'{arm}: frame schema mismatch')
        rows = [parse_frame(r) for r in raw_rows]
        arms[arm] = rows
        keyed = {(r['video_name'], r['frame_index']): r for r in rows}
        if set(keyed) != set(refs) or len(keyed) != len(rows):
            errors.append(f'{arm}: frame coverage/duplicates')
        for (key, row) in keyed.items():
            ref = refs.get(key, {})
            if row['arm'] != arm or any((not eq(row[k], ref.get(k)) for k in (*cmp.IDENTITY, 'landmark_file', 'frame', 'timestamp_ms', 'detected', 'width', 'height'))):
                errors.append(f'{arm}:{key}: metadata changed')
            if arm == 'A' and (row['pose_valid'] != old[key]['pose_valid'] or row['quality_flags'] != old[key]['quality_flags'] or any((not eq(row[k], old[key][k]) for k in solver.POSE_FIELDS))):
                errors.append(f'A:{key}: historical values changed')
        with gzip.open(directory / arm / 'raw_candidates.jsonl.gz', 'rt') as source:
            (count, seen) = (0, set())
            for (count, line) in enumerate(source, 1):
                raw = pilot.restore(json.loads(line))
                key = tuple(raw['frame_key'])
                if key in seen or key not in keyed:
                    errors.append(f'{arm}: duplicate/unknown raw frame')
                    continue
                seen.add(key)
                errors.extend((f'{arm}:{key}: {e}' for e in validate_raw(raw, keyed[key], model, heldout)))
                selected = next((c for c in raw['candidates'] if c['seed_id'] == keyed[key]['selected_seed']), None)
                if selected is not None:
                    for residual in selected['residuals']:
                        if residual['available']:
                            group = (arm, key[0], residual['landmark_id'], keyed[key]['pose_valid'], residual['fit'], residual['common6'], residual['heldout'])
                            residual_groups[group].append(residual['residual_px'])
            if count != len(rows) or seen != set(keyed):
                errors.append(f'{arm}: raw candidate frame coverage mismatch')
        (windows, videos) = cmp.temporal_tables(rows, arm)
        try:
            pilot.saved_pose.check_grid(windows, grid)
        except ValueError as exc:
            errors.append(str(exc))
        compare_table(directory / arm / 'windows.csv', windows, errors)
        compare_table(directory / arm / 'video_summaries.csv', videos, errors)
    for (name, expected) in cmp.compare(arms).items():
        compare_table(directory / 'comparison' / (name + '.csv'), expected, errors)
    residual_stats = [dict(arm=a, video_name=n, landmark_id=i, selected_pose_accepted=valid, fit_point=fit, common6=common, spatial_heldout=out, **cmp.stats(values)) for ((a, n, i, valid, fit, common, out), values) in sorted(residual_groups.items())]
    compare_table(directory / 'comparison/selected_landmark_residuals.csv', residual_stats, errors)
    metadata = json.loads((directory / 'provenance.json').read_text())
    if metadata['config']['solver'] != solver.CONFIG or metadata['config']['task_sha256'] != g.TASK_HASH:
        errors.append('Frozen model/solver configuration changed')
    for name in pilot.saved_pose.ARTIFACTS:
        key = 'pilot/head_pose_5fps/pilot_head_pose_v1/' + name
        if g.digest(directory / 'A' / ('saved_v1_' + name)) != metadata['inputs'][key]:
            errors.append(f'Byte-for-byte baseline snapshot differs: {name}')
    return errors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=g.ROOT)
    parser.add_argument('--run-name', default='pilot_001')
    args = parser.parse_args()
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in {'.', '..'}:
        parser.error('Run name must be a single directory name')
    try:
        directory = args.base / pilot.OUTPUT_ROOT / args.run_name
        solver.initialize()
        (_, model, _) = g.load_asset(args.base / 'models/face_landmarker.task')
        (heldout, _) = g.heldout_support(model)
        (reference, grid, baseline, _) = pilot.read_inputs(args.base)
        metadata = json.loads((directory / 'provenance.json').read_text())
        errors = validate_directory(directory, reference, baseline, grid, model, heldout)
        for (relative, checksum) in metadata['inputs'].items():
            path = (args.base / relative).resolve()
            if not path.is_relative_to(args.base.resolve()) or g.digest(path) != checksum:
                errors.append(f'Input fingerprint mismatch: {relative}')
        for (name, checksum) in metadata['code'].items():
            if g.digest(Path(__file__).parent / name) != checksum:
                errors.append(f'Experiment code fingerprint mismatch: {name}')
        print('Experimental validation: ' + ('FAIL' if errors else 'PASS'))
        for error in errors[:20]:
            print(error)
        return int(bool(errors))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Validation input error: {exc}')
        return 2
if __name__ == '__main__':
    raise SystemExit(main())
