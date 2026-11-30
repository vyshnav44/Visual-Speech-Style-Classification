from research._paths import resolve as _ccv2_path
"""Read-only head-pose artifact checks; never re-run pose fitting or write data."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import cv2
import numpy as np
import extract_head_pose as pose
from validate_temporal_features import equivalent

def boolean(value):
    if value is True or value == 'True':
        return True
    if value is False or value == 'False':
        return False
    raise ValueError(f'Invalid boolean: {value}')

def parse_frame(raw):
    row = dict(raw)
    row['frame_index'] = int(row['frame_index'])
    row['timestamp_ms'] = float(row['timestamp_ms'])
    for key in ('detected', 'pose_valid'):
        row[key] = boolean(row[key])
    for key in ('width', 'height', 'fx', 'fy', 'cx', 'cy', *pose.POSE_KEYS, *pose.QC_KEYS):
        row[key] = float(row[key])
    return row

def validate_tables(tables, reference, grid):
    (errors, parsed, seen) = ([], [], set())

    def require(ok, message):
        if not ok:
            errors.append(message)
    refs = {(r['video_name'], int(r['frame_index'])): r for r in reference}
    require(len(tables['frames.csv']) == len(reference), 'Frame record count mismatch')
    for (i, raw) in enumerate(tables['frames.csv']):
        location = f'frames.csv:{i + 2}'
        require(set(raw) == set(pose.FRAME_FIELDS), f'{location}: wrong fields')
        try:
            row = parse_frame(raw)
            parsed.append(row)
            key = (row['video_name'], row['frame_index'])
            require(key not in seen, f'{location}: duplicate frame')
            seen.add(key)
            ref = refs.get(key)
            require(ref is not None, f'{location}: unknown frame')
            if ref is not None:
                require(all((equivalent(row[k], ref[k]) for k in (*pose.temporal.IDENTITY, 'landmark_file', 'frame', 'timestamp_ms', 'detected'))), f'{location}: source metadata/detection mismatch')
            require(str(row['head_pose_version']) == pose.VERSION, f'{location}: wrong version')
            flags = row['quality_flags'].split(';') if row['quality_flags'] else []
            require(len(flags) == len(set(flags)) and set(flags) <= pose.FLAGS, f'{location}: invalid flags')
            require(row['pose_valid'] == (not flags), f'{location}: validity/flags mismatch')
            require(('missing_detection' in flags) == (not row['detected']), f'{location}: missing-detection flag')
            require(not any((math.isinf(row[k]) for k in (*pose.POSE_KEYS, *pose.QC_KEYS))), f'{location}: infinite measurement')
            dimensions_valid = all((math.isfinite(row[k]) and row[k] > 0 and row[k].is_integer() for k in ('width', 'height')))
            require(('invalid_dimensions' in flags) == (not dimensions_valid), f'{location}: dimension flag')
            if dimensions_valid:
                k = pose.camera(row['width'], row['height'])
                require(all((equivalent(row[field], value) for (field, value) in (('fx', k[0, 0]), ('fy', k[1, 1]), ('cx', k[0, 2]), ('cy', k[1, 2])))), f'{location}: intrinsic assumptions mismatch')
                if ref is not None:
                    require(equivalent(row['width'], ref['width']) and equivalent(row['height'], ref['height']), f'{location}: source dimensions mismatch')
            if not row['pose_valid']:
                require(all((math.isnan(row[k]) for k in pose.POSE_KEYS)), f'{location}: rejected pose was retained')
                continue
            require(all((math.isfinite(row[k]) for k in (*pose.POSE_KEYS, *pose.QC_KEYS))), f'{location}: accepted pose has unavailable values')
            if not all((math.isfinite(row[k]) for k in (*pose.POSE_KEYS, *pose.QC_KEYS))):
                continue
            rotation = pose.rotation_of(row)
            angles = pose.euler(rotation)
            require(all((equivalent(row[key], val) for (key, val) in zip(pose.POSE_KEYS[:3], angles))), f'{location}: Euler/rotation disagreement')
            threshold = max(pose.CONFIG['reprojection_floor_px'], pose.CONFIG['reprojection_eye_fraction'] * row['eye_span_px'])
            require(row['eye_span_px'] >= pose.CONFIG['min_eye_span_px'] and row['image_svd_ratio'] >= pose.CONFIG['min_image_svd_ratio'], f'{location}: degenerate accepted geometry')
            require(equivalent(threshold, row['reprojection_threshold_px']) and 0 <= row['reprojection_rmse_px'] <= threshold and equivalent(row['reprojection_rmse_over_eye'], row['reprojection_rmse_px'] / row['eye_span_px']), f'{location}: reprojection metrics')
            tvec = np.array([row[f'tvec_{axis}'] for axis in 'xyz'])
            (checks, depth) = pose.solution_checks(rotation, tvec, angles, row['reprojection_rmse_px'], threshold)
            require(not checks and equivalent(depth, row['min_depth_model_units']), f'{location}: accepted pose failed physical/orientation checks')
        except (ValueError, KeyError, TypeError, ZeroDivisionError, cv2.error) as exc:
            errors.append(f'{location}: invalid data ({exc})')
    require(seen == set(refs), 'Frame coverage differs from source')
    try:
        expected = pose.build_tables(parsed)
        pose.check_grid(expected['windows.csv'], grid)
        pose.check_grid(tables['windows.csv'], grid)
        for name in ('windows.csv', 'video_summaries.csv'):
            require(len(tables[name]) == len(expected[name]), f'{name}: record count mismatch')
            for (index, (actual, exp)) in enumerate(zip(tables[name], expected[name])):
                require(set(actual) == set(pose.ARTIFACTS[name]), f'{name}:{index + 2}: wrong fields')
                for key in pose.ARTIFACTS[name]:
                    require(equivalent(actual.get(key), exp[key]), f'{name}:{index + 2}: {key} mismatch')
    except (ValueError, KeyError, TypeError, cv2.error) as exc:
        errors.append(f'Temporal consistency failure: {exc}')
    return errors

def validate_landmark_reprojection(base, frames):
    """Reproject retained poses against the original 2D landmarks; no solvePnP."""
    errors = []
    groups = {}
    for raw in frames:
        row = parse_frame(raw)
        groups.setdefault(row['landmark_file'], {})[row['frame']] = row
    for (filename, lookup) in sorted(groups.items()):
        seen = set()
        with gzip.open(base / 'pilot/landmarks_5fps' / filename, 'rt') as handle:
            for line in handle:
                saved = json.loads(line)
                row = lookup.get(saved['frame'])
                if row is None or saved['frame'] in seen:
                    errors.append(f'{filename}: duplicate/unknown landmark frame')
                    continue
                seen.add(saved['frame'])
                if saved['detected'] != row['detected'] or not equivalent(saved['timestamp_ms'], row['timestamp_ms']):
                    errors.append(f"{filename}:{row['frame']}: source landmark alignment mismatch")
                if not row['pose_valid']:
                    continue
                points = np.asarray(saved.get('landmarks'), dtype=float)
                if points.shape != (478, 3) or not np.isfinite(points).all():
                    errors.append(f"{filename}:{row['frame']}: invalid source for accepted pose")
                    continue
                observed = points[list(pose.IDS), :2] * (row['width'], row['height'])
                rvec = np.array([row[f'rvec_{axis}'] for axis in 'xyz'])
                tvec = np.array([row[f'tvec_{axis}'] for axis in 'xyz'])
                projected = cv2.projectPoints(pose.MODEL, rvec, tvec, pose.camera(row['width'], row['height']), np.zeros(5))[0]
                error = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - observed) ** 2, axis=1))))
                span = float(np.linalg.norm(observed[2] - observed[3]))
                singular = np.linalg.svd(observed - observed.mean(axis=0), compute_uv=False)
                ratio = float(singular[1] / singular[0]) if singular[0] > 1e-09 else 0.0
                if np.any((points[list(pose.IDS), :2] < 0) | (points[list(pose.IDS), :2] > 1)) or not equivalent(error, row['reprojection_rmse_px']) or (not equivalent(span, row['eye_span_px'])) or (not equivalent(ratio, row['image_svd_ratio'])):
                    errors.append(f"{filename}:{row['frame']}: landmark reprojection/geometry mismatch")
        if seen != set(lookup):
            errors.append(f'{filename}: landmark frame coverage mismatch')
    return errors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=pose.BASE)
    parser.add_argument('--run-name', default='pilot_head_pose_v1')
    parser.add_argument('--eye-run', default='pilot_v2_temporal_v1')
    args = parser.parse_args()
    for name in (args.run_name, args.eye_run):
        if not name or Path(name).name != name or name in {'.', '..'}:
            parser.error('Run names must be single directory names')
    directory = args.base / 'pilot/head_pose_5fps' / args.run_name
    try:
        pose.initialize()
        errors = []
        if json.loads((directory / 'provenance.json').read_text()) != pose.provenance(args.base, args.eye_run):
            errors.append('Input hashes, numerical-library versions, or configuration differ from provenance')
        tables = {}
        for (name, expected_fields) in pose.ARTIFACTS.items():
            (fields, rows) = pose.temporal.read_csv(directory / name)
            if fields != list(expected_fields):
                errors.append(f'{name}: CSV schema mismatch')
            tables[name] = rows
        (reference, grid) = pose.load_references(args.base, args.eye_run)
        errors.extend(validate_tables(tables, reference, grid))
        errors.extend(validate_landmark_reprojection(args.base, tables['frames.csv']))
        counts = Counter((flag for row in tables['frames.csv'] for flag in row['quality_flags'].split(';') if flag))
        print('Head-pose validation: ' + ('FAIL' if errors else 'PASS'))
        print(f"Frames={len(tables['frames.csv'])}; windows={len(tables['windows.csv'])}; videos={len(tables['video_summaries.csv'])}; valid poses={sum((boolean(r['pose_valid']) for r in tables['frames.csv']))}")
        print('Quality flags: ' + json.dumps(dict(sorted(counts.items())), sort_keys=True))
        for message in errors[:20]:
            print('  ' + message)
        return int(bool(errors))
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        print(f'Validation input error: {exc}')
        return 2
if __name__ == '__main__':
    raise SystemExit(main())
