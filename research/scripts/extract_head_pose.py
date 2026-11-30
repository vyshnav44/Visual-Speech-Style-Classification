from research._paths import resolve as _ccv2_path
"""Uncalibrated four-video head-pose pilot; see HEAD_POSE.md.

Six 2D correspondences, fixed generic 3D model, deterministic solvePnP.
No training, MediaPipe rerun, smoothing, or subject calibration.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import cv2
import numpy as np
import extract_eye_features as landmarks_v1
import extract_temporal_features as temporal
from validate_temporal_features import equivalent
BASE = Path(__file__).resolve().parents[1]
IDS = (1, 152, 33, 263, 61, 291)
MODEL = np.array(((0, 0, 0), (0, 66, 13), (-45, -34, 27), (45, -34, 27), (-30, 30, 25), (30, 30, 25)), dtype=np.float64)
VERSION = '1'
CONFIG = dict(model='hand_specified_six_point_v1', landmark_ids=list(IDS), model_points=MODEL.tolist(), focal_length='max(width,height)', principal_point='((width-1)/2,(height-1)/2)', distortion='five zeros', min_eye_span_px=10.0, min_image_svd_ratio=0.05, reprojection_floor_px=3.0, reprojection_eye_fraction=0.08, max_abs_pitch_deg=75.0, max_abs_yaw_deg=75.0, max_abs_roll_deg=90.0, min_abs_cos_yaw=0.01, euler_order='Rz(roll) @ Ry(yaw) @ Rx(pitch)', solver='EPNP initialization then ITERATIVE refinement; no warm start/RANSAC')
POSE_KEYS = ('pitch_deg', 'yaw_deg', 'roll_deg', 'rvec_x', 'rvec_y', 'rvec_z', 'tvec_x', 'tvec_y', 'tvec_z')
QC_KEYS = ('eye_span_px', 'image_svd_ratio', 'reprojection_rmse_px', 'reprojection_threshold_px', 'reprojection_rmse_over_eye', 'min_depth_model_units')
FRAME_FIELDS = (*temporal.IDENTITY, 'landmark_file', 'frame', 'frame_index', 'timestamp_ms', 'detected', 'width', 'height', 'head_pose_version', 'fx', 'fy', 'cx', 'cy', *POSE_KEYS, *QC_KEYS, 'pose_valid', 'quality_flags')
METRICS = ('pose_valid_samples', 'pose_coverage', 'motion_valid_pairs', 'motion_pair_coverage', *(f'{angle}_{stat}' for angle in ('pitch_deg', 'yaw_deg', 'roll_deg') for stat in ('mean', 'std', 'min', 'max')), 'rotation_change_deg_mean', 'rotation_change_deg_std', 'rotation_change_deg_max', 'rotation_change_deg_total', 'angular_speed_deg_s_mean', 'angular_speed_deg_s_max', 'quality_flag_counts')
COMMON = (*temporal.IDENTITY, 'head_pose_version', 'start_ms', 'end_ms', 'supported_span_ms', 'expected_samples', 'observed_samples', 'sample_coverage', 'detected_samples', 'expected_internal_pairs', *METRICS)
WINDOW_FIELDS = ('window_index', 'partial_tail', *COMMON)
VIDEO_FIELDS = ('window_count', *COMMON)
ARTIFACTS = {'frames.csv': FRAME_FIELDS, 'windows.csv': WINDOW_FIELDS, 'video_summaries.csv': VIDEO_FIELDS}
FLAGS = {'missing_detection', 'invalid_landmarks', 'invalid_dimensions', 'landmark_out_of_image', 'degenerate_image_geometry', 'solvepnp_failed', 'nonfinite_solution', 'behind_camera', 'excessive_reprojection_error', 'implausible_orientation', 'euler_singularity'}

def initialize():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)

def camera(width, height):
    if not all((math.isfinite(v) and v > 0 and float(v).is_integer() for v in (width, height))):
        raise ValueError('Invalid image dimensions')
    f = float(max(width, height))
    return np.array(((f, 0, (width - 1) / 2), (0, f, (height - 1) / 2), (0, 0, 1)), dtype=np.float64)

def euler(rotation):
    yaw = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    pitch = math.atan2(rotation[2, 1], rotation[2, 2])
    roll = math.atan2(rotation[1, 0], rotation[0, 0])
    return np.degrees((pitch, yaw, roll))

def solution_checks(rotation, translation, angles, rmse, threshold):
    flags = []
    depths = (rotation @ MODEL.T + translation.reshape(3, 1))[2]
    if np.min(depths) <= 1e-06:
        flags.append('behind_camera')
    (pitch, yaw, roll) = angles
    if abs(math.cos(math.radians(yaw))) < CONFIG['min_abs_cos_yaw']:
        flags.append('euler_singularity')
    if abs(pitch) > CONFIG['max_abs_pitch_deg'] or abs(yaw) > CONFIG['max_abs_yaw_deg'] or abs(roll) > CONFIG['max_abs_roll_deg']:
        flags.append('implausible_orientation')
    if rmse > threshold:
        flags.append('excessive_reprojection_error')
    return (flags, float(np.min(depths)))

def estimate_pose(points, width, height, detected=True):
    result = dict.fromkeys((*POSE_KEYS, *QC_KEYS, 'fx', 'fy', 'cx', 'cy'), temporal.NAN)
    flags = []
    try:
        k = camera(width, height)
        result.update(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2])
    except (ValueError, TypeError):
        flags.append('invalid_dimensions')
    if not detected:
        flags.append('missing_detection')
    else:
        try:
            all_points = np.asarray(points, dtype=np.float64)
            if all_points.shape != (478, 3) or not np.isfinite(all_points).all():
                raise ValueError('Expected 478 finite normalized xyz triples')
        except (ValueError, TypeError):
            flags.append('invalid_landmarks')
    if flags:
        return dict(result, pose_valid=False, quality_flags=';'.join(flags))
    selected = all_points[list(IDS), :2]
    if np.any((selected < 0) | (selected > 1)):
        return dict(result, pose_valid=False, quality_flags='landmark_out_of_image')
    image = np.ascontiguousarray(selected * (width, height), dtype=np.float64)
    span = float(np.linalg.norm(image[2] - image[3]))
    singular = np.linalg.svd(image - image.mean(axis=0), compute_uv=False)
    ratio = float(singular[1] / singular[0]) if singular[0] > 1e-09 else 0.0
    threshold = max(CONFIG['reprojection_floor_px'], CONFIG['reprojection_eye_fraction'] * span)
    result.update(eye_span_px=span, image_svd_ratio=ratio, reprojection_threshold_px=threshold)
    if span < CONFIG['min_eye_span_px'] or ratio < CONFIG['min_image_svd_ratio']:
        return dict(result, pose_valid=False, quality_flags='degenerate_image_geometry')
    try:
        (ok, rvec, tvec) = cv2.solvePnP(MODEL, image, k, np.zeros(5), flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            return dict(result, pose_valid=False, quality_flags='solvepnp_failed')
        (ok, rvec, tvec) = cv2.solvePnP(MODEL, image, k, np.zeros(5), rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return dict(result, pose_valid=False, quality_flags='solvepnp_failed')
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            return dict(result, pose_valid=False, quality_flags='nonfinite_solution')
        (rotation, _) = cv2.Rodrigues(rvec)
        (projected, _) = cv2.projectPoints(MODEL, rvec, tvec, k, np.zeros(5))
        rmse = float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - image) ** 2, axis=1))))
        angles = euler(rotation)
        if not math.isfinite(rmse) or not np.isfinite(angles).all():
            return dict(result, pose_valid=False, quality_flags='nonfinite_solution')
        (flags, min_depth) = solution_checks(rotation, tvec, angles, rmse, threshold)
        result.update(reprojection_rmse_px=rmse, reprojection_rmse_over_eye=rmse / span, min_depth_model_units=min_depth)
        if not flags:
            result.update(zip(POSE_KEYS, (*angles, *rvec.reshape(3), *tvec.reshape(3))))
    except cv2.error:
        flags = ['solvepnp_failed']
    return dict(result, pose_valid=not flags, quality_flags=';'.join(flags))

def rotation_of(row):
    return cv2.Rodrigues(np.array([float(row[f'rvec_{axis}']) for axis in 'xyz']))[0]

def rotation_distance(a, b):
    relative = rotation_of(a).T @ rotation_of(b)
    sine = np.linalg.norm((relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1])) / 2
    cosine = float(np.clip((np.trace(relative) - 1) / 2, -1, 1))
    return math.degrees(math.atan2(float(sine), cosine))

def summarize(rows, identity, start, end, support_end):
    expected = round((end - start) / temporal.STEP_MS)
    good = [row for row in rows if row['pose_valid']]
    (deltas, speeds) = ([], [])
    for (a, b) in zip(rows, rows[1:]):
        if temporal.consecutive(a, b) and a['pose_valid'] and b['pose_valid']:
            delta = rotation_distance(a, b)
            deltas.append(delta)
            speeds.append(delta / ((b['timestamp_ms'] - a['timestamp_ms']) / 1000))
    flags = Counter((flag for row in rows for flag in row['quality_flags'].split(';') if flag))
    result = {**identity, 'head_pose_version': VERSION, 'start_ms': start, 'end_ms': end, 'supported_span_ms': max(0, min(end, support_end) - start), 'expected_samples': expected, 'observed_samples': len(rows), 'sample_coverage': len(rows) / expected, 'detected_samples': sum((row['detected'] for row in rows)), 'expected_internal_pairs': max(0, expected - 1), 'pose_valid_samples': len(good), 'pose_coverage': len(good) / expected, 'motion_valid_pairs': len(deltas), 'motion_pair_coverage': len(deltas) / (expected - 1) if expected > 1 else temporal.NAN, 'rotation_change_deg_mean': np.mean(deltas) if deltas else temporal.NAN, 'rotation_change_deg_std': np.std(deltas) if len(deltas) >= 2 else temporal.NAN, 'rotation_change_deg_max': max(deltas) if deltas else temporal.NAN, 'rotation_change_deg_total': math.fsum(deltas) if deltas else temporal.NAN, 'angular_speed_deg_s_mean': np.mean(speeds) if speeds else temporal.NAN, 'angular_speed_deg_s_max': max(speeds) if speeds else temporal.NAN, 'quality_flag_counts': json.dumps(dict(sorted(flags.items())), sort_keys=True)}
    for angle in ('pitch_deg', 'yaw_deg', 'roll_deg'):
        result.update({f'{angle}_{stat}': value for (stat, value) in temporal.describe([row[angle] for row in good]).items()})
    return result

def build_tables(frames):
    grouped = defaultdict(list)
    for row in frames:
        if row['frame_index'] < 0 or not math.isclose(row['timestamp_ms'], row['frame_index'] * 200, rel_tol=0, abs_tol=1e-06):
            raise ValueError('Invalid 5 FPS frame/timestamp grid')
        grouped[row['video_name']].append(row)
    (windows, videos) = ([], [])
    for (name, group) in sorted(grouped.items()):
        identity = {key: group[0][key] for key in temporal.IDENTITY}
        if any((any((row[key] != identity[key] for key in temporal.IDENTITY)) for row in group)):
            raise ValueError(f'Identity/split mismatch within {name}')
        if any((b['frame_index'] <= a['frame_index'] for (a, b) in zip(group, group[1:]))):
            raise ValueError(f'Unordered/duplicate frames in {name}')
        support_end = round(group[-1]['timestamp_ms']) + 200
        n = (support_end + 4999) // 5000
        for i in range(n):
            (start, end) = (i * 5000, (i + 1) * 5000)
            subset = [row for row in group if start <= row['timestamp_ms'] < end]
            windows.append(dict(window_index=i, partial_tail=end > support_end, **summarize(subset, identity, start, end, support_end)))
        videos.append(dict(window_count=n, **summarize(group, identity, 0, support_end, support_end)))
    return {'frames.csv': frames, 'windows.csv': windows, 'video_summaries.csv': videos}

def load_references(base, eye_run):
    reference = temporal.load_source(base, base / 'pilot/features_5fps/eye_features_v2.csv')
    (fields, grid) = temporal.read_csv(base / 'pilot/temporal_features_5fps' / eye_run / 'windows.csv')
    if fields != list(temporal.WINDOW_FIELDS):
        raise ValueError('Unexpected validated eye-window schema')
    return (reference, grid)

def check_grid(windows, eye_grid):
    fields = (*temporal.IDENTITY, 'window_index', 'partial_tail', 'start_ms', 'end_ms', 'supported_span_ms', 'expected_samples', 'observed_samples', 'expected_internal_pairs')
    if len(windows) != len(eye_grid) or any((not equivalent(a[key], b[key]) for (a, b) in zip(windows, eye_grid) for key in fields)):
        raise ValueError('Head-pose windows disagree with validated eye windows')

def extract_frames(base, reference):
    groups = defaultdict(list)
    for row in reference:
        groups[row['video_name']].append(row)
    frames = []
    for (name, refs) in sorted(groups.items()):
        path = base / 'pilot/landmarks_5fps' / (name.removesuffix('.mp4') + '.jsonl.gz')
        count = 0
        with gzip.open(path, 'rt') as handle:
            for (count, line) in enumerate(handle, 1):
                if count > len(refs):
                    raise ValueError(f'Too many records in {path.name}')
                (saved, ref) = (json.loads(line), refs[count - 1])
                if saved['frame'] != ref['frame'] or saved['timestamp_ms'] != ref['timestamp_ms'] or type(saved['detected']) is not bool or (saved['detected'] != ref['detected']):
                    raise ValueError(f'Landmark/metadata alignment mismatch at {path.name}:{count}')
                width = height = temporal.NAN
                try:
                    (width, height) = landmarks_v1.jpeg_size(base / 'pilot/frames_5fps' / name.removesuffix('.mp4') / saved['frame'])
                except (OSError, ValueError):
                    pass
                for (key, size) in (('width', width), ('height', height)):
                    if math.isfinite(size) and math.isfinite(float(ref[key])) and (size != float(ref[key])):
                        raise ValueError(f'Image size disagrees with v2 reference: {name}')
                row = {key: ref[key] for key in (*temporal.IDENTITY, 'frame', 'frame_index', 'timestamp_ms', 'detected')}
                row.update(landmark_file=path.name, width=width, height=height, head_pose_version=VERSION)
                row.update(estimate_pose(saved.get('landmarks'), width, height, saved['detected']))
                frames.append(row)
        if count != len(refs):
            raise ValueError(f'Missing landmark records in {path.name}')
    return frames

def provenance(base, eye_run):
    paths = [base / 'indonesian_paired_manifest.csv', base / 'indonesian_subject_splits.csv', base / 'pilot/features_5fps/eye_features_v2.csv', base / 'pilot/temporal_features_5fps' / eye_run / 'windows.csv', *[base / 'pilot/landmarks_5fps' / f'{stem}.jsonl.gz' for stem in landmarks_v1.PILOT]]
    return dict(head_pose_version=VERSION, config=CONFIG, opencv_version=cv2.__version__, numpy_version=np.__version__, sample_interval_ms=200, window_ms=5000, files={str(path.relative_to(base)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}, camera='uncalibrated approximation; translation is not metric ground truth', independence='subject; windows/frames are repeated measurements')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--run-name', default='pilot_head_pose_v1')
    parser.add_argument('--eye-run', default='pilot_v2_temporal_v1')
    args = parser.parse_args()
    for name in (args.run_name, args.eye_run):
        if not name or Path(name).name != name or name in {'.', '..'}:
            parser.error('Run names must be single directory names')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run estimation in a Slurm compute allocation')
    destination = args.base / 'pilot/head_pose_5fps' / args.run_name
    if destination.exists():
        parser.error(f'Refusing to overwrite {destination}')
    initialize()
    local = Path(tempfile.mkdtemp(prefix='ccv2_head_pose_', dir='/tmp'))
    try:
        metadata = provenance(args.base, args.eye_run)
        (reference, grid) = load_references(args.base, args.eye_run)
        tables = build_tables(extract_frames(args.base, reference))
        check_grid(tables['windows.csv'], grid)
        from validate_head_pose import validate_tables
        errors = validate_tables(tables, reference, grid)
        if errors:
            raise ValueError(f'Head-pose validation failed: {errors[:10]}')
        if metadata != provenance(args.base, args.eye_run):
            raise ValueError('Inputs changed during estimation')
        import csv
        for (name, fields) in ARTIFACTS.items():
            with (local / name).open('x', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(tables[name])
        (local / 'provenance.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
        temporal.publish(local, destination)
        print(json.dumps({name: len(rows) for (name, rows) in tables.items()}, sort_keys=True))
        print(f"Valid poses: {sum((row['pose_valid'] for row in tables['frames.csv']))}; saved: {destination}")
    except BaseException:
        print(f'Local staging retained at {local}', flush=True)
        raise
    else:
        shutil.rmtree(local)
if __name__ == '__main__':
    main()
