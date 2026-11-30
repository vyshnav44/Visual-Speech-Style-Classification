from research._paths import resolve as _ccv2_path
"""Prepared four-video evaluation entry point. No automatic Slurm submission."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import cv2
import numpy as np
from PIL import Image
import comparison as cmp
import geometry as g
import solver
sys.path.insert(0, str(g.ROOT / 'scripts'))
import extract_eye_features as source_eye
import extract_head_pose as saved_pose
import extract_temporal_features as saved_temporal
from validate_head_pose import parse_frame, validate_tables as check_saved
from validate_temporal_features import equivalent
OUTPUT_ROOT = 'pilot/head_pose_v2_experiment_v1'
META = (*cmp.IDENTITY, 'landmark_file', 'frame', 'frame_index', 'timestamp_ms', 'detected', 'width', 'height', 'experiment_version')
FRAME_FIELDS = (*META, *solver.new_result('B'))
PAIR_FIELDS = (*cmp.IDENTITY, 'arm', 'from_frame_index', 'to_frame_index', 'A_change_deg', 'candidate_change_deg', 'A_speed_deg_s', 'candidate_speed_deg_s')

def sanitize(value):
    """Strict JSON, preserving nonfinite kind as explicit strings (not zeros)."""
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else str(float(value))
    if isinstance(value, dict):
        return {str(k): sanitize(v) for (k, v) in value.items()}
    if isinstance(value, (tuple, list)):
        return [sanitize(v) for v in value]
    return value

def restore(value):
    if isinstance(value, str) and value in {'nan', 'inf', '-inf'}:
        return float(value)
    if isinstance(value, dict):
        return {k: restore(v) for (k, v) in value.items()}
    if isinstance(value, list):
        return [restore(v) for v in value]
    return value

@contextmanager
def raw_writer(path):
    with path.open('xb') as file:
        with gzip.GzipFile(filename='', fileobj=file, mode='wb', mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf-8', newline='\n') as text:
                yield (lambda value: text.write(json.dumps(sanitize(value), sort_keys=True, allow_nan=False) + '\n'))

def write_csv(path, rows, fields=None):
    if fields is None:
        if not rows:
            raise ValueError(f'An explicit schema is required for empty {path}')
        fields = list(rows[0])
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def read_inputs(base):
    (reference, grid) = saved_pose.load_references(base, 'pilot_v2_temporal_v1')
    directory = base / 'pilot/head_pose_5fps/pilot_head_pose_v1'
    tables = {}
    for (name, schema) in saved_pose.ARTIFACTS.items():
        (fields, rows) = saved_temporal.read_csv(directory / name)
        if fields != list(schema):
            raise ValueError(f'Saved v1 schema mismatch: {name}')
        tables[name] = rows
    errors = check_saved(tables, reference, grid)
    if errors:
        raise ValueError(f'Saved v1 consistency failed: {errors[:5]}')
    for row in tables['frames.csv']:
        k = g.camera(float(row['width']), float(row['height']))
        if any((not equivalent(row[key], value) for (key, value) in (('fx', k[0, 0]), ('fy', k[1, 1]), ('cx', k[0, 2]), ('cy', k[1, 2])))):
            raise ValueError('Historical camera differs from the frozen experimental camera')
    if len(reference) != 2146 or len(grid) != 89 or {r['subject_id'] for r in reference} != {'3566', '3569'} or ({r['split'] for r in reference} != {'train'}) or ({r['video_name'] for r in reference} != {stem + '.mp4' for stem in source_eye.PILOT}):
        raise ValueError('Experiment restricted to the four approved training recordings')
    paths = [base / 'models/face_landmarker.task', base / 'indonesian_paired_manifest.csv', base / 'indonesian_subject_splits.csv', base / 'pilot/features_5fps/eye_features_v2.csv', base / 'pilot/temporal_features_5fps/pilot_v2_temporal_v1/windows.csv', directory / 'provenance.json', *[directory / n for n in saved_pose.ARTIFACTS], *[base / 'pilot/landmarks_5fps' / (stem + '.jsonl.gz') for stem in source_eye.PILOT]]
    paths.extend((base / 'scripts' / name for name in ('extract_eye_features.py', 'extract_eye_features_v2.py', 'extract_temporal_features.py', 'extract_head_pose.py', 'validate_eye_features.py', 'validate_head_pose.py', 'validate_temporal_features.py')))
    provenance = json.loads((directory / 'provenance.json').read_text())
    if provenance['config'] != saved_pose.CONFIG:
        raise ValueError('Saved v1 model/camera configuration changed')
    for (name, checksum) in provenance['files'].items():
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()) or g.digest(path) != checksum:
            raise ValueError(f'Saved baseline provenance mismatch: {name}')
    return (reference, grid, [parse_frame(r) for r in tables['frames.csv']], paths)

def verify_dimensions(base, reference):
    """Finish ALL JPEG dimension checks before ANY real frame is fitted."""
    checked = []
    for ref in reference:
        path = base / 'pilot/frames_5fps' / Path(ref['video_name']).stem / ref['frame']
        header = source_eye.jpeg_size(path)
        with Image.open(path) as image:
            (pillow, orientation) = (image.size, image.getexif().get(274))
        if header != pillow or orientation not in (None, 1) or header != (int(float(ref['width'])), int(float(ref['height']))):
            raise ValueError(f'Dimension/EXIF inconsistency before estimation: {path}')
        checked.append(dict(video_name=ref['video_name'], frame_index=ref['frame_index'], width=header[0], height=header[1], exif_orientation=orientation, matches_saved_v2=True))
    return checked

def historical(row, landmarks):
    """Use saved A acceptance and pose verbatim. Never re-fit historical A."""
    result = solver.new_result('A')
    result.update(arm='A', pose_valid=row['pose_valid'], geometry_qc_valid=row['pose_valid'], quality_flags=row['quality_flags'], selected_seed='saved_v1' if row['pose_valid'] else '', eye_span_px=row['eye_span_px'], common6_threshold_px=row['reprojection_threshold_px'], fit_rmse_px=row['reprojection_rmse_px'], common6_rmse_px=row['reprojection_rmse_px'], **{key: row[key] for key in solver.POSE_FIELDS})
    raw = dict(arm='A', historical=True, raw_before_qc_available=False, limitation='v1 discarded rejected rvec/tvec; no raw rejected solution reconstructed', candidates=[], prechecks=[], selection=dict(result))
    if row['pose_valid']:
        xy = np.asarray(landmarks, dtype=float)[list(g.SIX), :2] * (row['width'], row['height'])
        rv = np.array([row[f'rvec_{a}'] for a in 'xyz'])
        tv = np.array([row[f'tvec_{a}'] for a in 'xyz'])
        projected = cv2.projectPoints(saved_pose.MODEL, rv, tv, g.camera(row['width'], row['height']), np.zeros(5))[0].reshape(-1, 2)
        residuals = [dict(landmark_id=i, fit=True, common6=True, heldout=False, available=True, observed_xy=a, projected_xy=b, residual_px=float(np.linalg.norm(a - b))) for (i, a, b) in zip(g.SIX, xy, projected)]
        raw['candidates'] = [dict(seed_id='saved_v1', success=True, finite=True, physical=True, rvec=rv, tvec=tv, residuals=residuals, qc_flags=[], objective=row['reprojection_rmse_px'] ** 2 / row['eye_span_px'] ** 2, fit_rmse_px=row['reprojection_rmse_px'], common6_rmse_px=row['reprojection_rmse_px'], heldout_available=0, heldout_rmse_px=float('nan'), cluster_id=0)]
        result.update(successful_candidates=1, **solver.candidate_diagnostics(raw['candidates']))
    raw['selection'] = dict(result)
    return (result, raw)

def missing(arm, width, height, model, heldout):
    result = solver.new_result(arm)
    raw = dict(arm=arm, support_ids=list(g.SIX if arm == 'B' else g.SUPPORT), initializers=[], candidates=[], prechecks=['missing_detection'])
    result['quality_flags'] = 'missing_detection'
    raw['selection'] = dict(result)
    return (result, raw)

def evaluate_pilot(base, local, reference, baseline, model, heldout):
    old = {(r['video_name'], r['frame_index']): r for r in baseline}
    groups = defaultdict(list)
    for ref in reference:
        groups[ref['video_name']].append(ref)
    arms = {arm: [] for arm in cmp.ARMS}
    residual_groups = defaultdict(list)
    with ExitStack() as stack:
        writers = {}
        for arm in cmp.ARMS:
            (local / arm).mkdir()
            writers[arm] = stack.enter_context(raw_writer(local / arm / 'raw_candidates.jsonl.gz'))
        for (name, refs) in sorted(groups.items()):
            source = base / 'pilot/landmarks_5fps' / (Path(name).stem + '.jsonl.gz')
            count = 0
            with gzip.open(source, 'rt') as handle:
                for (count, line) in enumerate(handle, 1):
                    if count > len(refs):
                        raise ValueError('Too many landmark records')
                    (saved, ref) = (json.loads(line), refs[count - 1])
                    if saved['frame'] != ref['frame'] or saved['timestamp_ms'] != ref['timestamp_ms'] or type(saved['detected']) is not bool or (saved['detected'] != ref['detected']):
                        raise ValueError(f'Landmark/reference mismatch: {name}:{count}')
                    (width, height) = (int(float(ref['width'])), int(float(ref['height'])))
                    metadata = {key: ref[key] for key in (*cmp.IDENTITY, 'landmark_file', 'frame', 'frame_index', 'timestamp_ms', 'detected')}
                    metadata.update(width=width, height=height, experiment_version=solver.CONFIG['experiment_version'])
                    for arm in cmp.ARMS:
                        if arm == 'A':
                            (result, raw) = historical(old[name, ref['frame_index']], saved.get('landmarks'))
                        elif not saved['detected']:
                            (result, raw) = missing(arm, width, height, model, heldout)
                        else:
                            (result, raw) = solver.fit_frame(saved.get('landmarks'), width, height, arm, model, heldout)
                        row = {**metadata, **result}
                        arms[arm].append(row)
                        raw['frame_key'] = [name, ref['frame_index']]
                        writers[arm](raw)
                        selected = next((c for c in raw['candidates'] if c['seed_id'] == result['selected_seed']), None)
                        if selected is not None:
                            for residual in selected['residuals']:
                                if residual['available']:
                                    key = (arm, name, residual['landmark_id'], row['pose_valid'], residual['fit'], residual['common6'], residual['heldout'])
                                    residual_groups[key].append(residual['residual_px'])
            if count != len(refs):
                raise ValueError(f'Missing landmark records: {name}')
    residual_stats = [dict(arm=a, video_name=n, landmark_id=i, selected_pose_accepted=valid, fit_point=fit, common6=common, spatial_heldout=out, **cmp.stats(values)) for ((a, n, i, valid, fit, common, out), values) in sorted(residual_groups.items())]
    return (arms, residual_stats)

def run(base, local):
    solver.initialize()
    (_, model, basis) = g.load_asset(base / 'models/face_landmarker.task')
    convention_checks = g.preflight(model)
    (heldout, regions) = g.heldout_support(model)
    (reference, grid, baseline, sources) = read_inputs(base)
    hashes = {str(path.relative_to(base)): g.digest(path) for path in sources}
    dimensions = verify_dimensions(base, reference)
    (arms, residual_stats) = evaluate_pilot(base, local, reference, baseline, model, heldout)
    for (arm, rows) in arms.items():
        write_csv(local / arm / 'frames.csv', rows, FRAME_FIELDS)
        (windows, videos) = cmp.temporal_tables(rows, arm)
        saved_pose.check_grid(windows, grid)
        write_csv(local / arm / 'windows.csv', windows)
        write_csv(local / arm / 'video_summaries.csv', videos)
    for name in saved_pose.ARTIFACTS:
        shutil.copyfile(base / 'pilot/head_pose_5fps/pilot_head_pose_v1' / name, local / 'A' / ('saved_v1_' + name))
    (local / 'comparison').mkdir()
    comparisons = cmp.compare(arms)
    for (name, rows) in comparisons.items():
        write_csv(local / 'comparison' / (name + '.csv'), rows, PAIR_FIELDS if name == 'common_pairs' else None)
    residual_fields = ('arm', 'video_name', 'landmark_id', 'selected_pose_accepted', 'fit_point', 'common6', 'spatial_heldout', 'n', 'mean', 'median', 'p95', 'max')
    write_csv(local / 'comparison/selected_landmark_residuals.csv', residual_stats, residual_fields)
    write_csv(local / 'dimensions_preflight.csv', dimensions)
    config = dict(solver=solver.CONFIG, task_sha256=g.TASK_HASH, metadata_sha256=g.ENTRY_HASH, canonical_transform='Q=diag(1,-1,-1); center at canonical vertex 1; units cm', six_ids=g.SIX, support_ids=g.SUPPORT, procrustes_basis=list(basis), procrustes_weights_used=False, heldout_ids=heldout, heldout_regions=regions, convention_preflight=convention_checks, scope='four approved training recordings only', opencv_version=cv2.__version__, numpy_version=np.__version__, independence='subject; no classifier or condition-label objective', raw_nonfinite_encoding='nan/inf/-inf strings')
    codes = {p.name: g.digest(p) for p in Path(__file__).parent.iterdir() if p.is_file()}
    metadata = dict(config=sanitize(config), inputs=hashes, code=codes)
    (local / 'provenance.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
    from validate import validate_directory
    errors = validate_directory(local, reference, baseline, grid, model, heldout)
    if errors:
        raise ValueError(f'Experimental validation failed: {errors[:10]}')
    from review import render
    render(base, local, arms)
    cache = local / '.mplconfig'
    if cache.exists():
        shutil.rmtree(cache)
    for (relative, checksum) in hashes.items():
        if g.digest(base / relative) != checksum:
            raise ValueError(f'Input changed during evaluation: {relative}')
    (local / 'comparison/interpretation.md').write_text('# Controlled geometric experiment\n\nIntegrity checks passed. Arm A is a saved reference, not a refit. Inspect all-frame coverage, acceptance transitions and identical frame/pair intersections together. Raw selected fits and spatial held-out errors are diagnostics, not independent angle ground truth. The 1/10-degree clustering/ambiguity and 10% cost-gap rules are provisional, fixed engineering choices. No support-specific residual threshold was tuned: all arms use the historical common-six gate for comparability. D also rejects ambiguity. Lower residuals, fewer jumps or greater coverage do not establish improved classification or pose accuracy. Do not choose parameters using scripted/nonscripted separation, validation/test subjects, or smoother traces alone.\n')
    return {arm: sum((r['pose_valid'] for r in rows)) for (arm, rows) in arms.items()}

def publish(local, destination):
    """Recursive copy on scratch, then exclusive publication. Retain /tmp on error."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    hidden = Path(tempfile.mkdtemp(prefix='.head_pose_v2_copy_', dir=destination.parent))
    try:
        for source in sorted(local.rglob('*')):
            target = hidden / source.relative_to(local)
            if source.is_dir():
                target.mkdir()
            else:
                with source.open('rb') as origin, target.open('xb') as out:
                    shutil.copyfileobj(origin, out)
                    out.flush()
                    os.fsync(out.fileno())
        destination.mkdir(exist_ok=False)
        hidden.rename(destination)
    except BaseException:
        print(f'Scratch staging retained at {hidden}', flush=True)
        raise

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=g.ROOT)
    parser.add_argument('--run-name', default='pilot_001')
    parser.add_argument('--execute-pilot', action='store_true', help='Explicit real-frame boundary; requires Slurm')
    args = parser.parse_args()
    if not args.execute_pilot or not os.environ.get('SLURM_JOB_ID'):
        parser.error('Real-frame processing requires --execute-pilot in an authorized Slurm compute allocation')
    if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in {'.', '..'}:
        parser.error('Run name must be one directory name')
    destination = args.base / OUTPUT_ROOT / args.run_name
    if destination.exists() or destination.is_symlink():
        parser.error(f'Refusing to overwrite {destination}')
    local = Path(tempfile.mkdtemp(prefix='ccv2_pose_v2_experiment_', dir='/tmp'))
    try:
        counts = run(args.base, local)
        publish(local, destination)
        print(json.dumps(dict(accepted=counts, saved=str(destination)), sort_keys=True))
    except BaseException:
        print(f'Failure: local staging retained at {local}', flush=True)
        raise
    else:
        shutil.rmtree(local)
if __name__ == '__main__':
    main()
