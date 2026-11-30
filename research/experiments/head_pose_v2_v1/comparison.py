from research._paths import resolve as _ccv2_path
"""Descriptive geometric comparisons only. Identity labels never rank methods."""
from collections import Counter, defaultdict
import itertools
import json
import math
import statistics
import cv2
import numpy as np
import geometry as g
IDENTITY = ('subject_id', 'condition', 'video_name', 'split')
ARMS = ('A', 'B', 'C', 'D')

def finite(values):
    return [float(v) for v in values if math.isfinite(float(v))]

def stats(values):
    values = finite(values)
    return dict(n=len(values), mean=statistics.mean(values) if values else float('nan'), median=statistics.median(values) if values else float('nan'), p95=float(np.percentile(values, 95)) if values else float('nan'), max=max(values) if values else float('nan'))

def rmatrix(row):
    return cv2.Rodrigues(np.array([row[f'rvec_{a}'] for a in 'xyz']))[0]

def adjacent(a, b):
    return all((a[key] == b[key] for key in IDENTITY)) and b['frame_index'] == a['frame_index'] + 1 and math.isclose(b['timestamp_ms'] - a['timestamp_ms'], 200.0, abs_tol=1e-06, rel_tol=0)

def motions(rows):
    return {(a['video_name'], a['frame_index'], b['frame_index']): dict(change=g.geodesic(rmatrix(a), rmatrix(b)), speed=g.geodesic(rmatrix(a), rmatrix(b)) / ((b['timestamp_ms'] - a['timestamp_ms']) / 1000)) for (a, b) in zip(rows, rows[1:]) if adjacent(a, b) and a['pose_valid'] and b['pose_valid']}

def summarize(rows, identity, arm, start, end, support_end):
    expected = round((end - start) / 200)
    valid = [r for r in rows if r['pose_valid']]
    pairs = list(motions(rows).values())
    flags = Counter((flag for row in rows for flag in row['quality_flags'].split(';') if flag))
    out = {**identity, 'arm': arm, 'start_ms': start, 'end_ms': end, 'supported_span_ms': max(0, min(end, support_end) - start), 'expected_samples': expected, 'observed_samples': len(rows), 'sample_coverage': len(rows) / expected, 'detected_samples': sum((r['detected'] for r in rows)), 'expected_internal_pairs': max(0, expected - 1), 'pose_valid_samples': len(valid), 'pose_coverage': len(valid) / expected, 'motion_valid_pairs': len(pairs), 'motion_pair_coverage': len(pairs) / (expected - 1) if expected > 1 else float('nan'), 'rotation_change_deg_mean': stats((p['change'] for p in pairs))['mean'], 'rotation_change_deg_max': stats((p['change'] for p in pairs))['max'], 'rotation_change_deg_total': math.fsum((p['change'] for p in pairs)) if pairs else float('nan'), 'angular_speed_deg_s_mean': stats((p['speed'] for p in pairs))['mean'], 'angular_speed_deg_s_max': stats((p['speed'] for p in pairs))['max'], 'changes_ge20deg': sum((p['change'] >= 20 for p in pairs)), 'quality_flag_counts': json.dumps(dict(sorted(flags.items())), sort_keys=True)}
    for angle in ('pitch_deg', 'yaw_deg', 'roll_deg'):
        values = [r[angle] for r in valid]
        out[f'{angle}_mean'] = statistics.mean(values) if values else float('nan')
        out[f'{angle}_std'] = statistics.pstdev(values) if len(values) >= 2 else float('nan')
    return out

def temporal_tables(rows, arm):
    grouped = defaultdict(list)
    for row in rows:
        if row['frame_index'] < 0 or not math.isfinite(row['timestamp_ms']) or (not math.isclose(row['timestamp_ms'], row['frame_index'] * 200, abs_tol=1e-06, rel_tol=0)):
            raise ValueError('Invalid 5 FPS grid')
        grouped[row['video_name']].append(row)
    (windows, videos) = ([], [])
    for (name, group) in sorted(grouped.items()):
        identity = {key: group[0][key] for key in IDENTITY}
        if any((any((r[key] != identity[key] for key in IDENTITY)) for r in group)):
            raise ValueError('Mixed subject/condition/split in video')
        if any((b['frame_index'] <= a['frame_index'] for (a, b) in zip(group, group[1:]))):
            raise ValueError('Duplicate/unordered frames')
        end = round(group[-1]['timestamp_ms']) + 200
        n = (end + 4999) // 5000
        for index in range(n):
            (start, stop) = (index * 5000, (index + 1) * 5000)
            part = [r for r in group if start <= r['timestamp_ms'] < stop]
            windows.append(dict(window_index=index, partial_tail=stop > end, **summarize(part, identity, arm, start, stop, end)))
        videos.append(dict(window_count=n, **summarize(group, identity, arm, 0, end, end)))
    return (windows, videos)

def compare(arms):
    keyed = {arm: {(r['video_name'], r['frame_index']): r for r in rows} for (arm, rows) in arms.items()}
    keys = set(keyed['A'])
    if any((set(k) != keys or len(arms[arm]) != len(k) for (arm, k) in keyed.items())):
        raise ValueError('Arm frame keys must be identical and unique')
    for key in keys:
        a = keyed['A'][key]
        for arm in ARMS:
            b = keyed[arm][key]
            if any((a[field] != b[field] for field in (*IDENTITY, 'frame', 'timestamp_ms', 'detected', 'width', 'height'))):
                raise ValueError('Arm metadata mismatch')
    (coverage, intersections, differences, pair_details, transitions) = ([], [], [], [], [])
    for name in sorted({key[0] for key in keys}):
        rows = {arm: [r for r in arms[arm] if r['video_name'] == name] for arm in ARMS}
        identity = {k: rows['A'][0][k] for k in IDENTITY}
        frame_sets = {arm: {r['frame_index'] for r in group if r['pose_valid']} for (arm, group) in rows.items()}
        pair_maps = {arm: motions(group) for (arm, group) in rows.items()}
        for (arm, group) in rows.items():
            coverage.append({**identity, 'arm': arm, 'frames': len(group), 'valid_frames': len(frame_sets[arm]), 'valid_pairs': len(pair_maps[arm]), 'pose_coverage': len(frame_sets[arm]) / len(group), 'geometry_qc_valid': sum((r['geometry_qc_valid'] for r in group)), 'ambiguity_flags': sum((r['ambiguous'] for r in group)), **{f'common6_all_finite_{k}': v for (k, v) in stats((r['common6_rmse_px'] for r in group)).items()}, **{f'heldout_selected_raw_{k}': v for (k, v) in stats((r['heldout_rmse_px'] for r in group)).items()}})
        for scope in (('A', 'B'), ('A', 'C'), ('A', 'D'), ARMS):
            common_frames = set.intersection(*(frame_sets[a] for a in scope))
            common_pairs = set.intersection(*(set(pair_maps[a]) for a in scope))
            union_frames = set.union(*(frame_sets[a] for a in scope))
            union_pairs = set.union(*(set(pair_maps[a]) for a in scope))
            for arm in scope:
                angular = [g.geodesic(rmatrix(keyed['A'][name, i]), rmatrix(keyed[arm][name, i])) for i in sorted(common_frames)]
                changes = [pair_maps[arm][k]['change'] for k in sorted(common_pairs)]
                intersections.append({**identity, 'scope': '_'.join(scope), 'arm': arm, 'full_valid_frames': len(frame_sets[arm]), 'full_valid_pairs': len(pair_maps[arm]), 'common_frames': len(common_frames), 'union_frames': len(union_frames), 'common_pairs': len(common_pairs), 'union_pairs': len(union_pairs), **{f'rotation_from_A_deg_{k}': v for (k, v) in stats(angular).items()}, **{f'common_pair_change_deg_{k}': v for (k, v) in stats(changes).items()}, 'common_pair_changes_ge20': sum((v >= 20 for v in changes))})
        for arm in ('B', 'C', 'D'):
            counter = Counter()
            for key in sorted((k for k in keys if k[0] == name)):
                (a, b) = (keyed['A'][key], keyed[arm][key])
                counter[a['pose_valid'], b['pose_valid']] += 1
                differences.append({**identity, 'arm': arm, 'frame_index': key[1], 'timestamp_ms': a['timestamp_ms'], 'A_valid': a['pose_valid'], 'candidate_valid': b['pose_valid'], 'geodesic_from_A_deg': g.geodesic(rmatrix(a), rmatrix(b)) if a['pose_valid'] and b['pose_valid'] else float('nan'), 'A_common6_rmse_px': a['common6_rmse_px'], 'candidate_common6_rmse_px': b['common6_rmse_px'], 'candidate_flags': b['quality_flags']})
            for (av, bv) in itertools.product((False, True), repeat=2):
                transitions.append({**identity, 'arm': arm, 'A_valid': av, 'candidate_valid': bv, 'frames': counter[av, bv]})
            for key in sorted(set(pair_maps['A']) & set(pair_maps[arm])):
                (av, bv) = (pair_maps['A'][key], pair_maps[arm][key])
                pair_details.append({**identity, 'arm': arm, 'from_frame_index': key[1], 'to_frame_index': key[2], 'A_change_deg': av['change'], 'candidate_change_deg': bv['change'], 'A_speed_deg_s': av['speed'], 'candidate_speed_deg_s': bv['speed']})
    return dict(coverage=coverage, intersections=intersections, frame_differences=differences, common_pairs=pair_details, acceptance_transitions=transitions)
