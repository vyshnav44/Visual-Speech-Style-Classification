from research._paths import resolve as _ccv2_path
"""Restartable evaluation-only native extraction, preserving Stage11 motion mathematics."""
import argparse, importlib.util, json, math, shutil, sys, tempfile, time, zipfile
from pathlib import Path
from types import SimpleNamespace
from contracts12 import *
from runtime12 import stage11, module

def extraction_hash():
    import hashlib
    pins = {str(p): sha(p) for p in [HERE / 'contracts12.py', HERE / 'runtime12.py', HERE / 'extract12.py', STAGE / 'common.py', STAGE / 'motion.py', STAGE / 'extract.py', ROOT / 'stage8y_hindi_array_v1/crop_adapter.py']}
    return hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()

def eval_sources():
    sources()
    for (p, h) in load(HERE / 'EVALUATION_INPUT_SHA256.json').items():
        require(sha(p) == h, 'Evaluation input changed: ' + p)

def hindi_observations(path, index, media, science, extract):
    """Stage11 observations with the previously established native-first Hindi ROI.

    Geometry, per-feature gates, derivatives, cadence and aggregation are unchanged.
    Each window owns fresh native and lazy ROI VIDEO trackers.
    """
    import mediapipe as mp
    import numpy as np
    crop = module('_stage12_historical_crop', ROOT / 'stage8y_hindi_array_v1/crop_adapter.py')
    (eyes, solver, model, heldout, asset) = science
    options = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)), running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1)
    result = []
    command = None
    last_ms = -1
    roi = None
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        try:
            for (rgb, t, pts, tb, command) in extract.decoded_frames(path, index * 5.0, media):
                millis = round((t - index * 5.0) * 1000)
                require(millis > last_ms, 'Detector timestamp')
                last_ms = millis
                detected = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), millis)
                points = None
                route = 'native'
                if detected.face_landmarks:
                    points = [[p.x, p.y, p.z] for p in detected.face_landmarks[0]]
                else:
                    (h, w) = rgb.shape[:2]
                    bounds = crop.crop_bounds(w, h)
                    (x0, y0, x1, y1) = bounds
                    if roi is None:
                        roi = mp.tasks.vision.FaceLandmarker.create_from_options(options)
                    detected = roi.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y0:y1, x0:x1])), millis)
                    if detected.face_landmarks:
                        points = crop.to_original([[p.x, p.y, p.z] for p in detected.face_landmarks[0]], w, h, bounds)
                        route = 'crop'
                    else:
                        route = 'missing'
                vals = [0.0] * 9
                valid = [False] * 9
                flags = []
                if points is not None and len(points) >= 478 and all((math.isfinite(x) for p in points for x in p)):
                    for (offset, eye) in [(0, 'right'), (3, 'left')]:
                        (features, ff, _) = eyes.eye_features(points, eye, rgb.shape[1], rgb.shape[0])
                        flags.extend(ff)
                        for (k, name) in enumerate(('ear', 'iris_x', 'iris_y')):
                            value = features[f'{eye}_{name}']
                            if math.isfinite(value):
                                vals[offset + k] = value
                                valid[offset + k] = True
                    (head, _) = solver.fit_frame(points, rgb.shape[1], rgb.shape[0], 'C', model, heldout)
                    flags.extend(head['quality_flags'].split(';'))
                    if head['pose_valid']:
                        for (j, name) in enumerate(('pitch_deg', 'yaw_deg', 'roll_deg'), 6):
                            vals[j] = head[name]
                            valid[j] = math.isfinite(head[name])
                result.append(dict(t=t, pts=pts, time_base=tb, values=vals, valid=valid, detected=points is not None, quality_flags=[f for f in flags if f], detection_route=route))
        finally:
            if roi is not None:
                roi.close()
    deltas = sorted((b['t'] - a['t'] for (a, b) in zip(result, result[1:])))
    cadence = deltas[len(deltas) // 2] if deltas else 1 / min(30.0, media['native_avg_fps'])
    agg = extract.aggregate(result, index * 5.0, cadence)
    return dict(window_index=index, start_seconds=index * 5, values=agg['values'], validity=agg['validity'], observations=result, diagnostics=agg['diagnostics'], decode_command=command, selected_pts_median_fps=1 / cadence)

def process(r, science, extract, pilot=False):
    folder = HERE / ('pilot/features' if pilot else 'features')
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (Path(r['recording']).stem + '.json.gz')
    marker = folder / (Path(r['recording']).stem + '.COMPLETE.json')
    selected = r['fixed_window_indices'][:1] if pilot else r['fixed_window_indices']
    if marker.exists():
        m = load(marker)
        require(m['artifact_sha256'] == sha(target) and m['extraction_sha256'] == extraction_hash() and (m['registration_sha256'] == sha(HERE / 'REGISTRATION.json')) and (m['selected'] == selected), 'Existing extraction marker mismatch')
        return load(target)
    began = time.monotonic()
    archive = Path(r['archive'])
    expected = load(HERE / 'REGISTRATION.json')['archives'][r['language']]
    require((archive.stat().st_size, archive.stat().st_mtime_ns) == (expected['bytes'], expected['mtime_ns']), 'Archive identity')
    with tempfile.TemporaryDirectory(prefix='ccv2_stage12_', dir='/tmp') as td:
        require(shutil.disk_usage(td).free > r['member_bytes'] + 256 * 2 ** 20, 'Local staging space')
        local = Path(td) / r['recording']
        with zipfile.ZipFile(archive) as z:
            info = z.getinfo(r['member'])
            require(info.CRC == r['crc32'] and info.file_size == r['member_bytes'], 'Member identity')
            with z.open(info) as src, local.open('xb') as dst:
                shutil.copyfileobj(src, dst, 2 ** 20)
        video_hash = sha(local)
        media = extract.probe(local)
        windows = []
        for index in selected:
            w = hindi_observations(local, index, media, science, extract) if r['language'] == 'hindi' else extract.observations(local, index, media, science)
            windows.append(w)
            print(json.dumps(dict(event='WINDOW_COMPLETE', recording=r['recording'], window=index, frames=len(w['observations']), elapsed_seconds=time.monotonic() - began)), flush=True)
    require((archive.stat().st_size, archive.stat().st_mtime_ns) == (expected['bytes'], expected['mtime_ns']), 'Archive changed during extraction')
    artifact = dict(recording=r['recording'], subject=r['subject'], language=r['language'], split='test', label=r['label'], features=list(extract.NEW_FEATURES), windows=windows, media=media, video_sha256=video_hash, pilot=pilot, elapsed_seconds=time.monotonic() - began, preprocessing='historical_native_first_crop' if r['language'] == 'hindi' else 'native_full_frame')
    gzsave(target, artifact)
    save(marker, dict(status='COMPLETE', artifact_sha256=sha(target), extraction_sha256=extraction_hash(), registration_sha256=sha(HERE / 'REGISTRATION.json'), selected=selected))
    return artifact

def verify_artifact(r, a, pilot=False):
    from fractions import Fraction
    from runtime12 import stage11
    (c, m, d) = stage11()
    require(a['recording'] == r['recording'] and a['subject'] == r['subject'] and (a['label'] == r['label']) and (a['language'] == r['language']) and (a['pilot'] == pilot), 'Artifact identity')
    require(a['features'] == list(c.NEW_FEATURES), 'Feature order')
    expected = r['fixed_window_indices'][:1] if pilot else r['fixed_window_indices']
    require([w['window_index'] for w in a['windows']] == expected, 'Frozen windows')
    import numpy as np
    for w in a['windows']:
        obs = w['observations']
        start = w['window_index'] * 5.0
        times = [o['t'] for o in obs]
        slots = [math.floor((t - start) * 30 + 1e-07) for t in times]
        require(0 < len(obs) <= 150 and len(set(slots)) == len(slots) and (slots == sorted(slots)), 'Actual-observation cap')
        require(all((start <= t < start + 5 for t in times)) and all((a < b for (a, b) in zip(times, times[1:]))), 'Time boundaries')
        require(all((abs(float(o['pts'] * Fraction(o['time_base'])) - a['media']['stream_start'] - o['t']) < 1e-08 for o in obs)), 'Integer PTS provenance')
        deltas = sorted((b - a for (a, b) in zip(times, times[1:])))
        cadence = deltas[len(deltas) // 2] if deltas else 1 / min(30.0, a['media']['native_avg_fps'])
        agg = m.aggregate(obs, start, cadence)
        require(agg['validity'] == w['validity'] and np.allclose(agg['values'], w['values'], rtol=1e-12, atol=1e-12), 'Exact mask and numerical reaggregation')
        require(np.array(w['values']).shape == (25, 16) and np.isfinite(np.array(w['values'])).all(), 'Feature shapes/finiteness')
    return sum((len(w['observations']) for w in a['windows']))

def run(mode, shard=0, shards=2):
    compute()
    eval_sources()
    implementation()
    (c, m, d) = stage11()
    extract = module('_stage12_bound_extraction', STAGE / 'extract.py')
    science = extract.scientific_functions()
    rr = [r for r in load(HERE / 'REGISTRATION.json')['records'] if r['eligible']]
    if mode == 'pilot':
        import hashlib
        rr = [min([r for r in rr if r['language'] == lang], key=lambda r: hashlib.sha256(('stage12-operational-pilot|' + r['recording']).encode()).hexdigest()) for lang in ('portuguese', 'hindi')]
        aa = [process(r, science, extract, True) for r in rr]
        frames = sum((verify_artifact(r, a, True) for (r, a) in zip(rr, aa)))
        save(HERE / 'pilot/EXTRACTION_VERIFICATION.json', dict(status='PASS', windows=2, frames=frames, records=[r['recording'] for r in rr], evaluation_predictions=False, extraction_sha256=extraction_hash(), elapsed_seconds=sum((a['elapsed_seconds'] for a in aa))))
    else:
        p = load(HERE / 'pilot/PILOT_VERIFICATION.json')
        require(p['status'] == 'PASS' and p['extraction_sha256'] == extraction_hash(), 'Verified pilot required')
        require(0 <= shard < shards, 'Shard')
        for r in rr[shard::shards]:
            try:
                process(r, science, extract)
            except Exception as e:
                save(HERE / 'features' / (Path(r['recording']).stem + '.FAILED.json'), dict(recording=r['recording'], error=repr(e), cohort_change_permitted=False))
                raise
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['pilot', 'full'])
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=2)
    a = p.parse_args()
    run(a.mode, a.shard, a.shards)
