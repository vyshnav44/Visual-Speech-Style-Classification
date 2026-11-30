from research._paths import resolve as _ccv2_path
"""Compute-node native-frame extraction. No full archive or video-frame dump.

Only one whitelisted ZIP member is staged at a time. FFmpeg seeks to the four
selected windows (decoder keyframe pre-roll may occur); only in-window PTS reach
landmark detection. A window creates a fresh VIDEO-mode detector.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from common import HERE, ROOT, FFMPEG, FFPROBE, NEW_FEATURES, load, save, save_gz, sha, require_compute, implementation_hash
from motion import aggregate

def probe(path):
    command = [FFPROBE, '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)]
    p = json.loads(subprocess.run(command, check=True, capture_output=True, text=True, timeout=45).stdout)
    stream = next((s for s in p['streams'] if s['codec_type'] == 'video'))
    fps = float(Fraction(stream['avg_frame_rate'])) if stream.get('avg_frame_rate', '0/0') != '0/0' else None
    if fps is None or fps <= 0:
        raise ValueError('Unavailable average FPS: explicit VFR cadence handling required before extraction')
    return dict(probe=p, native_avg_fps=fps, native_nominal_fps=float(Fraction(stream['r_frame_rate'])), stream_start=float(stream.get('start_time', 0)), command=command)

def token(stream):
    raw = bytearray()
    while True:
        b = stream.read(1)
        if not b:
            raise EOFError('Truncated PPM stream')
        if b == b'#':
            stream.readline()
            continue
        if b.isspace():
            if raw:
                return bytes(raw)
        else:
            raw.extend(b)

def decoded_frames(path, start, media):
    import numpy as np
    origin = media['stream_start']
    a = origin + start
    b = a + 5.0
    filt = f"trim=start={a:.9f}:end={b:.9f},select='isnan(prev_selected_t)+gt(floor((t-{a:.9f})*30+0.0000001),floor((prev_selected_t-{a:.9f})*30+0.0000001))',showinfo"
    command = [FFMPEG, '-hide_banner', '-nostdin', '-loglevel', 'info', '-threads', '1', '-copyts', '-ss', str(start), '-t', '5', '-i', str(path), '-an', '-sn', '-dn', '-filter_threads', '1', '-vf', filt, '-fps_mode', 'passthrough', '-c:v', 'ppm', '-f', 'image2pipe', 'pipe:1']
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    timestamps = queue.Queue()
    error_tail = []
    timebase = [None]

    def stderr():
        for raw in proc.stderr:
            line = raw.decode(errors='replace').strip()
            error_tail.append(line)
            if len(error_tail) > 30:
                error_tail.pop(0)
            match = re.search('config in time_base:\\s*(\\d+/\\d+)', line)
            if match:
                timebase[0] = match.group(1)
            match = re.search('\\bn:\\s*\\d+\\s+pts:\\s*(-?\\d+)\\s+pts_time:([^ ]+)', line)
            if match:
                if not timebase[0]:
                    timestamps.put(ValueError('Missing filter PTS time base'))
                    continue
                pts = int(match[1])
                tb = timebase[0]
                timestamps.put((float(pts * Fraction(tb)) - origin, pts, tb))
        timestamps.put(None)
    thread = threading.Thread(target=stderr, daemon=True)
    thread.start()
    count = 0
    previous = None
    previous_slot = None
    try:
        while True:
            prefix = proc.stdout.read(2)
            if not prefix:
                break
            if prefix != b'P6':
                raise ValueError('Expected PPM RGB output')
            (width, height, maximum) = (int(token(proc.stdout)), int(token(proc.stdout)), int(token(proc.stdout)))
            if maximum != 255:
                raise ValueError('Unexpected pixel depth')
            needed = width * height * 3
            raw = bytearray()
            while len(raw) < needed:
                chunk = proc.stdout.read(needed - len(raw))
                if not chunk:
                    raise EOFError('Truncated decoded frame')
                raw.extend(chunk)
            info = timestamps.get(timeout=60)
            if info is None or isinstance(info, Exception):
                raise ValueError('Missing decoded PTS')
            (t, pts, tb) = info
            if not start <= t < start + 5.0:
                raise ValueError(f'Out-of-window source PTS {t}; expected [{start},{start + 5})')
            slot = math.floor((t - start) * 30 + 1e-07)
            if previous is not None and (t <= previous or slot <= previous_slot):
                raise ValueError('Duplicated, unordered or above-cap observations')
            if not 0 <= slot < 150:
                raise ValueError('Native frame outside target sampling slots')
            previous = t
            previous_slot = slot
            count += 1
            yield (np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3), t, pts, tb, command)
        if proc.wait(timeout=30) != 0:
            raise RuntimeError('\n'.join(error_tail))
        if not count:
            raise ValueError('No native frames in selected window')
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
        thread.join(timeout=10)
        proc.stdout.close()
        proc.stderr.close()

def scientific_functions():
    for sub in ['scripts', 'experiments/head_pose_v2_v1']:
        sys.path.insert(0, str(ROOT / sub))
    import extract_eye_features_v2 as eyes
    import geometry
    import solver
    solver.initialize()
    asset = ROOT / 'models/face_landmarker.task'
    (_, model, _) = geometry.load_asset(asset)
    (heldout, _) = geometry.heldout_support(model)
    return (eyes, solver, model, heldout, asset)

def observations(path, index, media, science):
    import mediapipe as mp
    (eyes, solver, model, heldout, asset) = science
    options = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)), running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1)
    result = []
    command = None
    last_ms = -1
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for (rgb, t, pts, tb, command) in decoded_frames(path, index * 5.0, media):
            millis = round((t - index * 5.0) * 1000)
            if millis <= last_ms:
                raise ValueError('Non-increasing detector timestamp')
            last_ms = millis
            detected = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), millis)
            vals = [0.0] * 9
            valid = [False] * 9
            flags = []
            if detected.face_landmarks:
                points = [[p.x, p.y, p.z] for p in detected.face_landmarks[0]]
                if len(points) >= 478 and all((math.isfinite(x) for p in points for x in p)):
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
            result.append(dict(t=t, pts=pts, time_base=tb, values=vals, valid=valid, detected=bool(detected.face_landmarks), quality_flags=[f for f in flags if f]))
    times = [o['t'] for o in result]
    deltas = sorted((b - a for (a, b) in zip(times, times[1:])))
    observed_cadence = deltas[len(deltas) // 2] if deltas else 1 / min(30.0, media['native_avg_fps'])
    agg = aggregate(result, index * 5.0, observed_cadence)
    return dict(window_index=index, start_seconds=index * 5, values=agg['values'], validity=agg['validity'], observations=result, diagnostics=agg['diagnostics'], decode_command=command, selected_pts_median_fps=1 / observed_cadence)

def process_record(row, folder, science, only_first_window=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = Path(row['recording']).stem
    target = folder / (name + '.json.gz')
    marker = folder / (name + '.COMPLETE.json')
    if marker.exists():
        m = load(marker)
        if m['artifact_sha256'] != sha(target) or m['implementation_sha256'] != implementation_hash() or m['registration_sha256'] != sha(HERE / 'REGISTRATION.json'):
            raise ValueError('Existing extraction marker does not bind current artifact/code/registration')
        return load(target)
    began = time.monotonic()
    archive = Path(row['archive'])
    before = (archive.stat().st_size, archive.stat().st_mtime_ns)
    expected = load(HERE / 'REGISTRATION.json')['archives'][row['language']]
    if before != (expected['bytes'], expected['mtime_ns']):
        raise ValueError('Source archive changed')
    with tempfile.TemporaryDirectory(prefix='ccv2_stage11_', dir='/tmp') as td:
        local = Path(td) / row['recording']
        if shutil.disk_usage(td).free < row['member_bytes'] + 128 * 2 ** 20:
            raise OSError('Insufficient node-local member staging space')
        with zipfile.ZipFile(archive) as z:
            info = z.getinfo(row['member'])
            if info.CRC != row['crc32'] or info.file_size != row['member_bytes']:
                raise ValueError('ZIP member identity changed')
            with z.open(info) as src, local.open('xb') as dst:
                shutil.copyfileobj(src, dst, length=2 ** 20)
        staged_seconds = time.monotonic() - began
        media = probe(local)
        selected = row['fixed_window_indices'][:1] if only_first_window else row['fixed_window_indices']
        windows = []
        for index in selected:
            window = observations(local, index, media, science)
            windows.append(window)
            print(json.dumps(dict(event='WINDOW_COMPLETE', recording=row['recording'], window=index, frames=len(window['observations']), elapsed=time.monotonic() - began)), flush=True)
    if before != (archive.stat().st_size, archive.stat().st_mtime_ns):
        raise ValueError('Archive changed during extraction')
    artifact = dict(recording=row['recording'], subject=row['subject'], split=row['split'], language=row['language'], label=row['label'], features=list(NEW_FEATURES), windows=windows, media=media, staged_bytes=row['member_bytes'], staging_seconds=staged_seconds, elapsed_seconds=time.monotonic() - began, pilot=only_first_window)
    save_gz(target, artifact)
    save(marker, dict(status='COMPLETE', artifact_sha256=sha(target), recording=row['recording'], implementation_sha256=implementation_hash(), registration_sha256=sha(HERE / 'REGISTRATION.json'), selected_window_indices=selected))
    return artifact

def run(mode, shard=0, shards=1):
    require_compute()
    reg = load(HERE / 'REGISTRATION.json')
    rows = [r for r in reg['records'] if r['eligible']]
    if any((not r['video_available'] for r in rows)):
        raise FileNotFoundError('Registered video unavailable; cohort review needed')
    science = scientific_functions()
    if mode == 'pilot':
        rows = [sorted([r for r in rows if r['split'] == 'train' and r['language'] == lang and (r['label'] == label)], key=lambda r: hashlib.sha256(('stage11-pilot|' + r['recording']).encode()).hexdigest())[0] for lang in ('indonesian', 'portuguese') for label in (0, 1)]
        artifacts = [process_record(r, HERE / 'pilot/features', science, True) for r in rows]
        for a in artifacts:
            w = a['windows'][0]
            if not w['observations'] or not any((any(m) for m in w['validity'])):
                raise ValueError('Pilot has no valid new feature observations')
        stats = dict(status='EXTRACTED_PENDING_QUALITY_CHECK', recordings=len(artifacts), windows=len(artifacts), frames=sum((len(w['observations']) for a in artifacts for w in a['windows'])), elapsed_seconds=sum((a['elapsed_seconds'] for a in artifacts)), staged_bytes=sum((a['staged_bytes'] for a in artifacts)), training_only=True, measurements=[{k: a[k] for k in ['recording', 'language', 'label', 'elapsed_seconds', 'staging_seconds', 'staged_bytes']} for a in artifacts])
        save(HERE / 'pilot/PILOT_EXTRACTION.json', stats)
        print(json.dumps(stats), flush=True)
    else:
        if load(HERE / 'pilot/PILOT_VERIFICATION.json')['status'] != 'PASS':
            raise PermissionError('Passing pilot required')
        if not 0 <= shard < shards:
            raise ValueError('Shard')
        for r in rows[shard::shards]:
            process_record(r, HERE / 'features', science)
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['pilot', 'full'], required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    a = p.parse_args()
    run(a.mode, a.shard, a.shards)
