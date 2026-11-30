from research._paths import resolve as _ccv2_path
"""Scoped media IO plus unchanged reviewed per-frame/temporal calculations.

Real media functions are called only behind run_batch's authorization/allocation
gates. Tests inject synthetic inventories, detectors and subprocess results.
"""
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
import batch_io as bio
import common as c

def probe_media(mp4, tool, run=subprocess.run):
    args = [str(tool), '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(mp4)]
    result = run(args, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    video = next((s for s in data.get('streams', []) if s.get('codec_type') == 'video'), None)
    if not video or int(video.get('width', 0)) <= 0 or int(video.get('height', 0)) <= 0:
        raise ValueError('No valid video stream')
    duration = float(data.get('format', {}).get('duration', video.get('duration', 'nan')))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('Unavailable/nonpositive media duration')
    return dict(command=args, probe=data, encoded_width=int(video['width']), encoded_height=int(video['height']), duration_sec=duration, rotation_tags=video.get('tags', {}), rotation_side_data=video.get('side_data_list', []))

def sample_video(mp4, directory, tool, log_path, run=subprocess.run):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    args = [str(tool), '-hide_banner', '-nostdin', '-loglevel', 'error', '-n', '-i', str(mp4), '-vf', 'fps=5', '-start_number', '0', str(directory / 'frame_%06d.jpg')]
    with Path(log_path).open('xb') as log:
        run(args, check=True, stdout=log, stderr=log)
    return (args, frame_inventory(directory))

def frame_inventory(directory):
    from PIL import Image
    paths = sorted(Path(directory).glob('frame_*.jpg'))
    if not paths:
        raise ValueError('Sampling produced no frames')
    rows = []
    dims = set()
    for (i, path) in enumerate(paths):
        if path.name != f'frame_{i:06d}.jpg':
            raise ValueError('Missing/duplicate/noncanonical sampled index')
        size = c.eye_v1.jpeg_size(path)
        with Image.open(path) as im:
            if im.size != size or im.getexif().get(274, 1) not in (None, 1):
                raise ValueError('JPEG header/orientation disagreement')
            im.verify()
        dims.add(size)
        rows.append(dict(frame=path.name, frame_index=i, timestamp_ms=i * 200, width=size[0], height=size[1], sha256=bio.sha(path)))
    if len(dims) != 1:
        raise ValueError('Changing sampled dimensions within video')
    return rows

def decode_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f'Unreadable sampled image, not a face-missing observation: {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

class MediaPipeBackend:

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        import mediapipe as mp
        self.mp = mp
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model)), running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1))
        return self

    def detect(self, rgb, timestamp):
        result = self.detector.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), timestamp)
        return [[p.x, p.y, p.z] for p in result.face_landmarks[0]] if result.face_landmarks else None

    def __exit__(self, *args):
        self.detector.close()

def landmark_records(directory, inventory, detector, decode=decode_rgb):
    for (index, row) in enumerate(inventory):
        if row['frame_index'] != index or row['timestamp_ms'] != index * 200:
            raise ValueError('Detector input grid mismatch')
        rgb = decode(Path(directory) / row['frame'])
        if rgb.shape[:2] != (row['height'], row['width']):
            raise ValueError('Decoded JPEG dimensions changed')
        points = detector.detect(rgb, index * 200)
        yield dict(frame=row['frame'], timestamp_ms=index * 200, detected=points is not None, landmarks=points)

def eye_row(record, metadata, landmark_path, frames_directory, compat_root):
    parent = Path(compat_root) / 'pilot/frames_5fps'
    parent.mkdir(parents=True, exist_ok=True)
    link = parent / Path(metadata['video_name']).stem
    target = Path(frames_directory).resolve()
    if link.is_symlink():
        if link.resolve() != target:
            raise ValueError('Wrong compatibility frame link')
    elif link.exists():
        raise ValueError('Compatibility frame path collision')
    else:
        link.symlink_to(target, target_is_directory=True)
    return c.eye.make_row(record, metadata, Path(landmark_path), Path(compat_root))

def head_row(record, eye_row, model, heldout):
    if record['detected']:
        (result, raw) = c.solver.fit_frame(record['landmarks'], eye_row['width'], eye_row['height'], 'C', model, heldout)
    else:
        result = c.solver.new_result('C')
        result['quality_flags'] = 'missing_detection'
        raw = dict(arm='C', support_ids=list(c.geometry.SUPPORT), initializers=[], candidates=[], prechecks=['missing_detection'], selection=dict(result))
    raw['frame_key'] = [eye_row['video_name'], eye_row['frame_index']]
    metadata = {k: eye_row[k] for k in c.HEAD_META if k != 'experiment_version'}
    return (dict(**metadata, experiment_version='head_pose_v2_v1', **result), raw)

def parse_eye_rows(rows):
    parsed = []
    for row in rows:
        if set(row) != set(c.eye.FIELDS) or str(row['feature_version']) != '2':
            raise ValueError('Wrong eye schema/version')
        r = dict(row)
        r.update(frame_index=c.sequences.integer(str(row['frame_index'])), timestamp_ms=float(row['timestamp_ms']), detected=c.sequences.boolean(str(row['detected'])), quality_ok=c.sequences.boolean(str(row['quality_ok'])), flags=list(c.sequences.flags(row['quality_flags'])), values={f: float(row[f]) for f in c.eye_v1.FEATURES})
        parsed.append(r)
    return parsed

def temporal_tables(eye_rows, head_rows):
    eyes = c.temporal.build_tables(parse_eye_rows(eye_rows))
    (head_windows, head_videos) = c.comparison.temporal_tables(head_rows, 'C')
    return (eyes, head_windows, head_videos)
