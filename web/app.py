"""Minimal upload page for ccv2.inference.predict_video.

Run from the repository root with the scoring environment:

    CCV2_EXTRACT_PYTHON="$PWD/.venv-video/bin/python" \
      .venv-score/bin/python -B -m web.app

One video is processed at a time. Uploaded files are deleted as soon as
inference finishes. Results are kept in memory only.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import uuid

from flask import Flask, jsonify, request, send_from_directory

from ccv2.inference import ROOT, checked_assets, predict_video

MAX_SECONDS = 120
MAX_BYTES = 500 * 1024 * 1024
ALLOWED = {'.mp4', '.mov', '.webm', '.mkv'}
JOB_TTL = 3600

CONFIG = json.loads((ROOT / 'configs/demo.json').read_text())
ASSET_DIR = os.environ.get('CCV2_ASSET_DIR', str(ROOT / 'assets/imported'))

app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = MAX_BYTES

jobs = {}
jobs_lock = threading.Lock()
worker_lock = threading.Lock()  # inference is CPU heavy; run one at a time


def assets_ready():
    try:
        checked_assets(ASSET_DIR, CONFIG['family'], CONFIG['seed'])
        return (Path(ASSET_DIR) / 'face_landmarker.task').is_file()
    except (FileNotFoundError, ValueError):
        return False


def probe_duration(path):
    ffprobe = os.environ.get('CCV2_FFPROBE', 'ffprobe')
    out = subprocess.run([ffprobe, '-v', 'error', '-show_entries', 'format=duration',
                          '-of', 'json', str(path)], capture_output=True, text=True, timeout=45)
    if out.returncode:
        return None
    try:
        value = float(json.loads(out.stdout)['format']['duration'])
    except (KeyError, ValueError, TypeError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def set_job(job_id, **fields):
    with jobs_lock:
        jobs[job_id].update(fields)


def run_job(job_id, path, recording_key):
    try:
        with worker_lock:
            set_job(job_id, state='running')
            result = predict_video(
                str(path), asset_dir=ASSET_DIR, family=CONFIG['family'], seed=CONFIG['seed'],
                subject_key='web-upload', recording_key=recording_key,
                preprocessing=CONFIG['preprocessing'])
        set_job(job_id, state='done', result=result)
    except Exception as exc:  # never leave a job hanging
        set_job(job_id, state='done', result=dict(status='error', reason=type(exc).__name__))
    finally:
        path.unlink(missing_ok=True)
        path.parent.rmdir()


def prune_jobs():
    cutoff = time.time() - JOB_TTL
    with jobs_lock:
        for key in [k for k, v in jobs.items() if v['created'] < cutoff and v['state'] == 'done']:
            del jobs[key]


@app.get('/')
def index():
    return send_from_directory(Path(__file__).parent / 'static', 'index.html')


@app.get('/static/<path:name>')
def static_files(name):
    return send_from_directory(Path(__file__).parent / 'static', name)


@app.get('/api/status')
def status():
    return jsonify(ready=assets_ready(), max_seconds=MAX_SECONDS)


@app.post('/api/predict')
def predict():
    prune_jobs()
    upload = request.files.get('video')
    if upload is None or not upload.filename:
        return jsonify(error='No video file received.'), 400
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED:
        return jsonify(error='Unsupported file type. Use MP4, MOV, WebM or MKV.'), 400
    if not assets_ready():
        return jsonify(error='Model files are not installed on the server (assets/imported).'), 503

    folder = Path(tempfile.mkdtemp(prefix='ccv2_upload_'))
    path = folder / ('video' + suffix)
    digest = hashlib.sha256()
    with path.open('wb') as f:
        for chunk in iter(lambda: upload.stream.read(1 << 20), b''):
            digest.update(chunk)
            f.write(chunk)

    duration = probe_duration(path)
    error = None
    if duration is None:
        error = 'Could not read the video duration. Try an MP4 (H.264) file.'
    elif duration > MAX_SECONDS:
        error = f'Video is {duration:.0f} seconds long. The limit is {MAX_SECONDS} seconds.'
    if error:
        path.unlink(missing_ok=True)
        folder.rmdir()
        return jsonify(error=error), 400

    job_id = uuid.uuid4().hex
    with jobs_lock:
        jobs[job_id] = dict(state='queued', created=time.time(), duration=duration, result=None)
    # Content hash as recording key: the same file always selects the same windows.
    threading.Thread(target=run_job, args=(job_id, path, digest.hexdigest()[:32]), daemon=True).start()
    return jsonify(job=job_id, duration=duration), 202


@app.get('/api/jobs/<job_id>')
def job(job_id):
    with jobs_lock:
        item = jobs.get(job_id)
        if item is None:
            return jsonify(error='Unknown job.'), 404
        return jsonify(state=item['state'], duration=item['duration'], result=item['result'])


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f'File is larger than {MAX_BYTES // (1024 * 1024)} MB.'), 413


def main():
    p = argparse.ArgumentParser(description='Run the upload page.')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    a = p.parse_args()
    if not assets_ready():
        print('Warning: model assets missing or invalid in', ASSET_DIR)
    app.run(host=a.host, port=a.port, threaded=True)


if __name__ == '__main__':
    main()
