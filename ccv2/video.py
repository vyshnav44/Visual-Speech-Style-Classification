"""Offline video extraction using frozen eye-v2/Arm-C geometry and window policy.

The full 5-FPS JPEG/tracker pass is intentional: restarting it per selected
window would change tracker history and the eligibility candidate pool.
"""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace


def extract_video(video, *, asset_dir, subject_key, recording_key, motion=False,
                  preprocessing='native_full_frame'):
    import cv2
    import mediapipe as mp
    import numpy as np
    from ccv2.contracts import NEW_FEATURES
    from ccv2.features import eyes_v2, solver, geometry, native, crop
    from ccv2.features.base_mask import eye_valid
    from ccv2.features.hindi_native import hindi_observations
    if preprocessing not in ('native_full_frame','historical_native_first_crop'):raise ValueError('Unknown preprocessing')
    path=Path(video);asset=Path(asset_dir)/'face_landmarker.task'
    solver.initialize();_,model,_=geometry.load_asset(asset);heldout,_=geometry.heldout_support(model)
    ffmpeg=os.environ.get('CCV2_FFMPEG','ffmpeg');ffprobe=os.environ.get('CCV2_FFPROBE','ffprobe')
    p=json.loads(subprocess.run([ffprobe,'-v','error','-show_streams','-show_format','-of','json',str(path)],check=True,capture_output=True,text=True,timeout=45).stdout)
    stream=next(s for s in p['streams'] if s['codec_type']=='video')
    fps=float(Fraction(stream['avg_frame_rate']))
    if not math.isfinite(fps) or fps<=0:raise ValueError('Unavailable average FPS')
    duration=float(p['format'].get('duration',stream.get('duration',0)))
    if not math.isfinite(duration) or not 0<duration<=180:raise ValueError('Demo accepts videos up to 180 seconds')
    media=dict(native_avg_fps=fps,stream_start=float(stream.get('start_time',0)))
    options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1)
    def detect(detector,rgb,timestamp):
        result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),timestamp)
        return [[p.x,p.y,p.z] for p in result.face_landmarks[0]] if result.face_landmarks else None
    values=[];validity=[]
    with tempfile.TemporaryDirectory(prefix='ccv2_jpeg_') as td:
        # Exact historical sampling arguments (no resize, new JPEG quality or crop).
        subprocess.run([ffmpeg,'-hide_banner','-nostdin','-loglevel','error','-n','-i',str(path),'-vf','fps=5','-start_number','0',str(Path(td)/'frame_%06d.jpg')],check=True,capture_output=True,timeout=300)
        images=sorted(Path(td).glob('frame_*.jpg'))
        compat=Path(td)/'compat';links=compat/'pilot/frames_5fps';links.mkdir(parents=True)
        (links/'input').symlink_to(Path(td),target_is_directory=True)
        metadata=dict(subject_id=subject_key,condition='unspecified',video_name='input.mp4',split='test')
        if not images:raise ValueError('No sampled frames')
        with ExitStack() as stack:
            detector=stack.enter_context(mp.tasks.vision.FaceLandmarker.create_from_options(options));roi=None;size=None
            for i,image in enumerate(images):
                if image.name!=f'frame_{i:06d}.jpg':raise ValueError('Noncanonical frame inventory')
                bgr=cv2.imread(str(image))
                if bgr is None:raise ValueError('Unreadable sampled JPEG')
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
                if size is not None and size!=(w,h):raise ValueError('Changing sampled geometry')
                size=(w,h);points=detect(detector,rgb,i*200)
                if points is None and preprocessing=='historical_native_first_crop':
                    if roi is None:roi=stack.enter_context(mp.tasks.vision.FaceLandmarker.create_from_options(options))
                    bounds=crop.crop_bounds(w,h);x0,y0,x1,y1=bounds
                    pp=detect(roi,np.ascontiguousarray(rgb[y0:y1,x0:x1]),i*200)
                    if pp is not None:points=crop.to_original(pp,w,h,bounds)
                v=[0.]*9;m=[False]*9
                if points is not None:
                    if len(points)!=478 or not np.isfinite(points).all():raise ValueError('Malformed landmarks')
                    row=eyes_v2.make_row(dict(frame=image.name,timestamp_ms=i*200,detected=True,landmarks=points),metadata,Path('input.jsonl.gz'),compat)
                    row['detected']='True'  # Original table-loader string Boolean schema.
                    for offset,eye in ((0,'right'),(3,'left')):
                        iris_valid=eye_valid(row,eye,'iris')
                        masks=(eye_valid(row,eye,'ear'),iris_valid,iris_valid)
                        for j,name in enumerate(('ear','iris_x','iris_y')):
                            if masks[j]:v[offset+j]=row[f'{eye}_{name}'];m[offset+j]=True
                    head,_=solver.fit_frame(points,w,h,'C',model,heldout)
                    if head['pose_valid']:
                        for j,name in enumerate(('pitch_deg','yaw_deg','roll_deg'),6):
                            a=head[name]
                            if math.isfinite(a):v[j]=a;m[j]=True
                values.append(v);validity.append(m)
    # Partial tails never qualify. Full windows need >=20 all-nine-valid rows.
    candidates=[i for i in range(len(values)//25) if sum(all(m) for m in validity[i*25:(i+1)*25])>=20]
    selected=select_windows(candidates,subject_key,recording_key)
    result=dict(selected=selected,reason=None if selected else 'insufficient_eligible_windows',
                values=[values[i*25:(i+1)*25] for i in selected],
                validity=[validity[i*25:(i+1)*25] for i in selected],
                support=[[True]*25 for _ in selected],preprocessing=preprocessing,
                candidate_windows=len(candidates),sampled_frames=len(values),duration_seconds=duration)
    if selected and motion:
        science=(eyes_v2,solver,model,heldout,asset)
        windows=[hindi_observations(path,i,media,science,native) if preprocessing=='historical_native_first_crop' else native.observations(path,i,media,science) for i in selected]
        result.update(motion_features=list(NEW_FEATURES),motion_values=[w['values'] for w in windows],motion_validity=[w['validity'] for w in windows])
    return result


def select_windows(candidates,subject_key,recording_key):
    """Same frozen WindowPolicy hash tokens and chronological order, no tensors."""
    import hashlib
    if len(candidates)<4:return []
    if len(set(candidates))!=len(candidates):raise ValueError('Duplicate candidate')
    def rank(index):
        return hashlib.sha256(f'stage8b-window-v1|1729|{subject_key}|{recording_key}|{index}'.encode()).hexdigest(),index
    return sorted(sorted(candidates,key=rank)[:4])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('video');p.add_argument('--asset-dir',required=True)
    p.add_argument('--output',required=True);p.add_argument('--subject-key',required=True);p.add_argument('--recording-key',required=True)
    p.add_argument('--motion',action='store_true');p.add_argument('--preprocessing',choices=['native_full_frame','historical_native_first_crop'],default='native_full_frame')
    a=p.parse_args();result=extract_video(a.video,asset_dir=a.asset_dir,subject_key=a.subject_key,recording_key=a.recording_key,motion=a.motion,preprocessing=a.preprocessing)
    # This temporary feature file is dataset-derived and must stay private.
    target=Path(a.output)
    with target.open('x') as f:json.dump(result,f,allow_nan=False)

if __name__=='__main__':main()
