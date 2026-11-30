"""Portable file-based inference; no recording, service or model fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from ccv2.contracts import BASE_FEATURES, NEW_FEATURES, CHANNELS, LABELS, THRESHOLD

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def checked_assets(directory, family, seed):
    directory=Path(directory)
    manifest=json.loads((ROOT/'assets/MANIFEST.json').read_text())
    key=f'{family}_seed{seed}'
    if key not in manifest['models']: raise ValueError('Unregistered model family or seed')
    item=manifest['models'][key]
    names=[item['weights'],item['normalizer']]
    if family=='enhanced': names.append('motion_normalizer.json')
    for name in names:
        p=directory/name
        if not p.is_file(): raise FileNotFoundError('Required model asset unavailable: '+name)
        if digest(p)!=manifest['files'][name]['sha256']:raise ValueError('Model asset hash mismatch: '+name)
    return item

def pack_features(record, original, motion=None):
    """Frozen float32 normalization; invalid values become zero after scaling."""
    import torch
    if original['features']!=list(BASE_FEATURES):raise ValueError('Original feature order mismatch')
    selected=record['selected']
    if not selected:return torch.zeros(1,4,25,51 if motion else 19,dtype=torch.float32)
    if len(selected)!=4 or sorted(set(selected))!=selected:raise ValueError('Four distinct chronological windows required')
    v=torch.tensor(record['values'],dtype=torch.float32)
    raw_mask=torch.tensor(record['validity']);raw_support=torch.tensor(record['support'])
    if not ((raw_mask==0)|(raw_mask==1)).all() or not ((raw_support==0)|(raw_support==1)).all():raise ValueError('Nonbinary validity/support')
    m=raw_mask.bool();s=raw_support.bool()
    if v.shape!=(4,25,9) or m.shape!=v.shape or s.shape!=(4,25):raise ValueError('Base input dimensions')
    # Every selected research window has full support and >=20 complete frames.
    if not s.all() or (m.all(-1).sum(-1)<20).any():raise ValueError('Selected windows fail strict20 eligibility')
    if not torch.isfinite(v[m]).all():raise ValueError('Nonfinite valid feature')
    mean=torch.tensor(original['mean'],dtype=torch.float32);scale=torch.tensor(original['scale'],dtype=torch.float32)
    if mean.shape!=(9,) or scale.shape!=(9,) or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale<=0).any():raise ValueError('Invalid original normalization')
    norm=((v.masked_fill(~m,0)-mean)/scale).masked_fill(~m,0)
    x=torch.cat((norm,m.float(),s[...,None].float()),-1)
    if motion:
        if motion['features']!=list(NEW_FEATURES) or record['motion_features']!=list(NEW_FEATURES):raise ValueError('Motion feature ordering')
        values=torch.tensor(record['motion_values'],dtype=torch.float32);raw_mask=torch.tensor(record['motion_validity'])
        if not ((raw_mask==0)|(raw_mask==1)).all():raise ValueError('Nonbinary motion validity')
        mask=raw_mask.bool()
        if values.shape!=(4,25,16) or mask.shape!=values.shape:raise ValueError('Motion input dimensions')
        if (mask&~s[...,None]).any() or not torch.isfinite(values[mask]).all():raise ValueError('Motion validity')
        mean=torch.tensor(motion['mean'],dtype=torch.float32);scale=torch.tensor(motion['scale'],dtype=torch.float32)
        if mean.shape!=(16,) or scale.shape!=(16,) or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale<=0).any():raise ValueError('Invalid motion normalization')
        norm=((values.masked_fill(~mask,0)-mean)/scale).masked_fill(~mask,0)
        x=torch.cat((x,norm,mask.float()),-1)
    if not torch.isfinite(x).all():raise ValueError('Nonfinite packed input')
    return x[None]

def unavailable(reason, status='abstained', **metadata):
    return dict(classification=None,model_probability=None,eligible=False,reason=reason,status=status,
                probability_label='scripted',threshold=THRESHOLD,probability_is_calibrated=False,**metadata)

def predict_features(record, asset_dir='assets/imported', family='enhanced', seed=1729):
    """Predict from unnormalized frozen features. Raises on corrupt inputs/assets."""
    if family not in ('historical','reference','enhanced'):raise ValueError('Unknown family')
    meta=dict(model_family=family,seed=seed,selected_windows=record.get('selected',[]),
              preprocessing=record.get('preprocessing','archived_frozen_features'))
    if not record.get('selected'):return unavailable(record.get('reason') or 'insufficient_eligible_windows',**meta)
    import torch
    item=checked_assets(asset_dir,family,seed)
    root=Path(asset_dir)
    original=json.loads((root/item['normalizer']).read_text())
    motion=json.loads((root/'motion_normalizer.json').read_text()) if family=='enhanced' else None
    x=pack_features(record,original,motion)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if family=='historical':
        from ccv2.models.historical import HierarchicalTemporalTransformer
        model=HierarchicalTemporalTransformer()
    else:
        from ccv2.models.motion import MotionTransformer
        model=MotionTransformer(enhanced=family=='enhanced')
    state=torch.load(root/item['weights'],map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True);model.eval()
    with torch.inference_mode():
        logits,abstain=model(x[...,:9],x[...,9:18].bool(),x[...,18].bool()) if family=='historical' else model(x)
    if bool(abstain[0]):return unavailable('no_usable_window',**meta)
    probability=float(logits.sigmoid()[0])
    if not 0<=probability<=1:raise ValueError('Invalid model probability')
    return dict(classification=LABELS[int(probability>=THRESHOLD)],model_probability=probability,
                probability_label='scripted',threshold=THRESHOLD,probability_is_calibrated=False,
                eligible=True,reason=None,status='predicted',**meta)

def predict_video(video_path, *, asset_dir='assets/imported', family='enhanced', seed=1729,
                  subject_key, recording_key, extract_python=None, preprocessing='native_full_frame'):
    """Backend integration function. A complete local video is required.

    Use stable opaque keys; they participate in the frozen hash window rule.
    Extraction runs in a child process so MediaPipe and Torch may use separate
    Python environments. No image, landmark or result cache is retained.
    """
    if not subject_key or not recording_key:raise ValueError('Stable subject and recording keys are required')
    meta=dict(model_family=family,seed=seed,selected_windows=[],preprocessing=preprocessing)
    if not Path(video_path).is_file():return unavailable('video_not_found',status='error',**meta)
    try:
        checked_assets(asset_dir,family,seed)
        with tempfile.TemporaryDirectory(prefix='ccv2_inference_') as td:
            target=Path(td)/'features.json'
            command=[extract_python or os.environ.get('CCV2_EXTRACT_PYTHON',sys.executable),'-B','-m','ccv2.video',
                     str(Path(video_path).resolve()),'--output',str(target),'--asset-dir',str(Path(asset_dir).resolve()),
                     '--subject-key',subject_key,'--recording-key',recording_key,'--preprocessing',preprocessing]
            if family=='enhanced':command+=['--motion']
            proc=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=600)
            if proc.returncode or not target.exists():return unavailable('feature_extraction_failed; check decoder/runtime dependencies and input quality',status='error',**meta)
            record=json.loads(target.read_text())
        return predict_features(record,asset_dir,family,seed)
    except (FileNotFoundError,ValueError,RuntimeError,subprocess.SubprocessError,OSError) as exc:
        # No caller paths, raw subprocess logs or recording identity in returned errors.
        code='asset_unavailable_or_incompatible' if isinstance(exc,FileNotFoundError) else 'inference_failed: '+type(exc).__name__
        return unavailable(code,status='error',**meta)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--video');group.add_argument('--features')
    p.add_argument('--asset-dir',default='assets/imported');p.add_argument('--family',choices=['historical','reference','enhanced'],default='enhanced')
    p.add_argument('--seed',type=int,choices=[1729,2718,31415],default=1729)
    p.add_argument('--subject-key');p.add_argument('--recording-key');p.add_argument('--extract-python')
    p.add_argument('--preprocessing',choices=['native_full_frame','historical_native_first_crop'],default='native_full_frame')
    a=p.parse_args()
    if a.video and (not a.subject_key or not a.recording_key):p.error('--video requires --subject-key and --recording-key')
    if a.features:
        try:result=predict_features(json.loads(Path(a.features).read_text()),a.asset_dir,a.family,a.seed)
        except (OSError,ValueError,RuntimeError,KeyError) as exc:result=unavailable('feature_or_asset_error: '+type(exc).__name__,status='error')
    else:result=predict_video(a.video,asset_dir=a.asset_dir,family=a.family,seed=a.seed,subject_key=a.subject_key,recording_key=a.recording_key,extract_python=a.extract_python,preprocessing=a.preprocessing)
    print(json.dumps(result,allow_nan=False,sort_keys=True))
    return 2 if result['status']=='error' else 0

if __name__=='__main__':raise SystemExit(main())
