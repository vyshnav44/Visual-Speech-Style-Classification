import math
from ccv2.features.decoder import decoded_frames
from ccv2.features.motion import aggregate
def observations(path,index,media,science):
    import mediapipe as mp
    eyes,solver,model,heldout,asset=science
    options=mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1)
    result=[];command=None;last_ms=-1
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for rgb,t,pts,tb,command in decoded_frames(path,index*5.,media):
            millis=round((t-index*5.)*1000)
            if millis<=last_ms:raise ValueError('Non-increasing detector timestamp')
            last_ms=millis
            detected=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),millis)
            vals=[0.]*9;valid=[False]*9;flags=[]
            if detected.face_landmarks:
                points=[[p.x,p.y,p.z] for p in detected.face_landmarks[0]]
                # Use exactly the established eye-relative coordinate conventions/gates.
                if len(points)>=478 and all(math.isfinite(x) for p in points for x in p):
                    for offset,eye in [(0,'right'),(3,'left')]:
                        features,ff,_=eyes.eye_features(points,eye,rgb.shape[1],rgb.shape[0]);flags.extend(ff)
                        for k,name in enumerate(('ear','iris_x','iris_y')):
                            value=features[f'{eye}_{name}']
                            if math.isfinite(value):vals[offset+k]=value;valid[offset+k]=True
                    head,_=solver.fit_frame(points,rgb.shape[1],rgb.shape[0],'C',model,heldout)
                    flags.extend(head['quality_flags'].split(';'))
                    if head['pose_valid']:
                        for j,name in enumerate(('pitch_deg','yaw_deg','roll_deg'),6):
                            vals[j]=head[name];valid[j]=math.isfinite(head[name])
            result.append(dict(t=t,pts=pts,time_base=tb,values=vals,valid=valid,
                               detected=bool(detected.face_landmarks),quality_flags=[f for f in flags if f]))
    times=[o['t'] for o in result]
    deltas=sorted(b-a for a,b in zip(times,times[1:]))
    observed_cadence=deltas[len(deltas)//2] if deltas else 1/min(30.,media['native_avg_fps'])
    # Observed selected-frame median cadence is used only for gap QC, never a feature.
    agg=aggregate(result,index*5.,observed_cadence)
    return dict(window_index=index,start_seconds=index*5,values=agg['values'],validity=agg['validity'],
                observations=result,diagnostics=agg['diagnostics'],decode_command=command,
                selected_pts_median_fps=1/observed_cadence)
