import math
from ccv2.features.motion import aggregate
def require(ok,message):
    if not ok: raise ValueError(message)
def hindi_observations(path,index,media,science,extract):
    """Stage11 observations with the previously established native-first Hindi ROI.

    Geometry, per-feature gates, derivatives, cadence and aggregation are unchanged.
    Each window owns fresh native and lazy ROI VIDEO trackers.
    """
    import mediapipe as mp
    import numpy as np
    from ccv2.features import crop
    eyes,solver,model,heldout,asset=science
    options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(asset)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1)
    result=[];command=None;last_ms=-1;roi=None
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        try:
            for rgb,t,pts,tb,command in extract.decoded_frames(path,index*5.,media):
                millis=round((t-index*5.)*1000);require(millis>last_ms,'Detector timestamp');last_ms=millis
                detected=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),millis)
                points=None;route='native'
                if detected.face_landmarks:points=[[p.x,p.y,p.z] for p in detected.face_landmarks[0]]
                else:
                    h,w=rgb.shape[:2];bounds=crop.crop_bounds(w,h);x0,y0,x1,y1=bounds
                    if roi is None:roi=mp.tasks.vision.FaceLandmarker.create_from_options(options)
                    detected=roi.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb[y0:y1,x0:x1])),millis)
                    if detected.face_landmarks:
                        points=crop.to_original([[p.x,p.y,p.z] for p in detected.face_landmarks[0]],w,h,bounds);route='crop'
                    else:route='missing'
                vals=[0.]*9;valid=[False]*9;flags=[]
                if points is not None and len(points)>=478 and all(math.isfinite(x) for p in points for x in p):
                    for offset,eye in [(0,'right'),(3,'left')]:
                        features,ff,_=eyes.eye_features(points,eye,rgb.shape[1],rgb.shape[0]);flags.extend(ff)
                        for k,name in enumerate(('ear','iris_x','iris_y')):
                            value=features[f'{eye}_{name}']
                            if math.isfinite(value):vals[offset+k]=value;valid[offset+k]=True
                    head,_=solver.fit_frame(points,rgb.shape[1],rgb.shape[0],'C',model,heldout);flags.extend(head['quality_flags'].split(';'))
                    if head['pose_valid']:
                        for j,name in enumerate(('pitch_deg','yaw_deg','roll_deg'),6):vals[j]=head[name];valid[j]=math.isfinite(head[name])
                result.append(dict(t=t,pts=pts,time_base=tb,values=vals,valid=valid,detected=points is not None,quality_flags=[f for f in flags if f],detection_route=route))
        finally:
            if roi is not None:roi.close()
    deltas=sorted(b['t']-a['t'] for a,b in zip(result,result[1:]));cadence=deltas[len(deltas)//2] if deltas else 1/min(30.,media['native_avg_fps'])
    agg=extract.aggregate(result,index*5.,cadence)
    return dict(window_index=index,start_seconds=index*5,values=agg['values'],validity=agg['validity'],observations=result,diagnostics=agg['diagnostics'],decode_command=command,selected_pts_median_fps=1/cadence)
