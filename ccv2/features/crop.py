"""One deterministic native-first crop fallback; unchanged downstream original geometry."""
import numpy as np


def crop_bounds(width,height):
    if width<2 or height<2:raise ValueError('Invalid image dimensions')
    x0,y0,x1,y1=int(.20*width),int(.02*height),int(.80*width),int(.60*height)
    if not (0<=x0<x1<=width and 0<=y0<y1<=height):raise ValueError('Empty crop')
    return x0,y0,x1,y1


def to_original(points,width,height,bounds):
    a=np.asarray(points,dtype=float)
    if a.shape!=(478,3) or not np.isfinite(a).all():raise ValueError('Invalid detector landmarks')
    x0,y0,x1,y1=bounds
    if not (0<=x0<x1<=width and 0<=y0<y1<=height):raise ValueError('Invalid original/crop geometry')
    b=a.copy()
    b[:,0]=(x0+a[:,0]*(x1-x0))/width
    b[:,1]=(y0+a[:,1]*(y1-y0))/height
    # z is a weak-perspective detector output, not metric depth. Neither eye-v2 nor ArmC uses it.
    b[:,2]=a[:,2]*(x1-x0)/width
    return b.tolist()


class CropAssisted:
    def __init__(self,model,backend):
        self.model,self.backend=model,backend
        self.native=None;self.roi=None;self.last=None
    def __enter__(self):
        self.native=self.backend(self.model).__enter__()
        return self
    def detect(self,rgb,timestamp):
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('RGB uint8 required')
        points=self.native.detect(rgb,timestamp)
        h,w=rgb.shape[:2]
        if points is not None:
            self.last=dict(route='native',original_width=w,original_height=h)
            return points
        bounds=crop_bounds(w,h);x0,y0,x1,y1=bounds
        if self.roi is None:self.roi=self.backend(self.model).__enter__()
        points=self.roi.detect(np.ascontiguousarray(rgb[y0:y1,x0:x1]),timestamp)
        self.last=dict(route='crop' if points is not None else 'missing',bounds=list(bounds),original_width=w,original_height=h)
        return None if points is None else to_original(points,w,h,bounds)
    def __exit__(self,*args):
        if self.roi is not None:self.roi.__exit__(*args)
        if self.native is not None:self.native.__exit__(*args)
