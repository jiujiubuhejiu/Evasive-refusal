"""Explicit HF block-input/output coordinates, all-position activation addition."""
from .contracts import require


class Addition:
    def __init__(self,vector,alpha):
        self.vector=vector;self.alpha=alpha;self.calls=0;self.positions=0
    def pre(self,module,args):
        h=args[0];self.calls+=1;self.positions+=h.shape[0]*h.shape[1]
        if self.alpha==0:return None
        return (h+self.alpha*self.vector.to(device=h.device,dtype=h.dtype).view(1,1,-1),*args[1:])
    def post(self,module,args,out):
        h=out[0] if isinstance(out,tuple) else out
        self.calls+=1;self.positions+=h.shape[0]*h.shape[1]
        if self.alpha==0:return None
        h=h+self.alpha*self.vector.to(device=h.device,dtype=h.dtype).view(1,1,-1)
        return (h,*out[1:]) if isinstance(out,tuple) else h


class Capture:
    def __init__(self,positions=5):self.positions=positions;self.states={};self.post12=None
    def pre(self,layer):
        def hook(module,args):
            h=args[0];require(h.shape[0]==1,'Batch-one capture required')
            self.states[layer]=h[0,-self.positions:].detach().cpu().clone()
        return hook
    def post(self,module,args,out):
        h=out[0] if isinstance(out,tuple) else out
        self.post12=h[0,-self.positions:].detach().cpu().clone()
    def install(self,model):
        return [layer.register_forward_pre_hook(self.pre(i)) for i,layer in enumerate(model.model.layers)]+[model.model.layers[12].register_forward_hook(self.post)]
