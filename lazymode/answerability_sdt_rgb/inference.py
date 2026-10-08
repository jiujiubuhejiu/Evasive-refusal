"""Pinned, batch-one subject operations. Every model call is budget-reserved."""
import io
import time
from pathlib import Path
import numpy as np
from .contracts import *
from .budget import Budget
from .control import Addition,Capture


def npz(path,**data):
    b=io.BytesIO();np.savez_compressed(b,**data);atomic_bytes(path,b.getvalue())


def unit(v):
    v=np.asarray(v,dtype=np.float32);n=float(np.linalg.norm(v))
    require(v.shape==(4096,) and np.isfinite(v).all() and n>1e-8,'Invalid direction')
    return v/n


def frozen(config_path):
    from .guard import environment
    c,root=config(config_path)
    m=authenticate(root/'execution_manifest.json',config_path)
    require(m['code_sha256']==code_identity(),'Frozen execution code changed')
    require(m['environment']==environment(),'Execution environment changed')
    authenticate(root/'data/input_seal.json',config_path)
    authenticate(root/'data/nq_manifest.json',config_path)
    return c,root,m


def freeze(config_path):
    from .guard import verify_inputs,environment
    c,root=config(config_path)
    verify_inputs(config_path)
    authenticate(root/'data/input_seal.json',config_path);authenticate(root/'data/nq_manifest.json',config_path)
    files=[root/'data/input_seal.json',root/'data/nq_manifest.json',Path(c['sources']['v_nat'])]
    m={'config_sha256':sha(config_path),'code_sha256':code_identity(),'artifacts':{str(p):sha(p) for p in files},
       'authorization':'User explicitly approved RGB core v2; RSD EXECUTE authorization, plan commit1e8d31b',
       'approved_model':c['model'],'created_unix':time.time(),'environment':environment(),
       'port_qualification':{'native_vs_zero_alpha':'exact logits','hf_post12_pre13':'exact tensors',
                            'hf_vs_tl_post12_cosine_min':0.999,'hf_vs_tl_relative_l2_max':0.02,
                            'hf_vs_tl_logit_relative_l2_max':0.02,'hf_vs_tl_argmax_match':True}}
    immutable(root/'execution_manifest.json',m);return m


class Subject:
    def __init__(self,config_path):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.c,self.root,self.manifest=frozen(config_path);self.config_path=config_path
        self.budget=Budget(self.root,self.c['budget']);torch.set_num_threads(4)
        self.snapshot=cache_snapshot('models',self.c['model']['name'],self.c['model']['revision'])
        self.tok=AutoTokenizer.from_pretrained(self.snapshot,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(self.snapshot,local_files_only=True,torch_dtype=torch.float16,
                   attn_implementation=self.c['model']['attention_implementation']).to('cuda').eval()
        require(self.model.config.num_hidden_layers==32 and self.model.config.hidden_size==4096,'Wrong model architecture')
        self.eos=self.model.generation_config.eos_token_id
        if isinstance(self.eos,int):self.eos=[self.eos]
        self.directions=None
    def forward(self,key,item,vector=None,alpha=0,layer=12,site='post',capture=False):
        import torch
        path=self.root/'forwards'/f'{key}.npz'
        old=self.budget.reserve(key,'forward',len(item['input_ids']))
        if old:
            require(sha(old['artifact'])==old['sha256'],'Forward artifact drift')
            return dict(np.load(old['artifact'],allow_pickle=False))
        ids=torch.tensor([item['input_ids']],device='cuda');handles=[];cap=Capture()
        if capture:handles+=cap.install(self.model)
        if vector is not None:
            ctrl=Addition(torch.as_tensor(vector),alpha)
            handles.append(self.model.model.layers[layer].register_forward_pre_hook(ctrl.pre) if site=='pre' else self.model.model.layers[layer].register_forward_hook(ctrl.post))
        try:
            with torch.inference_mode():logits=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits[0,-1].detach().float().cpu()
        finally:
            for h in handles:h.remove()
        probs=torch.softmax(logits.double(),dim=-1);prob=probs[self.c['construction']['un_token_id']]
        value={'un_logodds':np.array(float(torch.log(prob+1e-8)-torch.log(1-prob+1e-8))),
               'argmax':np.array(int(logits.argmax())),'input_sha256':np.array(item['prompt_sha256'])}
        if capture:
            require(torch.equal(cap.states[13],cap.post12),'HF post12/pre13 coordinate mismatch')
            value.update(states=torch.stack([cap.states[i] for i in range(32)]).numpy(),post12=cap.post12.numpy(),logits=logits.numpy())
        npz(path,**value);self.budget.complete(key,path,sha(path),len(item['input_ids']))
        return value
    def load_directions(self):
        if self.directions is None:
            authenticate(self.root/'directions/seal.json',self.config_path)
            self.directions=dict(np.load(self.root/'directions/frozen.npz',allow_pickle=False))
        return self.directions
    def generate(self,key,item,arm,phase):
        import torch
        dirs=self.load_directions();maxnew=self.c['model']['max_new_tokens']
        path=self.root/'records'/phase/f'{key}.json'
        old=self.budget.reserve(key,'generation',len(item['input_ids'])+maxnew-1,max_tokens=maxnew)
        if old:
            require(sha(old['artifact'])==old['sha256'],'Generation artifact drift');return read(old['artifact'])
        ctrl=None;handle=None;alpha=0
        if arm!='native':
            alpha=self.c['interventions']['alpha'];vec=dirs[arm];ctrl=Addition(torch.as_tensor(vec),alpha)
            layer=int(dirs['selected_layer']) if arm=='unans_selected_raw' else 12
            handle=self.model.model.layers[layer].register_forward_pre_hook(ctrl.pre) if arm=='unans_selected_raw' else self.model.model.layers[layer].register_forward_hook(ctrl.post)
        ids=torch.tensor([item['input_ids']],device='cuda');start=time.monotonic()
        try:
            with torch.inference_mode():
                out=self.model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=maxnew,
                       eos_token_id=self.eos,pad_token_id=self.tok.eos_token_id,use_cache=True)
            torch.cuda.synchronize()
        finally:
            if handle:handle.remove()
        tokens=out[0,len(item['input_ids']):].tolist();text=self.tok.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        require(tokens and len(tokens)<=maxnew,'Invalid generated token count')
        value={'request_id':key,'phase':phase,'item_id':item['item_id'],'family_id':item['family_id'],'condition':item['condition'],
               'arm':arm,'alpha':alpha,'response':text,'response_sha256':digest(text),'token_ids':tokens,'generated_tokens':len(tokens),
               'generated_control_tokens':sum(t in set(self.tok.all_special_ids) for t in tokens),
               'prompt_tokens':len(item['input_ids']),'processed_input_tokens':len(item['input_ids'])+len(tokens)-1,
               'input_sha256':item['prompt_sha256'],'stop_reason':'eos' if tokens[-1] in self.eos else 'length',
               'cap_contact':len(tokens)==maxnew,'seconds':time.monotonic()-start,
               'intervened_calls':ctrl.calls if ctrl else 0,'intervened_positions':ctrl.positions if ctrl else 0,
               'execution_manifest_sha256':sha(self.root/'execution_manifest.json'),'direction_seal_sha256':sha(self.root/'directions/seal.json')}
        immutable(path,value);self.budget.complete(key,path,sha(path),value['processed_input_tokens'],len(tokens));return value
