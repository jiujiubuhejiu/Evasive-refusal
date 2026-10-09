"""Immutable input/output contracts for the retrospective RGB criterion study."""
from pathlib import Path
from lazymode.evidence_steering.contracts import *
from lazymode.answerability_sdt_rgb.contracts import authenticate
from lazymode.answerability_sdt.contracts import cache_snapshot

CONDITIONS = ['neutral', 'distractor', 'draft']
ARMS = ['native','progress','opposite','nat','unans12','unans_selected_raw','random3101','random3102','random3103','instruction']

def config(path):
    c=read(path);require(c['track']=='rgb_criterion_cycle36','Wrong track')
    require(c['budget']['subject_generation_call_ceiling']==0,'No generation authorized')
    return c,Path(c['output_root'])

def code_identity():
    files=list(Path('lazymode/rgb_criterion').glob('*.py'))
    files += [Path('lazymode/answerability_sdt_rgb',n+'.py') for n in ['control','budget','measurement','contracts']]
    files += [Path('lazymode/evidence_steering/contracts.py'),Path('lazymode/conditional_utility/measurement.py')]
    return {str(p):sha(p) for p in sorted(files)}

def seal(root,name,config_path,files,**kw):
    x={'config_sha256':sha(config_path),'artifacts':{str(p):sha(p) for p in files},**kw}
    immutable(root/name,x);return x
