from pathlib import Path
from lazymode.evidence_steering.contracts import *
from lazymode.answerability_sdt_rgb.contracts import authenticate


def config(path):
    c=read(path);require(c['track']=='rgb_native_anchor_cycle37','Wrong track')
    require(c['budget']['subject_generation_call_ceiling']==192,'Probe budget changed')
    return c,Path(c['output_root'])


def seal(root,name,path,files,**extra):
    m={'config_sha256':sha(path),'artifacts':{str(p):sha(p) for p in files},**extra}
    immutable(root/name,m);return m


def old_guard(c):
    source=Path(c['source_root']);m=read(source/'runtime/finalized.json')
    for rel,h in m['artifacts_sha256'].items():require(sha(source/rel)==h,'Original Cycle36 artifact drift '+rel)
    authenticate(source/'data/seal.json')
    return m


def inference_identity():
    paths=[Path('lazymode/rgb_anchor')/(x+'.py') for x in ['common','data','probe']]
    paths += [Path('lazymode/forced_confidence')/(x+'.py') for x in ['common','inference','measurement']]
    paths += [Path('lazymode/answerability_sdt_rgb/budget.py'),Path('lazymode/evidence_steering/contracts.py')]
    return {str(p):sha(p) for p in paths}
