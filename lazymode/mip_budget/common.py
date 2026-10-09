from pathlib import Path
from lazymode.evidence_steering.contracts import *
from lazymode.prefix_value_v2 import question_key

CONFIG='configs/mip_budget_p4.json'


def config(path=CONFIG):
    c=read(path);require(c['track']=='P4-MiP-deadline' and c['cycle']==38,'Wrong track')
    require(c['controls']==[198,151668,271] and c['checkpoint']==512 and c['forced_full_limit']==1539,'F changed')
    require(c['model']['max_new_tokens']==16384 and not c['secondary_original_prompt_arm'],'Scope changed')
    parent=read(c['parent_config'])
    require(c['generation']==parent['generation'] and c['thinking']==parent['thinking'],'P1 sampling/phase drift')
    require(all(c['model'][k]==parent['model'][k] for k in ['snapshot','dtype','attention','answer_tokens','context_limit']),'P1 subject drift')
    require(c['prompt_suffix']==parent['prompt_suffix']+'\nIf the problem does not provide enough information to determine a unique answer, state that directly and do not guess.','Prompt drift')
    return c,Path(c['root'])


def seal(root,name,path,files,**extra):
    m={'config_sha256':sha(path),'artifacts':{str(p):sha(p) for p in files},**extra}
    immutable(root/name,m);return m


def authenticate(path,config_path=None):
    m=read(path)
    if config_path:require(m['config_sha256']==sha(config_path),'Config changed')
    for p,h in m.get('artifacts',{}).items():require(sha(p)==h,'Artifact drift '+p)
    for p,h in m.get('code_sha256',{}).items():require(sha(p)==h,'Stage code drift '+p)
    return m


def identity(names):
    paths=[Path('lazymode/mip_budget')/(s+'.py') for s in names]
    paths += [Path('lazymode/evidence_steering/contracts.py'),Path('lazymode/prefix_value_v2.py')]
    return {str(p):sha(p) for p in paths}
