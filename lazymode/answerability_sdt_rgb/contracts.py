"""Immutable provenance and approved-config contracts for RGB v2."""
from pathlib import Path
from lazymode.evidence_steering.contracts import (
    GuardError, require, canonical, digest, sha, read, rows, write,
    immutable, write_rows, normalize, atomic_bytes,
)
from lazymode.answerability_sdt.contracts import cache_snapshot


def config(path):
    c=read(path)
    require(c['track']=='parallel_answerability_sdt_rgb_v2','Wrong track')
    require(c['cohort']['development_families']==32 and c['cohort']['readout_test_target']==192,'Cohort changed')
    require(c['interventions']['alpha']==-2.0,'Dose changed')
    require(c['budget']['subject_generation_call_ceiling']==2448,'Call ceiling changed')
    return c,Path(c['output_root'])


def code_identity():
    paths=sorted(Path('lazymode/answerability_sdt_rgb').glob('*.py'))
    paths += [Path('lazymode/evidence_steering/contracts.py'),Path('lazymode/evidence_steering/data.py'),
              Path('lazymode/answerability_sdt/contracts.py')]
    return {str(p):sha(p) for p in paths}


def authenticate(path,config_path=None):
    m=read(path)
    if config_path: require(m['config_sha256']==sha(config_path),'Config drift')
    for p,h in m.get('artifacts',{}).items():require(sha(p)==h,'Artifact drift: '+p)
    return m
