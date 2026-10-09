"""Gold-blind literal review of the short probe outputs; strict Cycle35 aliases."""
from .common import *
from lazymode.answerability_sdt_rgb.measurement import terminal
from lazymode.conditional_utility.measurement import validate_annotation


def packet(path):
    c,root=config(path);authenticate(root/'probes/seal.json',path)
    unique={};mapping=[]
    for item in rows(root/'data/inputs.jsonl'):
        rec=read(root/'probes'/(item['key']+'.json'));text=rec['raw_text'];aid=digest(['cycle37_probe_literal',text])[:24]
        candidate=terminal(text)
        if candidate['state']=='unresolved':candidate.update(state='unknown',reason='Short forced answer requires literal review; no FINAL field assumed.')
        unique[aid]={'audit_id':aid,'response':text,'response_sha256':digest(text),'candidate':candidate}
        mapping.append({'item_id':item['item_id'],'audit_id':aid})
    write_rows(root/'audit/packet.jsonl',sorted(unique.values(),key=lambda x:x['audit_id']),frozen=True)
    write_rows(root/'audit/mapping.jsonl',mapping,frozen=True)
    return {'probes':192,'distinct_literals':len(unique),'review_all':True}


def seal_audit(path):
    c,root=config(path);packets={p['audit_id']:p for p in rows(root/'audit/packet.jsonl')}
    rev=list(rows(root/'audit/reviews.jsonl'));require(len(rev)==len(packets)==len({x['audit_id'] for x in rev}),'Review coverage')
    for a in rev:
        require(a['audit_id'] in packets and a.get('reviewed'),'Missing literal review')
        validate_annotation(a,packets[a['audit_id']])
    return seal(root,'audit/seal.json',path,[root/'audit'/x for x in ['packet.jsonl','mapping.jsonl','reviews.jsonl']],
                reviewer='same_Codex_arm_reference_hidden_not_independent_gold',new_labels=len(rev),contract='Cycle35 literal spans and strict aliases')
