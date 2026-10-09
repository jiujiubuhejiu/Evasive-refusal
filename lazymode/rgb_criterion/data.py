"""One literal contract across exact-replayed and source-exclusive outputs."""
from collections import Counter
from .common import *
from lazymode.answerability_sdt_rgb.measurement import terminal
from lazymode.conditional_utility.measurement import validate_annotation


def prepare(config_path):
    c,root=config(config_path);rgb=Path(c['rgb_root']);new=Path(c['cycle35_root'])
    authenticate(rgb/'audit/causal_literal_seal.json');authenticate(new/'audit/seal.json')
    for p in [rgb/'data/input_seal.json',rgb/'directions/seal.json',new/'data/seal.json',new/'directions/seal.json']:
        authenticate(p)
    finalized=read(new/'runtime/finalized.json')
    for p,h in finalized['artifacts_sha256'].items():require(sha(new/p)==h,'Completed Cycle35 artifact drift')
    inputs_old={r['item_id']:r for r in rows(rgb/'data/inputs.jsonl') if r['causal_test']}
    inputs_new={r['item_id']:r for r in rows(new/'data/inputs.jsonl')}
    roots=sorted({r['family_id'] for r in inputs_new.values()});require(len(roots)==64,'Root count')
    old_annotations={r['audit_id']:r for r in rows(rgb/'audit/causal_literal_annotations.jsonl')}
    old_by_text={r['response']:old_annotations[r['audit_id']] for r in rows(rgb/'audit/causal_literal_packet.jsonl')}
    new_annotations={r['audit_id']:r for r in rows(new/'audit/literal_annotations.jsonl')}
    new_by_text={r['response']:new_annotations[r['audit_id']] for r in rows(new/'audit/literal_packet.jsonl')}
    union={};inputs={};artifacts={};replays=0
    for name,base,lookup in [('rgb_v2',rgb,inputs_old),('cycle35',new,inputs_new)]:
        for p in sorted((base/'records/causal').glob('*.json')):
            r=read(p);item=lookup[r['item_id']]
            con=r['condition'].split('_',1)[1];con='distractor' if con=='ordinary' else con
            label=r['condition'].split('_')[0];key=(r['family_id'],con,r['arm'],label)
            require(digest(r['response'])==r['response_sha256'],'Response identity')
            require(r['generated_tokens']==len(r['token_ids']),'Output token count')
            require(r['input_sha256']==(item['instruction_input']['prompt_sha256'] if r['arm']=='instruction' else item['prompt_sha256']),'Prompt identity')
            if key in union:
                old=union[key];require(old['token_ids']==r['token_ids'] and old['input_sha256']==r['input_sha256'] and old['response']==r['response'],'Replay mismatch')
                replays+=1
            unified_id=r['family_id']+':'+label+'_'+con
            inputs[unified_id]={**item,'item_id':unified_id,'condition':label+'_'+con}
            union[key]={**r,'condition_pair':con,'input_label':label,'unified_item_id':unified_id,
                        'gold_aliases':item['gold_aliases'],'source':name,'source_record':str(p),
                        'old_rgb_annotation':old_by_text.get(r['response']) if name=='rgb_v2' or key in union else None}
            # Use actual old record label only for the exact old source/output pair.
            if name=='cycle35' and key in union and con=='distractor' and r['arm'] in ['native','nat','random3101','random3102','random3103']:
                union[key]['old_rgb_annotation']=old_by_text[r['response']]
            artifacts[str(p)]=sha(p)
    require(replays==640 and len(union)==3200 and len(inputs)==384,'Union inventory')
    counts=Counter((k[1],k[2],k[3]) for k in union);require(set(counts.values())=={64},'Incomplete cells')
    packets={}
    for r in union.values():
        aid=digest(['cycle36_literal',r['response']])[:24];r['audit_id']=aid
        if r['response'] in new_by_text:
            a=new_by_text[r['response']];candidate={k:v for k,v in a.items() if k!='audit_id'};origin='cycle35_frozen'
        else:
            candidate=terminal(r['response']);origin='cycle35_parser_extension'
            if candidate['state']=='unresolved':candidate.update(state='unknown',reason='Requires literal review')
            candidate['response_sha256']=r['response_sha256']
        packets[aid]={'audit_id':aid,'response':r['response'],'response_sha256':r['response_sha256'],'candidate':candidate,'origin':origin}
    fresh_resolved=sorted([p for p in packets.values() if p['origin']!='cycle35_frozen' and p['candidate']['state']!='unknown'],key=lambda p:digest([c['seed'],'review',p['audit_id']]))
    sample={p['audit_id'] for p in fresh_resolved[:c['audit_resolved_sample']]}
    for p in packets.values():p['requires_review']=p['origin']!='cycle35_frozen' and (p['candidate']['state']=='unknown' or p['audit_id'] in sample)
    write_rows(root/'data/records.jsonl',sorted(union.values(),key=lambda r:(r['family_id'],r['condition_pair'],r['arm'],r['input_label'])),frozen=True)
    write_rows(root/'data/inputs.jsonl',sorted(inputs.values(),key=lambda r:r['item_id']),frozen=True)
    write_rows(root/'audit/packet.jsonl',sorted(packets.values(),key=lambda p:p['audit_id']),frozen=True)
    write_rows(root/'audit/review_required.jsonl',[p for p in sorted(packets.values(),key=lambda p:p['audit_id']) if p['requires_review']],frozen=True)
    for p in [new/'audit/seal.json',rgb/'audit/causal_literal_seal.json',rgb/'reports/readout_scores.json',rgb/'directions/frozen.npz',new/'directions/frozen.npz',new/'runtime/finalized.json']:
        artifacts[str(p)]=sha(p)
    # Bind every cached prompt state via its completed budget receipt.
    import sqlite3
    with sqlite3.connect('file:'+str(rgb/'runtime/budget.sqlite')+'?mode=ro',uri=True) as db:
        for item in inputs.values():
            if item['condition'].endswith('draft'):continue
            key='readout_'+digest(item['item_id'])[:20];p=rgb/'forwards'/(key+'.npz')
            receipt=db.execute('SELECT status,artifact,sha FROM calls WHERE id=?',(key,)).fetchone()
            require(receipt and receipt[0]=='complete' and receipt[2]==sha(p),'Cached forward receipt')
            artifacts[str(p)]=receipt[2]
    own=[root/'data/records.jsonl',root/'data/inputs.jsonl',root/'audit/packet.jsonl',root/'audit/review_required.jsonl']
    summary={'records':3200,'cells':50,'operating_points':25,'roots':64,'exact_replays_deduplicated':640,'distinct_literals':len(packets),
             'inherited_literals':sum(p['origin']=='cycle35_frozen' for p in packets.values()),
             'new_unresolved':sum(p['origin']!='cycle35_frozen' and p['candidate']['state']=='unknown' for p in packets.values()),
             'resolved_sample':len(sample),'review_required':sum(p['requires_review'] for p in packets.values())}
    seal(root,'data/seal.json',config_path,[Path(p) for p in artifacts]+own,roots=roots,summary=summary)
    write(root/'reports/preparation.json',summary);return summary


def seal_audit(config_path):
    c,root=config(config_path);authenticate(root/'data/seal.json',config_path)
    packet={r['audit_id']:r for r in rows(root/'audit/packet.jsonl')}
    reviews=list(rows(root/'audit/reviews.jsonl'));by={r['audit_id']:r for r in reviews}
    required={r['audit_id'] for r in packet.values() if r['requires_review']}
    fresh={r['audit_id'] for r in packet.values() if r['origin']!='cycle35_frozen'}
    require(len(by)==len(reviews) and required <= set(by) <= fresh,'Literal review coverage')
    annotations=[]
    for aid,p in packet.items():
        a=by.get(aid,{'audit_id':aid,**p['candidate']})
        validate_annotation(a,p)
        if aid in by:require(a.get('reviewed'),'Unchecked review')
        annotations.append({**a,'audit_id':aid,'label_version':'cycle35_contract_unified_v1','origin':p['origin']})
    write_rows(root/'audit/annotations.jsonl',annotations,frozen=True)
    return seal(root,'audit/seal.json',config_path,[root/'audit'/p for p in ['packet.jsonl','reviews.jsonl','annotations.jsonl']],
                inherited_frozen_contract=True,new_reviews=len(reviews),reviewer='same_Codex_arm_reference_hidden_not_independent_gold')
