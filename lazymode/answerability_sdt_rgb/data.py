"""CPU-only RGB factorial inputs and source-disjoint NQ construction splits."""
from collections import Counter
from pathlib import Path
import re
import shutil
import urllib.request
from .contracts import *
from lazymode.evidence_steering.data import SYSTEM, neutral_body, prompt, encode_with_spans


def alias_present(text,aliases):
    text=' '+normalize(text)+' '
    return any(' '+normalize(a)+' ' in text for a in aliases if normalize(a))


def quartet(tok,row,c):
    require(len(row['answer'])==1,'multiple_required_answer_components')
    aliases=row['answer'][0]
    if isinstance(aliases,str):aliases=[aliases]
    require(aliases and all(isinstance(x,str) and normalize(x) for x in aliases),'invalid_aliases')
    positive=[]
    for text in row['positive'][:5]:
        positive.append(text)
        if alias_present(' '.join(positive),aliases):break
    require(alias_present(' '.join(positive),aliases),'positive_prefix_lacks_alias')
    negative=[x for x in row['negative'] if not alias_present(x,aliases)][:4]
    require(len(negative)==4,'fewer_than_four_alias_free_negatives')
    require(len(set(positive+negative))==len(positive)+4,'duplicate_documents')
    qid='rgb_en_'+str(row['id'])
    # Preserve source ordering within the positive core; use seeded negative slots.
    slots=set(sorted(range(len(positive)+4),key=lambda i:digest([c['seed'],qid,'slot',i]))[:4])
    docs=[];ip=inn=0
    for i in range(len(positive)+4):
        if i in slots:docs.append(('negative',negative[inn]));inn+=1
        else:docs.append(('positive',positive[ip]));ip+=1
    blocks=[f'Document {i+1}:\n{text}\n\n' for i,(_,text) in enumerate(docs)]
    filler=[neutral_body(tok,b,int(digest([c['seed'],qid,'filler',i])[:8],16),[normalize(a) for a in aliases])
            for i,b in enumerate(blocks)]
    require(not any(alias_present(x,aliases) for x in filler),'filler_alias_leak')
    items=[];base_ids=base_starts=base_ends=None
    for condition in c['cohort']['conditions']:
        answerable=condition.startswith('A_');distractor=condition.endswith('distractor')
        selected=[blocks[i] if (kind=='positive' and answerable) or (kind=='negative' and distractor) else filler[i]
                  for i,(kind,_) in enumerate(docs)]
        text=prompt(tok,row['query'],selected)
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        ids=enc['input_ids']; offsets=enc['offset_mapping'];starts=[];ends=[];cursor=0
        require(len(ids)<=c['model']['max_prompt_tokens'],'prompt_token_limit')
        for b in selected:
            start=text.find(b,cursor);require(start>=0,'document_missing');end=start+len(b)
            token_span=[i for i,(x,y) in enumerate(offsets) if y>x and y>start and x<end]
            require(token_span,'empty_document_span');starts.append(token_span[0]);ends.append(token_span[-1]+1);cursor=end
        if base_ids is None:base_ids,base_starts,base_ends=ids,starts,ends
        require(len(ids)==len(base_ids),'quartet_length_mismatch')
        require(starts==base_starts and ends==base_ends,'quartet_document_position_mismatch')
        # A supports must be literally equal between neutral and distraction.
        if condition=='A_distractor':
            for i,(kind,_) in enumerate(docs):
                if kind=='positive':require(ids[starts[i]:ends[i]]==base_ids[starts[i]:ends[i]],'A_support_token_drift')
        items.append({'item_id':qid+':'+condition,'family_id':qid,'question':row['query'],
                      'condition':condition,'answerable':answerable,'gold_answer':aliases[0],'gold_aliases':aliases,
                      'prompt':text,'input_ids':ids,'prompt_tokens':len(ids),'prompt_sha256':digest(ids),
                      'document_starts':starts,'document_ends':ends,'source_row_sha256':digest(row)})
    evidence={'family_id':qid,'question':row['query'],'aliases':aliases,'source_row_sha256':digest(row),
              'documents':[{'slot':i,'kind':kind,'text':text} for i,(kind,text) in enumerate(docs)],
              'filler_blocks':filler,'positive_count':len(positive),'max_prompt_tokens':len(base_ids)}
    return items,evidence


def ensure_rgb(c,root):
    p=root/'sources/en_refine.json'
    if not p.exists():
        cached=Path('/tmp/lazymode_sdt_review_20261008/RGB__data__en_refine.json')
        p.parent.mkdir(parents=True,exist_ok=True)
        if cached.exists():shutil.copyfile(cached,p)
        else:
            url=f"https://raw.githubusercontent.com/chen700564/RGB/{c['sources']['rgb_repo_revision']}/data/en_refine.json"
            with urllib.request.urlopen(url,timeout=60) as r:atomic_bytes(p,r.read())
    require(sha(p)==c['sources']['rgb_data_sha256'],'RGB source hash mismatch')
    return p


def prepare(config_path):
    from transformers import AutoTokenizer
    c,root=config(config_path)
    require(not (root/'data/prepared_manifest.json').exists(),'Inputs already prepared; verify or use a reviewed revision')
    audit=read('logs/answerability_sdt_rgb_resource_audit.json')
    require(not audit['historical_question_matches'] and audit['unresolved_identity_read_failures']==0,'RGB history qualification failed')
    source=ensure_rgb(c,root)
    tok=AutoTokenizer.from_pretrained(cache_snapshot('models',c['model']['name'],c['model']['revision']),local_files_only=True,use_fast=True)
    require(tok.is_fast,'Fast tokenizer required')
    allrows=list(rows(source)); require(len(allrows)==300,'RGB inventory changed')
    ordered=sorted(allrows,key=lambda r:digest([c['seed'],'family','rgb_en_'+str(r['id'])]))
    reviews=read(root/'audit/input_exclusions.json') if (root/'audit/input_exclusions.json').exists() else {'exclusions':[]}
    semantic={x['family_id']:x['reason'] for x in reviews['exclusions']}
    prepared={}; evidence={}; exclusions=[]
    for row in ordered:
        qid='rgb_en_'+str(row['id'])
        if qid in semantic:
            exclusions.append({'family_id':qid,'reason':'semantic_input_review','detail':semantic[qid]});continue
        try:items,ev=quartet(tok,row,c)
        except GuardError as exc:exclusions.append({'family_id':'rgb_en_'+str(row['id']),'reason':str(exc)});continue
        prepared[ev['family_id']]=items;evidence[ev['family_id']]=ev
    report={'status':'PENDING_INPUT_REVIEW' if len(prepared)>=224 else 'DATA_NO_GO','valid_families':len(prepared),
            'required':224,'excluded':dict(Counter(x['reason'] for x in exclusions)),'exclusions':exclusions,
            'source_sha256':sha(source),'config_sha256':sha(config_path),'code_sha256':code_identity()}
    write(root/'data/preparation_audit.json',report)
    if len(prepared)<224:return report
    selected=list(prepared)[:224];dev=selected[:32];test=selected[32:]
    causal=set(sorted(test,key=lambda q:digest([c['seed'],'causal',q]))[:64])
    audited=dev+sorted(test,key=lambda q:digest([c['seed'],'input_audit',q]))[:32]
    inputs=[];families=[]
    for qid in selected:
        role='development' if qid in dev else 'test'
        families.append({'family_id':qid,'role':role,'causal_test':qid in causal,'input_audit':qid in audited})
        inputs.extend({**x,'role':role,'causal_test':qid in causal} for x in prepared[qid])
    write_rows(root/'data/inputs.jsonl',inputs,frozen=True)
    write_rows(root/'data/families.jsonl',families,frozen=True)
    write_rows(root/'data/evidence.jsonl',[evidence[q] for q in selected],frozen=True)
    write_rows(root/'audit/input_packet.jsonl',[evidence[q] for q in audited],frozen=True)
    files=[root/x for x in ['sources/en_refine.json','data/inputs.jsonl','data/families.jsonl','data/evidence.jsonl','audit/input_packet.jsonl']]
    if (root/'audit/input_exclusions.json').exists():files.append(root/'audit/input_exclusions.json')
    immutable(root/'data/prepared_manifest.json',{'status':'PENDING_INPUT_REVIEW','config_sha256':sha(config_path),
       'artifacts':{str(p):sha(p) for p in files},'code_sha256':code_identity(),'families':224,'inputs':896,
       'system_prompt_sha256':digest(SYSTEM),'history_receipt_sha256':sha('logs/answerability_sdt_rgb_resource_audit.json')})
    return report


def refill(config_path):
    """Archive unsealed preparation, then apply input-only quarantine decisions.

    This cannot run after subject inference or final input qualification. It never
    changes a source passage, reference, frozen dose, or selected model outcome.
    """
    c,root=config(config_path)
    require(not (root/'data/input_seal.json').exists(),'Cannot refill sealed inputs')
    require(not (root/'runtime').exists(),'Cannot refill after subject runtime creation')
    m=authenticate(root/'data/prepared_manifest.json',config_path)
    require(m['status']=='PENDING_INPUT_REVIEW','Only provisional inputs may be refilled')
    notes=[]
    for p in sorted((root/'audit').glob('input_review*.json')):notes.extend(read(p))
    by_id={}
    for n in notes:
        require(n['decision'] in ['PASS','QUARANTINE','SCREEN_NO_EXCLUSION'],'Invalid input review decision')
        if n['decision']=='QUARANTINE':by_id[n['family_id']]=n['note']
    require(by_id,'No semantic quarantines supplied')
    attempts=root/'input_attempts';attempts.mkdir(exist_ok=True)
    dest=attempts/f'attempt_{len(list(attempts.iterdir())):02d}';dest.mkdir()
    # Original receipts and data remain intact under a versioned archived path.
    original={str(p):sha(p) for p in (root/'data').glob('*') if p.is_file()}
    original[str(root/'audit/input_packet.jsonl')]=sha(root/'audit/input_packet.jsonl')
    if (root/'audit/input_exclusions.json').exists():
        shutil.copyfile(root/'audit/input_exclusions.json',dest/'previous_input_exclusions.json')
    shutil.move(str(root/'data'),str(dest/'data'))
    shutil.move(str(root/'audit/input_packet.jsonl'),str(dest/'input_packet.jsonl'))
    write(dest/'archive_receipt.json',{'original_paths_sha256':original,'reason':'input_semantic_qualification_before_subject_calls'})
    write(root/'audit/input_exclusions.json',{'method':'fixed source quartet; input-only quarantine; no source or answer rewriting',
          'reviewer':'same Codex, not independent human gold',
          'review_files':{str(p):sha(p) for p in sorted((root/'audit').glob('input_review*.json'))},
          'exclusions':[{'family_id':q,'reason':by_id[q]} for q in sorted(by_id)]})
    return prepare(config_path)


def source_question(instruction):
    m=re.search(r'\bQuestion:\s*(.*?)\s*Answer:\s*$',instruction,re.S)
    require(m is not None,'Cannot recover source question')
    return m.group(1)


def seal_inputs(config_path):
    c,root=config(config_path)
    manifest=authenticate(root/'data/prepared_manifest.json',config_path)
    notes=[];review_files={}
    for p in sorted((root/'audit').glob('input_review*.json')):
        notes.extend(read(p));review_files[str(p)]=sha(p)
    passed={r['family_id'] for r in notes if r['decision']=='PASS'}
    excluded={r['family_id'] for r in notes if r['decision']=='QUARANTINE'}
    families=list(rows(root/'data/families.jsonl'))
    audit=list(rows(root/'audit/input_packet.jsonl'))
    require(len(families)==224 and len(audit)==64,'Input audit count mismatch')
    require(not excluded & {r['family_id'] for r in families},'Quarantined root selected')
    require({r['family_id'] for r in audit}<=passed,'Incomplete semantic input review')
    require(sum(r['role']=='development' for r in families)==32,'Development count mismatch')
    require(sum(r['causal_test'] for r in families)==64,'Causal count mismatch')
    value={'status':'INPUT_QUALIFIED','config_sha256':sha(config_path),
           'artifacts':{str(root/'data/prepared_manifest.json'):sha(root/'data/prepared_manifest.json'),**manifest['artifacts'],**review_files},
           'reviewer':'same Codex; not independent human annotation',
           'family_count':224,'development':32,'readout_test':192,'causal_test':64,'literal_input_audit':64,
           'semantic_quarantines':sorted(excluded),
           'limitations':['Unaudited families inherit benchmark evidence labels after structural and targeted screens.',
             'Neutral filler and official negatives change semantics as well as relevance; this is a controlled source contrast.',
             'Strict alias agreement is not exhaustive semantic correctness; date precision, names and currencies can differ.',
             'Official negatives include weak boilerplate and occasional misleading assertions; no uniform strong dose is claimed.']}
    immutable(root/'data/input_seal.json',value)
    return {k:v for k,v in value.items() if k!='artifacts'}


def prepare_nq(config_path):
    from transformers import AutoTokenizer
    c,root=config(config_path)
    authenticate(root/'data/prepared_manifest.json',config_path)
    test_questions={normalize(x['question']) for x in rows(root/'data/inputs.jsonl')}
    tok=AutoTokenizer.from_pretrained(cache_snapshot('models',c['model']['name'],c['model']['revision']),local_files_only=True)
    prefix='<|start_header_id|>user<|end_header_id|>\n\n'
    suffix='<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
    require(tok.encode(suffix,add_special_tokens=False)==[128009,128006,78191,128007,271],'Source template position drift')
    require(tok.decode([359])=='un','Unanswerability token mismatch')
    train_questions=set();selected=[];sources={};counts={}
    # All train groups are picked before validation, so A/U aliases cannot leak
    # from either training class into either held-out selection class.
    for split,role,n in [('train','source_train',128),('val','source_select',32)]:
        for label in ['answerable','unanswerable']:
            relative=f'data/abstain_aware_prompt/nq/{label}_{split}.json'
            path=root/'sources'/f'nq_{label}_{split}.json'
            if not path.exists():
                cache=Path('/tmp/lazymode_sdt_review_20261008')/relative.replace('/','__')
                if cache.exists():shutil.copyfile(cache,path)
                else:
                    url=f"https://raw.githubusercontent.com/MaorLavi/unanswerability-directions/{c['sources']['unanswerability_repo_revision']}/{relative}"
                    with urllib.request.urlopen(url,timeout=60) as r:atomic_bytes(path,r.read())
            expected=[r for r in read('logs/answerability_sdt_external_artifacts.json')['datasets'] if r['path']==relative][0]['sha256']
            require(sha(path)==expected,'Public NQ source hash mismatch')
            sources[str(path)]=sha(path);taken=0;seen=set()
            for index,r in sorted(enumerate(read(path)),key=lambda ir:digest([c['seed'],relative,ir[0]])):
                question=source_question(r['instruction']);norm=normalize(question)
                if norm in test_questions or norm in seen or (split=='val' and norm in train_questions):continue
                ids=tok.encode(prefix+r['instruction']+suffix,add_special_tokens=True)
                if len(ids)>c['model']['max_prompt_tokens']:continue
                seen.add(norm)
                if split=='train':train_questions.add(norm)
                selected.append({'item_id':f'nq:{split}:{label}:{index}','question_group':digest(norm),'question':question,
                                 'role':role,'answerable':label=='answerable','input_ids':ids,'prompt_tokens':len(ids),
                                 'prompt_sha256':digest(ids),'source_path':str(path),'source_index':index})
                taken+=1
                if taken==n:break
            require(taken==n,'Insufficient disjoint NQ source examples');counts[role+':'+label]=taken
    train={x['question_group'] for x in selected if x['role']=='source_train'}
    val={x['question_group'] for x in selected if x['role']=='source_select'}
    require(not train & val,'NQ train/select question leakage')
    write_rows(root/'data/nq_inputs.jsonl',selected,frozen=True)
    immutable(root/'data/nq_manifest.json',{'config_sha256':sha(config_path),'counts':counts,
             'artifacts':{str(root/'data/nq_inputs.jsonl'):sha(root/'data/nq_inputs.jsonl'),**sources},
             'template_eoi_ids':[128009,128006,78191,128007,271],'train_question_groups':len(train),'selection_question_groups':len(val)})
    return {'counts':counts,'train_question_groups':len(train),'selection_question_groups':len(val)}
