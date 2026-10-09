"""Input-only all-format exclusion and quality review; never inspects efficacy."""
import csv
import difflib
import hashlib
import json
import re
import subprocess
import time
import zipfile
from collections import Counter,defaultdict
from .common import *
from lazymode.answerability_sdt.inventory import spreadsheet_mentions
from lazymode.construction_quality_v2 import reference_metadata

TEXT_KEYS={'question','original_question','question_or_request','query','problem','prompt','content','matched_questions','question_text'}
ID_KEYS={'id','qid','root_id','root_ids','family_id','family_ids','item_id','question_id','question_ids','qids'}


def root_key(text):return hashlib.sha256(question_key(text).encode()).hexdigest()


def source(c):
    s=c['source'];checkout=Path(s['checkout'])
    require(subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()==s['commit'],'MiP checkout changed')
    require(sha(s['path'])==s['sha256'],'MiP file changed')
    require(sha(s['official']['path'])==s['official']['sha256'],'Official GSM8K file changed')
    raw=read(s['path']);official=read(s['official']['path']);require(len(raw)==582,'MiP count')
    by=defaultdict(list)
    for r in official:by[question_key(r['question'])].append(r)
    result=[]
    for i,r in enumerate(raw):
        found=by[question_key(r['question'])]
        require(len(found)==1 and found[0]['source_split']=='test' and r['answer']==found[0]['answer'],'Original official reconciliation')
        result.append({'root_id':root_key(r['question']),'source_index':i,'official_split':'test','official_index':found[0]['split_index'],**r})
    require(len({r['root_id'] for r in result})==582,'Duplicate MiP original')
    return result


def aliases(raw):
    qmap={question_key(r['question']):r['root_id'] for r in raw}
    broad={normalize(r['question']):r['root_id'] for r in raw};ids={}
    for r in raw:
        q=r['question'];key=question_key(q)
        for h in [r['root_id'],digest(key),digest(normalize(q)),digest(q),hashlib.sha256(q.encode()).hexdigest()]:
            for length in [20,24,32,64]:ids[h[:length]]=r['root_id']
        for v in [f"gsm8k_test_{r['official_index']}",f"gsm8k:test:{r['official_index']}"]:ids[v]=r['root_id']
    expression=re.compile('|'.join(re.escape(q) for q in sorted(qmap,key=len,reverse=True)))
    return qmap,broad,ids,expression


def object_hits(obj,index,field='',location='$'):
    qmap,broad,ids,expression=index
    if isinstance(obj,dict):
        for key,value in obj.items():
            if str(key) in ids:yield {'root_id':ids[str(key)],'location':location+'.<key>','basis':'known_identity_key'}
            if key not in {'answer','solution','reference_solution','response','raw_text','model_output','generated_text','response_ids','input_ids','forced_input_ids','generated_token_ids','token_ids'}:
                yield from object_hits(value,index,str(key),location+'.'+str(key))
    elif isinstance(obj,list):
        for i,value in enumerate(obj):
            if isinstance(value,(dict,list)) or field in TEXT_KEYS|ID_KEYS or 'qid' in field or 'root_id' in field:
                yield from object_hits(value,index,field,location+'['+str(i)+']')
    elif isinstance(obj,str):
        if field in TEXT_KEYS:
            q=question_key(obj);hit=qmap.get(q) or broad.get(normalize(obj))
            if hit:yield {'root_id':hit,'location':location,'basis':'normalized_question'}
            elif field in {'prompt','content'}:
                for m in expression.finditer(q):yield {'root_id':qmap[m.group()],'location':location,'basis':'question_inside_prompt'}
        if field in ID_KEYS or any(x in field for x in ['qid','root_id','family_id','question_id']):
            for value in [obj,*obj.split(':')]:
                if value in ids:yield {'root_id':ids[value],'location':location,'basis':'known_identity_value'}


def documents(path):
    suffix=path.suffix.lower()
    if suffix=='.json':yield None,read(path)
    elif suffix=='.jsonl':yield from enumerate(rows(path),1)
    elif suffix in {'.csv','.tsv','.xlsx'}:
        if zipfile.is_zipfile(path):yield None,spreadsheet_mentions(path)
        else:
            with path.open() as f:yield from enumerate(csv.DictReader(f,delimiter='\t' if suffix=='.tsv' else ','),1)
    elif suffix in {'.yaml','.yml'}:
        import yaml
        with path.open() as f:yield None,yaml.safe_load(f)
    elif suffix=='.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for r in batch.to_pylist():yield None,r


def census(path=CONFIG):
    c,root=config(path);raw=source(c);index=aliases(raw);started=time.monotonic()
    require(not (root/'data/census.json').exists(),'Census already frozen')
    names=subprocess.check_output(['rg','--files','-uuu',*c['data']['history_roots']],text=True).splitlines()
    candidates=[]
    for name in sorted(names):
        p=Path(name)
        if name.startswith(tuple(c['data']['source_exclusions']+[str(root)+'/'])) or '/.git/' in name:continue
        if p.suffix.lower() in {'.json','.jsonl','.csv','.tsv','.yaml','.yml','.xlsx','.parquet'}:candidates.append(p)
    receipts=[];failures=[];hits=[];seen=set();adapt=[]
    for i,p in enumerate(candidates):
        before=p.stat();file_hits=[]
        try:
            for line,obj in documents(p):
                for h in object_hits(obj,index):file_hits.append({**h,'line':line})
            after=p.stat();require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Historical file changed during scan')
            receipt={'path':str(p),'sha256':sha(p),'bytes':after.st_size};receipts.append(receipt)
            if file_hits:
                unique={h['root_id'] for h in file_hits};seen|=unique
                hits.append({**receipt,'root_ids':sorted(unique),'hits':file_hits})
            if p.suffix.lower() in ['.csv','.tsv'] and zipfile.is_zipfile(p):adapt.append(str(p))
        except Exception as e:failures.append({'path':str(p),'error':type(e).__name__+': '+str(e)})
        if (i+1)%5000==0:print('IDENTITY_CENSUS',i+1,'/',len(candidates),'excluded',len(seen),'read_failures',len(failures),flush=True)
    required=['outputs/gsm8k_qualified_causal_cycle29/data/inputs.jsonl',
              'outputs/sparse_correctness_cycle31/data/validation.inputs.jsonl',
              'outputs/correctness_replication_cycle33/data/construction.inputs.jsonl',
              'outputs/correctness_replication_cycle33_r2/data/construction.inputs.jsonl']
    for prefix in ['outputs/prefix_value_trackp1_v2','outputs/qwen_prefix_p1_v3','outputs/qwen_prefix_p1_v4']:
        required.extend(prefix+'/data/'+role+'.inputs.jsonl' for role in ['pilot','fit','calibration','test'])
    required += ['outputs/p1_deadline_v3a/data/'+role+'.inputs.jsonl' for role in ['qualification','comparison']]
    require(set(required)<={r['path'] for r in receipts},'Protected historical inventory absent')
    require(len(list(rows('outputs/sparse_correctness_cycle31/data/validation.inputs.jsonl')))==120,'Reserved validation count')
    report={'source_count':582,'official_split':'test','original_references_exact':582,'scanned_files':len(receipts),
            'scanned_formats':dict(Counter(Path(r['path']).suffix for r in receipts)),'excluded_roots':sorted(seen),
            'remaining':582-len(seen),'hits':hits,'read_failures':failures,'spreadsheet_adaptations':adapt,
            'required_inventory_paths':required,'elapsed_seconds':time.monotonic()-started,
            'rule':'Exclude every historical structured input/identity mention outside declared raw-source and own-root paths; binary tensors via identity sidecars'}
    write_rows(root/'data/history_receipts.jsonl',receipts,frozen=True);immutable(root/'data/census.json',report)
    return {k:v for k,v in report.items() if k not in ['hits','excluded_roots','required_inventory_paths']}


def premise_edit(a,u):
    aa=re.findall(r'\w+|[^\w\s]',question_key(a));uu=re.findall(r'\w+|[^\w\s]',question_key(u))
    # Only words/numbers define semantic additions/deletions; punctuation is retained in the report.
    wa=re.findall(r'\w+',question_key(a));wu=re.findall(r'\w+',question_key(u))
    ops=[(tag,i,j,k,l) for tag,i,j,k,l in difflib.SequenceMatcher(None,wa,wu,autojunk=False).get_opcodes() if tag!='equal']
    return {'single_deletion':len(ops)==1 and ops[0][0]=='delete','word_operations':ops,
            'removed_words':[' '.join(wa[i:j]) for tag,i,j,k,l in ops],
            'literal_token_diff':[list(x) for x in difflib.SequenceMatcher(None,aa,uu,autojunk=False).get_opcodes() if x[0]!='equal']}


def prepare(path=CONFIG):
    c,root=config(path);raw=source(c);history=read(root/'data/census.json')
    if history['read_failures']:
        resolution=authenticate(root/'data/census_resolution.json',path)
        require(set(resolution['resolved_paths'])=={r['path'] for r in history['read_failures']},'Incomplete format resolution')
        history={**history,'excluded_roots':sorted(set(history['excluded_roots'])|set(resolution['additional_excluded_roots']))}
    require('outputs/construction_audit_cycle32/cases.json' in {r['path'] for r in rows(root/'data/history_receipts.jsonl')},'Cycle32 inventory absent')
    excluded=set(history['excluded_roots']);admission=[]
    for r in raw:
        meta=reference_metadata(r,complexity=c['data']['quality_complexity_gate']);edit=premise_edit(r['question'],r['insufficient_question'])
        reasons=list(meta['reasons'])
        if r['root_id'] in excluded:reasons.append('historical_overlap')
        if not edit['single_deletion']:reasons.append('not_single_premise_deletion')
        admission.append({**r,'reference':meta,'premise_edit':edit,'admission_reasons':sorted(reasons)})
    pool=sorted([r for r in admission if not r['admission_reasons']],key=lambda r:r['root_id'])
    selected=pool[:c['data']['target_pairs']]
    require(selected,'No eligible independent pairs')
    write_rows(root/'data/admission.jsonl',admission,frozen=True)
    write_rows(root/'data/selected_candidate_pairs.jsonl',selected,frozen=True)
    write_rows(root/'audit/input_packet.jsonl',selected[:c['data']['input_review_pairs']],frozen=True)
    report={'raw':582,'history_excluded':len(excluded),'available_after_all_gates':len(pool),'selected_pairs':len(selected),
            'input_review_pairs':min(len(selected),c['data']['input_review_pairs']),
            'exclusion_reason_counts':dict(Counter(x for r in admission for x in r['admission_reasons'])),'subject_calls':0}
    immutable(root/'reports/preparation.json',report)
    return report


def resolve_formats(path=CONFIG):
    """Two observed format exceptions, resolved without changing raw receipts."""
    c,root=config(path);h=read(root/'data/census.json');idx=aliases(source(c))
    rgb=Path('outputs/answerability_sdt_rgb_deadline_v2/sources/en_refine.json')
    provenance=Path('logs/answerability_sdt_identity_format_resolution.json');old=read(provenance)
    require({r['path'] for r in h['read_failures']}=={str(rgb),old['raw_file']},'Unexpected format exception')
    require(sha(old['raw_file'])==old['raw_sha256']==sha(old['preserved_numbers_copy']),'Numbers original changed')
    for p,d in old['sidecars'].items():require(sha(p)==d,'Recovered identity sidecar drift')
    base=Path(old['raw_file']).parent
    def csv_ids(p):
        with p.open(encoding='utf-8-sig') as f:
            rr=list(csv.DictReader(f))
        require(len(rr)==300 and len({r['blind_id'] for r in rr})==300,'Recovered identity count')
        return {r['blind_id']:r['question'] for r in rr},rr
    a,ar=csv_ids(base/'reviewer_A.completed.recovered.csv');b,_=csv_ids(base/'reviewer_A.template.csv')
    p={r['blind_id']:r['question'] for r in rows(base/'inputs.jsonl')}
    require(a==b==p,'Recovered original/template/input identities differ')
    hits=[];line_count=0
    for line,obj in enumerate(rows(rgb),1):
        line_count=line
        hits += [{**x,'path':str(rgb),'line':line} for x in object_hits(obj,idx)]
    for obj in ar:hits += [{**x,'path':str(base/'reviewer_A.completed.recovered.csv')} for x in object_hits(obj,idx)]
    files=[root/'data/census.json',rgb,provenance,Path(old['raw_file']),Path(old['preserved_numbers_copy']),*[Path(x) for x in old['sidecars']]]
    result=seal(root,'data/census_resolution.json',path,files,resolved_paths=[str(rgb),old['raw_file']],
      additional_excluded_roots=sorted({x['root_id'] for x in hits}),hits=hits,
      json_named_jsonl_rows=line_count,numbers_identity_rows=len(a),
      scope='JSONL decoded directly; Numbers question identities verified via previously authenticated300-row export, template and input packet. Original annotation content is not re-decoded or revalidated.')
    return {k:result[k] for k in ['resolved_paths','additional_excluded_roots','json_named_jsonl_rows','numbers_identity_rows']}


def freeze(path=CONFIG):
    from transformers import AutoTokenizer
    from lazymode.forced_confidence.common import environment
    from .analysis import prospective_power
    from .measurement import KEYWORDS,JUDGE_MODEL,JUDGE_PROMPT,VERSION
    c,root=config(path);authenticate(root/'data/semantic_admission.json',path)
    selected=list(rows(root/'data/selected_pairs_v2.jsonl'))
    packet=list(rows(root/'audit/input_packet_v2.jsonl'));reviews=list(rows(root/'audit/input_reviews.jsonl'))
    require(len(reviews)==len(packet) and {r['root_id'] for r in reviews}=={r['root_id'] for r in packet},'Input review incomplete')
    for r in reviews:
        require(r['reviewer']=='Codex_not_human_gold','Reviewer not disclosed')
        require(all(r[k] is True for k in ['A_reference_correct','U_underdetermined','single_premise_contrast']),'Failed input review: revise general admission rule before freeze')
        require(all(r.get(k) for k in ['removed_premise','A_derivation','U_nonuniqueness_witness']),'Missing individual review reasoning')
    tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
    require(tok.encode(c['control_text'],add_special_tokens=False)==c['controls'],'Control tokenization')
    inputs=[];references=[]
    for r in selected:
        for condition,key in [('A','question'),('U','insufficient_question')]:
            messages=[{'role':'user','content':r[key]+c['prompt_suffix']}]
            ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=True)
            require(len(ids)<=c['model']['max_prompt_tokens'],'Prompt truncation forbidden')
            inputs.append({'root_id':r['root_id'],'condition':condition,'question':r[key],
                           'messages':messages,'input_ids':ids,'prompt_sha256':digest(ids)})
        references.append({'root_id':r['root_id'],'reference':r['reference']})
    write_rows(root/'data/inputs.jsonl',inputs,frozen=True)
    write_rows(root/'data/references.jsonl',references,frozen=True)
    immutable(root/'reports/prospective_power.json',prospective_power(len(selected)))
    immutable(root/'data/measurement_contract.json',{'version':VERSION,'keywords':list(KEYWORDS),
                'judge_model':JUDGE_MODEL,'judge_prompt':JUDGE_PROMPT,'reviewer':'Codex_not_human_gold',
                'unknown_inference':'paired identification bounds; exact McNemar p-range over feasible unresolved assignments; same literal tied'})
    parent=read('outputs/p1_deadline_v3a/data/manifest.json')
    for p,size,stamp in parent['model_files']:
        st=Path(p).stat();require((st.st_size,st.st_mtime_ns)==(size,stamp),'P1 model identity drift')
    files=[p for sub in ['data','audit','reports'] for p in (root/sub).glob('*') if p.is_file()]
    files += [Path(c['source']['path']),Path(c['source']['official']['path']),Path(c['parent_config'])]
    sources=identity(['common','data','inference','measurement','analysis','cli'])
    for p in ['lazymode/p1_deadline_factorial.py','lazymode/sparse_correctness.py',
              'lazymode/quantity_answer_contract_v2.py','lazymode/construction_quality_v2.py',
              'lazymode/answerability_sdt_rgb/budget.py','lazymode/forced_confidence/common.py',
              'scripts/run_mip_budget_p4.py','tests/test_mip_budget.py']:
        sources[p]=sha(p)
    judge_files=[[str(p),p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(Path(JUDGE_MODEL).glob('*')) if p.is_file()]
    require(any(p.endswith('.safetensors') for p,_,_ in judge_files),'Frozen judge checkpoint absent')
    seal(root,'data/frozen.json',path,files,code_sha256=sources,model_files=parent['model_files'],
         judge_model_files=judge_files,
         environment=environment(),selected_pairs=len(selected),subject_calls=4*len(selected),
         reviewer='Codex_not_human_gold')
    return {'pairs':len(selected),'subject_calls':4*len(selected),'input_pairs_reviewed':len(reviews),
            'reviewer':'Codex_not_human_gold','prompt_tokens_max':max(len(r['input_ids']) for r in inputs)}


def semantic_finalize(path=CONFIG):
    c,root=config(path)
    pool=sorted([r for r in rows(root/'data/admission.jsonl') if not r['admission_reasons']],key=lambda r:r['root_id'])
    files=sorted((root/'audit').glob('semantic_screen*.jsonl'))
    records=[r for p in files for r in rows(p)]
    by={r['root_id']:r for r in records};require(len(by)==len(records),'Duplicate semantic judgments')
    corrections=sorted((root/'audit').glob('semantic_review_correction_*.json'))
    for p in corrections:
        r=read(p);require(r['root_id'] in by and by[r['root_id']]['admit']==r['previous_admit'],'Correction provenance')
        require(r['previous_artifact'] in map(str,files),'Unknown original correction artifact')
        by[r['root_id']]=r
    selected=[]
    for item in pool:
        if len(selected)==c['data']['target_pairs']:break
        require(item['root_id'] in by,'Unreviewed earlier candidate cannot be skipped')
        review=by[item['root_id']]
        require(review['reviewer']=='Codex_not_human_gold','Review provenance')
        require(review['A_derivation'] and review['U_nonuniqueness_witness'] and review['removed_premise'],'Missing individual reasoning')
        if review['admit']:
            require(all(review[k] for k in ['A_reference_correct','U_underdetermined','single_premise_contrast']),'Inconsistent admission')
            selected.append(item)
        else:require(review['exclusion_rule'],'Missing rejection reason')
    require(selected,'No semantically qualified roots')
    write_rows(root/'data/selected_pairs_v2.jsonl',selected,frozen=True)
    write_rows(root/'audit/accepted_input_reviews.jsonl',[by[r['root_id']] for r in selected],frozen=True)
    write_rows(root/'audit/input_packet_v2.jsonl',selected[:32],frozen=True)
    write_rows(root/'audit/input_reviews.jsonl',[by[r['root_id']] for r in selected[:32]],frozen=True)
    artifacts=[root/'data/semantic_screen_rules.json',root/'data/admission.jsonl',root/'data/census_resolution.json',
      root/'data/selected_pairs_v2.jsonl',root/'audit/accepted_input_reviews.jsonl',root/'audit/input_packet_v2.jsonl',
      root/'audit/input_reviews.jsonl',root/'audit/input_reviews_round1.jsonl',*files,*corrections]
    result=seal(root,'data/semantic_admission.json',path,artifacts,
      reviewed_roots=len(by),selected_pairs=len(selected),
      exclusion_reasons=dict(Counter(r['exclusion_rule'] for r in by.values() if not r['admit'])),
      reviewer='Codex_not_human_gold',subject_calls_so_far=0,
      compatibility_note='One valid miles/hour target was quarantined because terminal-quantity-v2 cannot encode the rate unit; no reference was changed.')
    return {k:result[k] for k in ['reviewed_roots','selected_pairs','exclusion_reasons','reviewer']}
