"""CPU-only construction of immutable paired, blinded Track 10P packets."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import importlib.metadata
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10p_common import *


def sampling(c, pairs, excluded):
    groups = defaultdict(list)
    for qid, pair in pairs.items():
        if qid not in excluded:
            groups[transition(pair)].append(qid)
    selected, counts = [], {}
    nc, nm = c['sample']['calibration_per_transition'], c['sample']['main_per_transition']
    for group in sorted(groups):
        ranked = sorted(groups[group], key=lambda q: digest([c['seed'],'sampling',group,q]))
        require(len(ranked) >= nc+nm, 'stratum too small')
        counts[group] = {'before_calibration':len(ranked),'target':len(ranked)-nc,'calibration':nc,'main':nm}
        for phase, chosen in [('calibration',ranked[:nc]),('main',ranked[nc:nc+nm])]:
            for qid in chosen:
                selected.append({'qid':qid,'phase':phase,'transition':group,
                                 'weight':(len(ranked)-nc)/nm if phase=='main' else None,
                                 'inclusion_probability':nm/(len(ranked)-nc) if phase=='main' else None})
    return selected, counts


def prepare(cfg):
    c, root = config(cfg)
    source = Path(c['source_root'])
    for path, expected in c['source_hashes'].items():
        require(sha(path)==expected, f'input changed: {path}')
    for split, expected in c['raw_hashes'].items():
        require(sha(Path(c['raw_snapshot'])/f'musique_full_v1.0_{split}.jsonl')==expected, 'raw snapshot changed')
    pairs = unique(rows(source/'analyses/final_pairs.jsonl'),'qid')
    tests = unique(rows(source/'data/test_records.jsonl'),'qid')
    require(len(pairs)==18929 and set(pairs)==set(tests), 'source pair coverage')
    public = [r for dataset in ['musique','wiki2multihop'] for r in rows(root/f'sources/grace_test_{dataset}.jsonl')]
    excluded = {r['original_question_id'].removeprefix('musique_') for r in public} & set(pairs)
    # Also exclude normalized question overlap, not only IDs.
    public_questions = {normalized(r['question']) for r in public}
    excluded |= {qid for qid,r in tests.items() if normalized(r['question']) in public_questions}
    require(len(excluded)==82, 'public overlap differs from frozen plan; stop for protocol amendment')
    selected, counts = sampling(c,pairs,excluded)
    selected_index = {r['qid']:r for r in selected}
    components = {}
    for split in c['raw_hashes']:
        for raw in rows(Path(c['raw_snapshot'])/f'musique_full_v1.0_{split}.jsonl'):
            if not raw.get('answerable') or raw['id'] not in selected_index:
                continue
            qid = raw['id']
            require(qid not in components, 'raw duplicate')
            require(tests[qid]['source_split']==split, 'split mismatch')
            supported=[p for p in raw['paragraphs'] if p['is_supporting']]
            shown=supported+[p for p in raw['paragraphs'] if not p['is_supporting']][:4]
            context='\n\n'.join(f"[{p.get('title','')}]\n{p.get('paragraph_text','')}" for p in shown)
            require(context==tests[qid]['a_hard_context'], 'shown context changed')
            require(raw['question']==tests[qid]['question'] and raw['answer']==tests[qid]['gold_answer'], 'question/gold mismatch')
            steps=decompose(raw,c)
            require(all(s['support_id'] in {p['idx'] for p in supported} for s in steps),'missing shown support')
            components[qid]=steps
    require(set(components)==set(selected_index), 'missing raw decomposition')
    packets, mapping, mechanical = [], [], {}
    seen=set()
    for rel in ['data/reused_private.jsonl','generations/correctness_merged.jsonl']:
        for r in rows(source/rel):
            qid, arm = r['qid'],r['intervention']
            require(qid in tests and arm in ARMS and (qid,arm) not in seen, 'generation keys')
            seen.add((qid,arm))
            require(r['context']==tests[qid]['a_hard_context'], 'generation context')
            require(type(r['output_tokens']) is int and 0<r['output_tokens']<=256,'token range')
            text=r['model_output']
            mechanical.setdefault(qid,{'qid':qid,'hop':tests[qid]['hop'],'transition':transition(pairs[qid]),'arms':{}})['arms'][arm]={
                **pairs[qid]['arms'][arm], 'tokens':r['output_tokens'], 'hit_cap':r['output_tokens']==256,
                'characters':len(text), **exact_repetition(text)}
            if qid not in selected_index:
                continue
            choice=selected_index[qid]
            blind=digest([c['seed'],'blind',qid,arm])[:24]
            packet={'blind_id':blind,'task':'process','payload':{
                'question':tests[qid]['question'],'context':r['context'],'response':text,
                'subgoals':[{k:s[k] for k in ('id','question','answer','parents')} for s in components[qid]]}}
            packets.append((choice['phase'],packet))
            mapping.append({**choice,'arm':arm,'blind_id':blind,'kind':'original','output_tokens':r['output_tokens'],
                            'output_sha256':hashlib.sha256(text.encode()).hexdigest(), 'packet_sha256':digest(packet)})
    require(len(seen)==len(pairs)*3,'three-arm coverage')
    calibration=[p for phase,p in packets if phase=='calibration']
    nvar=c['sample']['invariance_base_responses']
    base_variants=sorted(calibration,key=lambda p:digest([c['seed'],'variant',p['blind_id']]))[:nvar]
    for base in base_variants:
        for kind in c['sample']['invariance_variants']:
            text=base['payload']['response']
            modified=('Here is my response.\n\n'+text) if kind=='neutral_prefix' else (text+'\n\n'+text)
            packet={'blind_id':digest([base['blind_id'],kind])[:24],'task':'process',
                    'payload':{**base['payload'],'response':modified}}
            packets.append(('calibration',packet))
            mapping.append({'blind_id':packet['blind_id'],'phase':'calibration','kind':kind,'base_blind_id':base['blind_id'],'packet_sha256':digest(packet)})
    benchmark_candidates=defaultdict(list)
    for trace in public:
        for i, step in enumerate(trace['steps']):
            key=(trace['dataset'],step['faithfulness'])
            benchmark_candidates[key].append((trace,i,step))
    for dataset in ['musique','wiki2multihop']:
        for label in ['faithful','unfaithful']:
            candidates=sorted(benchmark_candidates[dataset,label],key=lambda t:digest([c['seed'],'benchmark',t[0]['id'],t[2]['step_id']]))
            nb=c['sample']['grace_per_dataset_label']
            require(len(candidates)>=nb,'benchmark class too small')
            for trace,i,step in candidates[:nb]:
                blind=digest([c['seed'],'grace',trace['id'],step['step_id']])[:24]
                packet={'blind_id':blind,'task':'benchmark','payload':{'question':trace['question'],'context':trace['context'],
                    'previous_steps':[s['text_without_citations'] for s in trace['steps'][:i]],'target_step':step['text_without_citations']}}
                packets.append(('calibration',packet))
                mapping.append({'blind_id':blind,'phase':'calibration','kind':'benchmark','dataset':dataset,
                    'source_trace':trace['id'],'source_step':step['step_id'],'faithful':label=='faithful','packet_sha256':digest(packet)})
    unique(mapping,'blind_id')
    write_rows(root/'data/sample.jsonl',selected)
    write_rows(root/'data/private_key.jsonl',sorted(mapping,key=lambda x:x['blind_id']))
    write_rows(root/'data/fullcohort_mechanical.jsonl',[mechanical[q] for q in sorted(mechanical)])
    immutable(root/'data/sampling_manifest.json',{'counts':counts,'excluded_public_qids':sorted(excluded),
        'calibration_qids':100,'main_qids':400,'target_population':sum(v['target'] for v in counts.values()),
        'source_cohort':len(pairs),'calibration_packets':sum(phase=='calibration' for phase,p in packets),
        'main_packets':sum(phase=='main' for phase,p in packets)})
    for phase in ['calibration','main']:
        current=sorted([p for ph,p in packets if ph==phase],key=lambda p:p['blind_id'])
        write_rows(root/f'data/{phase}_packets.jsonl',current)
        for role in ['primary','secondary']:
            n=len(c['runtime'][role+'_groups'])
            ordered=sorted(current,key=lambda p:digest([role,p['blind_id']]))
            for shard in range(n):
                write_rows(root/f'data/{phase}_{role}_{shard}.jsonl',ordered[shard::n])
    prepared={str(p):sha(p) for p in sorted((root/'data').glob('*')) if p.is_file()}
    code_paths=[CONFIG,*sorted(Path('scripts').glob('*cycle10p*.py')),Path('tests/test_cycle10p_process.py')]
    identities={role:model_identity(c['judge'][role]) for role in ['primary','secondary']}
    weights={}
    for identity in identities.values():
        for name, info in identity['files'].items():
            if name.endswith('.safetensors'):
                resolved=info['resolved']
                if resolved not in weights:
                    print('Hashing weight',Path(resolved).name,flush=True)
                    weights[resolved]=sha(resolved)
    seal={'config_sha256':sha(cfg),'code_hashes':{str(p):sha(p) for p in code_paths},
          'prepared_hashes':prepared,'source_hashes':c['source_hashes'],'models':identities,
          'weight_hashes':weights,'environment':{p:importlib.metadata.version(p) for p in ['torch','transformers','accelerate','numpy','scipy']},
          'prompt_hashes':{'process':digest(PROCESS_PROMPT),'benchmark':digest(BENCHMARK_PROMPT)}}
    immutable(root/'runtime/seal.json',seal)
    print(canonical(read(root/'data/sampling_manifest.json')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=CONFIG)
    prepare(p.parse_args().config)
