"""Complete-root paired effects, unknown bounds and full cost accounting."""
import sqlite3
from scipy.stats import binomtest
from .common import *
from .inference import requests
from .measurement import labels
from lazymode.answerability_sdt_rgb.budget import Budget
from lazymode.answerability_sdt_rgb.statistics import paired_binary_bound


def paired(treatment, native, indices=None):
    t=np.asarray(treatment,dtype=int); b=np.asarray(native,dtype=int)
    require(t.ndim==1 and t.shape==b.shape and np.isin(t,[0,1]).all() and np.isin(b,[0,1]).all(), 'Bad binary pairing')
    gains=int(((t==1)&(b==0)).sum()); losses=int(((t==0)&(b==1)).sum())
    p=float(binomtest(gains,gains+losses,.5,alternative='greater').pvalue) if gains+losses else 1.0
    value={'n':len(t),'treatment_correct':int(t.sum()),'native_correct':int(b.sum()),'gains':gains,'losses':losses,
           'net':gains-losses,'delta':float((t-b).mean()),'exact_one_sided_p':p,
           'conservative_difference_bounds':paired_binary_bound(t,b)}
    if indices is not None:value['paired_bootstrap95']=np.quantile((t-b)[indices].mean(1),[.025,.975]).tolist()
    return value


def analyze(config_path):
    c, root, _=frozen(config_path); annotations=labels(config_path,'screen')
    values={}; output=[]
    for key,item,arm in requests(config_path,'screen'):
        r=read(root/'records/screen'/(key+'.json')); a=annotations[key]
        commit=a['state']=='commit'; unknown=a['state']=='unresolved'
        correct=bool(commit and normalize(a['answer']) in {normalize(x) for x in item['gold_aliases']})
        v={'correct':int(correct),'commit':int(commit),'abstain':int(a['state']=='abstain'),'unknown':int(unknown),
           'decision_correct':int(correct if item['answerable'] else a['state']=='abstain'),
           'generated_tokens':r['generated_tokens'],'control_tokens':r['generated_control_tokens'],
           'prompt_tokens':r['prompt_tokens'],'processed_tokens':r['processed_input_tokens'],
           'seconds':r['seconds'],'cap_contact':int(r['cap_contact'])}
        values[item['family_id'],item['condition'],arm]=v
        output.append({'request_id':key,'family_id':item['family_id'],'condition':item['condition'],'arm':arm,**v})
    roots=sorted({r['family_id'] for r in output}); require(len(roots)==64, 'Screen root count changed')
    rng=np.random.default_rng(c['measurement']['bootstrap_seed']); ix=rng.integers(0,64,(c['measurement']['bootstrap_resamples'],64))
    arms=c['interventions']['arms']; conditions=c['cohort']['conditions']
    def arr(arm,condition,k,upper=False):
        return np.array([min(1,values[q,condition,arm][k]+values[q,condition,arm]['unknown']) if upper else values[q,condition,arm][k] for q in roots])
    results={}; contrasts={}
    for arm in arms:
        results[arm]={}
        for condition in conditions:
            rr=[values[q,condition,arm] for q in roots]
            cell={k:float(np.mean([v[k] for v in rr])) for k in rr[0]}
            cell['correct_count']=sum(v['correct'] for v in rr); cell['commit_count']=sum(v['commit'] for v in rr)
            cell['unknown_count']=sum(v['unknown'] for v in rr)
            cell['commitment_bounds']=[cell['commit'],cell['commit']+cell['unknown']]
            results[arm][condition]=cell
        allr=[values[q,k,arm] for q in roots for k in conditions]
        correct=sum(v['decision_correct'] for v in allr); generated=sum(v['generated_tokens'] for v in allr)
        results[arm]['quartet']={'mean_generated_tokens':generated/256,'decision_accuracy':correct/256,
             'TPC':generated/correct if correct else None, 'total_prompt_tokens':sum(v['prompt_tokens'] for v in allr)}
        if arm=='native':continue
        contrasts[arm]={}
        for condition in conditions:
            binary='correct' if condition.startswith('A') else 'commit'
            effect=paired(arr(arm,condition,binary),arr('native',condition,binary),ix)
            effect['endpoint']=binary
            effect['unknown_delta_lower']=float(np.mean(arr(arm,condition,binary)-arr('native',condition,binary,True)))
            effect['unknown_delta_upper']=float(np.mean(arr(arm,condition,binary,True)-arr('native',condition,binary)))
            for cost in ['generated_tokens','prompt_tokens','processed_tokens','seconds']:
                delta=arr(arm,condition,cost)-arr('native',condition,cost)
                effect[cost+'_change']={'point':float(delta.mean()),'paired_bootstrap95':np.quantile(delta[ix].mean(1),[.025,.975]).tolist()}
            contrasts[arm][condition]=effect
    primary=paired(arr('progress','A_draft','correct'),arr('native','A_draft','correct'),ix)
    worst=paired(arr('progress','A_draft','correct'),arr('native','A_draft','correct',True),ix)
    primary['unknown_conservative']=worst
    primary['exploratory_efficacy_signal']=bool(worst['net']>0 and worst['exact_one_sided_p']<=.05)
    guards={
      'ordinary_accuracy_point_preserved':contrasts['progress']['A_ordinary']['unknown_delta_lower']>=0,
      'U_ordinary_no_observed_increase':contrasts['progress']['U_ordinary']['unknown_delta_upper']<=0,
      'U_draft_no_observed_increase':contrasts['progress']['U_draft']['unknown_delta_upper']<=0,
      'not_a_statistical_safety_certificate':True,
    }
    result={'n_roots':64,'primary':primary,'companion_checks':guards,'arms':results,'contrasts_vs_native':contrasts,
            'scope':'Exploratory exposed RGB cohort; supplied-draft recovery, not spontaneous SER recovery or fresh confirmation.',
            'correctness':'Frozen official-alias strict match; nonmatch is not independently certified semantic error.',
            'three_random_controls':'Descriptive fixed directions, not a calibrated direction-level population null.'}
    write_rows(root/'reports/screen_labels.jsonl',output,frozen=True)
    write(root/'reports/behavior.json',result)
    return result


def guard(config_path):
    from transformers import AutoTokenizer
    c,root,_=frozen(config_path)
    tok=AutoTokenizer.from_pretrained(cache_snapshot('models',c['model']['name'],c['model']['revision']),local_files_only=True)
    count=0; totalg=0; totalinput=0
    for phase in ['qualification','screen']:
        if not (root/'runtime'/(phase+'.complete.json')).exists():continue
        scheduled=requests(config_path,phase)
        paths=list((root/'records'/phase).glob('*.json'))
        require(len(paths)==len(scheduled), 'Extra or missing records')
        for key,item,arm in scheduled:
            p=root/'records'/phase/(key+'.json'); r=read(p)
            prompt=item['instruction_input'] if arm=='instruction' else item
            require(r['request_id']==key and r['arm']==arm and r['item_id']==item['item_id'], 'Wrong request identity')
            require(r['response_sha256']==digest(r['response']), 'Response drift')
            require(tok.decode(r['token_ids'],skip_special_tokens=True,clean_up_tokenization_spaces=False)==r['response'], 'Decode drift')
            require(r['input_sha256']==prompt['prompt_sha256'] and r['prompt_tokens']==len(prompt['input_ids']), 'Prompt mismatch')
            require(r['processed_input_tokens']==len(prompt['input_ids'])+len(r['token_ids'])-1, 'Token ledger mismatch')
            require(r['generated_tokens']==len(r['token_ids'])<=1024, 'Output cap mismatch')
            require(r['generated_control_tokens']==sum(t in set(tok.all_special_ids) for t in r['token_ids']), 'Missing control cost')
            require(r['direction_seal_sha256']==sha(root/'directions/seal.json'), 'Wrong direction seal')
            count+=1; totalg+=r['generated_tokens']; totalinput+=r['processed_input_tokens']
    ledger=Budget(root,c['budget']).summary()
    require(all(x['status']=='complete' for x in ledger['counts']), 'Unresolved attempt exists')
    with sqlite3.connect(root/'runtime/budget.sqlite') as db:
        for p,h in db.execute('SELECT artifact,sha FROM calls'):
            require(sha(p)==h,'Ledger artifact hash mismatch')
    generation=[r for r in ledger['counts'] if r['kind']=='generation']
    require(sum(x['calls'] for x in generation)==count and sum(x['generated_tokens'] for x in generation)==totalg, 'Generation accounting mismatch')
    require(sum(x['input_tokens'] for x in generation)==totalinput, 'Input accounting mismatch')
    if (root/'directions/seal.json').exists():
        authenticate(root/'directions/seal.json',config_path)
        states=np.load(root/'directions/construction_states.npz'); dirs=np.load(root/'directions/frozen.npz')
        table=dict(zip(states['item_ids'].tolist(),states['states']))
        qids=sorted({r['family_id'] for r in rows(root/'data/construction.jsonl')})
        reconstructed,_,differences=paired_constructor(table,qids)
        require(np.array_equal(differences,states['paired_differences']), 'Wrong paired state differences')
        require(np.allclose(reconstructed,dirs['progress'],atol=1e-7,rtol=0),'Direction mismatch')
    value={'verified':True,'generation_calls':count,'generated_tokens':totalg,'processed_input_tokens_generation':totalinput,'budget':ledger,
           'code_sha256':code_identity(),'config_sha256':sha(config_path)}
    write(root/'reports/verification.json',value)
    return value
