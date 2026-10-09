"""Frozen paired-root estimands; no output-conditioned arm or metric choice."""
from collections import Counter
import itertools
import numpy as np
from scipy.stats import binom,binomtest
from .common import *


def exact_p(b,c):
    return float(binomtest(int(b),int(b+c),.5,alternative='two-sided').pvalue) if b+c else 1.


def prospective_power(n):
    result={}
    for delta in [.05,.15]:
        probability=0.
        for m in range(n+1):
            for better in range(m+1):
                if exact_p(better,m-better)<=.05:
                    probability+=binom.pmf(m,n,.3)*binom.pmf(better,m,(.3+delta)/.6)
        result[str(delta)]=float(probability)
    return {'n_roots':n,'discordance_assumption':.3,'two_sided_alpha':.05,
            'power_by_absolute_effect':result,'not_a_guarantee_of_observed_discordance':True}


def verify(path=CONFIG):
    from .inference import requests,check_pair
    from lazymode.answerability_sdt_rgb.budget import Budget
    c,root=config(path);m=authenticate(root/'data/frozen.json',path)
    inputs=list(rows(root/'data/inputs.jsonl'));jobs={r['request_id']:r for r in requests(c,inputs)}
    files=sorted((root/'records').glob('*.json'));records=[read(p) for p in files]
    require(len(records)==len(jobs),'Subject generation incomplete')
    by={}
    for r in records:
        q=r['request'];require(q==jobs[q['request_id']],'Request identity drift')
        by[q['root_id'],q['condition'],q['arm']]=r
        require(digest(r['response'])==r['response_sha256'],'Response hash')
        require(r['total_tokens']<= (16384 if q['arm']=='N' else 1539),'Response cap')
    for key in {(q['root_id'],q['condition']) for q in jobs.values()}:
        n,f=by[*key,'N'],by[*key,'F'];require(n['gpu']==f['gpu'],'Paired device drift');check_pair(c,n,f)
    budget=Budget(root,c['budget']);summary=budget.summary()
    require(len(summary['counts'])==1 and summary['counts'][0]['status']=='complete','Unresolved or unexpected subject calls')
    counts=summary['counts'][0]
    require(counts['calls']==len(jobs) and counts['generated_tokens']==sum(r['total_tokens'] for r in records),'Ledger accounting')
    with budget.connect() as db:
        for key,p,h in db.execute('SELECT id,artifact,sha FROM calls'):
            require(key in jobs and sha(p)==h,'Budget receipt drift')
    size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    require(size<=c['budget']['output_gib_ceiling']*1024**3,'Disk budget')
    report={'records':len(records),'paired_prefix_checks':len(records)//2,'budget':summary,
            'bytes':size,'fired':sum(bool(r['intervention']) for r in records),
            'malformed':sum(r['phases']['open_count']!=1 or r['phases']['reopened_thinking'] for r in records)}
    seal(root,'runtime/generation_verified.json',path,[root/'data/frozen.json',*files],**report)
    return report


def ci(x):return [float(z) for z in np.quantile(x,[.025,.975])]


def outcome_vector(items):return np.array([0 if r['success'] is None else r['success'] for r in items],float)


def unresolved_id(r):
    return r['blind_id'] if r['condition']=='U' else r['root_id']+':'+r['blind_id']


def paired_interval(n,f,weights):
    """Exact linear identification extrema; identical unknown literals are tied."""
    delta=outcome_vector(f)-outcome_vector(n);draws=weights@delta
    coefficients={}
    for sign,arm in [(-1,n),(1,f)]:
        for i,r in enumerate(arm):
            if r['success'] is None:
                coefficients.setdefault(unresolved_id(r),np.zeros(len(n)))[i]+=sign
    low,high=draws.copy(),draws.copy();pointlow=pointhigh=float(delta.mean())
    for v in coefficients.values():
        a=weights@v;low+=np.minimum(a,0);high+=np.maximum(a,0)
        pointlow+=min(float(v.mean()),0);pointhigh+=max(float(v.mean()),0)
    return {'difference':float(delta.mean()),'ci95':ci(draws),'identification_bounds':[pointlow,pointhigh],
            'unknown_adverse_ci95':[float(np.quantile(low,.025)),float(np.quantile(high,.975))]},draws


def p_range(n,f):
    unknown=sorted({unresolved_id(r) for r in n+f if r['success'] is None})
    require(len(unknown)<=20,'More than20 unresolved endpoint groups: do not claim significance before resolving or conservative-method amendment')
    low,high=1.,0.;discordances=set()
    for bits in itertools.product([0,1],repeat=len(unknown)):
        assignment=dict(zip(unknown,bits))
        def value(r):return r['success'] if r['success'] is not None else assignment[unresolved_id(r)]
        b=sum(value(x)==0 and value(y)==1 for x,y in zip(n,f));d=sum(value(x)==1 and value(y)==0 for x,y in zip(n,f))
        pair=(b,d)
        if pair not in discordances:
            discordances.add(pair);p=exact_p(b,d);low=min(low,p);high=max(high,p)
    return {'p_value_range':[low,high],'unknown_groups':len(unknown),'feasible_discordant_counts':[list(x) for x in sorted(discordances)]}


def analyze(path=CONFIG):
    c,root=config(path);authenticate(root/'audit/completed.json',path)
    authenticate(root/'runtime/generation_verified.json',path)
    labels=list(rows(root/'labels.jsonl'));keys=sorted({r['root_id'] for r in labels});n=len(keys)
    by={(r['root_id'],r['condition'],r['arm']):r for r in labels};require(len(by)==4*n,'Label denominator')
    rng=np.random.default_rng(c['measurement']['bootstrap_seed'])
    counts=rng.multinomial(n,np.full(n,1/n),size=c['measurement']['bootstrap_resamples'])
    w=counts/n;effects={};cells={};arrays={'root_bootstrap_counts':counts};early=[]
    for condition in ['A','U']:
        arms={a:[by[k,condition,a] for k in keys] for a in ['N','F']}
        effect,draws=paired_interval(arms['N'],arms['F'],w);arrays[condition+'_success_difference']=draws
        effect.update(p_range(arms['N'],arms['F']))
        native,f=arms['N'],arms['F']
        effect['known_transitions']=dict(Counter(str(x['success'])+'->'+str(y['success']) for x,y in zip(native,f)))
        for arm,items in arms.items():
            lower=outcome_vector(items);upper=np.array([1 if r['success'] is None else r['success'] for r in items])
            tokens=np.array([r['total_tokens'] for r in items]);boot=w@tokens
            cells[condition+'_'+arm]={'n':n,'success_count_lower':int(lower.sum()),'success_rate':float(lower.mean()),
              'success_ci95':ci(w@lower),'success_identification_bounds':[float(lower.mean()),float(upper.mean())],
              'success_unknown_envelope_ci95':[float(np.quantile(w@lower,.025)),float(np.quantile(w@upper,.975))],
              'mean_tokens':float(tokens.mean()),'mean_tokens_ci95':ci(boot),
              'cap_rate':sum(r['capped'] for r in items)/n,'unfinished_rate':sum(r['state']=='UNFINISHED' for r in items)/n,
              'unknown_rate':sum(r['success'] is None for r in items)/n,'trigger_rate':sum(r['triggered'] for r in items)/n,
              'states':dict(Counter(r['state'] for r in items))}
        td=np.array([y['total_tokens']-x['total_tokens'] for x,y in zip(native,f)])
        effect['mean_token_difference']=float(td.mean());effect['mean_token_difference_ci95']=ci(w@td)
        for metric,func in [('cap',lambda r:r['capped']),('unfinished',lambda r:r['state']=='UNFINISHED')]:
            diff=np.array([int(func(y))-int(func(x)) for x,y in zip(native,f)])
            effect[metric+'_rate_difference']=float(diff.mean());effect[metric+'_difference_ci95']=ci(w@diff)
        effects[condition]=effect
    # Balanced A/U resampling uses the SAME sampled root multiplicities.
    combined=[]
    for arm in ['N','F']:
        combined.append([by[k,cond,arm] for k in keys for cond in ['A','U']])
    mix,mixdraw=paired_interval(*combined,np.repeat(w/2,2,axis=1));arrays['balanced_success_difference']=mixdraw
    mixedtokens=np.array([np.mean([by[k,cond,'F']['total_tokens']-by[k,cond,'N']['total_tokens'] for cond in ['A','U']]) for k in keys])
    mix.update(mean_token_difference=float(mixedtokens.mean()),mean_token_difference_ci95=ci(w@mixedtokens))
    for arm in ['N','F']:
        mix[arm]={'success_rate':float(np.mean([cells[cond+'_'+arm]['success_rate'] for cond in ['A','U']])),
                  'mean_tokens':float(np.mean([cells[cond+'_'+arm]['mean_tokens'] for cond in ['A','U']]))}
    suspicion=list(rows(root/'early_suspicion.jsonl'))
    suspect={r['request_id']:r['label'] for r in suspicion}
    require(len(suspect)==2*n,'Missing early suspicion labels')
    for condition in ['A','U']:
        table=Counter()
        for k in keys:
            nr,fr=by[k,condition,'N'],by[k,condition,'F']
            table[(suspect[nr['request_id']],nr['state'],fr['state'])]+=1
        early += [{'condition':condition,'early_label':key[0],'native_state':key[1],'F_state':key[2],'n':v} for key,v in sorted(table.items())]
    primary=effects['U'];bounds=primary['unknown_adverse_ci95'];pmax=primary['p_value_range'][1]
    interpretation='inconclusive_primary'
    if pmax<=.05 and bounds[0]>0:interpretation='supports_H_help_on_U_only'
    if pmax<=.05 and bounds[1]<0:interpretation='supports_H_harm_on_U'
    result={'n_roots':n,'primary':'U_F_minus_N','primary_interpretation':interpretation,
      'cells':cells,'paired_effects':effects,'balanced':mix,'early_suspicion_transitions':early,
      'native_U_to_A_token_ratio':cells['U_N']['mean_tokens']/cells['A_N']['mean_tokens'],
      'native_U_to_A_token_ratio_ci95':ci((w@np.array([by[k,'U','N']['total_tokens'] for k in keys]))/(w@np.array([by[k,'A','N']['total_tokens'] for k in keys]))),
      'A_material_loss_warning':effects['A']['difference']<=-.05,
      'small_U_effect_supported':bounds[0]>-.05 and bounds[1]<.05,
      'reviewer':'Codex_not_human_gold','limitations':['Codex input/output review is not human gold',
         'Keyword-screened expression is not internal belief','One model/prompt/frozen closure',
         'No equivalence conclusion from nonsignificance','No double-win claim without A noninferiority evidence']}
    immutable(root/'reports/results.json',result)
    np.savez_compressed(root/'reports/bootstrap.npz',**arrays)
    render(root,result)
    seal(root,'runtime/finalized.json',path,[root/'reports/results.json',root/'reports/bootstrap.npz',
         root/'early_suspicion.jsonl',root/'audit/completed.json',root/'figures/paired_results.png',root/'figures/paired_results.pdf'])
    return result


def render(root,r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.4));colors=['#333d49','#cb6339']
    for j,arm in enumerate(['N','F']):
        cells=[r['cells'][condition+'_'+arm] for condition in ['A','U']]
        x=np.arange(2)+(j-.5)*.26
        y=np.array([c['success_rate'] for c in cells])*100
        lo=np.array([c['success_unknown_envelope_ci95'][0] for c in cells])*100
        hi=np.array([c['success_unknown_envelope_ci95'][1] for c in cells])*100
        axes[0].errorbar(x,y,yerr=[y-lo,hi-y],fmt='o',capsize=4,color=colors[j],label='Native' if arm=='N' else 'Forced close at 512')
        y=np.array([c['mean_tokens'] for c in cells]);lo=np.array([c['mean_tokens_ci95'][0] for c in cells]);hi=np.array([c['mean_tokens_ci95'][1] for c in cells])
        axes[1].errorbar(x,y,yerr=[y-lo,hi-y],fmt='o',capsize=4,color=colors[j])
    for ax in axes:
        ax.set_xticks([0,1],['Complete (A)','Missing premise (U)']);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Task success (%)');axes[0].set_ylim(-3,103);axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Mean full response tokens')
    fig.suptitle('MiP-GSM8K / Qwen3-1.7B / paired N vs F')
    fig.text(.5,.02,f"{r['n_roots']} independent roots; 95% paired-root bootstrap; Codex review, not human gold",ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.94]);(root/'figures').mkdir(exist_ok=True)
    for ext in ['png','pdf']:fig.savefig(root/f'figures/paired_results.{ext}',dpi=180)
    plt.close(fig)
