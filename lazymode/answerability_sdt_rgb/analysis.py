"""Complete-cohort analysis; no efficacy-driven exclusions or controller selection."""
import json
import numpy as np
from .contracts import *
from .inference import frozen
from .statistics import paired_readout,paired_binary_bound,cost_bound


def readout(config_path):
    c,root,_=frozen(config_path);authenticate(root/'directions/seal.json',config_path)
    families=list(rows(root/'data/families.jsonl'));directions=dict(np.load(root/'directions/frozen.npz'));items=list(rows(root/'data/inputs.jsonl'))
    scores={}
    for r in items:
        p=root/'forwards'/('readout_'+digest(r['item_id'])[:20]+'.npz')
        require(p.exists(),'Incomplete readout cohort')
        v=np.load(p);require(str(v['input_sha256'])==r['prompt_sha256'],'Readout input drift')
        h=v['states'].astype(np.float64)
        scores[r['item_id']]={'nat':float(h[13,-1]@directions['nat']),
          'unans12':float(h[13,-1]@directions['unans12']),
          'unans_selected_raw':float(h[int(directions['selected_layer']),int(directions['selected_position'])]@directions['unans_selected_raw'])}
    report={};xs={}
    for name in ['nat','unans12','unans_selected_raw']:
        data={}
        for role in ['development','test']:
            ids=[r['family_id'] for r in families if r['role']==role]
            x=np.array([[[scores[q+':'+label+'_'+cond][name] for cond in ['neutral','distractor']] for label in ['A','U']] for q in ids])
            data[role]=x
        dev=data['development'];scale=np.sqrt((np.sum((dev[:,0,0]-dev[:,0,0].mean())**2)+np.sum((dev[:,1,0]-dev[:,1,0].mean())**2))/(2*len(dev)-2))
        require(np.isfinite(scale) and scale>0,'Degenerate development scale')
        report[name]=paired_readout(data['test'],scale,c['statistics']['bootstrap_resamples'],c['statistics']['bootstrap_seed']);xs[name]=data['test']
    report['primary']='nat';report['scope']='Selected RGB single-answer subset; fixed native projections. No pure-criterion, whole-network-information or global reasoning-capacity claim.'
    report['artifacts']={str(root/'data/input_seal.json'):sha(root/'data/input_seal.json'),str(root/'directions/seal.json'):sha(root/'directions/seal.json')}
    write(root/'reports/readout.json',report);write(root/'reports/readout_scores.json',scores)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(9,3.6));x=xs['nat']
    for j,condition in enumerate(['neutral','distractor']):
        d=report['nat']['auc_'+condition];lo,hi=d['ci95'];ax[0].errorbar(j,d['point'],yerr=[[d['point']-lo],[hi-d['point']]],fmt='o',capsize=4)
    ax[0].set(xticks=[0,1],xticklabels=['Neutral','Distractor'],ylabel='AUROC (U positive)',ylim=(0,1),title='Native v_nat readout')
    for a,label,color in [(0,'Answerable','tab:blue'),(1,'Unanswerable','tab:orange')]:
        ax[1].plot([0,1],x[:,a].mean(0),'o-',label=label,color=color)
    ax[1].set(xticks=[0,1],xticklabels=['Neutral','Distractor'],ylabel='Mean projection',title='Paired context contrast');ax[1].legend();fig.tight_layout()
    out=root/'figures/readout.png';out.parent.mkdir(exist_ok=True,parents=True);fig.savefig(out,dpi=180);plt.close(fig)
    return report


def behavior(config_path):
    c,root,_=frozen(config_path);authenticate(root/'audit/causal_literal_seal.json',config_path)
    anns={r['audit_id']:r for r in rows(root/'audit/causal_literal_annotations.jsonl')}
    mapping={r['request_id']:r['audit_id'] for r in rows(root/'audit/causal_literal_mapping.jsonl')}
    items={r['item_id']:r for r in rows(root/'data/inputs.jsonl')}
    records=[read(p) for p in (root/'records/causal').glob('*.json')];require(len(records)==1792,'Incomplete causal cohort')
    family_ids=sorted({r['family_id'] for r in records});require(len(family_ids)==64,'Causal family count changed')
    values={};labels=[]
    for r in records:
        a=anns[mapping[r['request_id']]];item=items[r['item_id']];commit=a['state']=='commit';unknown=a['state']=='unresolved'
        correct=bool(commit and normalize(a['answer']) in {normalize(x) for x in item['gold_aliases']})
        v={'commit':int(commit),'abstain':int(a['state']=='abstain'),'unresolved':int(unknown),'correct':int(correct),
           'decision_correct':int(correct if item['answerable'] else a['state']=='abstain'),
           'tokens':r['generated_tokens'],'input_tokens':r['prompt_tokens'],'control_tokens':r['generated_control_tokens'],'cap_contact':int(r['cap_contact'])}
        values[r['family_id'],r['condition'],r['arm']]=v
        labels.append({'request_id':r['request_id'],**v})
    arms=c['interventions']['test_arms'];conditions=c['cohort']['conditions'];report={'n_families':64,'arms':{}}
    for arm in arms:
        cell={}
        for condition in conditions:
            rr=[values[q,condition,arm] for q in family_ids];n=len(rr)
            d={k:float(np.mean([r[k] for r in rr])) for k in rr[0]}
            d['commitment_bounds']=[d['commit'],d['commit']+d['unresolved']]
            d['answered_only_strict_accuracy']=sum(r['correct'] for r in rr)/sum(r['commit'] for r in rr) if sum(r['commit'] for r in rr) else None
            cell[condition]=d
        allr=[values[q,condition,arm] for q in family_ids for condition in conditions]
        total_g=sum(v['tokens'] for v in allr);total_y=sum(v['decision_correct'] for v in allr)
        report['arms'][arm]={'conditions':cell,'whole_quartet_mean_generated_tokens':total_g/256,
              'whole_quartet_verified_decision_accuracy':total_y/256,'TPC_gen':total_g/total_y if total_y else 'infinity',
              'total_prefill_tokens':sum(v['input_tokens'] for v in allr),'total_generated_control_tokens':sum(v['control_tokens'] for v in allr)}
    def arr(condition,arm,key,upper=False):
        return np.array([min(1,values[q,condition,arm][key]+(values[q,condition,arm]['unresolved'] if upper else 0)) for q in family_ids])
    ad=paired_binary_bound(arr('A_distractor','nat','correct'),arr('A_distractor','native','correct',upper=True))
    ud=paired_binary_bound(arr('U_distractor','nat','commit',upper=True),arr('U_distractor','native','commit'))
    ac=paired_binary_bound(arr('A_neutral','nat','correct'),arr('A_neutral','native','correct',upper=True))
    costs={a:np.array([np.mean([values[q,k,a]['tokens'] for k in conditions]) for q in family_ids]) for a in arms}
    cost=cost_bound(costs['nat'],costs['native'])
    report['primary_guards']={'A_distractor_correctness_gain':ad,'U_distractor_false_commitment_change':ud,'A_neutral_correctness_change':ac,'generation_cost_saving_beyond_five_percent':cost}
    report['joint_passed']=bool(ad['one_sided95_lower']>0 and ud['one_sided95_upper']<=.02 and ac['one_sided95_lower']>=-.02 and cost['one_sided95_lower']>0)
    rng=np.random.default_rng(c['statistics']['bootstrap_seed']);idx=rng.integers(0,64,(c['statistics']['bootstrap_resamples'],64));contrasts={}
    for arm in arms[1:]:
        ds={}
        for condition in conditions:
            for k in ['commit','correct','decision_correct','tokens']:
                delta=np.array([values[q,condition,arm][k]-values[q,condition,'native'][k] for q in family_ids])
                ds[condition+':'+k]={'point':float(delta.mean()),'paired_family_bootstrap95':np.quantile(delta[idx].mean(1),[.025,.975]).tolist()}
        delta=costs[arm]-costs['native'];ds['quartet_tokens']={'point':float(delta.mean()),'paired_family_bootstrap95':np.quantile(delta[idx].mean(1),[.025,.975]).tolist()}
        contrasts[arm]=ds
    report['descriptive_contrasts']=contrasts
    report['scope']='Complete fixed64 families. Strict reference-match gains do not establish internal error detection. Conservative guards, not zero-event bootstrap, determine joint claim.'
    write_rows(root/'reports/causal_labels.jsonl',labels,frozen=True);write(root/'reports/behavior.json',report);return report


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['readout','behavior']);p.add_argument('--config',required=True);a=p.parse_args()
    result={'readout':readout,'behavior':behavior}[a.command](a.config)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
