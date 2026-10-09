"""Display already computed negative gaps and baseline-invalid reference comparisons."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from lazymode.rgb_criterion.common import *
from lazymode.rgb_criterion.plot import STYLE,TITLES,save


def main():
    path='configs/rgb_criterion_cycle36.json';c,root=config(path)
    authenticate(root/'reports/seal.json',path);authenticate(root/'reports/final_audit_seal.json',path)
    r=read(root/'reports/results.json');audit=read(root/'reports/final_audit.json');out=root/'figures'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(15,7),sharey=True)
    colors=['#7B9E87','#CC6677','#8EACCD','#E2E2E2']
    for ax,con in zip(axes,CONDITIONS):
        b=next(x for x in r['common_bounds'] if x['condition_pair']==con and x['score']==c['main_decomposition_score'])
        levels=[0,b['L0']['point'],b['L1']['point'],b['L2']['point'],1.]
        for k in range(4):
            start,end=levels[k:k+2];low=min(start,end);height=abs(end-start)
            ax.bar(k,height,bottom=low,width=.73,color=colors[k],edgecolor='white',hatch='///' if k==3 else None,zorder=2)
            if k==1:ax.annotate('',xy=(k,end),xytext=(k,start),arrowprops={'arrowstyle':'->','color':'#8C2941','lw':1.4},zorder=4)
            text=f'{end-start:+.1%}' if k in [1,2] else f'{end-start:.1%}'
            ax.text(k,low+height/2,text,ha='center',va='center',fontsize=10,color='black',zorder=5)
            if k<3:ax.hlines(end,k+.36,k+1-.36,color='.55',lw=.8)
        for level,key,col in [(levels[2],'L1','#8B6200'),(levels[3],'L2','#355779')]:
            ax.hlines(level,-.4,4.5,color=col,linestyle='--' if key=='L1' else '-.',lw=1)
            labelx=.85 if key=='L1' else 2.1
            offset=-.042 if key=='L1' else .035
            ax.text(labelx,level+offset,f'{key} {level:.1%}',ha='center',fontsize=9,color=col)
        subset=[p for p in r['points'] if p['condition_pair']==con]
        for i,p in enumerate(subset):
            _,col,marker=STYLE[p['arm']]
            ax.scatter(3.9+(i%3)*.14,p['metrics']['D_task']['point'],c=col,marker=marker,s=95 if p['arm']=='native' else 40,edgecolors='white',linewidths=.4,zorder=7)
        ax.set(title=TITLES[con],xticks=[0,1,2,3,4.05],xticklabels=['Native','Criterion\ngap','Ranking\ngap','Bank\nresidual','Actual\narms'],xlim=(-.6,4.5),ylim=(0,1.12))
        ax.tick_params(axis='x',labelsize=9);ax.grid(axis='y',alpha=.15)
        ax.text(2,1.055,'Native > L1: not a nonnegative error partition',color='#A33249',ha='center',fontsize=8)
        ax.text(1.8,.04,f"Fixed bank: {STYLE[b['answer_provider']][0]}\nMissing A proposals: {b['missing_k']}/64",ha='center',fontsize=9)
    axes[0].set_ylabel('Balanced task utility / fixed-bank reference')
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.suptitle('Figure B · Signed reference gaps expose the failed upper-bound premise',fontsize=15)
    handles=[Patch(facecolor=col,label=txt,hatch='///' if i==3 else None) for i,(col,txt) in enumerate(zip(colors,['L0: native task success','L1 − L0: negative criterion gap','L2 − L1: score-ranking gap','1 − L2: answer-bank residual']))]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.105),ncol=2,frameon=False,fontsize=10)
    fig.text(.5,.015,'Same prespecified nat readout and numerical values as the initial Figure B; waterfall layout preserves the negative components.\n'
             'Dots are actual arm task success (symbols from Figure A). These are conditional reference gaps, not identified causal error fractions.\n'
             'L2 depends on the answer provider and strict reference matching: the residual is not a demonstrated model-knowledge gap.\n'
             '95% bootstrap intervals and missing-proposal ranges are in the bound tables and all-readout supplement.',ha='center',fontsize=9)
    fig.subplots_adjust(top=.89,bottom=.26,wspace=.10,left=.065,right=.985)
    save(fig,out/'figure_B_signed_reference_gaps')
    validity={(x['condition_pair'],x['arm']):x for x in audit['own_reference_validity']}
    fig,ax=plt.subplots(figsize=(12,9))
    for j,b in enumerate(r['own_bounds']):
        m=b['robust_excess'];_,col,marker=STYLE[b['arm']]
        ax.hlines(j,*m['bootstrap95'],color=col,lw=1)
        ax.scatter(m['point'],j,marker=marker,color=col,s=45)
        ax.scatter(b['bonferroni_one_sided95_lower'],j,marker='|',color=col,s=110)
    labels=[]
    for b in r['own_bounds']:
        invalid=validity[b['condition_pair'],b['arm']]['native_policy_same_bank_above_optimistic_L1']
        labels.append(TITLES[b['condition_pair']].split(' (')[0]+' · '+STYLE[b['arm']][0]+('  †' if invalid else ''))
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel='Actual D_task − optimistic own-score / own-answer-bank L1')
    ax.invert_yaxis();ax.axvline(0,color='black',ls='--');ax.grid(axis='x',alpha=.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.suptitle('Own-score exceedances: all eight positive comparisons have invalid baseline bounds',fontsize=13)
    fig.text(.5,.018,'† Native policy already exceeds this scalar reference using the SAME answer bank, even granting all missing proposals in L1.\n'
             'Thus these readouts cannot upper-bound native policy; positive random-arm excess is not improved discrimination.\n'
             'Bars: paired-root bootstrap95. Ticks: Bonferroni one-sided95% lower bounds across20 points.\n'
             'No named learned direction has a robust positive excess. Non-exceedance does not prove criterion-only behavior.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.34,bottom=.16,top=.92);save(fig,out/'supplement_own_score_excess_validity')
    files=[p for stem in ['figure_B_signed_reference_gaps','supplement_own_score_excess_validity'] for p in out.glob(stem+'.*')]
    seal(root,'figures/presentation_validity_seal.json',path,files+[root/'reports/seal.json',root/'reports/final_audit_seal.json',Path(__file__)],
         numerical_estimates_unchanged=True,reason='Initial native>L1 in all panels: signed layout and same-bank validity flags prevent a misleading positive stack.')
    print('Rendered two validity-explicit figures in PNG/PDF/SVG; no numerical estimate changed.')

if __name__=='__main__':main()
