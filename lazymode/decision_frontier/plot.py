"""Portable plots: task utility, conditional bank references and explicit uncertainty."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def upper_frontier(points):
    """Upper concave envelope of observed points and their random mixtures."""
    by_x={}
    for x,y in points:by_x[x]=max(y,by_x.get(x,-np.inf))
    stack=[]
    for p in sorted(by_x.items()):
        while len(stack)>=2:
            a,b=stack[-2:]
            cross=(b[0]-a[0])*(p[1]-b[1])-(b[1]-a[1])*(p[0]-b[0])
            if cross>=0:stack.pop()
            else:break
        stack.append(p)
    return np.array(stack)


def save(fig,path):
    for ext in ['png','pdf','svg']:fig.savefig(str(path)+'.'+ext,dpi=200,bbox_inches='tight')
    plt.close(fig)


def bar(ax,x,y,bounds,color,vertical=False,width=1,alpha=1):
    lo,hi=bounds
    if lo is None or hi is None:return
    if vertical:ax.plot([x,x],[lo,hi],color=color,lw=width,alpha=alpha,zorder=2)
    else:ax.plot([lo,hi],[y,y],color=color,lw=width,alpha=alpha,zorder=2)


def render(result,out,condition_order=None,arm_labels=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cons=condition_order or sorted({p['condition'] for p in result['points']})
    labels=arm_labels or {};arms=sorted({p['arm'] for p in result['points']},key=lambda a:(a!='native',a))
    palette=plt.get_cmap('tab10');colors={a:('black' if a=='native' else palette(i%10)) for i,a in enumerate(arms)}
    markers={a:['*','o','s','^','v','D','P','X','<','>'][i%10] for i,a in enumerate(arms)}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    banks={b['condition']:b for b in result['banks']}
    fig,axes=plt.subplots(1,len(cons),figsize=(5*len(cons),5.6),squeeze=False)
    for ax,con in zip(axes[0],cons):
        pp=[p for p in result['points'] if p['condition']==con]
        cap=banks[con]['anchored_A_reference'];ax.axhspan(*cap['ci95'],color='#999999',alpha=.10)
        ax.axhline(cap['point'],color='#666666',ls='--',lw=1.2)
        cap_unknown=cap['unknown_bounds']
        if cap_unknown[1]>cap_unknown[0]:ax.axhspan(*cap_unknown,color='#666666',alpha=.2)
        xy=[(p['metrics']['F']['point'],p['metrics']['H_correct']['point']) for p in pp]
        hull=upper_frontier(xy);ax.plot(hull[:,0],hull[:,1],color='#8c6d31',lw=1.3,alpha=.7,zorder=1)
        for utility in [.5,.6,.7,.8,.9]:
            x=np.linspace(0,1,100);y=x+2*utility-1;ax.plot(x,y,color='#e2e2e2',lw=.6,zorder=0)
        for p in sorted(pp,key=lambda p:p['arm']=='native'):
            arm=p['arm'];m=p['metrics'];x=m['F']['point'];y=m['H_correct']['point'];co=colors[arm]
            bar(ax,x,y,m['F']['ci95'],co,alpha=.5);bar(ax,x,y,m['H_correct']['ci95'],co,True,alpha=.5)
            bar(ax,x,y,m['F']['unknown_bounds'],co,width=4);bar(ax,x,y,m['H_correct']['unknown_bounds'],co,True,width=4)
            ax.scatter(x,y,c=[co],marker=markers[arm],s=125 if arm=='native' else 55,zorder=5 if arm=='native' else 4,edgecolors='white',linewidths=.5)
        ax.set(xlim=(-.025,1.015),ylim=(0,1),title=con.capitalize(),xlabel='F: commitment on unanswerable inputs',ylabel='Correct answers / all answerable inputs')
        ax.grid(alpha=.12)
    handles=[Line2D([],[],color=colors[a],marker=markers[a],ls='',label=labels.get(a,a),markersize=8) for a in arms]
    handles += [Line2D([],[],color='#666666',ls='--',label='Native-anchored bank reference'),Line2D([],[],color='#8c6d31',label='Observed-arm mixture envelope')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.02),ncol=4,frameon=False)
    fig.suptitle('RGB: correctness–commitment operating points (64 reused roots)',fontsize=14)
    fig.text(.5,.01,'Thin bars: paired-root 95% CIs; thick ranges: UNKNOWN bounds. Bank line is not a universal knowledge ceiling.\nGray diagonals use (H_correct + 1 − F)/2; unfinished U outputs require the separate task-success view.',ha='center',fontsize=8)
    fig.subplots_adjust(bottom=.35,top=.87,wspace=.28);save(fig,out/'figure_A_correctness_plane')

    fig,axes=plt.subplots(1,len(cons),figsize=(5*len(cons),5.6),squeeze=False)
    for ax,con in zip(axes[0],cons):
        pp=[next((p for p in result['points'] if p['condition']==con and p['arm']==a),None) for a in arms if a!='native'];pp=[p for p in pp if p]
        for i,p in enumerate(pp):
            s=p['vs_native']['D_task'];x=100*s['point'];co=colors[p['arm']]
            bar(ax,x,i,np.array(s['ci95'])*100,co);bar(ax,x,i,np.array(s['unknown_bounds'])*100,co,width=4)
            ax.scatter(x,i,color=co,marker=markers[p['arm']],s=45)
        ax.axvline(0,color='black',lw=1);ax.set_yticks(range(len(pp)),[labels.get(p['arm'],p['arm']) for p in pp]);ax.invert_yaxis()
        ax.set(title=con.capitalize(),xlabel='Task success minus native (percentage points)');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Paired task utility: correct A answers and explicit U abstentions',fontsize=14)
    fig.text(.5,.015,'Unfinished outputs count as failures; UNKNOWN retained in thick ranges. Thin lines: 95% paired-root CIs; no multiplicity-adjusted discovery claim.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.93));save(fig,out/'figure_B_paired_task_effects')

    readouts=result['readout_validity'];names=sorted({r['score'] for r in readouts})
    fig,axes=plt.subplots(3,len(cons),figsize=(5*len(cons),10),squeeze=False)
    for j,con in enumerate(cons):
        rr=[next(r for r in readouts if r['condition']==con and r['score']==name) for name in names]
        for i,r in enumerate(rr):
            for key,offset,co in [('AUROC_A_vs_U',-.12,'#2878b5'),('AUROC_native_commit',.12,'#d95319')]:
                s=r[key]
                if s['point'] is not None:bar(axes[0,j],s['point'],i+offset,s['ci95'],co);axes[0,j].plot(s['point'],i+offset,'o',color=co,ms=4)
            for row,key in [(1,'L1_minus_L0'),(2,'crossfit_minus_native')]:
                s=r[key];co='#2878b5' if r['empirically_eligible'] else '#888888'
                bar(axes[row,j],100*s['point'],i,np.array(s['ci95'])*100,co)
                bar(axes[row,j],100*s['point'],i,np.array(s['unknown_bounds'])*100,co,width=4)
                axes[row,j].plot(100*s['point'],i,'o' if r['empirically_eligible'] else 'x',color=co,ms=5)
        for row in range(3):
            ax=axes[row,j];ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
            ax.axvline(.5 if row==0 else 0,color='black',lw=.7)
        axes[0,j].set(title=con.capitalize(),xlim=(0,1),xlabel='AUROC: blue A/U; orange native commitment')
        axes[1,j].set_xlabel('In-sample L1 − native (pp)')
        axes[2,j].set_xlabel('Cross-fitted policy − native (pp)')
    fig.suptitle('Frozen readout validity and refitted threshold uncertainty',fontsize=14)
    fig.text(.5,.005,'Gray x: L1 ≤ native, so decomposition fails its necessary prerequisite. Crossfit intervals refit thresholds in every root-bootstrap draw.\nRandom readouts are diagnostics; no random intervention is compared with its own-score bound.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.95));save(fig,out/'figure_C_readout_validity')

    fig,axes=plt.subplots(1,len(cons),figsize=(5*len(cons),5),squeeze=False)
    for ax,con in zip(axes[0],cons):
        rr=[r for r in result['appendix_decompositions'] if r['condition']==con and r['eligible']]
        if not rr:ax.text(.5,.5,'No readout passes L1 > L0',ha='center',transform=ax.transAxes)
        for i,r in enumerate(rr):
            vals=[r['L0'],r['criterion_gap']['point'],r['ranking_gap']['point'],r['bank_residual']['point']]
            bottom=0
            for value,co in zip(vals,['#555555','#8ab17d','#d9b44a','#d8d8d8']):ax.bar(i,value,bottom=bottom,color=co,width=.65);bottom+=value
        ax.set_xticks(range(len(rr)),[r['score'] for r in rr],rotation=55,ha='right');ax.set(ylim=(0,1),title=con.capitalize(),ylabel='Fraction of A/U judgments')
    fig.legend(handles=[Line2D([],[],color=co,lw=8,label=lab) for co,lab in zip(['#555555','#8ab17d','#d9b44a','#d8d8d8'],['Native L0','L1 − L0','L2 − L1','1 − L2 (bank residual)'])],loc='lower center',ncol=4,frameon=False)
    fig.suptitle('Appendix: eligible fixed-bank algebra (not causal knowledge fractions)',fontsize=13)
    fig.tight_layout(rect=(0,.09,1,.92));save(fig,out/'appendix_eligible_decomposition')

    from scipy.stats import norm
    fig,axes=plt.subplots(1,len(cons),figsize=(5*len(cons),5),squeeze=False)
    for ax,con in zip(axes[0],cons):
        pp=[p for p in result['points'] if p['condition']==con];native=next(p for p in pp if p['arm']=='native')
        n=native['n_roots'];h=native['metrics']['H']['point'];f=native['metrics']['F']['point']
        dp=norm.ppf((h*n+.5)/(n+1))-norm.ppf((f*n+.5)/(n+1))
        x=np.linspace(.0001,.9999,400);ax.plot(x,norm.cdf(norm.ppf(x)+dp),'--',color='#777777',lw=1)
        ax.plot([0,1],[0,1],color='#dddddd',lw=.8)
        for p in pp:
            a=p['arm'];m=p['metrics'];xx=m['F']['point'];yy=m['H']['point']
            bar(ax,xx,yy,m['F']['ci95'],colors[a],alpha=.45);bar(ax,xx,yy,m['H']['ci95'],colors[a],True,alpha=.45)
            ax.scatter(xx,yy,color=colors[a],marker=markers[a],s=100 if a=='native' else 40)
        ax.set(title=con.capitalize(),xlim=(-.025,1.025),ylim=(-.025,1.025),xlabel='F: U commitment',ylabel='H: A commitment')
    fig.suptitle('Appendix: commitment-only view and corrected SDT reference',fontsize=13)
    fig.text(.5,.015,'Dashed: equal-variance SDT curve at log-linear-corrected native d′. It passes through corrected, not raw, rates.\nCeiling cells and 64-root sampling limit interpretation; d′ changes are not evidence of identified perception changes.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.92));save(fig,out/'appendix_detection_sdt')
    return [str(p) for p in sorted(out.glob('*')) if p.suffix in ['.png','.pdf','.svg']]
