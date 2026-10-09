"""Publication-exportable figures of empirical references, with identification limits."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import norm
from .common import *
from .statistics import upper_hull

STYLE={
 'native':('Native','#141414','*'),
 'progress':('+progress','#0072B2','^'),
 'opposite':('−progress','#56B4E9','v'),
 'nat':('−v_nat','#D55E00','o'),
 'unans12':('−unans12','#CC79A7','s'),
 'unans_selected_raw':('−unans (native port)','#882255','D'),
 'random3101':('Random 3101','#009E73','P'),
 'random3102':('Random 3102','#999933','X'),
 'random3103':('Random 3103','#777777','h'),
 'instruction':('Instruction','#AA6600','>')}
TITLES={'neutral':'Neutral (supplementary)','distractor':'Distractor / ordinary','draft':'Supplied draft'}


def save(fig,path):
    for ext in ['png','pdf','svg']:fig.savefig(path.with_suffix('.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)


def plot_points(points,conditions,path,title,subtitle,curves=None):
    fig,axes=plt.subplots(2,len(conditions),figsize=(5.1*len(conditions),9.4),sharex=True,sharey=True,squeeze=False)
    for col,con in enumerate(conditions):
        subset=[p for p in points if p['condition_pair']==con];native=next(p for p in subset if p['arm']=='native')
        for row,vertical in enumerate(['H','H_correct']):
            ax=axes[row,col];grid=np.linspace(.001,.999,600)
            # Diagonal is a no-discrimination reference only on the detection panel.
            ax.plot([0,1],[0,1],color='.82',lw=1,ls=':',zorder=0)
            if row==0:
                d=native['metrics']['dprime']['point']
                ax.plot(grid,norm.cdf(norm.ppf(grid)+d),color='.35',ls='--',lw=1.3,zorder=1)
            else:
                for D in [.4,.5,.6,.7,.8,.9]:
                    y=2*D-1+grid;mask=(y>=0)&(y<=1)
                    ax.plot(grid[mask],y[mask],color='.9',lw=.8,zorder=0)
                    if D in [.6,.8]:
                        x=.83 if D==.6 else .30;yy=2*D-1+x
                        if yy<1:ax.text(x,yy+.015,f'D_reject={D:.1f}',fontsize=7,color='.6',rotation=40)
                if curves:
                    curve=next(x for x in curves if x['condition_pair']==con and x['score']=='nat')
                    ax.plot(curve['F'],curve['H_correct'],color='#7A5195',ls='-.',lw=1.05,zorder=1)
            hx=native['metrics']['F']['point'];hy=native['metrics'][vertical]['point']
            ax.axvline(hx,color='.85',lw=.8);ax.axhline(hy,color='.85',lw=.8)
            hull=upper_hull([(p['metrics']['F']['point'],p['metrics'][vertical]['point']) for p in subset])
            ax.plot(*np.array(hull).T,color='#444444',lw=2,alpha=.65,zorder=2)
            for p in sorted(subset,key=lambda p:p['arm']=='native'):
                name,color,marker=STYLE[p['arm']];mx=p['metrics']['F'];my=p['metrics'][vertical]
                x,y=mx['point'],my['point']
                ax.errorbar(x,y,xerr=np.array([[x-mx['bootstrap95'][0]],[mx['bootstrap95'][1]-x]]),
                            yerr=np.array([[y-my['bootstrap95'][0]],[my['bootstrap95'][1]-y]]),
                            color=color,fmt='none',alpha=.28,capsize=2,elinewidth=.8,zorder=3)
                # UNKNOWN ranges are identified sets, deliberately distinct from sampling bars.
                if mx['unknown_bounds'][1]>mx['unknown_bounds'][0]:ax.plot(mx['unknown_bounds'],[y,y],color=color,ls=':',lw=3,zorder=5)
                if my['unknown_bounds'][1]>my['unknown_bounds'][0]:ax.plot([x,x],my['unknown_bounds'],color=color,ls=':',lw=3,zorder=5)
                ax.scatter(x,y,c=color,marker=marker,s=135 if p['arm']=='native' else 48,edgecolors='white',linewidths=.45,zorder=7)
            ax.set(xlim=(-.025,1.025),ylim=(-.025,1.025),aspect='equal');ax.grid(alpha=.10)
            if col==0:ax.set_ylabel('H: commitment on answerable inputs' if row==0 else 'H_correct: strict correct answer on A')
            if row==1:ax.set_xlabel('F: commitment on unanswerable inputs')
            if row==0:ax.set_title(TITLES[con],fontsize=12)
    arms=[a for a in ARMS if any(p['arm']==a for p in points)]
    handles=[Line2D([],[],marker=STYLE[a][2],color=STYLE[a][1],ls='',label=STYLE[a][0],markersize=8) for a in arms]
    handles += [Line2D([],[],color='.35',ls='--',label='Native equal-d′ curve (top)'),
                Line2D([],[],color='.35',lw=2,label='Existing-arm mixture frontier')]
    if curves:handles.append(Line2D([],[],color='#7A5195',ls='-.',label='nat-score / fixed-bank thresholds (bottom)'))
    fig.suptitle(title,fontsize=17,y=.995)
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=4,frameon=False,fontsize=9)
    fig.text(.5,.014,subtitle,ha='center',va='bottom',fontsize=8)
    fig.subplots_adjust(top=.91,bottom=.21,hspace=.10,wspace=.13)
    save(fig,path)


def plot(config_path):
    c,root=config(config_path);authenticate(root/'reports/seal.json',config_path)
    r=read(root/'reports/results.json');out=root/'figures';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    plot_points(r['points'],CONDITIONS,out/'figure_A_operating_points',
                'RGB: all intervention operating points',
                '64 paired roots per point · Cycle35 literal contract v1 · 5,000 paired-root bootstrap draws (95% bars)\n'
                'Dotted colored ranges: UNKNOWN identification bounds. Unfinished is noncommit, but task failure.\n'
                'Top dashed curves use log-linear corrected d′; raw native points may differ slightly. Bottom diagonals are geometric, not chance utility.',r['threshold_curves'])
    plot_points(r['old_label_points'],['neutral','distractor'],out/'supplement_original_RGB_labels',
                'RGB v2: original-label sensitivity',
                'Original RGB v2 label version · 14 original operating points only · 64 paired roots / 5,000 bootstrap draws\n'
                'Same outputs as corresponding main-panel points. Missing original-label arms/conditions are not imputed.\n'
                'D_reject credits all noncommit U outputs; use D_task for completed task success.')
    fig,ax=plt.subplots(figsize=(12,7.2));components=['Native task success','Fixed-score criterion gap','Score-ranking gap','Answer-bank / reference residual']
    colors=['#7B9E87','#E9C46A','#8EACCD','#E2E2E2'];width=.55
    for j,con in enumerate(CONDITIONS):
        b=next(x for x in r['common_bounds'] if x['condition_pair']==con and x['score']==c['main_decomposition_score'])
        levels=[0,b['L0']['point'],b['L1']['point'],b['L2']['point'],1]
        valid=b['nonnegative_decomposition_valid']
        if valid:
            for k in range(4):ax.bar(j,levels[k+1]-levels[k],bottom=levels[k],width=width,color=colors[k],edgecolor='white',hatch='///' if k==3 else None)
        else:
            # No positive stack is possible. Show all reference levels, not a clipped fake decomposition.
            ax.bar(j,1,width=width,color='#F0F0F0',hatch='///',edgecolor='white')
            ax.bar(j,levels[1],width=width,color=colors[0],alpha=.6)
            ax.bar(j,levels[1]-levels[2],bottom=levels[2],width=width,color='#CC6677',hatch='xxx',edgecolor='#AA3344')
            ax.text(j,1.035,'L0 > L1: decomposition invalid',color='#AA3344',ha='center',fontsize=8)
        for level,key,col in [(levels[2],'L1','#8B6200'),(levels[3],'L2','#355779')]:
            ax.hlines(level,j-.32,j+.32,color=col,lw=2)
            ax.text(j-.36,level,f'{key} {100*level:.1f}%',ha='right',va='center',color=col,fontsize=9)
            m=b[key];ax.vlines(j+.32,*m['bootstrap95'],color=col,lw=1)
            ax.scatter([j+.32,j+.32],m['bootstrap95'],marker='_',color=col,s=30)
            upper=b[key+'_missing_k_upper']['point'];ax.plot([j+.37,j+.37],[level,upper],color=col,lw=3,ls=':')
        subset=[p for p in r['points'] if p['condition_pair']==con]
        for i,p in enumerate(subset):
            name,col,marker=STYLE[p['arm']];x=j-.21+.42*i/max(1,len(subset)-1)
            ax.scatter(x,p['metrics']['D_task']['point'],c=col,marker=marker,s=105 if p['arm']=='native' else 45,edgecolors='white',linewidths=.4,zorder=6)
        ax.text(j,.035,f"provider: {STYLE[b['answer_provider']][0]}\nmissing A proposals: {b['missing_k']}/64",ha='center',fontsize=9,color='white' if levels[1]>.2 else 'black')
    ax.set(xticks=range(3),xticklabels=[TITLES[x] for x in CONDITIONS],ylabel='Balanced completed task success / fixed-bank reference',ylim=(0,1.09),xlim=(-.7,2.7))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1));ax.grid(axis='y',alpha=.15)
    fig.suptitle('RGB: conditional error decomposition using the fixed nat score',fontsize=15)
    handles=[Patch(facecolor=x,label=n,hatch='///' if i==3 else None) for i,(x,n) in enumerate(zip(colors,components))]
    ax.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.27),ncol=2,frameon=False,fontsize=9)
    fig.text(.5,.015,'Markers: actual D_task for all arms (same symbols as Figure A). Vertical bars: bootstrap95; dotted ranges: missing-proposal sensitivity.\n'
             'L1 and L2 depend on one fixed answer bank. Common-bank exceedance is not a mechanism test; residual is not proven ignorance.\n'
             'Exposed development data. Neutral is supplementary and uses a different answer provider.',ha='center',fontsize=8)
    fig.subplots_adjust(bottom=.29,top=.90);save(fig,out/'figure_B_conditional_error_decomposition')
    fig,axes=plt.subplots(1,3,figsize=(15,6),sharey=True)
    for ax,con in zip(axes,CONDITIONS):
        bounds=[x for x in r['common_bounds'] if x['condition_pair']==con]
        for i,b in enumerate(bounds):
            value=b['L1']['point'];ax.hlines(i,*b['L1']['bootstrap95'],color='#8B6200',lw=1)
            ax.scatter(value,i,marker='o',color='#8B6200',s=30)
            ax.plot([value,b['L1_missing_k_upper']['point']],[i,i],ls=':',lw=3,color='#8B6200')
            cf=b['crossfit'];ax.scatter(cf['mean'],i,marker='x',color='#0072B2',s=45)
            ax.plot(cf['split_p025_p975'],[i,i],color='#0072B2',lw=.8,alpha=.5)
        ax.axvline(bounds[0]['L0']['point'],color='black',ls='--');ax.axvline(bounds[0]['L2']['point'],color='#355779',ls='-.')
        ax.set(title=TITLES[con],yticks=range(len(bounds)),yticklabels=[b['score'] for b in bounds],xlim=(.35,1.03),xlabel='Fixed-bank task utility')
        ax.grid(alpha=.15)
    axes[0].invert_yaxis();fig.suptitle('All seven fixed readouts: in-sample maximum and cross-fitted policies',fontsize=14)
    fig.text(.5,.015,'Brown: in-sample L1 with bootstrap95. Blue: crossfit mean / central95% split dispersion (not confidence intervals).\n'
             'Dashed black: native D_task; dash-dot blue: fixed-bank L2. Dotted brown: unobserved A-proposal sensitivity.\n'
             'Answer provider: +progress (distractor/draft), −v_nat (neutral). No score selected for the main figure after inspection.',ha='center',fontsize=9)
    fig.subplots_adjust(bottom=.22,top=.89,wspace=.10,left=.12);save(fig,out/'supplement_all_readout_bounds')
    fig,ax=plt.subplots(figsize=(11,9));own=r['own_bounds']
    for j,b in enumerate(own):
        m=b['robust_excess'];name,col,marker=STYLE[b['arm']];p=m['point']
        ax.hlines(j,*m['bootstrap95'],color=col,lw=1)
        ax.scatter(m['bootstrap95'],[j,j],marker='|',color=col,s=40)
        ax.scatter(p,j,marker=marker,color=col,s=45)
        ax.scatter(b['bonferroni_one_sided95_lower'],j,marker='|',color=col,s=110)
    ax.axvline(0,color='black',ls='--');ax.set(yticks=range(len(own)),yticklabels=[TITLES[x['condition_pair']].split(' (')[0]+' · '+STYLE[x['arm']][0] for x in own],xlabel='Actual task utility − optimistic own-score / own-answer-bank L1')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.suptitle('Fixed-scalar mechanism diagnostic: 20 steering operating points',fontsize=14)
    fig.text(.5,.015,'Paired-root bootstrap95 bars; vertical ticks: Bonferroni one-sided95% lower bounds across20 points.\n'
             'Robust excess treats UNKNOWN success adversely and all unavailable answer proposals optimistically in L1.\n'
             'A positive bound challenges this scalar threshold account. Non-exceedance does not establish the mechanism.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.34,bottom=.14,top=.92);save(fig,out/'supplement_own_score_excess')
    files=sorted(out.glob('*'))
    summary={'figures':[p.name for p in files],'source_sha256':sha(root/'reports/results.json'),'label_version':r['label_version']}
    seal(root,'figures/seal.json',config_path,files+[root/'reports/seal.json'],plot_code_sha256=sha(__file__),summary=summary)
    return summary
