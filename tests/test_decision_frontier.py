import numpy as np
from sklearn.metrics import roc_auc_score
from lazymode.decision_frontier.statistics import fit_thresholds,evaluate_thresholds,crossfit_refit,split_plan,weighted_auc,quadrant_report
from lazymode.decision_frontier.schema import anchor_bank


def literal_fit(scores,k,weights):
    use=np.flatnonzero(weights>0);s=scores[use];v=k[use];w=weights[use]
    unique=np.unique(s);cuts=np.r_[-np.inf,unique[:-1]+np.diff(unique)/2,np.inf]
    values=[]
    for t in cuts:values.append(((s[:,0]<t)*v*w+(s[:,1]>=t)*w).sum()/(2*w.sum()))
    j=np.argmax(values);return values[j],cuts[j]


def test_weighted_thresholds_match_replication_ties_and_absent_training_roots():
    rng=np.random.default_rng(31)
    for _ in range(15):
        s=rng.integers(-3,4,(8,2)).astype(float);k=rng.integers(0,2,8).astype(float)
        w=rng.multinomial(8,np.ones(8)/8,size=12)
        value,tau=fit_thresholds(s,k,w)
        for j in range(len(w)):
            v,t=literal_fit(s,k,w[j]);assert value[j]==v and tau[j]==t
        assert np.allclose(value,evaluate_thresholds(s,k,w,tau))


def test_native_anchor_never_replaces_wrong_commit_with_correct_probe():
    native=[{'state':'commit','correct':0},{'state':'commit','correct':1},{'state':'abstain','correct':0},{'state':'unfinished','correct':0}]
    probe=[{'state':'commit','correct':1}]*4
    b=anchor_bank(native,probe)
    assert list(b['k_lower'])==[0,1,1,1]
    assert list(b['A_recovery_lower'])==[0,0,1,1]
    assert (1+b['k_lower'].mean())/2>=(1+np.mean([x['correct'] for x in native]))/2


def test_native_unknown_retains_coupled_recovery_interval():
    b=anchor_bank([{'state':'unknown','correct':0}],[{'state':'commit','correct':0}])
    assert b['k_lower'][0]==0 and b['k_upper'][0]==1
    assert b['A_recovery_lower'][0]==b['A_recovery_upper'][0]==0


def test_weighted_auc_matches_sklearn_with_ties_unknowns_and_root_duplicates():
    x=np.array([1,2,2,3,1,4]);y=np.array([1,0,1,0,-1,1]);w=np.array([[1,2,1,1,4,1],[3,0,2,1,0,1]])
    got=weighted_auc(x,y,w)
    for j in range(len(w)):
        ix=np.repeat(np.arange(len(x)),w[j]);ix=ix[y[ix]>=0]
        assert np.isclose(got[j],roc_auc_score(y[ix],x[ix]))
    assert np.isnan(weighted_auc(x,np.ones(6),w)).all()


def test_crossfit_bootstrap_refits_train_threshold_without_root_leakage():
    rng=np.random.default_rng(4);s=rng.normal(size=(8,2));k=rng.integers(0,2,8).astype(float)
    w=np.vstack([np.ones(8),rng.multinomial(8,np.ones(8)/8,size=10)]);splits=split_plan(8,4,9)
    value,upper,point_splits,_=crossfit_refit(s,k,k,w,splits)
    expected=[]
    for wi in w:
        rr=[]
        for a,b in splits:
            total=0
            for tr,te in [(a,b),(b,a)]:
                assert not set(tr)&set(te)
                if wi[tr].sum()==0:total=np.nan;break
                _,tau=literal_fit(s[tr],k[tr],wi[tr])
                total+=np.sum(((s[te,0]<tau)*k[te]+(s[te,1]>=tau))*wi[te])
            rr.append(total/(2*wi.sum()))
        expected.append(np.mean(rr))
    assert np.allclose(value,expected,equal_nan=True)
    assert np.allclose(value,upper,equal_nan=True)
    assert len(point_splits)==4


def test_heldout_labels_and_scores_cannot_define_training_cut():
    s=np.array([[0.,4.],[1.,3.],[2.,5.],[6.,7.]])
    k=np.ones(4);train=np.array([0,1]);_,tau=fit_thresholds(s[train],k[train],np.ones((1,2)))
    s[2:]=100;k[2:]=0
    _,tau2=fit_thresholds(s[train],k[train],np.ones((1,2)))
    assert np.array_equal(tau,tau2)


def test_quadrant_frequencies_and_monte_carlo_intervals_are_separate():
    q=quadrant_report([1,1,-1,-1,0],[-1,1,-1,1,0])
    assert sum(x['frequency'] for x in q.values())==1
    for x in q.values():assert x['monte_carlo95'][0] <= .2 <= x['monte_carlo95'][1]


def test_portable_analysis_preserves_native_bank_identity_and_unknown_failure():
    from lazymode.decision_frontier.analysis import analyze
    records=[];probes=[];readouts=[]
    for q in range(8):
        probes.append({'root_id':str(q),'condition':'test','state':'commit','correct':1})
        for t in ['A','U']:
            readouts.append({'root_id':str(q),'condition':'test','input_label':t,'scores':{'sensor':q+10*(t=='U')}})
            for arm in ['native','intervention']:
                state=('abstain' if q==7 else 'commit') if t=='A' else ('unknown' if q==7 else 'abstain')
                records.append({'root_id':str(q),'condition':'test','arm':arm,'input_label':t,'state':state,
                                'correct':int(t=='A' and state=='commit' and q<4),'tokens':3})
    data={'label_version':'synthetic','answer_source_rule':'native_anchor_forced_noncommit','records':records,'probes':probes,'readouts':readouts}
    opts={'seed':3,'bootstrap_resamples':50,'crossfit_bootstrap_resamples':50,'crossfit_repeats':2,'crossfit_seed':4,
          'primary_condition':'test','primary_score':'sensor','score_for_arm':{'intervention':'sensor'}}
    r,_=analyze(data,opts);bank=r['banks'][0];native=next(p for p in r['points'] if p['arm']=='native')
    assert bank['L0']['point']==11/16 and bank['L2']['point']==13/16
    assert bank['native_policy_anchored_bank']['point']==bank['L0']['point']
    assert bank['A_only_recovery']['point']==1/16
    assert bank['L2_minus_L0']['unknown_bounds']==[1/16,2/16]
    assert native['vs_native']['D_task']['unknown_bounds']==[0,0]
    assert r['readout_validity'][0]['AUROC_A_vs_U']['point']==1
    assert native['metrics']['D_task']['point']!=native['metrics']['D_reject']['point']
