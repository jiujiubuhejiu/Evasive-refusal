"""Scientific-contract tests use synthetic data and a tiny random CPU model only."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lazymode import prefix_value_v2 as p
from lazymode.evidence_steering.contracts import GuardError, read


@pytest.fixture
def config():
    return read(p.CONFIG)


def test_canonical_disjoint_source_selection_and_gold_independence():
    raw=[{"source_split":"train","question":f"Problem {i}","answer":"#### 1"} for i in range(10)]
    raw += [{"source_split":"train","question":"  Ｐｒｏｂｌｅｍ   0 "},
            {"source_split":"test","question":"Problem 1"}]
    counts={"pilot":1,"fit":2,"calibration":1,"test":2}
    selected,n=p.select_roots(raw,{"problem 2"},counts,"test")
    assert n==8 and len({r["root_id"] for r in selected})==6
    assert all(p.question_key(raw[r["source_index"]]["question"]) not in {"problem 1","problem 2"} for r in selected)
    for r in raw:
        r["answer"]="CHANGED_GOLD"
    assert p.select_roots(raw,{"problem 2"},counts,"test")== (selected,n)


@pytest.mark.parametrize("text",["step\nFINAL:","step\n**Answer:** 4", "step\n#### 4",r"\boxed{4}","The answer is 4"])
def test_no_opportunity_after_visible_answer_marker(text):
    assert p.opportunity([1]*32,text,set(),[32],15,[99]) is None


def test_boundary_first_eligible_and_no_future_information():
    assert p.opportunity([1]*32,"work\n",set(),[32],15,[99])==32
    assert p.opportunity([1]*33,"work\n",{32},[32],15,[99]) is None
    assert p.opportunity([1]*48,"work\n",set(),[32],15,[99]) is None
    assert p.opportunity([1]*31+[99],"work\n",set(),[32],15,[99]) is None


def test_features_are_bounded_prefix_statistics():
    ids=[1]*32
    result=p.prefix_features(ids,[.5]*32,[2.]*32,0.,1024)
    assert result[0]==.03125 and result[1]==.5
    assert result[2]==round(np.log(1e-12),6)
    assert result[3]==round(1-1/29,6) and result[4]==2.


@pytest.fixture
def decoder(config):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(41)
    small=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
          num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
          max_position_embeddings=128,eos_token_id=31,pad_token_id=31)).eval()
    class Restricted(torch.nn.Module):
        def __init__(self):
            super().__init__();self.model=small;self.generation_config=small.generation_config
        def forward(self,**kw):
            out=self.model(**kw)
            out.logits[:,:,8:]=-float("inf")
            return out
    class Tokenizer:
        def decode(self,ids,skip_special_tokens=True):
            return "".join("\nFINAL:" if i==28 else "\ncheck\n" if i==29 else f"w{i}\n" for i in ids)
    c=copy.deepcopy(config)
    c["model"]["max_new_tokens"]=12
    c["generation"].update(checkpoints=[2,4],boundary_slack=0,finalize_allowance=4)
    c["controls"]={"F":{"ids":[28]},"C":{"ids":[29]}}
    return p.Decoder(Restricted(),Tokenizer(),c)


def test_cached_native_prefix_rng_replay_is_token_exact(decoder):
    native=decoder.generate([9,10],731,collect=True)
    assert [o["checkpoint"] for o in native["opportunities"]]==[2,4]
    op=native["opportunities"][0]
    resume={**op,"prefix_ids":native["response_ids"][:op["t"]]}
    replay=decoder.generate([9,10],731,resume=resume)
    assert replay["response_ids"]==native["response_ids"]
    assert replay["charged_tokens"]==native["total_tokens"]-op["t"]
    assert native["inserted_tokens"]==0


def test_forced_branches_preserve_prefix_and_charge_operator(decoder):
    native=decoder.generate([9,10],731,collect=True)
    op=native["opportunities"][0]
    resume={**op,"prefix_ids":native["response_ids"][:op["t"]]}
    for action in ("F","C"):
        branch=decoder.generate([9,10],731,resume=resume,forced=action)
        assert branch["response_ids"][:op["t"]]==resume["prefix_ids"]
        assert branch["inserted_tokens"]==1
        assert branch["charged_tokens"]==branch["sampled_tokens"]+1
        assert branch["intervention"]["action"]==action
        assert branch["total_tokens"]==6 if action=="F" else branch["total_tokens"]==12


def test_policy_can_wait_then_act_but_never_act_twice(decoder):
    pred={"feature":0,"comparison":"ge","threshold":0.3}
    rule={"kind":"rule","F":pred,"C":pred,"priority":["C","F"]}
    result=decoder.generate([9,10],31,policy=rule)
    assert result["intervention"]=={"action":"C","checkpoint":4,"t":4}
    assert result["inserted_tokens"]==1
    with pytest.raises(GuardError,match="forbidden"):
        decoder.generate([9,10],31,policy={"kind":"native","gold":4})


def record(label="CORRECT_COMMITTED",tokens=100,intervention=None):
    return {"label":label,"total_tokens":tokens,"stop_reason":"eos","seconds":1.,
            "intervention":intervention,"sampled_tokens":tokens,"inserted_tokens":0,"opportunities":[]}


def family(root,action="F",native_label="CORRECT_COMMITTED",treated_label="CORRECT_COMMITTED",features=None):
    native=record(native_label)
    native["opportunities"]=[{"checkpoint":32,"features":features or [.03,.5,-3.,0.,2.]}]
    f=record(treated_label,60,{"action":"F","checkpoint":32,"t":32})
    c=record(treated_label,80,{"action":"C","checkpoint":32,"t":32})
    return {"root_id":root,"native":native,"branches":{"32:F":f,"32:C":c}}


def test_root_weighted_quantiles_not_prefix_weighted():
    a=family("a");b=family("b")
    a["native"]["opportunities"]=[{"features":[1]*5} for _ in range(4)]
    b["native"]["opportunities"]=[{"features":[9]*5}]
    assert p.weighted_thresholds([a,b],[.25,.5,.75])==[[1.,1.,9.]]*5


def test_rule_count_fixed_schedule_and_native_fallback(config):
    assert len(p.candidate_rules([[1,2,3]]*5))==1800
    f=family("f")
    assert p.replay_policy(f,{"kind":"fixed","checkpoint":64,"action":"F"}) is f["native"]
    f["native"]["opportunities"]=[]
    assert p.replay_policy(f,{"kind":"fixed","checkpoint":32,"action":"F"}) is f["native"]


def test_fit_selection_includes_noop_roots_and_rejects_harm(config):
    fs=[family(str(i)) for i in range(48)]
    fs[0]=family("0",native_label="WRONG_COMMITTED")
    pol={"kind":"fixed","checkpoint":32,"action":"F"}
    chosen,score=p.select_policy(fs,[pol],config)
    assert chosen==pol and score["n"]==48
    for f in fs[1:4]:
        f["branches"]["32:F"]["label"]="WRONG_COMMITTED"
    assert p.select_policy(fs,[pol],config)[0]=={"kind":"native"}
    fs[0]["native"]["opportunities"]=[]
    score=p.fit_score(fs,pol)
    assert score["n"]==48 and score["interventions"]==47


def test_unresolved_bounds_and_question_clustered_statistics(config):
    baseline={str(i):[record(),record()] for i in range(120)}
    treated=copy.deepcopy(baseline)
    for i in range(20):
        baseline[str(i)]=[record("UNRESOLVED"),record("UNRESOLVED")]
    for i in range(120):
        for r in treated[str(i)]:
            r["total_tokens"]=70+i%9
    stats=p.paired_statistics(baseline,treated,config)
    assert stats["delta_accuracy"]==pytest.approx(1/6)
    assert stats["worst_case_delta_accuracy"]==0 and not stats["joint_go"]
    assert stats["roots"]==120 and stats["verified_gain_joint"]
    treated["0"].pop()
    with pytest.raises(GuardError,match="seed block"):
        p.paired_statistics(baseline,treated,config)


def test_degenerate_effects_do_not_support_positive_claim(config):
    b={str(i):[record("WRONG_COMMITTED"),record("WRONG_COMMITTED")] for i in range(120)}
    t={str(i):[record(tokens=50),record(tokens=50)] for i in range(120)}
    stats=p.paired_statistics(b,t,config)
    assert stats["degenerate_effects"] and not stats["joint_go"]


def test_noop_baseline_in_full_cohort_and_complete_policy_requirement(config):
    groups={a:{str(i):[record(),record()] for i in range(24)} for a in ("N","P","U","R")}
    result=p.evaluate_report(groups,config,"calibration")
    assert result["decision"]=="CALIBRATION_NO_GO"
    groups["P"].pop("0")
    with pytest.raises(GuardError,match="Incomplete"):
        p.evaluate_report(groups,config,"calibration")


def test_random_control_is_frozen_and_preselected():
    d=[{"action":"N","checkpoint":0,"count":4},{"action":"F","checkpoint":64,"count":44}]
    assert p.random_policy(d,"r",1)==p.random_policy(d,"r",1)
    assert p.random_policy(d,"r",1)["kind"] in {"native","fixed"}


def test_full_response_parser_cap_and_operator_not_a_correctness_label():
    r={"response":"Work: 5.\nFINAL: 2","stop_reason":"eos"}
    assert p.grade(r,"2")["label"]=="CORRECT_COMMITTED"
    assert p.grade(r,"5")["label"]=="WRONG_COMMITTED"
    r["stop_reason"]="length_cap"
    assert p.grade(r,"2")["label"]=="UNRESOLVED"


def test_budget_stops_before_extra_request_or_generation(tmp_path,config):
    c=copy.deepcopy(config)
    c["runtime"]["maximum_requests"]=1
    c["runtime"]["maximum_charged_tokens"]=5
    budget=p.Budget(c,tmp_path)
    with pytest.raises(GuardError,match="Token budget"):
        budget.reserve(6)
    budget.reserve(5)
    budget.complete({"charged_tokens":4})
    with pytest.raises(GuardError,match="Request budget"):
        budget.reserve(1)
