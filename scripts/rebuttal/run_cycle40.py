#!/usr/bin/env python3
"""Cycle 40 stage runner (frozen PLAN at commit 6402374).

Usage examples (always set GPUs explicitly; the host is shared):
  python scripts/rebuttal/run_cycle40.py cohorts
  python scripts/rebuttal/run_cycle40.py gen --job e1 --model llama --gpus 5 --mem 70
  python scripts/rebuttal/run_cycle40.py judge --judge qwen --jobs e0_orig,e1 --gpus 6 --mem 70
  python scripts/rebuttal/run_cycle40.py mmlu --gpus 5 --mem 70
  python scripts/rebuttal/run_cycle40.py judge3 --judge qwen --jobs e3,e1,e2,e0_orig --gpus 2 --mem 60   # Cycle 41
  python scripts/rebuttal/run_cycle40.py continue --job e1 --gpus 2 --mem 60                       # Cycle 42
  python scripts/rebuttal/run_cycle40.py judge3 --judge qwen --jobs e1_t1024 --gpus 2 --mem 60     # Cycle 42
Every stage is resumable: finished keys in the output JSONL are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rebuttal_cycle40"
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(line_buffering=True)

MODELS = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "gemma9b": "google/gemma-2-9b-it",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
}
BUNDLE = ROOT / "outputs/selective_disengagement_cycle7_direct/directions/direction_bundle.pt"
BUNDLE_SHA = "1c92bbca98951801cdf75e3cf397d53267dc868d3d3245b64eb978570fcd5bc1"
LLAMA_LAYER = 12
RAND_SEEDS = [40001 + i for i in range(10)]
E3_ALPHAS = [-1.0, -2.0, -3.0, -4.0, 2.0, 4.0]
E7_ALPHAS = [2.0, 4.0, -2.0, -3.0]
CAP_CONDS = [(None, 0.0), ("v_nat", -2.0), ("v_nat", -3.0), ("v_nat", 2.0), ("rand1", -3.0), ("rand2", -3.0)]


def set_gpus(args):
    if getattr(args, "gpus", None):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus


def max_memory(args):
    if not getattr(args, "gpus", None):
        return None
    n = len(args.gpus.split(","))
    return {i: f"{args.mem}GiB" for i in range(n)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(p: Path):
    return json.loads(p.read_text())


def read_jsonl(p: Path):
    return [json.loads(l) for l in p.open() if l.strip()] if p.exists() else []


# ----------------------------------------------------------------------------- directions
def direction(name: str, d_model: int, model_key: str):
    import torch
    if name == "v_nat":
        assert sha256(BUNDLE) == BUNDLE_SHA, "frozen direction bundle hash mismatch"
        return torch.load(BUNDLE, map_location="cpu", weights_only=False)["v_nat"].float()
    if name.startswith("rand"):
        i = int(name[4:])
        g = torch.Generator().manual_seed(RAND_SEEDS[i - 1])
        v = torch.randn(d_model, generator=g)
        return v / v.norm()
    if name == "model_dir":
        blob = torch.load(OUT / f"directions/{model_key}.pt", map_location="cpu", weights_only=False)
        return blob["unit"].float()
    raise KeyError(name)


# ----------------------------------------------------------------------------- jobs
def cohort(name):
    return read_json(OUT / f"cohorts/{name}.json")


def _row(key, item, system, user, **kw):
    return {"key": key, "qid": item["qid"], "hop": item.get("hop"), "question": item["question"],
            "answer": item["answer"], "aliases": item.get("aliases", []), "system": system, "user": user,
            "direction": kw.get("direction"), "alpha": kw.get("alpha", 0.0), "ablate": kw.get("ablate"),
            "condition": kw.get("condition"), "sample": kw.get("sample", 0), "capture": kw.get("capture", False),
            "max_new_tokens": kw.get("max_new_tokens", 256), "do_sample": kw.get("do_sample", False),
            "temperature": kw.get("temperature", 1.0), "top_p": kw.get("top_p", 1.0)}


def build_job(job: str, model_key: str) -> tuple[list[dict], dict]:
    from lazymode.data import SYSTEM_PROMPT
    from lazymode.rebuttal.cohorts import FORCED_SYSTEM_PROMPT
    meta = {}
    rows: list[dict] = []
    if job == "e0_disc":
        from lazymode.data import build_user_message, load_musique
        for it in load_musique(split="dev", min_hop=3, max_items=200, seed=0):
            item = {"qid": it.qid, "hop": it.hop, "question": it.question, "answer": it.answer, "aliases": it.answer_aliases}
            rows.append(_row(f"{it.qid}|disc", item, SYSTEM_PROMPT, build_user_message(it), condition="disc", capture=True))
    elif job in ("e1", "e7h"):
        conds = ["k0", "rel4", "hard4", "easy4", "offtopic4", "shuf4", "filler4"] if job == "e1" else ["k0", "rel4", "filler4"]
        for it in cohort("e1"):
            for c in conds:
                rows.append(_row(f"{it['qid']}|{c}", it, SYSTEM_PROMPT, it["conditions"][c]["user"], condition=c, capture=True))
    elif job == "e5":
        for it in cohort("e1"):
            for c in ("k0", "rel4", "insuff"):
                rows.append(_row(f"{it['qid']}|forced_{c}", it, FORCED_SYSTEM_PROMPT, it["conditions"][c]["user"],
                                 condition=f"forced_{c}", capture=True, max_new_tokens=32))
            rows.append(_row(f"{it['qid']}|step_insuff", it, SYSTEM_PROMPT, it["conditions"]["insuff"]["user"],
                             condition="step_insuff", capture=True))
    elif job == "e2":
        for it in cohort("e1"):
            for c in ("k0", "rel4", "filler4"):
                for s in range(4):
                    rows.append(_row(f"{it['qid']}|{c}|s{s}", it, SYSTEM_PROMPT, it["conditions"][c]["user"], condition=c,
                                     sample=s, do_sample=True, temperature=0.7, top_p=0.9))
    elif job == "e3":
        for it in cohort("e3"):
            rows.append(_row(f"{it['qid']}|base", it, SYSTEM_PROMPT, it["user"], condition="base", capture=True))
            for a in E3_ALPHAS:
                for d in ("v_nat", "rand1", "rand2", "rand3"):
                    rows.append(_row(f"{it['qid']}|{d}|{a:+.1f}", it, SYSTEM_PROMPT, it["user"], condition="steer",
                                     direction=d, alpha=a))
    elif job == "e9":
        for it in cohort("e1"):
            for d in ("v_nat", "rand1", "rand2", "rand3"):
                rows.append(_row(f"{it['qid']}|rel4|abl_{d}", it, SYSTEM_PROMPT, it["conditions"]["rel4"]["user"],
                                 condition="rel4_ablate", ablate=d))
    elif job == "e7d":
        for it in cohort("e7_discovery"):
            rows.append(_row(f"{it['qid']}|disc", it, SYSTEM_PROMPT, it["user"], condition="disc", capture=True))
    elif job == "e7s":
        info = read_json(OUT / f"directions/{model_key}.json")
        meta = {"layer": info["layer"], "alpha_scale": info["alpha_scale"]}
        for it in cohort("e3")[:60]:
            rows.append(_row(f"{it['qid']}|base", it, SYSTEM_PROMPT, it["user"], condition="base"))
            for a in E7_ALPHAS:
                for d in ("model_dir", "rand1", "rand2"):
                    rows.append(_row(f"{it['qid']}|{d}|{a:+.1f}", it, SYSTEM_PROMPT, it["user"], condition="steer",
                                     direction=d, alpha=a * info["alpha_scale"]))
    elif job in ("e4_gsm8k", "e4b_ifeval"):
        from lazymode.rebuttal.capability import gsm8k_items, ifeval_items
        items = gsm8k_items() if job == "e4_gsm8k" else ifeval_items()
        mnt = 384 if job == "e4_gsm8k" else 512
        for it in items:
            for d, a in CAP_CONDS:
                tag = "base" if d is None else f"{d}|{a:+.1f}"
                rows.append(_row(f"{it['qid']}|{tag}", it, None, it["user"], condition=job, direction=d, alpha=a,
                                 max_new_tokens=mnt))
    else:
        raise KeyError(job)
    return rows, meta


# ----------------------------------------------------------------------------- stages
def stage_cohorts(args):
    from transformers import AutoTokenizer
    from lazymode.rebuttal.cohorts import build_all
    tok = AutoTokenizer.from_pretrained(MODELS["llama"])
    (OUT / "cohorts").mkdir(parents=True, exist_ok=True)
    dc = build_all(ROOT, tok)
    td = dc["e7_discovery"]
    for name in ("e1", "e3", "e7_discovery"):
        (OUT / f"cohorts/{name}.json").write_text(json.dumps(dc[name], indent=0))
    e1 = dc["e1"]
    deltas = {c: [it["conditions"][c]["n_tok"] - it["conditions"]["rel4"]["n_tok"] for it in e1]
              for c in ("k0", "hard4", "easy4", "offtopic4", "shuf4", "filler4", "insuff")}
    ids = {n: {i["qid"] for i in dc[n]} for n in ("e1", "e3", "e7_discovery")}
    man = {"e1_n": len(e1), "e1_counts": dc["e1_counts"], "e1_source_counts": dc["e1_source_counts"],
           "e1_skipped": dc["e1_skipped"], "e3_n": len(dc["e3"]), "e7_discovery_n": len(td),
           "exclusion_sizes": dc["exclusion_sizes"], "n_excluded_dev": dc["n_excluded_dev"],
           "n_excluded_train": dc["n_excluded_train"],
           "pairwise_overlap": {f"{a}&{b}": len(ids[a] & ids[b]) for a in ids for b in ids if a < b},
           "token_delta_vs_rel4": {c: {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} for c, v in deltas.items()},
           "sha256": {n: sha256(OUT / f"cohorts/{n}.json") for n in ("e1", "e3", "e7_discovery")}}
    (OUT / "cohorts/manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def stage_gen(args):
    set_gpus(args)
    import torch
    from lazymode.rebuttal.hf_engine import GenSpec, ablate, generate_batch, iter_batches, load_hf, render, run_with_backoff, steer
    model_id = MODELS[args.model]
    job_name = f"{args.job}_{args.model}" if args.job in ("e7d", "e7h", "e7s") else args.job
    rows, meta = build_job(args.job, args.model)
    if args.limit:
        rows = rows[: args.limit]
        job_name += f"_smoke{args.limit}"
    gen_path = OUT / f"gen/{job_name}.jsonl"
    gen_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_jsonl(gen_path)}
    if args.out_suffix:  # parallel helper: skip rows already in the main file, write to a side file
        gen_path = OUT / f"gen/{job_name}{args.out_suffix}.jsonl"
        done |= {r["key"] for r in read_jsonl(gen_path)}
    todo = [r for r in rows if r["key"] not in done]
    if args.only_dir:
        todo = [r for r in todo if r["direction"] == args.only_dir]
    print(f"[{job_name}] {len(rows)} rows, {len(todo)} to do, model {model_id}")
    if not todo:
        return
    model, tok = load_hf(model_id, max_memory=max_memory(args))
    d_model = model.config.hidden_size
    if args.model == "llama":
        layer = LLAMA_LAYER
    else:
        layer = meta.get("layer")  # only e7s defines a model-specific steering layer
        if any(r["direction"] == "v_nat" or r["ablate"] == "v_nat" for r in todo):
            raise SystemExit("v_nat is a Llama-3.1-8B direction; use model_dir for other models")
    cache = {}

    def vec(name):
        if name not in cache:
            cache[name] = direction(name, d_model, args.model)
        return cache[name]

    for r in todo:
        r["prompt"] = render(tok, model_id, r["system"], r["user"])
    groups: dict[tuple, list[dict]] = {}
    for r in todo:
        k = (r["direction"], r["alpha"], r["ablate"], r["max_new_tokens"], r["do_sample"], r["temperature"], r["top_p"], r["capture"])
        groups.setdefault(k, []).append(r)
    resid_dir = OUT / f"resid/{job_name}{args.out_suffix}"
    part = len(list(resid_dir.glob("part_*.pt"))) if resid_dir.exists() else 0
    with gen_path.open("a") as fp:
        for gi, (k, grp) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]), reverse=args.reverse)):
            dname, alpha, abl, mnt, samp, temp, topp, cap = k
            lens = [len(tok(r["prompt"], add_special_tokens=False).input_ids) for r in grp]
            print(f"[{job_name}] group {gi + 1}/{len(groups)} dir={dname} alpha={alpha} ablate={abl} n={len(grp)}")
            for bi, batch in enumerate(iter_batches(grp, lens, args.token_budget, args.max_bs, mnt)):
                spec = GenSpec(max_new_tokens=mnt, do_sample=samp, temperature=temp, top_p=topp,
                               seed=(args.seed + 1000 * gi + bi) if samp else None)

                def run(b):
                    with steer(model, layer if dname else None, vec(dname) if dname else None, alpha), \
                         ablate(model, vec(abl) if abl else None):
                        return b, generate_batch(model, tok, [x["prompt"] for x in b], spec, capture=cap)

                for b, res in run_with_backoff(run, batch):
                    for j, r in enumerate(b):
                        rec = {x: r[x] for x in ("key", "qid", "hop", "question", "answer", "aliases", "condition", "direction",
                                                 "alpha", "ablate", "sample", "do_sample", "temperature", "top_p", "max_new_tokens")}
                        rec.update(model=args.model, text=res["texts"][j], n_new_tokens=res["n_new_tokens"][j],
                                   finished=res["finished"][j], n_prompt_tokens=res["n_prompt_tokens"][j], layer=layer)
                        if cap:
                            rec.update(entropy=res["entropy"][j], first_token=res["first_token"][j])
                        fp.write(json.dumps(rec) + "\n")
                    if cap:
                        resid_dir.mkdir(parents=True, exist_ok=True)
                        torch.save({"keys": [x["key"] for x in b], "resid": res["resid"]}, resid_dir / f"part_{part:05d}.pt")
                        part += 1
                fp.flush()
    print(f"[{job_name}] done")


def stage_judge(args):
    set_gpus(args)
    from lazymode.rebuttal.judge import Judge, rows_from_generations
    jobs = args.jobs.split(",")
    J = Judge(args.judge, max_memory=max_memory(args))
    for job in jobs:
        if job == "e0_orig":
            src = ROOT / "outputs/selective_disengagement_cycle9_legacy_judge/data"
            key = {r["blind_id"]: r["qid"] for r in read_jsonl(src / "legacy_mistral_private_key.jsonl")}
            rows = [{"key": key[r["blind_id"]] + "|orig", "messages": r["messages"]} for r in read_jsonl(src / "legacy_mistral_input.jsonl")]
        else:
            rows = rows_from_generations(OUT / f"gen/{job}.jsonl")
        n = J.judge_rows(rows, OUT / f"judge/{args.judge}/{job}.jsonl", token_budget=args.token_budget, max_bs=args.max_bs)
        print(f"[judge {args.judge}] {job}: {n} new labels")


SER_JOBS = ["e0_orig", "e0_disc", "e1", "e7d_qwen7b", "e7d_gemma9b", "e7h_qwen7b", "e7h_gemma9b", "e3",
            "e7s_qwen7b", "e7s_gemma9b", "e2", "e7d_llama3b", "e7h_llama3b", "e7s_llama3b", "e9"]


def stage_judge_loop(args):
    """Load the judge once; label every available SER-judged generation file until STOP exists."""
    import time
    set_gpus(args)
    from lazymode.rebuttal.judge import Judge, rows_from_generations
    J = Judge(args.judge, max_memory=max_memory(args))
    jobs = args.jobs.split(",") if args.jobs else SER_JOBS
    stop = OUT / f"judge/{args.judge}/STOP"
    while True:
        total = 0
        for job in jobs:
            if job == "e0_orig":
                src = ROOT / "outputs/selective_disengagement_cycle9_legacy_judge/data"
                key = {r["blind_id"]: r["qid"] for r in read_jsonl(src / "legacy_mistral_private_key.jsonl")}
                rows = [{"key": key[r["blind_id"]] + "|orig", "messages": r["messages"]}
                        for r in read_jsonl(src / "legacy_mistral_input.jsonl")]
            else:
                gp = OUT / f"gen/{job}.jsonl"
                if not gp.exists():
                    continue
                rows = rows_from_generations(gp)
            n = J.judge_rows(rows, OUT / f"judge/{args.judge}/{job}.jsonl", token_budget=args.token_budget, max_bs=args.max_bs)
            if n:
                print(f"[judge-loop {args.judge}] {job}: +{n}", flush=True)
            total += n
        if total == 0:
            if stop.exists():
                break
            time.sleep(60)


BUDGET = 1024  # Cycle 42 total new-token budget


def stage_continue(args):
    """Cycle 42: extend every response that stopped at 256 tokens without EOS to a 1,024-token budget.

    Prefix = rendered prompt ids + the response's own (re-tokenized) ids; same steering as the original row.
    Finished rows are copied unchanged. Output: gen/<job>_t1024.jsonl (resumable by key)."""
    set_gpus(args)
    from lazymode.rebuttal.hf_engine import GenSpec, generate_from_ids, iter_batches, load_hf, render, run_with_backoff, steer
    src = {r["key"]: r for r in read_jsonl(OUT / f"gen/{args.job}.jsonl")}
    spec_rows = {r["key"]: r for r in build_job(args.job, "llama")[0]}
    out_path = OUT / f"gen/{args.job}_t1024.jsonl"
    done = {r["key"] for r in read_jsonl(out_path)}
    with out_path.open("a") as fp:
        for k, r in src.items():
            if r["finished"] and k not in done:
                fp.write(json.dumps({**r, "continued": False, "budget": BUDGET}) + "\n")
                done.add(k)
    todo = [r for k, r in src.items() if not r["finished"] and k not in done]
    print(f"[continue {args.job}] {len(src)} rows, {sum(not r['finished'] for r in src.values())} unfinished, {len(todo)} to do")
    if not todo:
        return
    model, tok = load_hf(MODELS["llama"], max_memory=max_memory(args))
    cache = {}

    def vec(name):
        if name not in cache:
            cache[name] = direction(name, model.config.hidden_size, "llama")
        return cache[name]

    for r in todo:
        sr = spec_rows[r["key"]]
        p_ids = tok(render(tok, MODELS["llama"], sr["system"], sr["user"]), add_special_tokens=False).input_ids
        r["_prev"] = tok(r["text"], add_special_tokens=False).input_ids
        r["_ids"] = p_ids + r["_prev"]
    groups: dict[tuple, list[dict]] = {}
    for r in todo:
        groups.setdefault((r["direction"], r["alpha"], r["do_sample"], r["temperature"], r["top_p"]), []).append(r)
    with out_path.open("a") as fp:
        for gi, (key, grp) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
            dname, alpha, samp, temp, topp = key
            new_tok = BUDGET - 256
            print(f"[continue {args.job}] group {gi + 1}/{len(groups)} dir={dname} alpha={alpha} n={len(grp)}", flush=True)
            for bi, batch in enumerate(iter_batches(grp, [len(r["_ids"]) for r in grp], args.token_budget, args.max_bs, new_tok)):
                spec = GenSpec(max_new_tokens=new_tok, do_sample=samp, temperature=temp, top_p=topp,
                               seed=(args.seed + 1000 * gi + bi) if samp else None)

                def run(b):
                    with steer(model, LLAMA_LAYER if dname else None, vec(dname) if dname else None, alpha):
                        return b, generate_from_ids(model, tok, [x["_ids"] for x in b], spec)

                for b, res in run_with_backoff(run, batch):
                    for j, r in enumerate(b):
                        full = r["_prev"] + res["new_ids"][j]
                        rec = {x: v for x, v in r.items() if not x.startswith("_")}
                        rec.update(text_256=r["text"], text=tok.decode(full, skip_special_tokens=True),
                                   n_new_tokens=len(full), n_new_tokens_256=r["n_new_tokens"], retok_len=len(r["_prev"]),
                                   finished=res["finished"][j], continued=True, budget=BUDGET)
                        fp.write(json.dumps(rec) + "\n")
                fp.flush()
    print(f"[continue {args.job}] done", flush=True)


def stage_judge3(args):
    """Cycle 41: frozen three-way attempt rubric on existing responses -> judge3/<judge>/<job>.jsonl."""
    set_gpus(args)
    from lazymode.rebuttal.judge3 import Judge3, messages3_from_legacy, rows3_from_generations
    J = Judge3(args.judge, max_memory=max_memory(args))
    for job in args.jobs.split(","):
        if job == "e0_orig":
            src = ROOT / "outputs/selective_disengagement_cycle9_legacy_judge/data"
            key = {r["blind_id"]: r["qid"] for r in read_jsonl(src / "legacy_mistral_private_key.jsonl")}
            rows = [{"key": key[r["blind_id"]] + "|orig", "messages": messages3_from_legacy(r["messages"])}
                    for r in read_jsonl(src / "legacy_mistral_input.jsonl")]
        elif job.endswith("_t1024"):
            # Cycle 42: carry over Cycle 41 labels for unchanged (finished) rows; judge continued rows with a
            # 12,000-character input limit so that the end of a 1,024-token response is visible.
            out_path = OUT / f"judge3/{args.judge}/{job}.jsonl"
            have = {r["key"] for r in read_jsonl(out_path)}
            old = {r["key"]: r for r in read_jsonl(OUT / f"judge3/{args.judge}/{job[:-6]}.jsonl")}
            gen_rows = read_jsonl(OUT / f"gen/{job}.jsonl")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("a") as fp:
                for g in gen_rows:
                    if not g["continued"] and g["key"] not in have:
                        fp.write(json.dumps({**old[g["key"]], "carried_over": True}) + "\n")
            rows = rows3_from_generations(OUT / f"gen/{job}.jsonl", max_chars=12000, keep=lambda g: g["continued"])
        else:
            rows = rows3_from_generations(OUT / f"gen/{job}.jsonl")
        n = J.judge_rows(rows, OUT / f"judge3/{args.judge}/{job}.jsonl", token_budget=args.token_budget, max_bs=args.max_bs)
        print(f"[judge3 {args.judge}] {job}: {n} new labels", flush=True)


def stage_mmlu(args):
    set_gpus(args)
    from lazymode.rebuttal.capability import mmlu_run
    mmlu_run(args, MODELS["llama"], LLAMA_LAYER, CAP_CONDS, lambda n, d: direction(n, d, "llama"), OUT / "capability/mmlu_llama.jsonl")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cohorts")
    for name in ("gen", "judge", "judge-loop", "judge3", "continue", "mmlu"):
        p = sub.add_parser(name)
        p.add_argument("--gpus", default=None)
        p.add_argument("--mem", type=int, default=70)
        p.add_argument("--token-budget", type=int, default=60000)
        p.add_argument("--max-bs", type=int, default=32)
        if name == "continue":
            p.add_argument("--job", required=True, choices=["e1", "e2", "e3"])
            p.add_argument("--seed", type=int, default=20261128)
        if name == "gen":
            p.add_argument("--job", required=True)
            p.add_argument("--model", default="llama", choices=sorted(MODELS))
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--seed", type=int, default=20261127)
            p.add_argument("--reverse", action="store_true", help="process groups in reverse order (parallel helper)")
            p.add_argument("--out-suffix", default="", help="write to gen/<job><suffix>.jsonl (parallel helper)")
            p.add_argument("--only-dir", default="", help="restrict to one steering direction (parallel helper)")
        if name in ("judge", "judge-loop", "judge3"):
            p.add_argument("--judge", default="qwen", choices=["qwen", "phi4"])
            p.add_argument("--jobs", required=(name in ("judge", "judge3")), default=None)
    args = ap.parse_args()
    {"cohorts": stage_cohorts, "gen": stage_gen, "judge": stage_judge, "judge-loop": stage_judge_loop, "judge3": stage_judge3,
     "continue": stage_continue, "mmlu": stage_mmlu}[args.cmd](args)


if __name__ == "__main__":
    main()
