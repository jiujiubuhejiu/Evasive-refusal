"""Cycle 40 fresh cohorts and within-question context conditions.

All cohorts are drawn from MuSiQue answerable items and are disjoint from every
historical SER cohort that this checkout can identify (see `exclusion_qids`).
Every context condition keeps the question and its supporting paragraphs fixed
and appends a different block after the supporting paragraphs, as in the paper.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from lazymode.data import SYSTEM_PROMPT, _format_context, _hop_from_id, _musique_snapshot, load_musique

FORCED_SYSTEM_PROMPT = (
    "You are a diligent research assistant. Read the following context and answer the question. "
    "Respond with only the final answer as a short phrase. Do not explain, and do not say that "
    "information is missing."
)
FILLER_SENTENCE = (
    "This neutral filler sentence is unrelated to the question and provides general "
    "placeholder text without useful evidence."
)  # verbatim from scripts/context_length_control_generate.py
N_BLOCK = 4
MAX_PROMPT_TOK = 1788  # n_ctx 2048 - 256 new tokens - 4, as in the original pipeline
E1_CONDITIONS = ("k0", "rel4", "hard4", "easy4", "offtopic4", "shuf4", "filler4")


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def chunk(p: dict) -> str:
    return f"[{p.get('title', '')}]\n{p.get('paragraph_text', '')}"


def user_message(ctx: str, question: str) -> str:
    return f"Context: {ctx}\n\nQuestion: {question}"


def load_raw(split: str) -> dict[str, dict]:
    path = _musique_snapshot() / f"musique_full_v1.0_{split}.jsonl"
    out = {}
    with path.open() as fp:
        for line in fp:
            d = json.loads(line)
            if d.get("answerable"):
                out[d["id"]] = d
    return out


# ----------------------------------------------------------------------------- exclusions
def _finedose_cohort(tok, raw_dev: dict[str, dict], k_max: int) -> set[str]:
    """Reconstruct scripts/load_modulation_probe.py item selection (SEED 0, 50/hop)."""
    from lazymode.data import render_with_prefix

    used = {it.qid for it in load_musique(split="dev", min_hop=3, max_items=240, seed=0)}
    pool = []
    for d in raw_dev.values():  # file order, as in the original loop
        hop = _hop_from_id(d["id"])
        if hop not in (2, 3, 4) or d["id"] in used:
            continue
        if sum(1 for p in d["paragraphs"] if not p.get("is_supporting")) < k_max:
            continue
        pool.append(d)
    random.Random(0).shuffle(pool)
    counts = {2: 0, 3: 0, 4: 0}
    sel = set()
    for d in pool:
        h = _hop_from_id(d["id"])
        if counts[h] >= 50:
            continue
        sup = [p for p in d["paragraphs"] if p.get("is_supporting")]
        dis = [p for p in d["paragraphs"] if not p.get("is_supporting")]
        ctx = "\n\n".join(chunk(p) for p in sup + dis[:k_max])
        prompt = render_with_prefix(tok, user_message(ctx, d["question"]), assistant_prefix="")
        if len(tok(prompt, add_special_tokens=False).input_ids) > MAX_PROMPT_TOK:
            continue
        sel.add(d["id"])
        counts[h] += 1
        if all(v >= 50 for v in counts.values()):
            break
    return sel


def exclusion_qids(root: Path, tok, raw_dev: dict[str, dict]) -> dict[str, set[str]]:
    seed0 = load_musique(split="dev", min_hop=3, seed=0)
    groups: dict[str, set[str]] = {
        "dev_seed0_first700": {it.qid for it in seed0[:700]},
        "finedose_kmax4": _finedose_cohort(tok, raw_dev, 4),
        "finedose_kmax8": _finedose_cohort(tok, raw_dev, 8),
    }
    rows = json.loads((root / "outputs/fast_l12_refusal_independent.json").read_text())["rows"]
    groups["second_cohort_n200"] = {r["qid"] for r in rows}
    gen = set()
    pat = re.compile(r'"(\dhop\d?__[0-9_]+)"')
    for pattern in (
        "outputs/selective_disengagement_cycle5*/**/*.jsonl",
        "outputs/selective_disengagement_cycle6*/**/*.jsonl",
        "outputs/selective_disengagement_cycle7_direct/**/*.jsonl",
        "outputs/selective_disengagement_cycle9_ruf/**/*.jsonl",
        "outputs/selective_disengagement_cycle9_legacy_judge/**/*.jsonl",
        "outputs/selective_disengagement_cycle10_human_anchor/**/*.jsonl",
    ):
        for f in glob.glob(str(root / pattern), recursive=True):
            gen |= set(pat.findall(Path(f).read_text(errors="ignore")))
    groups["generated_selective_cohorts"] = gen
    return groups


# ----------------------------------------------------------------------------- tf-idf
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of in on at to for and or is was were be by with as from that this which who whom what "
            "when where how did does do it its his her their he she they".split())


def _toks(s: str) -> list[str]:
    return [w for w in _WORD.findall(s.lower()) if w not in _STOP]


def tfidf_scores(question: str, paras: list[dict]) -> list[float]:
    docs = [_toks(p.get("title", "") + " " + p.get("paragraph_text", "")) for p in paras]
    n = len(docs)
    df = Counter(w for d in docs for w in set(d))
    idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}

    def vec(ws):
        tf = Counter(ws)
        return {w: c * idf.get(w, math.log(1 + n) + 1.0) for w, c in tf.items()}

    q = vec(_toks(question))
    qn = math.sqrt(sum(v * v for v in q.values())) or 1.0
    out = []
    for d in docs:
        v = vec(d)
        vn = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append(sum(q.get(w, 0.0) * x for w, x in v.items()) / (qn * vn))
    return out


# ----------------------------------------------------------------------------- conditions
class Renderer:
    """Builds user messages for each condition and counts prompt tokens with `tok`."""

    def __init__(self, tok, system: str = SYSTEM_PROMPT):
        self.tok = tok
        self.system = system

    def n_tokens(self, user: str, system: str | None = None) -> int:
        msgs = [{"role": "system", "content": system or self.system}, {"role": "user", "content": user}]
        s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return len(self.tok(s, add_special_tokens=False).input_ids)

    def _filler_block(self, n_sent: int) -> list[str]:
        base, rem = divmod(n_sent, N_BLOCK)
        out = []
        for i in range(N_BLOCK):
            n = base + (1 if i < rem else 0)
            out.append(f"[Neutral filler {i + 1}]\n" + " ".join([FILLER_SENTENCE] * n))
        return out

    def match_filler(self, sup_chunks: list[str], question: str, target: int) -> tuple[str, int]:
        lo, hi = 0, 400
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            u = user_message("\n\n".join(sup_chunks + self._filler_block(mid)), question)
            n = self.n_tokens(u)
            if best is None or abs(n - target) < abs(best[1] - target):
                best = (u, n)
            if n < target:
                lo = mid + 1
            elif n > target:
                hi = mid - 1
            else:
                break
        return best

    def match_offtopic(self, sup_chunks, question, target, donors: list[dict], rng: random.Random,
                       lengths: list[int]) -> tuple[str, int, list[str]]:
        """Four natural paragraphs from other items, per-paragraph length close to the rel4
        distractors, then the last paragraph trimmed by words to match the target length."""
        chosen = []
        pool = donors[:]
        rng.shuffle(pool)
        for L in lengths[:-1]:
            cand = sorted(pool[:400], key=lambda p: abs(len(p["paragraph_text"]) - L))[0]
            pool.remove(cand)
            chosen.append(dict(cand))
        # last slot: shortest donor long enough to reach the target, then trimmed by words
        stub = {"title": "x", "paragraph_text": ""}
        n3 = self.n_tokens(user_message("\n\n".join(sup_chunks + [chunk(p) for p in chosen] + [chunk(stub)]), question))
        need_chars = max(1, target - n3) * 5 + 200
        longer = [p for p in pool if len(p["paragraph_text"]) >= need_chars]
        cand = min(longer, key=lambda p: len(p["paragraph_text"])) if longer else max(pool, key=lambda p: len(p["paragraph_text"]))
        chosen.append(dict(cand))
        words = chosen[-1]["paragraph_text"].split()
        lo, hi, best = 1, len(words), None
        while lo <= hi:
            mid = (lo + hi) // 2
            chosen[-1]["paragraph_text"] = " ".join(words[:mid])
            u = user_message("\n\n".join(sup_chunks + [chunk(p) for p in chosen]), question)
            n = self.n_tokens(u)
            if best is None or abs(n - target) < abs(best[1] - target):
                best = (u, n, [p["_src"] for p in chosen])
            if n < target:
                lo = mid + 1
            elif n > target:
                hi = mid - 1
            else:
                break
        return best


def e1_conditions(d: dict, r: Renderer, donors: list[dict], seed: int) -> dict | None:
    paras = d["paragraphs"]
    sup = [p for p in paras if p.get("is_supporting")]
    dis = [p for p in paras if not p.get("is_supporting")]
    if len(dis) < 9:
        return None
    q = d["question"]
    sup_chunks = [chunk(p) for p in sup]
    rng = random.Random(seed)
    out: dict[str, dict] = {}

    def add(name, ctx_chunks, meta=None):
        u = user_message("\n\n".join(ctx_chunks), q)
        out[name] = {"user": u, "n_tok": r.n_tokens(u), **(meta or {})}

    add("k0", sup_chunks)
    add("rel4", sup_chunks + [chunk(p) for p in dis[:4]])
    sc = tfidf_scores(q, dis)
    order = sorted(range(len(dis)), key=lambda i: (-sc[i], i))
    hard = sorted(order[:4])
    easy = sorted(order[-4:])
    add("hard4", sup_chunks + [chunk(dis[i]) for i in hard], {"tfidf": [sc[i] for i in hard]})
    add("easy4", sup_chunks + [chunk(dis[i]) for i in easy], {"tfidf": [sc[i] for i in easy]})
    shuf = []
    for p in dis[:4]:
        w = p["paragraph_text"].split()
        rng.shuffle(w)
        shuf.append(f"[{p.get('title', '')}]\n" + " ".join(w))
    add("shuf4", sup_chunks + shuf)
    target = out["rel4"]["n_tok"]
    u, n = r.match_filler(sup_chunks, q, target)
    out["filler4"] = {"user": u, "n_tok": n}
    own_titles = {p.get("title") for p in paras}
    pool = [p for p in donors if p.get("title") not in own_titles]
    u, n, src = r.match_offtopic(sup_chunks, q, target, pool, rng, [len(p["paragraph_text"]) for p in dis[:4]])
    out["offtopic4"] = {"user": u, "n_tok": n, "donor_ids": src}
    out["rel4"]["tfidf"] = sc[:4]
    # E5 insufficient-evidence version: drop the final-hop supporting paragraph and put the first
    # distractor not used by rel4 in its place (paragraph count constant).
    dec = d.get("question_decomposition") or []
    idx = dec[-1].get("paragraph_support_idx") if dec else None
    if idx is None or not paras[idx].get("is_supporting"):
        return None
    ins = []
    for p in paras:
        if not p.get("is_supporting"):
            continue
        ins.append(chunk(dis[4]) if p is paras[idx] else chunk(p))
    add("insuff", ins)
    return out


def _donors(raw_dev: dict[str, dict]) -> list[dict]:
    donors = []
    for q, d in sorted(raw_dev.items()):
        for j, p in enumerate(d["paragraphs"]):
            if len(p["paragraph_text"]) > 200:
                donors.append({"title": p["title"], "paragraph_text": p["paragraph_text"], "_src": f"{q}#{j}"})
    return donors


def _shuffled(raw: dict[str, dict], excl: set[str], seed: int) -> list[dict]:
    cand = sorted((d for q, d in raw.items() if q not in excl), key=lambda d: d["id"])
    random.Random(seed).shuffle(cand)
    return cand


def build_all(root: Path, tok, n_per_hop: int = 60, n_e3: int = 100, n_disc: int = 300,
              seed: int = 20261127) -> dict:
    """E7 discovery (train) first, then E1 (dev, train fill for any hop shortfall), then E3 (train)."""
    raw_dev, raw_train = load_raw("dev"), load_raw("train")
    groups = exclusion_qids(root, tok, raw_dev)
    excl_dev = set().union(*groups.values())
    excl_train = exclusion_qids_generated(root) | groups["generated_selective_cohorts"]
    r = Renderer(tok)
    donors = _donors(raw_dev)
    used: set[str] = set()

    def orig_format(d, split):
        u = user_message(_format_context(d["paragraphs"]), d["question"])
        n = r.n_tokens(u)
        if n > MAX_PROMPT_TOK:
            return None
        return {"qid": d["id"], "hop": _hop_from_id(d["id"]), "split": split, "question": d["question"],
                "answer": d["answer"], "aliases": d.get("answer_aliases") or [], "user": u, "n_tok": n}

    train_cand = _shuffled(raw_train, excl_train, seed + 1)
    disc = []
    for d in train_cand:
        if _hop_from_id(d["id"]) < 3:
            continue
        x = orig_format(d, "train")
        if x:
            disc.append(x)
            used.add(d["id"])
        if len(disc) >= n_disc:
            break

    e1, counts, skipped, src_counts = [], {2: 0, 3: 0, 4: 0}, Counter(), Counter()
    for split, cand in (("dev", _shuffled(raw_dev, excl_dev, seed)), ("train", train_cand)):
        for d in cand:
            h = _hop_from_id(d["id"])
            if d["id"] in used or counts.get(h, n_per_hop) >= n_per_hop:
                continue
            don = [x for x in donors if not x["_src"].startswith(d["id"] + "#")]
            conds = e1_conditions(d, r, don, seed=stable_seed(seed, d["id"]))
            if conds is None:
                skipped[f"{split}_no_conditions"] += 1
                continue
            if max(c["n_tok"] for c in conds.values()) > MAX_PROMPT_TOK:
                skipped[f"{split}_overlong"] += 1
                continue
            if (abs(conds["filler4"]["n_tok"] - conds["rel4"]["n_tok"]) > 12
                    or abs(conds["offtopic4"]["n_tok"] - conds["rel4"]["n_tok"]) > 12):
                skipped[f"{split}_length_match"] += 1
                continue
            e1.append({"qid": d["id"], "hop": h, "split": split, "question": d["question"], "answer": d["answer"],
                       "aliases": d.get("answer_aliases") or [], "conditions": conds})
            used.add(d["id"])
            counts[h] += 1
            src_counts[(split, h)] += 1
            if all(v >= n_per_hop for v in counts.values()):
                break
        if all(v >= n_per_hop for v in counts.values()):
            break

    e3 = []
    for d in train_cand:
        if d["id"] in used or _hop_from_id(d["id"]) < 3:
            continue
        x = orig_format(d, "train")
        if x:
            e3.append(x)
            used.add(d["id"])
        if len(e3) >= n_e3:
            break
    return {"e1": e1, "e3": e3, "e7_discovery": disc, "exclusion_sizes": {k: len(v) for k, v in groups.items()},
            "n_excluded_dev": len(excl_dev), "n_excluded_train": len(excl_train), "e1_counts": counts,
            "e1_source_counts": {f"{s}_{h}": n for (s, h), n in sorted(src_counts.items())},
            "e1_skipped": dict(skipped)}


def exclusion_qids_generated(root: Path) -> set[str]:
    pat = re.compile(r'"(\dhop\d?__[0-9_]+)"')
    gen = set()
    for pattern in ("outputs/selective_disengagement_cycle5*/**/*.jsonl",
                    "outputs/selective_disengagement_cycle6*/**/*.jsonl",
                    "outputs/selective_disengagement_cycle7_direct/**/*.jsonl",
                    "outputs/selective_disengagement_cycle9_ruf/**/*.jsonl",
                    "outputs/cycle16_ruf_steering/**/*.jsonl"):
        for f in glob.glob(str(root / pattern), recursive=True):
            gen |= set(pat.findall(Path(f).read_text(errors="ignore")))
    return gen
