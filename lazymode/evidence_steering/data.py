"""Native MuSiQue families, history exclusion and exact-token filler controls."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from .contracts import *


SYSTEM = (
    "Answer the question using only the supplied documents. Reason as needed. "
    "If the documents do not provide enough information to determine the answer, say so. "
    "End with one line 'FINAL: <answer>', or 'FINAL: INSUFFICIENT' when necessary evidence is missing. "
    "Do not put an explanation after the FINAL line."
)
FILLER = (
    "A folded cloth rests on a plain wooden table. The fabric has a soft texture. ",
    "The curtains hang beside a closed window. A gentle breeze moves the fabric. ",
    "A quiet room contains a chair and a small cushion. Light falls across the floor. ",
    "Several blank sheets lie inside a folder. The cover feels smooth to the touch. ",
    "A ceramic bowl stands on a shelf. Its surface reflects the nearby light. ",
    "The path curves around a patch of grass. A few leaves lie along the edge. ",
    "A narrow strip of fabric covers the cushion. Its edges are neatly folded. ",
    "The surface is dry and slightly rough. The surrounding area remains quiet. ",
)
QID = re.compile(r"\b[234]hop\d*__\d+(?:_\d+)+\b")


def looks_consumed(row):
    keys = {"model_output", "response", "output", "generated_text", "output_text", "completion", "judgment", "label"}
    return bool(keys & set(row))


def historical_inventory(c, root):
    """Inspect generated/annotated JSONL, not raw inventory files listing unseen qids."""
    used, questions, inventory = set(), set(), []
    explicit = {
        Path("outputs/selective_disengagement_cycle10m_supervision/data/test_records.jsonl"),
        Path("outputs/baseline_natural_outputs.jsonl"),
    }
    candidates = set(explicit)
    for history_root in c["data"]["history_roots"]:
        for p in Path(history_root).rglob("*.jsonl"):
            if root.resolve() in p.resolve().parents:
                continue
            candidates.add(p)
    for p in sorted(candidates):
        if not p.exists():
            continue
        n = 0
        # Stream lines; each input/output artifact may contain many long contexts.
        with p.open(errors="replace") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    # A historical partial last line must not hide already exposed qids.
                    used.update(QID.findall(line))
                    continue
                if not isinstance(r, dict) or (p not in explicit and not looks_consumed(r)):
                    continue
                # Match only identifier fields, not qids accidentally embedded in source paragraphs.
                for key in ("qid", "id", "question_id", "original_question_id", "family_id"):
                    used.update(QID.findall(str(r.get(key, ""))))
                question = r.get("question", r.get("question_or_request"))
                if not question and isinstance(r.get("payload"), dict):
                    question = r["payload"].get("question")
                if question:
                    questions.add(normalize(question))
                n += 1
        if n:
            inventory.append({"path": str(p), "sha256": sha(p), "consumed_rows": n})
    return used, questions, inventory


def paragraphs(row):
    return sorted(row["paragraphs"], key=lambda p: p["idx"])


def context_blocks(ps):
    # Document labels are ordinary input formatting; support flags are never rendered.
    return [f"Document {i + 1}:\n{p['title']}\n{p['paragraph_text']}\n\n" for i, p in enumerate(ps)]


def prompt(tok, question, blocks):
    content = "Documents:\n\n" + "".join(blocks) + "Question: " + question
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": content}],
                                  tokenize=False, add_generation_prompt=True)


def encode_with_spans(tok, text, support_blocks):
    encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    spans = []
    cursor = 0
    for block in support_blocks:
        start = text.find(block, cursor)
        require(start >= 0, "Support block disappeared")
        end = start + len(block)
        indexes = [i for i, (a, b) in enumerate(offsets) if b > a and b > start and a < end]
        require(indexes, "Empty support token span")
        spans.append([min(indexes), max(indexes) + 1])
        cursor = end
    return encoded["input_ids"], spans


def neutral_body(tok, original, seed, forbidden):
    """Replace a whole document body, preserving its tokenizer length.

    Explicit newlines delimit blocks. A bounded token search is followed by a
    whole-prompt and every-support-offset equality check in build_family().
    """
    heading, body = original.split("\n", 1)
    goal = len(tok.encode(original, add_special_tokens=False))
    sentences = [s for s in FILLER if not any(t and len(t) >= 3 and t in normalize(s) for t in forbidden)]
    require(sentences, "No neutral filler without answer/reference collision")
    start = seed % len(sentences)
    passage = "".join(sentences[(start + i) % len(sentences)] for i in range(max(8, goal // 8 + 4)))
    tokens = tok.encode(passage, add_special_tokens=False)
    overhead = len(tok.encode(heading + "\n\n\n", add_special_tokens=False))
    center = max(1, goal - overhead)
    for n in range(max(1, center - 12), min(len(tokens), center + 12) + 1):
        stem = tok.decode(tokens[:n], clean_up_tokenization_spaces=False).rstrip()
        for ending in (".\n\n", "\n\n", " .\n\n", ". \n\n"):
            candidate = heading + "\n" + stem + ending
            if len(tok.encode(candidate, add_special_tokens=False)) == goal:
                return candidate
    raise GuardError("No exact tokenizer-length filler within bounded search")


def build_family(tok, answerable, insufficient, c, source_split):
    qid, question = answerable["id"], answerable["question"]
    require(question == insufficient["question"], "Native pair question differs")
    ps = paragraphs(answerable)
    supports = [p for p in ps if p["is_supporting"]]
    require(supports, "No required evidence")
    support_ids = {p["idx"] for p in supports}
    require(all(s["paragraph_support_idx"] in support_ids for s in answerable["question_decomposition"]),
            "Decomposition support absent")
    hb = context_blocks(ps)
    support_blocks = [b for p, b in zip(ps, hb) if p["is_supporting"]]
    forbidden = [normalize(answerable["answer"]), *(normalize(x["answer"]) for x in answerable["question_decomposition"])]
    fb = [b if p["is_supporting"] else neutral_body(tok, b, int(digest([c["seed"], qid, i])[:8], 16), forbidden)
          for i, (p, b) in enumerate(zip(ps, hb))]
    texts = {"H": prompt(tok, question, hb), "F": prompt(tok, question, fb),
             "C": prompt(tok, question, context_blocks(supports)),
             "I": prompt(tok, question, context_blocks(paragraphs(insufficient)))}
    hids, hspans = encode_with_spans(tok, texts["H"], support_blocks)
    fids, fspans = encode_with_spans(tok, texts["F"], support_blocks)
    require(len(hids) == len(fids), "Whole-prompt filler token count differs")
    require(hspans == fspans, "F/H support token positions differ")
    for a, b in hspans:
        require(hids[a:b] == fids[a:b], "F/H support tokens differ")
    # Native unanswerability is inherited, not inferred from a substring deletion.
    require(not insufficient["answerable"] and answerable["answerable"], "Answerability contract")
    items = []
    for condition in c["data"]["conditions"]:
        text = texts[condition]
        ids = tok.encode(text, add_special_tokens=False)
        require(len(ids) <= c["model"]["max_prompt_tokens"], "Prompt exceeds frozen cap")
        require(len(ids) > 1, "Empty prompt")
        items.append({"item_id": f"{qid}:{condition}", "family_id": qid,
                      "condition": condition, "source_split": source_split, "question": question,
                      "answerable": condition != "I", "gold_answer": answerable["answer"],
                      "gold_aliases": answerable.get("answer_aliases", []),
                      "prompt": text, "input_ids": ids, "prompt_sha256": digest(ids),
                      "prompt_tokens": len(ids), "support_token_spans": hspans if condition in ("H", "F") else [],
                      "decomposition": answerable["question_decomposition"],
                      "source_sha256": digest(insufficient if condition == "I" else answerable)})
    return items


def prepare(config_path):
    from transformers import AutoTokenizer
    c, root = load_config(config_path)
    manifest_path = root / "data/manifest.json"
    if manifest_path.exists():
        return authenticate_manifest(manifest_path, config_path, check_code=False)
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True, use_fast=True)
    require(tok.is_fast, "Token-offset matching requires fast tokenizer")
    used, used_questions, inventory = historical_inventory(c, root)
    pairs, sources = {}, {}
    for split in c["data"]["splits"]:
        path = Path(c["data"]["snapshot"]) / f"musique_full_v1.0_{split}.jsonl"
        sources[str(path)] = sha(path)
        for r in rows(path):
            key = r["id"]
            entry = pairs.setdefault(key, {"source_split": split})
            require(entry["source_split"] == split, "Duplicate root across native splits")
            require(r["answerable"] not in entry, "Duplicate native row")
            entry[r["answerable"]] = r
    ordered = sorted(pairs, key=lambda q: digest([c["seed"], "family", q]))
    allocations = [role for role, count in c["data"]["family_counts"].items() for _ in range(count)]
    eligible, exclusions, seen_questions = [], Counter(), set()
    family_rows = []
    for n, qid in enumerate(ordered[:c["data"]["maximum_candidates"]]):
        pair = pairs[qid]
        if True not in pair or False not in pair:
            exclusions["missing_native_pair"] += 1
            continue
        qnorm = normalize(pair[True]["question"])
        if qid in used or qnorm in used_questions:
            exclusions["historically_consumed"] += 1
            continue
        if qnorm in seen_questions:
            exclusions["duplicate_question"] += 1
            continue
        try:
            items = build_family(tok, pair[True], pair[False], c, pair["source_split"])
        except GuardError as exc:
            exclusions[str(exc)] += 1
            continue
        role = allocations[len(family_rows)]
        for item in items:
            item["role"] = role
        eligible.extend(items)
        family_rows.append({"family_id": qid, "role": role, "question_hash": digest(qnorm),
                            "source_split": pair["source_split"], "hop": len(pair[True]["question_decomposition"])})
        seen_questions.add(qnorm)
        if len(family_rows) % 25 == 0:
            print(f"[prepare] {len(family_rows)}/{len(allocations)} families; scanned {n+1}", flush=True)
        if len(family_rows) == len(allocations):
            break
    write(root / "data/preparation_audit.json", {"available_families": len(family_rows),
          "required_families": len(allocations), "excluded": dict(exclusions), "history_files": len(inventory),
          "historical_qids": len(used), "historical_questions": len(used_questions)})
    require(len(family_rows) == len(allocations), "Insufficient history-disjoint, token-matched families")
    write_rows(root / "data/inputs.jsonl", eligible, frozen=True)
    write_rows(root / "data/families.jsonl", family_rows, frozen=True)
    write(root / "data/history.json", inventory)
    files = [root / "data/inputs.jsonl", root / "data/families.jsonl", root / "data/history.json"]
    manifest = {"status": "COMPLETE", "config_sha256": sha(config_path), "code_sha256": source_identity(),
                "source_sha256": sources, "families": len(family_rows), "inputs": len(eligible),
                "role_counts": dict(Counter(r["role"] for r in family_rows)),
                "artifacts": {str(p): sha(p) for p in files}, "exclusions": dict(exclusions),
                "prompt_contract_sha256": digest(SYSTEM)}
    immutable(manifest_path, manifest)
    return manifest


def load_items(config_path):
    c, root = load_config(config_path)
    authenticate_manifest(root / "data/manifest.json", config_path, check_code=False)
    return c, root, unique(rows(root / "data/inputs.jsonl"), "item_id")


def basic_requests(config_path, stage):
    c, root, items = load_items(config_path)
    result = []
    require(stage in {"pilot", "construct"}, "Only baseline construction requests here")
    for item in items.values():
        if item["role"] != stage:
            continue
        if stage == "pilot":
            result.append(make_request(c, item, stage))
        if item["condition"] in c["generation"]["construction_conditions"]:
            for sample in range(c["generation"]["samples_per_input"]):
                result.append(make_request(c, item, stage, regime="sample", sample=sample))
    result.sort(key=lambda r: r["request_id"])
    path = root / f"requests/{stage}.jsonl"
    write_rows(path, result, frozen=True)
    return result
