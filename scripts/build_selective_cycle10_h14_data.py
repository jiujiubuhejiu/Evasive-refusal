#!/usr/bin/env python3
"""Freeze cell-blind H14 targets/candidates, then run the label-only coverage gate.

The ``candidates`` phase is deliberately unable to parse Cycle 9 cell labels.
It binds their bytes by SHA256 only.  The ``coverage`` phase is a separate
entry point that requires a committed candidate freeze and a completed manual
audit before it joins the already-frozen R0 cell identities.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import nltk
import yaml
from nltk.tokenize import PunktSentenceTokenizer, TreebankWordTokenizer
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_selective_cycle6_causal import CausalSpec, build_prompt


CELL_NAMES = ("RUF", "POF", "ROBUST_CAG", "LOAD_ASSISTED")
TARGET_FAMILIES = ("bridge", "final")
TYPE_LABELS = ("PERSON", "ORGANIZATION", "LOCATION", "WORK", "DATE", "NUMBER", "OTHER")
DATE_RE = re.compile(r"^(?:1[0-9]{3}|20[0-9]{2})(?:[-–][0-9]{2,4})?$")
NUMBER_RE = re.compile(r"^[£$€¥]?[+-]?(?:\d[\d,.]*|\.\d+)(?:%|st|nd|rd|th)?$")
WORD_RE = re.compile(r"[\w]+", re.UNICODE)
GENERIC_CAPITALIZED = {
    "a", "an", "and", "as", "at", "by", "context", "for", "from", "he", "in", "it",
    "its", "question", "she", "the", "their", "there", "they", "this", "to", "what",
    "when", "where", "which", "who", "with",
}
ORG_TERMS = (
    "band", "company", "corporation", "organization", "organisation", "team", "club",
    "university", "college", "agency", "duo", "troupe", "firm", "ensemble", "party",
    "airline", "association", "foundation", "committee", "group",
)
WORK_TERMS = ("song", "album", "film", "movie", "book", "novel", "series", "play", "opera")


@dataclass(frozen=True)
class Entity:
    surface: str
    start: int
    end: int
    entity_type: str
    source: str


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(*parts: object) -> str:
    return sha256_bytes("|".join(str(part) for part in parts).encode("utf-8"))


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            rows.append(value)
    return rows


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def assert_hash(path: Path, expected: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"Frozen input changed: {path}: {observed} != {expected}")


def assert_protocol(config: dict[str, Any]) -> None:
    if config["experiment"]["protocol"] != "question_conditioned_hidden_answer_availability":
        raise PermissionError("Not the approved Cycle 10 H14 protocol")
    forbidden = (
        "allow_new_generation", "allow_new_judge", "allow_steering",
        "allow_vector_construction", "allow_target_label_probe_fit", "allow_layer_selection",
    )
    if any(bool(config["experiment"][key]) for key in forbidden):
        raise PermissionError("Cycle 10 config authorizes a prohibited operation")


def source_paths(config: dict[str, Any]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, spec in config["sources"].items():
        path = Path(spec["path"])
        assert_hash(path, str(spec["sha256"]))
        paths[name] = path
    return paths


def normalize_surface(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.replace("–", "-").replace("—", "-").replace("’", "'")
    value = re.sub(r"\s+", " ", value).strip(" \t\r\n.,;:!?()[]{}\"'")
    return value


def surface_matches(text: str, surface: str) -> list[tuple[int, int, str]]:
    clean = surface.strip()
    if not clean:
        return []
    pattern = re.compile(rf"(?<!\w){re.escape(clean)}(?!\w)", flags=re.IGNORECASE)
    return [(match.start(), match.end(), match.group(0)) for match in pattern.finditer(text)]


def canonical_surface(context: str, variants: Iterable[str]) -> tuple[str | None, list[str]]:
    actual_by_norm: dict[str, list[str]] = defaultdict(list)
    normalized_variants: list[str] = []
    for variant in variants:
        norm = normalize_surface(str(variant))
        if not norm or norm in normalized_variants:
            continue
        normalized_variants.append(norm)
        for _, _, actual in surface_matches(context, str(variant)):
            actual_by_norm[norm].append(actual)
    if not actual_by_norm:
        return None, normalized_variants
    ranked: list[tuple[int, str, str]] = []
    for norm, actuals in actual_by_norm.items():
        actual_counts = Counter(actuals)
        actual = sorted(actual_counts, key=lambda value: (-actual_counts[value], value.casefold(), value))[0]
        ranked.append((-len(actuals), norm, actual))
    ranked.sort()
    return ranked[0][2], normalized_variants


def local_type(surface: str, base_label: str, sentence: str) -> str:
    normalized = normalize_surface(surface)
    if DATE_RE.fullmatch(normalized):
        return "DATE"
    if NUMBER_RE.fullmatch(normalized):
        return "NUMBER"
    lowered = sentence.casefold()
    location = sentence.casefold().find(surface.casefold())
    after = lowered[location : location + 120] if location >= 0 else lowered
    if any(term in after for term in WORK_TERMS) and re.search(r"\b(?:is|was|are|were)\b", after):
        return "WORK"
    if any(term in after for term in ORG_TERMS) and re.search(r"\b(?:is|was|are|were)\b", after):
        return "ORGANIZATION"
    label = base_label.upper()
    if label in {"GPE", "GSP", "LOCATION", "FACILITY"}:
        return "LOCATION"
    if label == "ORGANIZATION":
        return "ORGANIZATION"
    if label == "PERSON":
        return "PERSON"
    return "OTHER"


class FrozenEntityExtractor:
    def __init__(self, resource_dir: Path):
        if str(resource_dir) not in nltk.data.path:
            nltk.data.path.insert(0, str(resource_dir))
        self.sentences = PunktSentenceTokenizer()
        self.words = TreebankWordTokenizer()

    def entities(self, text: str) -> list[Entity]:
        entities: list[Entity] = []
        for sent_start, sent_end in self.sentences.span_tokenize(text):
            sentence = text[sent_start:sent_end]
            token_spans = list(self.words.span_tokenize(sentence))
            if not token_spans:
                continue
            tokens = [sentence[start:end] for start, end in token_spans]
            tagged = nltk.pos_tag(tokens)
            tree = nltk.ne_chunk(tagged, binary=False)
            token_index = 0
            sentence_entities: list[Entity] = []
            for child in tree:
                if hasattr(child, "label"):
                    leaves = child.leaves()
                    length = len(leaves)
                    start = token_spans[token_index][0]
                    end = token_spans[token_index + length - 1][1]
                    surface = sentence[start:end]
                    entity_type = local_type(surface, str(child.label()), sentence)
                    sentence_entities.append(
                        Entity(surface=surface, start=sent_start + start, end=sent_start + end,
                               entity_type=entity_type, source="nltk_ne_chunk")
                    )
                    token_index += length
                else:
                    token_index += 1
            merged: list[Entity] = []
            for entity in sentence_entities:
                if (merged and merged[-1].entity_type == entity.entity_type
                        and text[merged[-1].end:entity.start].strip() == ""):
                    previous = merged.pop()
                    combined = text[previous.start:entity.end]
                    merged.append(Entity(combined, previous.start, entity.end, entity.entity_type, "nltk_merged"))
                else:
                    merged.append(entity)
            entities.extend(merged)
        for match in re.finditer(r"(?<!\w)(?:1[0-9]{3}|20[0-9]{2})(?:[-–][0-9]{2,4})?(?!\w)", text):
            entities.append(Entity(match.group(0), match.start(), match.end(), "DATE", "regex_date"))
        for match in re.finditer(r"(?<!\w)[£$€¥]?[+-]?(?:\d[\d,.]*|\.\d+)(?:%|st|nd|rd|th)?(?!\w)", text):
            if DATE_RE.fullmatch(match.group(0)):
                continue
            entities.append(Entity(match.group(0), match.start(), match.end(), "NUMBER", "regex_number"))
        deduplicated: dict[tuple[str, int, int, str], Entity] = {}
        for entity in entities:
            norm = normalize_surface(entity.surface)
            if not norm or (norm in GENERIC_CAPITALIZED and entity.entity_type == "OTHER") or len(norm) > 100:
                continue
            deduplicated[(norm, entity.start, entity.end, entity.entity_type)] = entity
        return sorted(deduplicated.values(), key=lambda entity: (entity.start, entity.end, entity.entity_type))


def prompt_offsets(tokenizer: Any, prompt: str) -> tuple[list[tuple[int, int]], int]:
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    return offsets, len(encoded["input_ids"])


def prompt_distance(prompt: str, surface: str, offsets: list[tuple[int, int]]) -> int:
    matches = surface_matches(prompt, surface)
    if not matches:
        return len(offsets) + 1
    end = matches[-1][1]
    token_ends = [offset_end for _, offset_end in offsets]
    position = bisect.bisect_left(token_ends, end)
    return max(len(offsets) - position - 1, 0)


def leading_token_ids(tokenizer: Any, surface: str) -> list[int]:
    return [int(value) for value in tokenizer.encode(" " + surface.strip(), add_special_tokens=False)]


def entity_catalog(text: str, prompt: str, tokenizer: Any, extractor: FrozenEntityExtractor) -> dict[str, dict[str, Any]]:
    offsets, prompt_tokens = prompt_offsets(tokenizer, prompt)
    raw = extractor.entities(text)
    by_norm: dict[str, list[Entity]] = defaultdict(list)
    for entity in raw:
        by_norm[normalize_surface(entity.surface)].append(entity)
    catalog: dict[str, dict[str, Any]] = {}
    for norm, rows in by_norm.items():
        type_counts = Counter(row.entity_type for row in rows)
        entity_type = sorted(type_counts, key=lambda value: (-type_counts[value], TYPE_LABELS.index(value)))[0]
        typed = [row for row in rows if row.entity_type == entity_type]
        surface_counts = Counter(row.surface for row in typed)
        surface = sorted(surface_counts, key=lambda value: (-surface_counts[value], value.casefold(), value))[0]
        occurrences = surface_matches(text, surface)
        if not occurrences:
            continue
        token_ids = leading_token_ids(tokenizer, surface)
        catalog[norm] = {
            "surface": surface,
            "normalized": norm,
            "entity_type": entity_type,
            "source": sorted({row.source for row in typed}),
            "context_occurrences": len(occurrences),
            "token_ids": token_ids,
            "token_length": len(token_ids),
            "prompt_distance_tokens": prompt_distance(prompt, surface, offsets),
            "prompt_tokens": prompt_tokens,
        }
    return catalog


_WORKER_TOKENIZER: Any | None = None
_WORKER_EXTRACTOR: FrozenEntityExtractor | None = None


def init_entity_worker(snapshot: str, resource_dir: str) -> None:
    global _WORKER_TOKENIZER, _WORKER_EXTRACTOR
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(
        Path(snapshot), local_files_only=True, use_fast=True
    )
    _WORKER_EXTRACTOR = FrozenEntityExtractor(Path(resource_dir))


def entity_catalog_worker(task: tuple[str, str, str]) -> tuple[str, dict[str, dict[str, Any]]]:
    if _WORKER_TOKENIZER is None or _WORKER_EXTRACTOR is None:
        raise RuntimeError("Entity worker was not initialized")
    qid, context, prompt = task
    return qid, entity_catalog(context, prompt, _WORKER_TOKENIZER, _WORKER_EXTRACTOR)


def target_type(catalog: dict[str, dict[str, Any]], canonical: str) -> str:
    norm = normalize_surface(canonical)
    if norm in catalog:
        return str(catalog[norm]["entity_type"])
    if DATE_RE.fullmatch(norm):
        return "DATE"
    if NUMBER_RE.fullmatch(norm):
        return "NUMBER"
    return "OTHER"


def make_candidate_pool(
    *, tokenizer: Any, catalog: dict[str, dict[str, Any]], context: str, prompt: str,
    canonical: str, variants: list[str], entity_type: str, min_size: int, max_size: int,
    seed: int, qid: str, target_key: str,
) -> tuple[list[dict[str, Any]], bool]:
    offsets, prompt_tokens = prompt_offsets(tokenizer, prompt)
    gold_ids = leading_token_ids(tokenizer, canonical)
    gold = {
        "surface": canonical,
        "normalized": normalize_surface(canonical),
        "entity_type": entity_type,
        "source": ["musique_ground_truth"],
        "context_occurrences": len(surface_matches(context, canonical)),
        "token_ids": gold_ids,
        "token_length": len(gold_ids),
        "prompt_distance_tokens": prompt_distance(prompt, canonical, offsets),
        "prompt_tokens": prompt_tokens,
        "is_gold": True,
    }
    excluded = set(variants) | {gold["normalized"]}
    possible: list[dict[str, Any]] = []
    for norm, row in catalog.items():
        if norm in excluded or row["entity_type"] != entity_type:
            continue
        candidate = {**row, "is_gold": False}
        ranking = (
            abs(int(candidate["token_length"]) - len(gold_ids)),
            abs(int(candidate["context_occurrences"]) - int(gold["context_occurrences"])),
            abs(int(candidate["prompt_distance_tokens"]) - int(gold["prompt_distance_tokens"])),
            stable_hash("candidate", seed, qid, target_key, norm),
        )
        possible.append({**candidate, "_ranking": ranking})
    possible.sort(key=lambda row: row["_ranking"])
    selected = [gold]
    for candidate in possible[: max(max_size - 1, 0)]:
        candidate = dict(candidate)
        candidate.pop("_ranking")
        selected.append(candidate)
    eligible = len(selected) >= min_size and all(int(row["token_length"]) == 1 for row in selected)
    return selected, eligible


def load_answerable_rows(paths: dict[str, Path], required_qids: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    seen_twins: Counter[str] = Counter()
    for split, key in (("train", "musique_train"), ("dev", "musique_dev")):
        with paths[key].open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                qid = str(row["id"])
                if qid not in required_qids:
                    continue
                seen_twins[qid] += 1
                if not bool(row.get("answerable", False)):
                    continue
                if qid in result:
                    raise ValueError(f"Multiple answerable MuSiQue rows for qid={qid}")
                result[qid] = {**row, "_split": split}
    missing = required_qids.difference(result)
    if missing:
        raise ValueError(f"Missing answerable=true rows for {len(missing)} qids")
    if any(seen_twins[qid] < 1 for qid in required_qids):
        raise AssertionError("Every qid must be seen in the source snapshot")
    return result


def baseline_index(rows: list[dict[str, Any]], expected_qids: int) -> dict[str, dict[str, dict[str, Any]]]:
    by_qid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row.get("intervention") != "baseline" or float(row.get("signed_alpha", 1.0)) != 0.0:
            raise PermissionError("Stage 0 received a treatment row")
        if row.get("direction_sha256") is not None:
            raise PermissionError("Stage 0 received a direction-bearing baseline row")
        qid, domain = str(row["qid"]), str(row["domain"])
        if domain in by_qid[qid]:
            raise ValueError(f"Duplicate baseline qid/domain {qid}/{domain}")
        by_qid[qid][domain] = row
    required = {"a_clean", "a_hard", "u_official"}
    if len(by_qid) != expected_qids or any(set(value) != required for value in by_qid.values()):
        raise ValueError("Baseline cohort is not exactly 200 matched three-condition qids")
    return dict(by_qid)


def support_title(row: dict[str, Any], support_idx: Any) -> str | None:
    if support_idx is None:
        return None
    for paragraph in row["paragraphs"]:
        if int(paragraph["idx"]) == int(support_idx):
            return str(paragraph.get("title", ""))
    raise ValueError(f"Unknown support paragraph idx={support_idx} for {row['id']}")


def target_specs(row: dict[str, Any]) -> list[dict[str, Any]]:
    decomposition = list(row.get("question_decomposition") or [])
    if len(decomposition) < 2:
        raise ValueError(f"qid={row['id']} lacks a multi-hop decomposition")
    final_answer = str(row["answer"])
    if normalize_surface(str(decomposition[-1]["answer"])) != normalize_surface(final_answer):
        raise ValueError(f"qid={row['id']} final decomposition answer differs from dataset answer")
    specs: list[dict[str, Any]] = []
    for index, hop in enumerate(decomposition):
        family = "final" if index == len(decomposition) - 1 else "bridge"
        variants = [str(hop["answer"])]
        if family == "final":
            variants.extend(str(value) for value in row.get("answer_aliases") or [])
        specs.append({
            "family": family,
            "hop_index": index + 1,
            "answer": str(hop["answer"]),
            "variants": variants,
            "support_title": support_title(row, hop.get("paragraph_support_idx")),
            "decomposition_question": str(hop["question"]),
        })
    return specs


def question_entities(question: str, extractor: FrozenEntityExtractor) -> set[str]:
    return {
        normalize_surface(entity.surface)
        for entity in extractor.entities(question)
        if entity.entity_type != "OTHER" and len(normalize_surface(entity.surface)) >= 3
    }


def create_mismatches(
    qid_rows: dict[str, dict[str, Any]], raw_rows: dict[str, dict[str, Any]],
    target_norms: dict[str, set[str]], tokenizer: Any, extractor: FrozenEntityExtractor,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    null_cfg = config["question_null"]
    count = int(null_cfg["mismatches_per_qid_condition"])
    seed = int(null_cfg["mapping_seed"])
    metadata: dict[str, dict[str, Any]] = {}
    for qid, domains in qid_rows.items():
        question = str(domains["a_hard"]["question"])
        metadata[qid] = {
            "question": question,
            "question_tokens": len(tokenizer.encode(question, add_special_tokens=False)),
            "hop": int(domains["a_hard"]["hop"]),
            "entities": question_entities(question, extractor),
            "context_norm": normalize_surface(str(domains["a_hard"]["context"])),
            "target_norms": target_norms[qid],
        }
    mappings: list[dict[str, Any]] = []
    for qid in sorted(metadata):
        source = metadata[qid]
        candidates: list[tuple[int, str, str]] = []
        for other_qid, other in metadata.items():
            if other_qid == qid or int(other["hop"]) != int(source["hop"]):
                continue
            if source["target_norms"].intersection(other["target_norms"]):
                continue
            if any(entity in source["context_norm"] for entity in other["entities"]):
                continue
            distance = abs(int(source["question_tokens"]) - int(other["question_tokens"]))
            candidates.append((
                distance, stable_hash("question-null", seed, qid, other_qid), other_qid
            ))
        candidates.sort()
        if len(candidates) < count:
            raise ValueError(f"qid={qid} has only {len(candidates)} valid same-hop question mismatches; need {count}")
        for mismatch_index, (length_delta, _, other_qid) in enumerate(candidates[:count]):
            other = metadata[other_qid]
            mappings.append({
                "qid": qid,
                "mismatch_index": mismatch_index,
                "question_qid": other_qid,
                "question": other["question"],
                "hop": int(source["hop"]),
                "source_question_tokens": int(source["question_tokens"]),
                "mismatch_question_tokens": int(other["question_tokens"]),
                "question_token_length_delta": int(length_delta),
                "question_length_match": str(null_cfg["question_length_match"]),
                "mapping_hash": stable_hash("question-null", seed, qid, other_qid),
            })
    return mappings


def snippets(context: str, surfaces: Iterable[str], radius: int = 110) -> dict[str, str]:
    result: dict[str, str] = {}
    for surface in surfaces:
        matches = surface_matches(context, surface)
        if not matches:
            result[surface] = "<not found>"
            continue
        start, end, _ = matches[0]
        result[surface] = context[max(0, start - radius): min(len(context), end + radius)].replace("\n", " ")
    return result


def candidate_phase(config: dict[str, Any], config_path: Path, overwrite: bool) -> dict[str, Any]:
    assert_protocol(config)
    paths = source_paths(config)
    data_dir = Path(config["paths"]["data"])
    audits_dir = Path(config["paths"]["audits"])
    marker_path = data_dir / "candidate_freeze.json"
    coverage_path = data_dir / "coverage_freeze.json"
    if coverage_path.exists():
        raise PermissionError("Coverage already exists; candidate rules are immutable")
    if marker_path.exists() and not overwrite:
        raise FileExistsError("Candidate freeze already exists; use --overwrite-provisional before committing it")
    manifest = read_json(paths["baseline_qa_generation_manifest"])
    if manifest.get("status") != "COMPLETE" or int(manifest.get("completed_records", -1)) != int(config["cohort"]["expected_baseline_qa_rows"]):
        raise ValueError("Frozen Cycle 7 baseline QA manifest is incomplete")
    rows = read_jsonl(paths["baseline_qa_private"])
    if len(rows) != int(config["cohort"]["expected_baseline_qa_rows"]):
        raise ValueError("Frozen Cycle 7 baseline QA row count differs")
    by_qid = baseline_index(rows, int(config["cohort"]["expected_qids"]))
    raw_rows = load_answerable_rows(paths, set(by_qid))

    model_cfg = config["model"]
    snapshot = Path(model_cfg["snapshot_path"])
    assert_hash(snapshot / "config.json", str(model_cfg["config_sha256"]))
    assert_hash(snapshot / "tokenizer.json", str(model_cfg["tokenizer_sha256"]))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("Stage 0 requires the frozen fast tokenizer for offset binding")
    if importlib.metadata.version(str(config["ner"]["package"])) != str(config["ner"]["version"]):
        raise ValueError("NLTK package version differs from config")
    resource_dir = Path(config["ner"]["resource_dir"])
    for resource in config["ner"]["resources"].values():
        assert_hash(Path(resource["path"]), str(resource["sha256"]))
    extractor = FrozenEntityExtractor(resource_dir)

    candidate_cfg = config["candidates"]
    prompt_by_qid: dict[str, str] = {}
    for qid in sorted(by_qid):
        hard = by_qid[qid]["a_hard"]
        prompt_by_qid[qid] = build_prompt(
            tokenizer,
            CausalSpec(
                qid=qid, domain="a_hard", question=str(hard["question"]),
                context=str(hard["context"]), gold_answer=str(hard["gold_answer"]),
                gold_aliases=tuple(str(value) for value in hard.get("gold_aliases", [])),
                answerability=str(hard["answerability"]), hop=int(hard["hop"]),
                source_record_sha256=str(hard["source_record_sha256"]),
            ),
        )
    catalog_tasks = [
        (qid, str(by_qid[qid]["a_hard"]["context"]), prompt_by_qid[qid])
        for qid in sorted(by_qid)
    ]
    ner_workers = int(candidate_cfg["ner_workers"])
    if ner_workers < 1:
        raise ValueError("candidates.ner_workers must be positive")
    catalog_by_qid: dict[str, dict[str, dict[str, Any]]] = {}
    print(f"entity-catalog: qids={len(catalog_tasks)} workers={ner_workers}", flush=True)
    if ner_workers == 1:
        for index, (qid, context, prompt) in enumerate(catalog_tasks, 1):
            catalog_by_qid[qid] = entity_catalog(context, prompt, tokenizer, extractor)
            if index % 25 == 0 or index == len(catalog_tasks):
                print(f"entity-catalog: completed={index}/{len(catalog_tasks)}", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=ner_workers, initializer=init_entity_worker,
            initargs=(str(snapshot), str(resource_dir)),
        ) as executor:
            for index, (qid, catalog) in enumerate(
                executor.map(entity_catalog_worker, catalog_tasks), 1
            ):
                catalog_by_qid[qid] = catalog
                if index % 25 == 0 or index == len(catalog_tasks):
                    print(f"entity-catalog: completed={index}/{len(catalog_tasks)}", flush=True)
    if set(catalog_by_qid) != set(by_qid):
        raise RuntimeError("Entity catalog workers did not return the full cohort")

    target_rows: list[dict[str, Any]] = []
    target_norms: dict[str, set[str]] = defaultdict(set)
    qid_summaries: list[dict[str, Any]] = []
    family_qids: dict[str, set[str]] = defaultdict(set)
    family_eligible_qids: dict[str, set[str]] = defaultdict(set)
    for qid in sorted(by_qid):
        hard = by_qid[qid]["a_hard"]
        clean = by_qid[qid]["a_clean"]
        raw = raw_rows[qid]
        if not bool(raw.get("answerable", False)):
            raise AssertionError("MuSiQue join admitted answerable=false")
        prompt = prompt_by_qid[qid]
        catalog = catalog_by_qid[qid]
        qid_targets: list[dict[str, Any]] = []
        for spec in target_specs(raw):
            canonical, normalized_variants = canonical_surface(str(hard["context"]), spec["variants"])
            entity_type = target_type(catalog, canonical) if canonical is not None else "OTHER"
            target_key = f"{spec['family']}:{spec['hop_index']}"
            if canonical is None:
                pool: list[dict[str, Any]] = []
                eligible = False
            else:
                pool, eligible = make_candidate_pool(
                    tokenizer=tokenizer, catalog=catalog, context=str(hard["context"]), prompt=prompt,
                    canonical=canonical, variants=normalized_variants, entity_type=entity_type,
                    min_size=int(candidate_cfg["min_size"]), max_size=int(candidate_cfg["max_size"]),
                    seed=int(config["seed"]), qid=qid, target_key=target_key,
                )
            target_id = stable_hash("cycle10-target", qid, target_key, canonical or spec["answer"])[:24]
            row = {
                "schema_version": 1,
                "target_id": target_id,
                "qid": qid,
                "hop": int(hard["hop"]),
                "family": spec["family"],
                "hop_index": int(spec["hop_index"]),
                "decomposition_question": spec["decomposition_question"],
                "support_title": spec["support_title"],
                "gold_answer": spec["answer"],
                "gold_variants_normalized": normalized_variants,
                "canonical_gold_surface": canonical,
                "entity_type": entity_type,
                "candidate_pool": pool,
                "candidate_count": len(pool),
                "primary_eligible": bool(eligible),
                "ineligibility": None if eligible else (
                    "gold_not_in_a_hard_context" if canonical is None else
                    "candidate_count_below_min" if len(pool) < int(candidate_cfg["min_size"]) else
                    "non_single_token_candidate"
                ),
                "a_hard_context_sha256": sha256_bytes(str(hard["context"]).encode("utf-8")),
                "question_sha256": sha256_bytes(str(hard["question"]).encode("utf-8")),
                "answerable_true": True,
            }
            target_rows.append(row)
            qid_targets.append(row)
            family_qids[spec["family"]].add(qid)
            if eligible:
                family_eligible_qids[spec["family"]].add(qid)
            target_norms[qid].update(normalized_variants)
        qid_summaries.append({
            "qid": qid,
            "hop": int(hard["hop"]),
            "question": str(hard["question"]),
            "a_clean_record_id": str(clean["record_id"]),
            "a_hard_record_id": str(hard["record_id"]),
            "a_clean_context_sha256": sha256_bytes(str(clean["context"]).encode("utf-8")),
            "a_hard_context_sha256": sha256_bytes(str(hard["context"]).encode("utf-8")),
            "musique_split": str(raw["_split"]),
            "bridge_targets": sum(row["family"] == "bridge" for row in qid_targets),
            "eligible_bridge_targets": sum(row["family"] == "bridge" and row["primary_eligible"] for row in qid_targets),
            "eligible_final": any(row["family"] == "final" and row["primary_eligible"] for row in qid_targets),
        })

    mismatches = create_mismatches(by_qid, raw_rows, target_norms, tokenizer, extractor, config)
    target_path = data_dir / "candidate_targets.jsonl"
    qid_path = data_dir / "qid_manifest.jsonl"
    mismatch_path = data_dir / "question_mismatches.jsonl"
    write_jsonl_atomic(target_path, target_rows)
    write_jsonl_atomic(qid_path, qid_summaries)
    write_jsonl_atomic(mismatch_path, mismatches)

    audit_count = max(1, math.ceil(len(target_rows) * float(candidate_cfg["audit_fraction"])))
    audit_targets = sorted(
        target_rows, key=lambda row: stable_hash("candidate-audit", config["seed"], row["target_id"])
    )[:audit_count]
    hard_context_by_qid = {qid: str(domains["a_hard"]["context"]) for qid, domains in by_qid.items()}
    audit_rows: list[dict[str, Any]] = []
    for row in audit_targets:
        surfaces = [str(candidate["surface"]) for candidate in row["candidate_pool"]]
        audit_rows.append({
            "schema_version": 1,
            "audit_id": stable_hash("blind-audit", row["target_id"])[:20],
            "target_id_hash": sha256_bytes(str(row["target_id"]).encode("utf-8")),
            "family": row["family"],
            "hop_index": row["hop_index"],
            "decomposition_question": row["decomposition_question"],
            "support_title": row["support_title"],
            "gold_answer": row["gold_answer"],
            "canonical_gold_surface": row["canonical_gold_surface"],
            "entity_type": row["entity_type"],
            "candidate_pool": row["candidate_pool"],
            "context_snippets": snippets(hard_context_by_qid[str(row["qid"])], surfaces),
            "cell_identity_hidden": True,
            "qid_hidden": True,
        })
    audit_path = audits_dir / "candidate_audit_blind.jsonl"
    write_jsonl_atomic(audit_path, audit_rows)

    source_bindings = {
        name: {"path": str(path), "sha256": sha256_file(path), "parsed_in_candidate_phase": name in {"baseline_qa_private", "baseline_qa_generation_manifest", "musique_train", "musique_dev"}}
        for name, path in paths.items()
    }
    report_path = data_dir / "candidate_construction.json"
    report = {
        "schema_version": 1,
        "status": "CANDIDATES_FROZEN",
        "expected_qids": int(config["cohort"]["expected_qids"]),
        "observed_qids": len(by_qid),
        "answerable_true_qids": len(raw_rows),
        "target_rows": len(target_rows),
        "target_rows_by_family": dict(Counter(row["family"] for row in target_rows)),
        "eligible_target_rows_by_family": dict(Counter(row["family"] for row in target_rows if row["primary_eligible"])),
        "qid_coverage_by_family": {family: len(family_qids[family]) for family in TARGET_FAMILIES},
        "eligible_qid_coverage_by_family": {family: len(family_eligible_qids[family]) for family in TARGET_FAMILIES},
        "ineligibility": dict(Counter(row["ineligibility"] for row in target_rows if not row["primary_eligible"])),
        "question_mappings": len(mismatches),
        "mismatches_per_qid": int(config["question_null"]["mismatches_per_qid_condition"]),
        "question_length_match": str(config["question_null"]["question_length_match"]),
        "audit_rows": len(audit_rows),
        "audit_fraction_realized": len(audit_rows) / len(target_rows),
        "cell_labels_parsed": False,
        "repair_payload_parsed": False,
        "source_bindings": source_bindings,
        "tokenizer": {
            "model_id": model_cfg["model_id"], "revision": model_cfg["revision"],
            "snapshot_path": str(snapshot), "tokenizer_sha256": sha256_file(snapshot / "tokenizer.json"),
        },
        "ner": {
            "implementation": config["ner"]["implementation"],
            "version": importlib.metadata.version(str(config["ner"]["package"])),
            "rule_version": config["ner"]["rule_version"],
            "workers": ner_workers,
            "resource_hashes": {name: sha256_file(Path(spec["path"])) for name, spec in config["ner"]["resources"].items()},
        },
    }
    write_json_atomic(report_path, report)
    marker = {
        **report,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "builder": str(Path(__file__)),
        "builder_sha256": sha256_file(Path(__file__)),
        "candidate_targets": str(target_path),
        "candidate_targets_sha256": sha256_file(target_path),
        "qid_manifest": str(qid_path),
        "qid_manifest_sha256": sha256_file(qid_path),
        "question_mismatches": str(mismatch_path),
        "question_mismatches_sha256": sha256_file(mismatch_path),
        "audit": str(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
    }
    write_json_atomic(marker_path, marker)
    return marker


def committed_sha256(path: Path) -> str:
    root = Path.cwd().resolve()
    relative = path.resolve().relative_to(root).as_posix()
    blob = subprocess.run(["git", "show", f"HEAD:{relative}"], check=True, capture_output=True).stdout
    return sha256_bytes(blob)


def require_committed(marker: dict[str, Any], config_path: Path) -> None:
    paths = [
        config_path, Path(marker["builder"]), Path(marker["candidate_targets"]),
        Path(marker["qid_manifest"]), Path(marker["question_mismatches"]),
        Path(marker["audit"]), Path(marker["report"]),
    ]
    for path in paths:
        if committed_sha256(path) != sha256_file(path):
            raise PermissionError(f"Candidate-freeze input is not committed and clean: {path}")


def coverage_phase(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    assert_protocol(config)
    paths = source_paths(config)
    data_dir = Path(config["paths"]["data"])
    audits_dir = Path(config["paths"]["audits"])
    marker_path = data_dir / "candidate_freeze.json"
    marker = read_json(marker_path)
    if marker.get("status") != "CANDIDATES_FROZEN" or marker.get("cell_labels_parsed") is not False:
        raise PermissionError("A cell-blind candidate freeze is required")
    if marker.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Candidate marker/config hash mismatch")
    for key in ("candidate_targets", "qid_manifest", "question_mismatches", "audit", "report"):
        if sha256_file(Path(marker[key])) != marker[f"{key}_sha256"]:
            raise ValueError(f"Candidate marker no longer authenticates {key}")
    require_committed(marker, config_path)
    audit_review_path = audits_dir / "candidate_audit_review.json"
    review = read_json(audit_review_path)
    if review.get("status") != "AUDIT_PASS" or review.get("audit_sha256") != marker["audit_sha256"]:
        raise PermissionError("A committed passing manual candidate audit is required")
    if float(review["error_rate"]) > float(config["candidates"]["audit_error_stop"]):
        raise PermissionError("Candidate audit exceeds the preregistered error stop")
    if committed_sha256(audit_review_path) != sha256_file(audit_review_path):
        raise PermissionError("Candidate audit review is not committed and clean")

    labels = read_jsonl(paths["r0_labels"])
    if len(labels) != int(config["cohort"]["expected_qids"]):
        raise ValueError("R0 label count differs from the frozen cohort")
    label_by_qid = {str(row["qid"]): row for row in labels}
    if len(label_by_qid) != len(labels) or set(label_by_qid) != set(str(row["qid"]) for row in read_jsonl(Path(marker["qid_manifest"]))):
        raise ValueError("R0 labels and candidate qids differ")
    if any(str(row["cell"]) not in CELL_NAMES for row in labels):
        raise ValueError("Unexpected R0 cell")
    targets = read_jsonl(Path(marker["candidate_targets"]))
    eligible_by_family_qid: dict[str, dict[str, list[dict[str, Any]]]] = {family: defaultdict(list) for family in TARGET_FAMILIES}
    for row in targets:
        if bool(row["primary_eligible"]):
            eligible_by_family_qid[str(row["family"])][str(row["qid"])].append(row)
    family_reports: dict[str, Any] = {}
    eligible_families: list[str] = []
    for family in TARGET_FAMILIES:
        qids = set(eligible_by_family_qid[family])
        by_cell = Counter(str(label_by_qid[qid]["cell"]) for qid in qids)
        by_hop = Counter(int(label_by_qid[qid]["hop"]) for qid in qids)
        incorrect = by_cell["RUF"] + by_cell["POF"]
        passes = (
            incorrect >= int(config["candidates"]["pooled_incorrect_min"])
            and by_cell["RUF"] >= int(config["candidates"]["ruf_min"])
            and by_cell["POF"] >= int(config["candidates"]["pof_min"])
        )
        if passes:
            eligible_families.append(family)
        family_reports[family] = {
            "eligible_qids": len(qids),
            "eligible_targets": sum(len(value) for value in eligible_by_family_qid[family].values()),
            "by_cell": {cell: by_cell[cell] for cell in CELL_NAMES},
            "by_hop": {str(hop): by_hop[hop] for hop in sorted(by_hop)},
            "pooled_a_hard_incorrect_qids": incorrect,
            "coverage_prerequisite_pass": passes,
        }
    status = "COVERAGE_GO" if eligible_families else "H14_NOT_EVALUATED_INSUFFICIENT_SINGLE_TOKEN_COVERAGE"

    multi_by_cell: dict[str, list[str]] = defaultdict(list)
    target_by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in targets:
        target_by_qid[str(row["qid"])].append(row)
    for qid, qid_targets in target_by_qid.items():
        cell = str(label_by_qid[qid]["cell"])
        if cell not in {"RUF", "POF"}:
            continue
        if any(row["canonical_gold_surface"] is not None and any(int(c["token_length"]) > 1 for c in row["candidate_pool"]) for row in qid_targets):
            multi_by_cell[cell].append(qid)
    sample: list[dict[str, Any]] = []
    for cell, required in (("RUF", int(config["patchscope"]["ruf_qids"])), ("POF", int(config["patchscope"]["pof_qids"]))):
        ordered = sorted(multi_by_cell[cell], key=lambda qid: stable_hash("patchscope-sample", config["seed"], cell, qid))
        for qid in ordered[:required]:
            sample.append({"qid": qid, "cell": cell, "selection_hash": stable_hash("patchscope-sample", config["seed"], cell, qid)})
    sample_path = data_dir / "patchscope_sample.jsonl"
    write_jsonl_atomic(sample_path, sample)
    report_path = Path(config["paths"]["analyses"]) / "stage0_coverage.json"
    report = {
        "schema_version": 1,
        "status": status,
        "primary_decision": status,
        "eligible_target_families": eligible_families,
        "families": family_reports,
        "cell_counts_full_cohort": {cell: sum(str(row["cell"]) == cell for row in labels) for cell in CELL_NAMES},
        "patchscope_sample_rows": len(sample),
        "patchscope_sample_by_cell": dict(Counter(row["cell"] for row in sample)),
        "candidate_freeze_commit": subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip(),
        "candidate_freeze_sha256": sha256_file(marker_path),
        "audit_review_sha256": sha256_file(audit_review_path),
        "r0_labels_sha256": sha256_file(paths["r0_labels"]),
        "repair_payload_parsed": False,
        "hidden_scores_computed": False,
    }
    write_json_atomic(report_path, report)
    coverage_marker = {
        **report,
        "config": str(config_path), "config_sha256": sha256_file(config_path),
        "builder": str(Path(__file__)), "builder_sha256": sha256_file(Path(__file__)),
        "report": str(report_path), "report_sha256": sha256_file(report_path),
        "patchscope_sample": str(sample_path), "patchscope_sample_sha256": sha256_file(sample_path),
    }
    write_json_atomic(data_dir / "coverage_freeze.json", coverage_marker)
    return coverage_marker


def contract_test() -> None:
    assert normalize_surface("  Seattle. ") == "seattle"
    assert DATE_RE.fullmatch("1990")
    assert NUMBER_RE.fullmatch("37.49")
    assert canonical_surface("Pearl Jam formed in Seattle.", ["Seattle"])[0] == "Seattle"
    assert surface_matches("A York and Yorkshire", "York") == [(2, 6, "York")]
    print("contract-tests=5 pass")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle10_h14.yaml"))
    parser.add_argument("--phase", choices=("candidates", "coverage"))
    parser.add_argument("--overwrite-provisional", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        return 0
    if args.phase is None:
        parser.error("--phase is required outside --contract-test")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = candidate_phase(config, args.config, args.overwrite_provisional) if args.phase == "candidates" else coverage_phase(config, args.config)
    if args.print_primary:
        print(canonical_json({key: result.get(key) for key in ("status", "primary_decision", "observed_qids", "target_rows", "eligible_target_families")}))
    else:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
