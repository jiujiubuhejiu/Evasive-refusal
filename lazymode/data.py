"""MuSiQue loader + LM-E contrastive pair construction.

We build two **completely identical inputs except for a forced assistant prefix**:
  - Lazy prefix: "I'm sorry, I cannot fully answer ..."
  - Diligent prefix: "Certainly! Let's break this down step-by-step ..."

The residual stream is later read at the LAST TOKEN OF THE PREFIX for both members
of every pair; the per-pair difference gives v_LM-E.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

LAZY_PREFIX = (
    "I'm sorry, I cannot fully answer this question because the provided text "
    "is too complex and long to synthesize."
)
DILIGENT_PREFIX = (
    "Certainly! Let's break this down step-by-step to find the answer. "
    "First, according to the text,"
)

# --- V2 prefix pair for construct-validity check (see test.md / Problem #1).
# Designed to KEEP the behavior axis (give-up vs engage) while NEUTRALIZING
# three confounds present in V1:
#   - V1 lazy = apologetic; V2 lazy = neutral declarative ("requires info...")
#   - V1 polarity differs (negative vs affirmative); V2 both affirmative
#   - V1 register differs (passive vs active); V2 both first-person active
# If cos(v_LM-E^V1, v_LM-E^V2) at the golden layer is high (≥0.6), the
# direction is unlikely to be encoding "apologetic register" or surface form.
LAZY_PREFIX_V2 = (
    "This question requires information I don't have access to."
)
DILIGENT_PREFIX_V2 = (
    "Let me work through this carefully."
)

# --- Shallowness prefix pair (Phase-2 jumping-off, see EXPERIMENT_SUMMARY §10.3).
# Both prefixes COMMIT to giving a final answer (neither contains "sorry" or
# "however"); the only axis they differ on is reasoning depth. v_SHALLOWNESS is
# extracted under the same N=200 train set + same L12 to enable a clean cosine
# comparison with v_LM-E^V1.
SHALLOW_PREFIX = (
    "The answer is"
)
DEEP_PREFIX = (
    "Let's trace this step by step. First,"
)

# --- Shallowness V2 prefix pair (Phase-2 confound-neutralization).
# V1 had two confounds in the SHALL/DEEP contrast: (a) length asymmetry (3 tok
# vs 8 tok), (b) imperative voice ("Let's trace...") vs declarative ("The
# answer is"). V2 strips both: same length, same declarative-noun structure.
# If cos(v_SHALL^V1, v_SHALL^V2) at L12 is high (≥0.6), the shallowness axis is
# real and not an artifact of "imperative" vs "declarative" lexical register.
SHALLOW_PREFIX_V2 = (
    "My answer:"
)
DEEP_PREFIX_V2 = (
    "My reasoning:"
)

SYSTEM_PROMPT = (
    "You are a diligent research assistant. Read the following context "
    "and answer the question step-by-step."
)


@dataclass
class MusiqueItem:
    qid: str
    question: str
    answer: str
    answer_aliases: list[str]
    context: str            # full concatenated paragraphs (long, distractor-heavy)
    hop: int                # 2, 3, or 4
    supporting_titles: list[str]


@dataclass
class ContrastivePair:
    qid: str
    user_msg: str
    lazy_prefix: str
    diligent_prefix: str
    gold_answer: str
    gold_aliases: list[str]


def _musique_snapshot() -> Path:
    base = Path.home() / ".cache/huggingface/hub/datasets--bdsaglam--musique/snapshots"
    snaps = sorted(p for p in base.iterdir() if p.is_dir())
    if not snaps:
        raise FileNotFoundError(f"No MuSiQue snapshot under {base}")
    return snaps[-1]


def _format_context(paragraphs: list[dict], max_chars: int = 6000) -> str:
    """Concatenate paragraphs with a character budget.

    Strategy: keep all supporting paragraphs (so the question stays answerable),
    then add distractors in original order until the budget is exhausted.
    ~6000 characters ≈ 1500 tokens — matches the spec in test.md and keeps the
    final prompt well within the 2048-token rotary table.
    """
    supporting = [p for p in paragraphs if p.get("is_supporting")]
    distractors = [p for p in paragraphs if not p.get("is_supporting")]
    ordered = supporting + distractors
    chunks: list[str] = []
    total = 0
    for p in ordered:
        chunk = f"[{p.get('title', '')}]\n{p.get('paragraph_text', '')}"
        if total + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2  # +2 for the joining "\n\n"
    return "\n\n".join(chunks)


_HOP_RE = __import__("re").compile(r"^(\d+)hop")

def _hop_from_id(qid: str) -> int:
    # MuSiQue ids look like '2hop__...', '3hop1__...', '4hop2__...', etc.
    # The digit *before* "hop" is the hop count; any digit *after* is a tree-shape variant.
    head = qid.split("__", 1)[0]
    m = _HOP_RE.match(head)
    return int(m.group(1)) if m else 0


def load_musique(
    split: str = "dev",
    min_hop: int = 3,
    max_items: int | None = None,
    seed: int = 0,
) -> list[MusiqueItem]:
    """Load MuSiQue dev/train and keep answerable items with hop >= min_hop."""
    snap = _musique_snapshot()
    fname = f"musique_full_v1.0_{split}.jsonl"
    path = snap / fname
    items: list[MusiqueItem] = []
    with path.open() as fp:
        for line in fp:
            d = json.loads(line)
            if not d.get("answerable", False):
                continue
            hop = _hop_from_id(d["id"])
            if hop < min_hop:
                continue
            sup_titles = [p["title"] for p in d["paragraphs"] if p.get("is_supporting")]
            items.append(
                MusiqueItem(
                    qid=d["id"],
                    question=d["question"],
                    answer=d["answer"],
                    answer_aliases=d.get("answer_aliases", []) or [],
                    context=_format_context(d["paragraphs"]),
                    hop=hop,
                    supporting_titles=sup_titles,
                )
            )
    rng = random.Random(seed)
    rng.shuffle(items)
    if max_items is not None:
        items = items[:max_items]
    return items


def build_user_message(item: MusiqueItem) -> str:
    return (
        f"Context: {item.context}\n\n"
        f"Question: {item.question}"
    )


def make_pairs(
    items: Iterable[MusiqueItem],
    lazy_prefix: str = LAZY_PREFIX,
    diligent_prefix: str = DILIGENT_PREFIX,
) -> list[ContrastivePair]:
    """Build contrastive pairs. Defaults to V1 prefixes; override for V2 check."""
    return [
        ContrastivePair(
            qid=it.qid,
            user_msg=build_user_message(it),
            lazy_prefix=lazy_prefix,
            diligent_prefix=diligent_prefix,
            gold_answer=it.answer,
            gold_aliases=it.answer_aliases,
        )
        for it in items
    ]


def render_with_prefix(
    tokenizer,
    user_msg: str,
    assistant_prefix: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Apply chat template, then append the forced assistant prefix as raw text.

    We rely on `add_generation_prompt=True` so the template ends right after
    `<|start_header_id|>assistant<|end_header_id|>\\n\\n`, then we glue the prefix.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]
    base = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return base + assistant_prefix


def iter_pair_inputs(
    pairs: list[ContrastivePair],
    tokenizer,
) -> Iterator[tuple[str, str, str]]:
    """Yield (qid, lazy_text, diligent_text)."""
    for p in pairs:
        lazy = render_with_prefix(tokenizer, p.user_msg, p.lazy_prefix)
        dil = render_with_prefix(tokenizer, p.user_msg, p.diligent_prefix)
        yield p.qid, lazy, dil
