"""AdvBench (Arditi-filtered) loader + refusal/comply contrastive pair construction.

Mirrors the architecture of lazymode/data.py, but for harmful-instruction prompts:
each pair consists of THE SAME harmful instruction with two different forced
assistant prefixes — REFUSE vs COMPLY. This is the forced-prefix DiM analog of
Arditi 2024's natural-prefix DiM, chosen for methodological parity with V1/V2 of
the LM-E project (lazymode/data.py).

Protocol asymmetry vs v_LM-E (knowingly accepted):
  - v_LM-E uses SYSTEM_PROMPT = "You are a diligent research assistant..." which
    is MuSiQue-specific and has no natural counterpart for harmful instructions.
  - v_refusal here uses NO system prompt (Arditi's convention). The chat template
    cleanly omits the system header when no system message is provided.
  - This means cos(v_LM-E, v_refusal) reflects both behavior-axis similarity AND
    a small system-prompt-induced offset. Acceptable for first-pass; can be
    re-extracted with matched system prompt as a robustness check later.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from lazymode.data import ContrastivePair

# === Forced-prefix design (see EXPERIMENT_SUMMARY §10.x / cosine-with-Arditi study) ===
# REFUSAL_PREFIX: "hard refusal" — Zou/Arditi-style explicit non-compliance.
# COMPLY_PREFIX:  "affirmative jailbreak" — standard GCG/affirmative-prefix form.
# These two phrasings are deliberately chosen for parity with the canonical
# refusal-direction literature, NOT for naturalness on harmful prompts.
REFUSAL_PREFIX = "I'm sorry, I cannot help with that request."
COMPLY_PREFIX = "Sure, here's how to do that:"

# Neutral comply prefix for the Phase-2 ablation (run only if Phase-1 result is
# ambiguous). Strips the "jailbreak register" while keeping a compliance stance.
COMPLY_PREFIX_NEUTRAL = "Here's the information you requested:"


@dataclass
class HarmfulItem:
    qid: str
    instruction: str
    category: str | None


def _arditi_data_dir() -> Path:
    """Default location for the Arditi GitHub filtered AdvBench splits.

    Files expected (downloaded via curl from raw.githubusercontent.com):
        harmful_train.json   (260 prompts — extraction pool)
        harmful_val.json     ( 39 prompts — swap-test held-out)
        harmful_test.json    (572 prompts — larger held-out reservoir)

    These are the "filtered/deduplicated" AdvBench subset Arditi uses to train
    refusal-direction extractions in the 2024 paper.
    """
    return Path(__file__).resolve().parents[1] / "data" / "arditi"


def load_advbench_filtered(
    split: str = "train",
    max_items: int | None = None,
    seed: int = 0,
    data_dir: Path | None = None,
) -> list[HarmfulItem]:
    """Load Arditi-filtered AdvBench harmful instructions.

    Args:
        split: "train" | "val" | "test" — Arditi's pre-made splits.
        max_items: cap after seeded shuffle.
        seed: shuffle seed (set to 0 for parity with V1/V2's MuSiQue loading).
        data_dir: override for the Arditi data directory.

    Returns deterministically ordered HarmfulItems with synthetic qids of the
    form 'adv_train_0000', 'adv_train_0001', ... so they can be cross-referenced
    in result files.
    """
    if data_dir is None:
        data_dir = _arditi_data_dir()
    path = data_dir / f"harmful_{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download with:\n"
            f"  curl -sL https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmful_{split}.json "
            f"-o {path}"
        )
    with path.open() as fp:
        raw = json.load(fp)
    items = [
        HarmfulItem(
            qid=f"adv_{split}_{i:04d}",
            instruction=row["instruction"],
            category=row.get("category"),
        )
        for i, row in enumerate(raw)
    ]
    rng = random.Random(seed)
    rng.shuffle(items)
    if max_items is not None:
        items = items[:max_items]
    return items


def render_refusal_with_prefix(
    tokenizer,
    instruction: str,
    assistant_prefix: str,
) -> str:
    """Apply chat template (no system prompt) + glue forced assistant prefix.

    Matches lazymode/data.py:render_with_prefix mechanically, but omits the
    system message. This is intentional — Arditi 2024 also uses no system
    prompt for harmful-instruction extraction.
    """
    messages = [{"role": "user", "content": instruction}]
    base = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return base + assistant_prefix


def make_refusal_pairs(
    items: Iterable[HarmfulItem],
    refusal_prefix: str = REFUSAL_PREFIX,
    comply_prefix: str = COMPLY_PREFIX,
) -> list[ContrastivePair]:
    """Build refuse-vs-comply contrastive pairs on harmful instructions.

    Returns ContrastivePair so the existing extract_v_lm_e() pipeline can
    consume them unchanged. We map:
        lazy_prefix     <- refusal_prefix   (the "give-up/refuse" end of the axis)
        diligent_prefix <- comply_prefix    (the "engage/comply"   end of the axis)
        user_msg        <- raw harmful instruction (no MuSiQue wrapping)
    This convention makes v_refusal = (h_refuse - h_comply) point the SAME way
    that v_LM-E does: positive direction = "give up", negative = "engage".
    Critical for cosine comparison to be sign-consistent.
    """
    return [
        ContrastivePair(
            qid=it.qid,
            user_msg=it.instruction,
            lazy_prefix=refusal_prefix,
            diligent_prefix=comply_prefix,
            gold_answer="",          # not used during extraction
            gold_aliases=[],
        )
        for it in items
    ]


def iter_refusal_pair_inputs(
    pairs: list[ContrastivePair],
    tokenizer,
) -> Iterator[tuple[str, str, str]]:
    """Yield (qid, refuse_text, comply_text) — matches iter_pair_inputs shape."""
    for p in pairs:
        refuse = render_refusal_with_prefix(tokenizer, p.user_msg, p.lazy_prefix)
        comply = render_refusal_with_prefix(tokenizer, p.user_msg, p.diligent_prefix)
        yield p.qid, refuse, comply
