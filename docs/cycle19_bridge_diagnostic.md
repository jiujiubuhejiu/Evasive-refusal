# Cycle 19: component diagnosis and bridge-cue repair

This is an implementation guide. Research hypotheses, predictions, permissions
and interpretations are recorded in `RSD.md`, Cycle 19.

## What runs

1. Prepare a deterministic, historically excluded MuSiQue 3/4-hop candidate
   cohort and audit all subject prompt lengths with the actual tokenizer.
2. Audit the evidence chain and helper for every candidate before any subject
   generation. Retain the passing items without replacing failed candidates.
3. Generate unassisted full-question k0 and k4 baselines; judge and freeze all
   four behavioral strata, including RUF (`success(k0) && !success(k4)`).
4. Query **every** official component separately at k0 and k4. Substitute
   upstream *gold* answers only at dependency references. Freeze these results.
5. Answer the original k4 full question with a true bridge helper and with an
   answer-withheld helper. Both contain the same component question.
6. Report paired true-minus-sham supported recovery over the **entire** RUF
   group, plus baseline recovery, component diagnostics and other strata.

All high-load arms contain exactly the same documents in the same order.
The default bridge is the earliest root ancestor of the final node, chosen
before outcomes. This rule supports branching DAGs and provides one bridge
binding without exposing upstream gold answers in the helper.

The sham uses `[not supplied]` and at most 64 punctuation-padding repetitions,
selected solely to minimize the difference in full-prompt token length. The
exact mismatch is saved in `items.jsonl`; equality is not assumed.

The endpoint requires a correct final answer **and supported reasoning**.
Full-question judgments use the same reference chain and rubric across arms,
and exclude the helper, qid, cell and load tags. The response and document
content can still indirectly reveal treatment or load.

## Environment

Use the existing repository environment:

```bash
.venv/bin/python -m pytest -q tests/test_cycle19_bridge_diagnostic.py
.venv/bin/python scripts/cycle19_bridge_diagnostic.py --help
```

No new Python dependency is required; history inventory also uses `rg`.
The default config pins the existing local MuSiQue **dev** split,
Llama-3.1-8B-Instruct and Qwen2.5-14B-Instruct snapshots. On another machine,
edit the paths in a new config **before** preparing its output directory.
Weights are loaded only by `generate` and `judge`, using local files only.

The subject runs through Hugging Face Transformers with greedy decoding,
eager attention and a fresh conversation for each request. This is a new
runtime/prompt protocol, so old Cycle 9/16/17 labels are not reused.
The 8192-token subject window includes the 256-token completion budget.
No truncation, quantization, automatic model replacement or prompt search occurs.

## CPU-only preparation

These commands prepare data and tokenization; they do not run a model:

```bash
.venv/bin/python scripts/cycle19_bridge_diagnostic.py prepare
.venv/bin/python scripts/cycle19_bridge_diagnostic.py guard
```

The default output is `outputs/cycle19_bridge_diagnostic/`. `prepare` refuses
an existing output directory. Use `--output /path/to/new/run` consistently on
every command for an independent run. Source/config/code hashes, local snapshot
file identities, exclusions, construction attrition and prompt hashes are saved.
Preparation does not certify semantic answerability.

Historical exclusions combine the declared reservation/deny files and an
index of actual output-bearing JSON/JSONL records in `data.history_root`.
The current output directory is excluded from that inventory. Pure candidate
metadata does not establish model-outcome exposure; the resulting cohort is
described as **outcome-unseen in the indexed history**, not annotation-unseen.
The separate Cycle 10L candidate cohort remains reserved. `config.json` and
`history_exclusions.json` preserve the preparation inputs and history snapshot.

## Ordered inference commands

Execute within the approved Cycle 19 research plan. The shipped config has
four deterministic shards. For **each** generation/judging stage, run shards
`0`, `1`, `2`, `3`; a command without `--shard` runs only shard `0`.
Each process uses its visible GPUs with Transformers `device_map="auto"`.
Allocate enough visible memory for the BF16 subject/judge and its KV cache.
GPU geometry and resolved model placement must remain identical across shards
and phases for each role; CPU/disk offload is rejected. Physical GPU IDs may
differ while their local geometry and placement agree.

For example, run one shard as follows; repeat for all four shard IDs:

```bash
CUDA_VISIBLE_DEVICES=1,2 .venv/bin/python scripts/cycle19_bridge_diagnostic.py judge --stage audit --shard 0
```

After **all four** audit shards complete:

```bash
.venv/bin/python scripts/cycle19_bridge_diagnostic.py prepare-baseline
```

Then run these stages in order. Lines containing `--shard 0` must each be
completed for **all four shards** before moving to the next line/stage:

```bash
.venv/bin/python scripts/cycle19_bridge_diagnostic.py generate --stage baseline --shard 0
.venv/bin/python scripts/cycle19_bridge_diagnostic.py judge --stage baseline --shard 0
.venv/bin/python scripts/cycle19_bridge_diagnostic.py prepare-components
.venv/bin/python scripts/cycle19_bridge_diagnostic.py generate --stage components --shard 0
.venv/bin/python scripts/cycle19_bridge_diagnostic.py judge --stage components --shard 0
.venv/bin/python scripts/cycle19_bridge_diagnostic.py prepare-repair
.venv/bin/python scripts/cycle19_bridge_diagnostic.py generate --stage repair --shard 0
.venv/bin/python scripts/cycle19_bridge_diagnostic.py judge --stage repair --shard 0
.venv/bin/python scripts/cycle19_bridge_diagnostic.py analyze
.venv/bin/python scripts/cycle19_bridge_diagnostic.py guard
```

The `prepare-*` transitions verify complete upstream artifacts and freeze
cohort/component labels. Repair requests cannot be prepared before both freezes.
These transitions operate on the audited cohort, including POF and robust
items; analysis alone identifies the primary RUF stratum.

### Resumption and label review

Rerun the identical command for an interrupted, unfinalized shard. Completed
records are checked and skipped; a stale record or malformed partial JSON line
causes an error. Raw records are flushed and fsynced individually. A completed
shard cannot be silently regenerated. Keep the same software, source files,
config and code throughout a run; a changed binding requires an explicit new
run rather than mixing runtimes.

Invalid judge JSON is retained in the raw artifact and blocks the next phase.
It is **not** scored as a failed model answer. To review labels uniformly,
export a blinded packet:

```bash
.venv/bin/python scripts/cycle19_bridge_diagnostic.py export-judge --stage baseline --path /tmp/c19_baseline_review.jsonl
```

If the research plan authorizes adjudication, prepare a complete JSONL with
one object per request, using the opaque IDs from the packet:

```json
{"request_id":"opaque-id","judgment":{"answered":true,"correct":true,"supported":true,"contradiction":false,"reason":"Evidence-based explanation."}}
```

Import before opening the downstream phase:

```bash
.venv/bin/python scripts/cycle19_bridge_diagnostic.py import-labels --stage baseline --path /tmp/c19_baseline_labels.jsonl
```

Imports require complete raw judge artifacts, preserve them, record the import
hash, and cannot overwrite a prior import or change an already frozen stage.
Audit imports use the `AUDIT_SYSTEM` schema, including one supported-document
quote per step. No automated correctness claim is made for semantic judges.

## Another open dataset

MuSiQue is the native adapter. To use another dataset, explicitly convert it
to the normalized JSONL contract, set `data.format` to `normalized`, and pin
the new file's SHA256. Also set the intended hop range and historical exclusions.
Do not pool a new dataset's results with MuSiQue by silently changing a running
config.

Each normalized row has this form:

```json
{
  "qid": "dataset-qualified-unique-id",
  "dataset": "source-name-and-version",
  "metadata": {"source_url": "https://example.org/source", "split": "train"},
  "question": "Which country contains Orin's mentor's birthplace?",
  "answer": "Noria",
  "aliases": [],
  "documents": [
    {"id":"d1","title":"Orin","text":"Orin's mentor was Tera.","supporting":true},
    {"id":"d2","title":"Tera","text":"Tera was born in Luma.","supporting":true},
    {"id":"d3","title":"Luma","text":"Luma is in Noria.","supporting":true},
    {"id":"d4","title":"Vera","text":"Vera wrote a book.","supporting":false},
    {"id":"d5","title":"Sola","text":"Sola is a port.","supporting":false},
    {"id":"d6","title":"Mera","text":"Mera founded a school.","supporting":false},
    {"id":"d7","title":"Iona","text":"Iona likes art.","supporting":false}
  ],
  "steps": [
    {"id":1,"question":"Who was Orin's mentor?","answer":"Tera","aliases":[],"parents":[],"support_ids":["d1"]},
    {"id":2,"question":"Where was #1 born?","answer":"Luma","aliases":[],"parents":[1],"support_ids":["d2"]},
    {"id":3,"question":"Which country contains #2?","answer":"Noria","aliases":[],"parents":[2],"support_ids":["d3"]}
  ]
}
```

Requirements: topologically ordered steps numbered `1..n`, exact agreement
between `#i` references and `parents`, every nonfinal step an ancestor of the
final step, complete gold-document coverage, at least four nonsupport
documents, and a final step answer equivalent to the full answer.
Entity aliases must be supplied when known. Surface screening cannot rule out
unknown semantic equivalents; the evidence audit checks those.

2WikiMultiHopQA has useful evidence triples and supporting sentences, but it
is **not** accepted as native input by this implementation. An adapter must
provide validated component questions and their dependencies. Missing metadata
is rejected instead of synthesized implicitly.

## Outputs

- `freeze.json`, `items.jsonl`: source/provenance, selected contexts, helper
  choices, token matching and preflight checks.
- `audit/`, `baseline/`, `components/`, `repair/`: requests, resumable raw
  subject/judge shards and completion manifests.
- `audit_freeze.json`, `baseline_freeze.json`, `component_freeze.json`:
  pre-outcome stage decisions.
- `report.json`: full-RUF paired effect, bootstrap interval, exact one-sided
  discordant-pair test, all behavioral cells, per-step/joint success, frozen
  component subgroups, truncation and output-length diagnostics.

`BRIDGE_CUE_ADVANTAGE` requires a positive bootstrap lower bound and exact
one-sided p < 0.05; the exact test prevents tiny degenerate bootstrap samples
from being declared supportive. Empty RUF cohorts return `NO_RUF_ITEMS`.
The report describes an oracle prompt intervention, not internal availability
or neural mediation.
