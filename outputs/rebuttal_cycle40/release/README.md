# Rebuttal generations and labels (Cycles 40 to 42)

Built by `scripts/rebuttal/export_release.py` from the git-ignored working files in `outputs/rebuttal_cycle40/{gen,judge,judge3}/`. Each `*.jsonl.gz` holds one JSON object per line. `MANIFEST.json` lists row counts and sha256 values.

`gen/` has one row per model response. `key` is `qid|condition` (plus steering and sample fields where relevant). Fields include `question`, `condition`, `direction`, `alpha`, `do_sample`, `temperature`, `sample`, `text`, `finished` and `n_new_tokens`. The `*_t1024` files continue every response cut off at 256 tokens to a 1,024-token budget (`continued`, `budget`). Gold answers (`answer`, `aliases`) are removed. Join on `qid` with MuSiQue or GSM8K to recover them. Model-written text can still contain answer strings.

`judge/<judge>/` has the legacy binary SER labels (`LAZY` / `DILIGENT`). `judge3/<judge>/` has the frozen three-way labels (`NO_ATTEMPT` / `ATTEMPT_WRONG` / `ATTEMPT_CORRECT`, rubric `three_way_c41`). Every file keeps the raw judge output. `qwen` is Qwen2.5-14B-Instruct and `phi4` is Phi-4. Rows with `carried_over` reuse the 256-token label because the response had already finished.

Experiment ids follow `docs/experiments/cycle40_reviewer_controls.md`. E0 covers judge reproducibility. E1 and E2 are the unified 180-question cohort under greedy and sampled decoding. E3 is unscreened steering. E4 is capability. E5 is the forced short-answer format. E7 is cross-model. E9 is all-layer ablation. The summary statistics are in `../reports/`.
