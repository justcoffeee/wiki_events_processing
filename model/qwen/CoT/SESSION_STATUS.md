# Completed session, 23 October 2026

Run `runs/all_data_20261023_01` COMPLETED all 796,766 pairs at
2026-10-23 14:51:06 UTC (21:51:06 Asia/Saigon), process exit 0.
No runner or verification session remains active. Independent audit passed:
`audit_after_20261023_215247_713426.json`, 349 protected files unchanged and no
added files outside CoT/. All input events and A/B pairs match prior zero-shot.

Final: 25,206 clear A/B predictions, accuracy 0.4875426485757359,
macro-F1 0.37327096311194, clear coverage 0.03163538604809944;
140,761 valid UNCERTAIN; 630,799 parse/schema errors; 0 inference/context errors.
No person has all pairs valid, so tau/exact-match are null (zero ranking coverage).
Report, predictions.csv, metrics.json, summary.csv, comparison.csv and
ranking_common_subset.csv exported and reviewed. README links completed results.
Inference on all source data is NOT independent holdout evaluation.

At the end, resource batch briefly changed 256 -> 128 -> 256 on user steering;
records are resource_adjustment_*.json. No prompt/generation/parser changes.
Do not resume/recreate this completed output or rerun report.py over its files.

---

## Historical in-progress snapshot (superseded by completion above)

Task: finish Qwen CoT zero-shot inference on ALL 796,766 eligible pairs in
`data process/data_ai.csv`, without changing any pre-existing files outside CoT/.
No fine-tuning, epochs, few-shot demonstrations or fabricated results.

As of 2026-10-23 07:22:12 UTC (14:22:12 Asia/Saigon), 201,332 pairs processed.
The authoritative live counter is `runs/all_data_20261023_01/progress.json` and
append log `progress.jsonl`. This snapshot does NOT certify completion.

Active unified exec session ID: **76774**. Do not launch a second runner while
it is alive (SQLite uses exclusive locking). Most recent monitor cell 509 closed.
Poll that session with write_stdin, 45–55 seconds per wait; give progress updates.
Do not end the task at a partial result while inference can continue.

Run folder: `C:/Code/wiki_events_processing/model/qwen/CoT/runs/all_data_20261023_01`.
Model: local `Qwen/Qwen2.5-0.5B-Instruct`, revision
`7ae557604adf67be50417f59c2c2f167def9a775`, bf16, seed42, SDPA.
Original model cache is protected, read-only. No model downloads performed.
Free greedy JSON generation, max_new_tokens96, num_beams1, do_sampleFalse,
repetition_penalty1.1 inherited from cached generation_config; top_p/k/temperature
ignored with no sampling. Parameters recorded in generation_parameters.json.

Prompt asks for short text-grounded evidence and final label, no outside knowledge,
no examples. Exactly system+one user JSON A/B, masked event content only. No years,
person field, IDs or gold passed to model. Gold created after decoder returns.
Strict parser requires whole JSON with exactly explanation(nonempty string) and
label in A_BEFORE_B/B_BEFORE_A/UNCERTAIN. Fences, duplicate keys, extra text,
missing explanation are errors. No JSON repair or extracting labels from prose.
An error has predicted='', meaning ABSENT, never an imputed label. Raw preserved.
UNCERTAIN counted only when schema valid. Ranking excludes any person with a parse
or inference failure; report ranking-person coverage and nullable tau/exact.

Data: 160644 source rows, columns Nhân vật/Năm/Sự kiện/Score; Score unused.
22 masked person/year/text duplicates removed, 160622 events, 15427 persons,
15418 with pairs, 9 without. 74585 same-year pairs excluded, 8 indistinguishable
masked cross-year pairs excluded. Every remaining unordered pair evaluated once,
A/B direction independently seeded. All digits/decimals and Roman centuries masked
consistently with earlier full-data zero/few-shot runs. No input truncation/caps.

Resource history (NOT prompt/model/generation tuning):
- Started batch256. Stopped after 10496 commits for isolated synthetic CUDA Graph
  probes, then resumed same run. Graph outputs matched synthetic probes but were
  slower, so graph_probe.py is NOT used on evaluation data.
- Tried batch512, returned256. Stopped after29440 commits to build exact token
  length buckets (batching.py), resumed same run with --token-buckets.
- token_schedule contains all796766 lengths and does NOT alter events/pairs.
  Fingerprint ties prompt/tokenizer; each batch has equal token length, reducing
  padding. Resume reuses this schedule automatically, no need to retokenize.
- Tried512 with token buckets, used384, returned256 for VRAM headroom. Current
  runtime_control.json: batch256, cuda_cache_clear_every16, cache budget4GiB.
  Cache threshold is NOT a hard total VRAM limit. All changes in progress.jsonl.
- Do not keep changing resource settings without a measured issue. Four unit
  tests passed (parser, prompt, absent-label/resume/metrics, token schedule).

New files are only here: run.py, inference.py, storage.py, batching.py,
test_cot.py, benchmark.py, graph_probe.py, uniform_probe.py, verify_completed.py,
report.py, README.md, .gitignore, audit_before.json, SESSION_STATUS.md,
benchmarks/ and runs/. Imports zero_shot/storage.py read-only.

349 pre-existing files protected by audit_before.json. Git state already had
deleted root preprocessing files and untracked data process/model directories;
do NOT revert, commit, move, delete or fix that pre-existing state.
Actual PhoBERT pipeline is model/phobert/order_events.py (old root path was moved
in an earlier user-authorized task). Do NOT modify PhoBERT/LSTM/zero/few outputs.

RAM CIM query failed; system_memory_observation.json was corrected to unavailable
with null values (do not interpret its initial zero placeholders as actual RAM).
psutil fallback succeeded: 15.69GiB total, 5.29GiB available at observation time,
stored in system_memory_observation_fallback.json. GPU RTX4060 Laptop8GiB.

Next required actions:
1. Continue monitoring session76774 to all796766. No fabricated metrics or
   full-success claims until completion.json exists and process exit0.
2. Runner auto-exports predictions.csv, persons.jsonl, metrics.json and completion.
3. Run read-only independent verification (can take about a minute):

```powershell
python -B -X utf8 model/Qwen/CoT/verify_completed.py --run model/Qwen/CoT/runs/all_data_20261023_01 --before model/Qwen/CoT/audit_before.json --reference-run model/Qwen/zero_shot/runs/all_data_20261022_01
```

4. Use the returned NEW audit_after filename to publish report:

```powershell
python -B -X utf8 model/Qwen/CoT/report.py --run model/Qwen/CoT/runs/all_data_20261023_01 --audit model/Qwen/CoT/audit_after_TIMESTAMP.json
```

report.py creates new REPORT.md, summary.csv, comparison.csv (zero/few/CoT), and
ranking_common_subset.csv. It refuses overwrites. It handles null ranking metrics.
Audit checks raw parsing, absent labels, recomputed metrics/ranking/coverage,
CSV/SQLite integrity/unique pair count, input equivalence with zero-shot and all
protected file hashes. Quality diagnostics count field order, long/multisentence
explanations without relabeling. User asked for brief rationale; do not claim
model obeyed every instruction, used no outside knowledge, or actually reasoned
before label if raw output shows otherwise.

5. Review generated report, append completed result pointer in CoT/README only,
   git status check, preserve pre-existing files. Final Vietnamese answer: modelID,
   number pairs/persons, metrics+denominators/coverage, parse/inference errors,
   UNCERTAIN, paths to report/predictions/comparison, no holdout claim. Only
   report actual completed outcomes; poor or null metrics are valid findings.

If process interrupted, do NOT recreate --out or overwrite previous predictions:

```powershell
python -B -X utf8 model/Qwen/CoT/run.py --resume model/Qwen/CoT/runs/all_data_20261023_01 --batch-size 256 --token-buckets --cuda-cache-clear-every 16 --cuda-cache-budget-gib 4
```

No subagents authorized, no goals or automations created, no network browsing
needed so far. Continue active task rather than prematurely ending with partial
status. User may steer while running; answer status briefly then resume unless
explicitly stopped or replaced.
