# Ranking metric audit (12/11/2026)

This folder contains **new** predictions and metric calculations. Scripts read
existing checkpoints, prediction stores, splits, and logs without changing them.
`build_report.py` updates only the marked new section in root `result.md`.

## Inputs and policies

- `verify_alignment.py` checks the same 796,766 pair IDs and source rows across
  completed all-source Qwen/Llama runs, plus the same Qwen fine-tune split pair
  IDs/gold labels across the three repartitioned prompt variants.
- `compute.py` reconstructs hard pair wins using each run's saved tie order.
  Tau-b and Spearman Rho are per-person means, with average gold ranks for
  same-year ties. Exact Match allows within-year permutations.
- A person is excluded from **all** ranking metrics if any eligible pair is
  missing, unparsable, or `UNCERTAIN`. Pairs omitted by the original same-year
  policy are not treated as missing. Accuracy/F1/Loss keep their verified source
  definitions and are not inferred from one another.
- PhoBERT's saved 100-person rank reports and 20,000-pair validation metrics
  are different cohorts, displayed separately.

## New inference

- `infer_lstm_all.py` saved one orientation of each unordered pair for all four
  all-source LSTM checkpoints, using the frozen event tokens and vocabulary.
- `infer_lstm_holdout.py` saved missing per-epoch predictions on the frozen
  person-disjoint Qwen split. Epoch-4 train/test continue to use their original
  GPU prediction files because CPU recomputation differs on a few near-tie
  logits.
- `infer_qwen_ft.py --epoch {2,3,4} --split {train,validation,test}` evaluates
  one missing adapter/split combination and resumes safely from its own SQLite
  checkpoint. `run_qwen_missing.py` runs only combinations lacking a completion
  marker, starting after the separately launched epoch-2 validation job.
- After all nine Qwen jobs complete, run `python
  model/evaluations/ranking_metrics_20261112_01/finalize_qwen.py` to verify CSV
  counts, compute ranking, and refresh `summary.csv` and root `result.md`.

The Qwen inference queue writes `qwen_queue.json` and `qwen_queue.log`; each
job has its own `progress.json`, `predictions.sqlite3`, `predictions.csv`,
`metrics.json`, and `completion.json` or `failure.json`.
