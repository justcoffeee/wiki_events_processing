# Llama few-shot event ordering

This is inference only. The model is `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
at revision `fe8a4ea1ffedaf415f4da2f062534de366a451e6`, loaded from the
existing local snapshot. No fine-tuning or epochs are used.

## Current full-data run

`runs/all_data_20261028_01/` holds the immutable configuration, the exact
three demonstrations, the rendered prompt definition, model provenance,
prepared pairs, append-only predictions, progress, and eventual metrics.

The command used to start it was:

```powershell
python -B -X utf8 model/Llama/few_shot/run.py --out model/Llama/few_shot/runs/all_data_20261028_01 --batch-size 16 --max-input-tokens 2048 --max-new-tokens 12 --cuda-cache-budget-gib 4
```

The runner reads `runtime_control.json` between batches. The batch size was
raised from 16 to 32, then 64 after initial GPU observation; changes are
logged in `progress.jsonl`. To resume after the process has stopped:

```powershell
python -B -X utf8 model/Llama/few_shot/run.py --resume model/Llama/few_shot/runs/all_data_20261028_01 --cuda-cache-budget-gib 4
```

Do not start a second runner while one is active. The SQLite database is the
checkpoint; `progress.json` is an atomic reporting cache. Each committed
prediction is keyed by `pair_id`, so resume skips it.

## Data and support examples

The source has `Nhân vật`, `Năm`, `Sự kiện`, and `Score`. Only masked `Sự kiện`
text is sent to the model, as in the existing pairwise pipeline. The mask
removes every numeric sequence, including years, ages, dates, and other
numbers, plus Roman-numeral centuries. Names, years, row IDs, scores, and gold
labels are absent from the prompt. Year is used for eligibility before
inference and to build the gold label only when committing a prediction.

The support pool is `synthetic_examples.json`; the first three examples are
fixed for every prompt. They contain two `A_BEFORE_B` and one `B_BEFORE_A`
labels, the closest possible two-label balance with an odd number of shots.
They were written independently of `data_ai.csv`, and the runner checks that
none of the example texts occurs in the source. Thus zero evaluated pairs
are excluded as support examples. The selected examples and source hash are
saved in `examples.json` inside the run.

Rows lacking a person, integral year, or substantive event text are omitted.
Repeated `(person, year, masked event text)` rows are collapsed. Each unordered
within-person cross-year pair is evaluated once with a deterministic A/B
orientation. Same-year pairs and cross-year pairs with identical masked texts
are omitted. `data_info.json` records the exact counts.

## Parsing and metrics

Greedy generation has at most 12 new tokens. Only a response whose stripped
content is exactly one of `A_BEFORE_B`, `B_BEFORE_A`, or `UNCERTAIN` is accepted.
An invalid response triggers one additional generation with a format reminder.
Both raw responses and both parse statuses are saved. If still invalid, the
prediction remains SQL `NULL`; it is never silently mapped to `UNCERTAIN`.

The final summary reports pairwise accuracy and macro-F1 on clearly predicted
pairs, and also an all-pair view where abstentions and parse failures count
against coverage. It reconstructs each person's order by pairwise wins and
reports mean Kendall tau-b and exact match when complete. These are metrics
on all remaining eligible source pairs, **not** an independent person-level
holdout test.
