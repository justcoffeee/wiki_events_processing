# Simple baselines, year gap, and both orders (2026-12-31)

No large model was trained here. The saved models are the ones chosen on validation:
Qwen2.5-0.5B + LoRA epoch 1, BiLSTM epoch 4, PhoBERT epoch 1.

- **Baselines** (`baselines.py`): a seeded coin flip; a hand-written keyword rule (coin flip when
  no keyword decides); and TF-IDF + logistic regression, trained on the 553,823 training pairs with
  its regularisation chosen on validation.
- **Both orders** (`swap.py`): asks each model about (B, A) as well as (A, B). A model contradicts
  itself when both answers cannot be true. `*_both_orders` averages the two probabilities.
- **Year gap** (`analyze.py`): accuracy grouped by the number of years between the two events.

Scopes in `metrics.json`: `shared_test` is all 116,074 test pairs. `clean_people` is the 60,306 pairs
from people PhoBERT never saw, the only scope where PhoBERT is scored.

## Run

From this folder, with the saved checkpoints and the evaluation database available locally:

```
python -X utf8 baselines.py
python -X utf8 swap.py lstm
python -X utf8 swap.py phobert
python -X utf8 swap.py qwen --shard 0 --shards 2
python -X utf8 swap.py qwen --shard 1 --shards 2
python -X utf8 analyze.py
```

Run the two Qwen shards one after the other on an 8 GB GPU: together they run out of GPU memory on
the longest pairs and slow down sharply. The prediction CSVs are not in Git.
