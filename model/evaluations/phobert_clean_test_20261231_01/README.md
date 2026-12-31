# PhoBERT on unseen test people

Scores the four saved PhoBERT checkpoints without retraining, and rescores the saved
Qwen LoRA and held-out LSTM predictions on exactly the same pairs.

- **People:** the shared 15% test split, minus anyone with a sentence in PhoBERT's
  `pairs_train.csv` or `pairs_val.csv`. That leaves 1,173 people and 60,306 pairs
  (`clean_people.json`).
- **Input:** `all_digits` masks every digit, as for Qwen and the LSTM, and is the main
  result. `native_mask` uses PhoBERT's own 3–4 digit masking and shows the effect of masking.
- **Check:** the script reproduces the validation accuracy in `trainer_state.json` to within
  5 of 20,000 pairs (`validation_check.json`).
- **Scores:** `metrics.json`, with 95% intervals from resampling people.

Run from the repository root, in an environment with PyTorch, Transformers and SciPy:

```powershell
python -X utf8 model/evaluations/phobert_clean_test_20261231_01/infer.py prepare
python -X utf8 model/evaluations/phobert_clean_test_20261231_01/infer.py check
python -X utf8 model/evaluations/phobert_clean_test_20261231_01/infer.py run
python -X utf8 model/evaluations/phobert_clean_test_20261231_01/score.py
```

These need the checkpoints, dataset and saved prediction CSVs, which are not in Git.
