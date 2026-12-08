# Llama supervised temporal ordering

Run `runs/run_20261030_01` uses the locally cached `TinyLlama/TinyLlama-1.1B-Chat-v1.0` instruct/chat model. It trains a frozen bfloat16 base with locally implemented LoRA on attention `q_proj` and `v_proj`; no quantization is used because `bitsandbytes` is absent in this Windows Python 3.14 environment. The adapter files use a local PyTorch format and are loaded with `train.py`, not PEFT's adapter loader.

`prepare.py` reads `data process/data_ai.csv` without changing it. It validates the actual CSV columns, masks every digit and Roman-numeral century as the existing Llama pipeline does, drops invalid rows and duplicate `(person, year, masked text)` rows, and excludes same-year and identical-masked-text pairs. Person names are split 80/10/10 by a fixed seed and recorded in `person_split.json`. The model prompt contains only the masked A/B event texts; years, names, IDs, gold labels and `Score` are absent. Selected pair counts and sampling caps are in `data/data_info.json`.

Training uses exactly four epochs, saving an adapter, adapter config, optimizer, and metrics after each epoch. Validation selects the preferred epoch. All four checkpoints are then evaluated on the same test pairs; test results do not affect selection. Exact-label constrained classification uses the distinct first tokens of `A_BEFORE_B` and `B_BEFORE_A`; the output is always one exact label and `invalid_outputs=0` by construction. Test ranking uses pair-win counts and an independent deterministic tie-break, with Kendall tau-b and exact-match reported for complete selected person graphs.

Run from the repository root:

```powershell
python -B -X utf8 model/Llama/fine_tune_4epoch/train.py --run model/Llama/fine_tune_4epoch/runs/run_20261030_01
```

If interrupted, the same command resumes from the last completed epoch checkpoint, rerunning any incomplete epoch. The base model cache, source CSV and other experiment files stay untouched.

Reuse the validation-selected adapter for a new pair:

```powershell
python -B -X utf8 model/Llama/fine_tune_4epoch/predict.py --run model/Llama/fine_tune_4epoch/runs/run_20261030_01 --event-a "Ông bắt đầu học." --event-b "Ông tốt nghiệp."
```
