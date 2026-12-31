# Historical Event Ordering Under Temporal Masking

Can a language model put the events of a person's life in chronological order when every
year is hidden? This repo builds a Vietnamese benchmark for that question from Wikipedia
and compares encoder models, a BiLSTM, and small LLMs on it.

**Main result:** LoRA fine-tuning lifts Qwen2.5-0.5B-Instruct from about 49% pairwise
accuracy (zero-shot) to **74.2%** on a held-out set of people, and Kendall's tau from
0.03 to **0.51**.

## Pipeline

```mermaid
flowchart LR
  A[Vietnamese Wikipedia<br/>18 people categories] -->|BFS crawl, MediaWiki API| B[50,000+ biographies]
  B --> C[Extract sentences<br/>with a year]
  C --> D[Rule filters + Wikidata check<br/>+ POS tagging]
  D --> E[PhoBERT event filter<br/>LLM-labelled, human review]
  E --> F[160K events · 15K people]
  F --> G[Mask years, split by person,<br/>build event pairs]
  G --> H[PhoBERT · BiLSTM · Qwen · TinyLlama]
  H --> I[Accuracy · macro-F1 ·<br/>Kendall tau · exact match]
```

### Data (`data process/`)

| Step | Script | What it does |
|---|---|---|
| 1 | `data_downloading.py` | Breadth-first crawl of 18 Wikipedia categories (politicians, scientists, athletes, …), up to 3 levels deep, with rate limiting and retries for HTTP 429 |
| 2 | `data_processing.py` | Clean and deduplicate the collected article URLs |
| 3 | `data_extracting.py` | Fetch article text in batches through the MediaWiki API |
| 4 | `data_filtering.py` | Keep sentences that describe an event of that person in a given year: drops references, lists and definitions, checks the entity on Wikidata, uses underthesea POS tags; keeps 5–15 events per person |
| 4b | `data_filtering_ai.py` | Replaces hand-written semantic rules with a fine-tuned `vinai/phobert-base` classifier: sample → label with an LLM → train → predict → review uncertain cases by hand and retrain |
| 5 | `data_merging.py` | Merge several filtered batches, normalise names (NFC, case-folding) and deduplicate by person |

The process is documented in `data process/Bao_cao_quy_trinh_xu_ly_du_lieu_Wiki_Events.pdf`.

### Models (`model/`)

| Folder | Approach |
|---|---|
| `phobert/` | `vinai/phobert-base` pairwise classifier: "does event A come before event B?" |
| `LSTM/`, `experiments/bilstm.py` | BiLSTM pair model (≈4M parameters) trained from scratch |
| `qwen/` | `Qwen/Qwen2.5-0.5B-Instruct`: zero-shot, 3-shot, chain-of-thought, LoRA fine-tune |
| `Llama/` | `TinyLlama-1.1B-Chat`: zero-shot, 3-shot, chain-of-thought, fine-tune |
| `experiments/` | Shared CLI: prepare person-level splits, train, predict to a common JSONL format, evaluate |
| `evaluations/` | Held-out evaluation runs and ranking metrics |

Pairwise predictions are turned into a full timeline per person, which is scored with
Kendall's tau-b and exact match.

## Results

Full tables, per-epoch numbers and caveats are in [`result.md`](result.md).

| Model | Setting | Evaluated on | Pairwise acc. | Macro-F1 | Kendall tau-b |
|---|---|---|---:|---:|---:|
| **Qwen2.5-0.5B + LoRA** | 4 epochs | **held-out people** (116K pairs) | **0.742** | **0.741** | **0.506** |
| BiLSTM | 4 epochs, from scratch | held-out people (same 116K pairs) | 0.696 | 0.696 | 0.410 |
| TinyLlama-1.1B + LoRA | 4 epochs, 4,096 training pairs | held-out people (**only 512 pairs**, 32 people) | 0.545 | 0.489 | 0.151 |
| PhoBERT-base | fine-tune | validation people (20K pairs) | 0.749 | 0.756 (binary F1) | 0.536 (100 validation people) |
| Qwen2.5-0.5B | zero-shot | all pairs, no training | 0.493 | 0.342 | 0.031 |
| Qwen2.5-0.5B | 3-shot | all pairs, no training | 0.227 | 0.241 | −0.001 |
| TinyLlama-1.1B | zero-shot | all pairs, no training | 0.499 | 0.333 | 0.033 |
| TinyLlama-1.1B | 3-shot | all pairs, no training | 0.470 | 0.411 | 0.016 |

**Same test pairs.** The trained models and simple baselines scored on 60,306 pairs from 1,173 people that
none of them saw in training, with every digit masked:

| Model | Epoch (chosen on validation) | Pairwise acc. | Macro-F1 | Kendall tau-b | Exact match |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B + LoRA | 1 | 0.742 | 0.742 | 0.504 | 62 / 1,173 |
| PhoBERT-base | 1 | 0.736 | 0.736 | 0.496 | 64 / 1,173 |
| TF-IDF + logistic regression | – | 0.715 | 0.715 | 0.447 | 61 / 1,173 |
| BiLSTM | 4 | 0.698 | 0.698 | 0.410 | 49 / 1,173 |
| Keyword rule | – | 0.567 | 0.567 | 0.167 | 11 / 1,173 |
| Coin flip | – | 0.500 | 0.500 | 0.025 | 10 / 1,173 |

PhoBERT is 0.6 points behind Qwen in accuracy (95% interval 0.1 to 1.1), with no clear difference
in tau-b, and well ahead of the BiLSTM. PhoBERT was trained on 200K pairs, the other two on
554K, so this compares the saved models, not the architectures.

**Simple baselines.** TF-IDF + logistic regression, trained on the same 554K pairs, **beats the
BiLSTM**: 0.712 against 0.696 on all 116K test pairs (95% interval of the gap 1.3 to 2.0 points).
Qwen + LoRA is 3.0 points above TF-IDF (2.6 to 3.4), so much of the score comes from word cues such
as "born" or "died". The keyword rule and the coin flip mark the floor.

**Accuracy by years between the two events** (all 116K test pairs). Events close in time are hard
for every model:

| Model | 1 year | 2–3 | 4–10 | 11–30 | 31+ |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B + LoRA | 0.608 | 0.675 | 0.746 | 0.821 | 0.855 |
| TF-IDF + logistic regression | 0.593 | 0.659 | 0.719 | 0.776 | 0.806 |
| BiLSTM | 0.588 | 0.643 | 0.700 | 0.759 | 0.784 |

**Asking in both orders.** When the two events are swapped, Qwen contradicts itself on 11.8% of
pairs, PhoBERT on 9.3% and the BiLSTM on 1.1%. Averaging both orders, with no extra training, lifts
Qwen from 0.742 to 0.748 and PhoBERT from 0.736 to 0.740, and leaves the BiLSTM unchanged. It
doubles the inference cost. Details: [`baselines_swap_20261231_01`](model/evaluations/baselines_swap_20261231_01/README.md).

Notes:
- Zero-shot and few-shot runs score `UNCERTAIN` answers and parse failures as wrong, so
  they mostly show that sub-1B models can't do this task without training.
- Chain-of-thought didn't help. With Qwen, most outputs failed to parse (accuracy 0.015).
  With TinyLlama, output was limited to the labels, so nothing failed to parse, but it gave
  the same label to almost every pair and scored the same as zero-shot (0.499).
- The BiLSTM row is a separate run trained only on the training split, using the same
  person-level split as Qwen + LoRA. An earlier run trained on all the data reached 0.756,
  but that is training accuracy, so it is not in the table.
- The TinyLlama + LoRA run is a small trial: it was tested on **only 512 pairs from 32
  people**, on a different split, so its score is a rough indication and can't be compared
  directly with the 116K-pair rows.
- PhoBERT's tau-b comes from a sample of 100 validation people, not the 20K pairs behind
  its accuracy. PhoBERT also masks only 3–4 digit numbers, so days, months and ages stay
  visible, while the Qwen and BiLSTM runs mask every digit. To compare PhoBERT with the
  other models, use the same-pairs table instead.
- Splits and metric definitions differ between runs, so rows are not a strictly fair
  comparison. In the first table, only Qwen + LoRA and the BiLSTM share the same test set;
  the PhoBERT row is on validation people, also used to pick its checkpoint.

## Repository contents

Model weights, checkpoints, the large CSV/JSONL data files and prediction caches
(about 20 GB) are not in Git; see `.gitignore`. The repo holds the code, configs,
run manifests, metrics and reports.

## Running

Requires Python 3, PyTorch and Hugging Face Transformers
(`model/experiments/requirements.txt`). Run commands from the repository root; see
[`model/README.md`](model/README.md) and [`model/experiments/README.md`](model/experiments/README.md)
for the CLI. Each run writes to a new output folder and never overwrites earlier results.
