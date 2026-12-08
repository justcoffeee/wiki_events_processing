# -*- coding: utf-8 -*-
"""Trích metrics 4 epoch từ trainer_state + vẽ đường loss."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st = json.load(open(HERE / "order_model/checkpoint-25000/trainer_state.json", encoding="utf-8"))
train_losses, evals = [], []
for e in st["log_history"]:
    if "eval_accuracy" in e:
        evals.append(e)
    elif "loss" in e:
        train_losses.append((e["epoch"], e["loss"]))

print(f"{'epoch':<6}{'train_loss':<12}{'eval_loss':<11}{'acc':<8}{'f1':<8}")
table = []
n_ep = len(evals)
per = len(train_losses) // n_ep
for i, e in enumerate(evals, 1):
    seg = train_losses[(i - 1) * per:i * per]
    tl = sum(v for _, v in seg) / max(1, len(seg))
    table.append({"epoch": i, "train": tl, "eval_loss": e["eval_loss"],
                  "acc": e["eval_accuracy"], "f1": e["eval_f1"]})
    print(f"{i:<6}{tl:<12.4f}{e['eval_loss']:<11.4f}{e['eval_accuracy']:<8.4f}{e['eval_f1']:<8.4f}")

print("\n--- delta vs epoch trước ---")
for i in range(1, len(table)):
    a, b = table[i - 1], table[i]
    print(f"ep{i}->{i + 1}: d_train={b['train'] - a['train']:+.4f} "
          f"d_eval_loss={b['eval_loss'] - a['eval_loss']:+.4f} "
          f"d_acc={b['acc'] - a['acc']:+.4f} d_f1={b['f1'] - a['f1']:+.4f}")

xs = [t["epoch"] for t in table]
plt.figure()
plt.plot(xs, [t["train"] for t in table], marker="o", label="train loss")
plt.plot(xs, [t["eval_loss"] for t in table], marker="s", label="eval loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(HERE / "training_curves.png", dpi=100)
print(f"\nDa ve {HERE / 'training_curves.png'}")
with open(HERE / "metrics_4epochs.json", "w", encoding="utf-8") as f:
    json.dump(table, f, ensure_ascii=False, indent=2)
