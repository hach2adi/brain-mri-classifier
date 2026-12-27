"""Build the comparison table and chart from the evaluated models."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.models import BUILDERS

out = Path("outputs")
rows = []
for name in BUILDERS:
    res = out / f"test_results_{name}.json"
    if not res.exists():
        print(f"Skipping {name}: not evaluated yet")
        continue
    r = json.loads(res.read_text())
    t = out / f"train_time_{name}.json"
    rows.append({"model": name, "accuracy": r["test_accuracy"], "macro_f1": r["macro_f1"],
                 "glioma_recall": r["glioma_recall"], "params_m": r["params_m"],
                 "train_min": json.loads(t.read_text())["minutes"] if t.exists() else None})

if not rows:
    raise SystemExit("No results found. Run src.train then src.evaluate first.")

df = pd.DataFrame(rows).set_index("model")
print(df.round(4).to_string())
df.to_csv(out / "comparison.csv")
df[["accuracy", "macro_f1", "glioma_recall"]].plot.bar(rot=0, figsize=(9, 4), ylim=(0, 1))
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(out / "comparison.png", dpi=150)