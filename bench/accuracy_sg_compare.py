"""Summary of the SG accuracy runs: completeness, FedAvg vs secure, and the effect of the scaler fit.

  python bench/accuracy_sg_compare.py results/20261226_accuracy_sg_scalerfix
"""
import json
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
runs = {}
for s in ("iid", "dir03", "dir10"):
    for m in ("fedavg", "secure", "secure_scalerall"):
        d = root / f"sg_{s}_{m}"
        t = pd.read_csv(d / "metrics.csv")
        a = json.loads((d / "args.json").read_text())
        assert list(t["round"]) == list(range(1, 101)), d
        assert a["scaler_fit"] == ("all" if m.endswith("all") else "train") and a["rounds"] == 100 and a["seed"] == 42, d
        assert t.accuracy.notna().all() and (m == "fedavg" or (t.attempts >= 1).all()), d
        runs[s, m] = t
print("9 runs, 100 measured rounds each")
out = []
for s in ("iid", "dir03", "dir10"):
    f, p, q = (runs[s, m] for m in ("fedavg", "secure", "secure_scalerall"))
    out.append({"split": s, "fedavg_final": f.accuracy.iloc[-1], "secure_final": p.accuracy.iloc[-1],
                "fedavg_last10": f.accuracy[-10:].mean(), "secure_last10": p.accuracy[-10:].mean(),
                "secure_best": p.accuracy.max(), "fedavg_best": f.accuracy.max(),
                "paired_max_acc_diff": (p.accuracy - p.accuracy_fedavg).abs().max(),
                "paired_max_param_dev": p.max_abs_dev_vs_fedavg.max(),
                "separate_runs_max_diff": (f.accuracy - p.accuracy).abs().max(),
                "scalerall_final": q.accuracy.iloc[-1], "scalerall_last10": q.accuracy[-10:].mean(),
                "scaler_max_diff": (p.accuracy - q.accuracy).abs().max(),
                "first_round_above_0.939": next((int(r) for r, x in zip(p["round"], p.accuracy) if x > 0.939), None)})
o = pd.DataFrame(out).set_index("split").T
o.to_csv(root / "summary.csv")
print(o.to_string(float_format=lambda x: f"{x:.5g}"))
