"""Verify the fold-calibrated AUCs from anonymous feature tables."""
import json
from pathlib import Path

import numpy as np

import dt32

root = Path(__file__).resolve().parent
def read(name):
    return json.loads((root / name).read_text(encoding="utf-8-sig"))

data = read("fold_calibrated_gait.json")
real = {row["id"]: row["features"] for row in read("features.json")}
xr = np.array([[real[key][feature] for feature in data["feature_order"]]
               for key in data["real_test_ids"]])
for name, baseline in read("d4_historical_gait.json")["results"].items():
    cols = baseline["columns_zero_based"]
    scores = []
    for partition in data["partitions"]:
        scores.append([])
        for fold, indices in zip(data["folds"], partition["real_test_row_indices"]):
            synthetic = fold["synthetic_by_group"]
            held = str(fold["held"])
            mask = np.ones(len(xr), dtype=bool)
            mask[indices] = False
            sim_train = np.concatenate([v for k, v in synthetic.items() if k != held])
            sim_test = synthetic[held]
            train = np.vstack([xr[mask], sim_train])[:, cols]
            test = np.vstack([xr[indices], sim_test])[:, cols]
            mean, sd = train.mean(0), train.std(0) + 1e-12
            w, b = dt32._logreg((train - mean) / sd, np.repeat([0, 1], [sum(mask), len(sim_train)]))
            scores[-1].append(dt32._auc(np.repeat([0, 1], [len(indices), len(sim_test)]),
                                        (test - mean) / sd @ w + b))
    np.testing.assert_allclose(scores, data["results"][name]["aucs"], rtol=0, atol=1e-12)
    print(f"{name}: {np.mean(scores):.6f}")
