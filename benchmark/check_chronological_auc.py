import json
from pathlib import Path

import numpy as np

import dt32

root = Path(__file__).resolve().parent
rows = [r for r in json.loads((root / "features.json").read_text(encoding="utf-8"))
        if "original_fold" in r]
x = np.array([[r["features"][f] for f in dt32.FEATURES] for r in rows])
y = np.array([r["chronological_class"] for r in rows])
folds = np.array([r["original_fold"] for r in rows])
scores = np.empty(len(rows))
aucs = []
for fold in range(1, 6):
    test = folds == fold
    train = x[~test]
    mean, scale = train.mean(0), train.std(0) + 1e-12
    w, b = dt32._logreg((train - mean) / scale, y[~test])
    scores[test] = (x[test] - mean) / scale @ w + b
    aucs.append(dt32._auc(y[test], scores[test]))
expected = json.loads((root / "chronological_auc.json").read_text(encoding="utf-8"))["original"]
pooled = dt32._auc(y, scores)
macro = float(np.mean(aucs))
assert np.allclose(aucs, [f["auc"] for f in expected["folds"]], atol=1e-12, rtol=0)
assert abs(pooled - expected["pooled"]) < 1e-12
assert abs(macro - expected["macro"]) < 1e-12
print(f"pooled: {pooled:.6f}; within-fold mean: {macro:.6f}; folds: {aucs}")
