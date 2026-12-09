"""Reproduce the file-level and source-video-held-out D4 AUCs."""
import json
from pathlib import Path

import numpy as np

import dt32

root = Path(__file__).resolve().parent


def load(name):
    return json.loads((root / name).read_text(encoding="utf-8"))


data = load("d4_historical_gait.json")
rows = {r["id"]: r for r in load("features.json")}
assert data["feature_order"] == dt32.FEATURES
real = np.array([[rows[row_id]["features"][k] for k in dt32.FEATURES]
                 for row_id in data["real_test_ids"]])
synthetic = np.array([r["features"] for r in data["synthetic"]])
groups = np.array([r["video_group"] for r in data["synthetic"]])
assert (len(real), len(synthetic), len(set(groups))) == (77, 56, 7)


def fold_auc(test_indices, held_group, cols):
    test_real = np.zeros(len(real), dtype=bool)
    test_real[test_indices] = True
    test_synthetic = groups == held_group
    training = np.vstack([real[~test_real], synthetic[~test_synthetic]])[:, cols]
    testing = np.vstack([real[test_real], synthetic[test_synthetic]])[:, cols]
    y_train = np.repeat([0, 1], [sum(~test_real), sum(~test_synthetic)])
    y_test = np.repeat([0, 1], [sum(test_real), sum(test_synthetic)])
    mean, scale = training.mean(0), training.std(0) + 1e-12
    w, b = dt32._logreg((training - mean) / scale, y_train)
    return dt32._auc(y_test, (testing - mean) / scale @ w + b)


for key, reference in data["results"].items():
    cols = reference["columns_zero_based"]
    pooled = dt32.domain_auc(real[:, cols], synthetic[:, cols])
    aucs = []
    for partition in data["partitions"]:
        folds = partition["real_test_row_indices"]
        assert sorted(i for test in folds for i in test) == list(range(len(real)))
        aucs.append(np.mean([fold_auc(test, group, cols) for group, test in enumerate(folds)]))
    assert abs(pooled - reference["pooled_auc"]) < 1e-12
    assert np.allclose(aucs, reference["partition_macro_auc"], atol=1e-12, rtol=0)
    assert abs(np.mean(aucs) - reference["mean_macro_auc"]) < 1e-12
    print(f"{key}: pooled={pooled:.6f}, video-held-out={np.mean(aucs):.6f}")

