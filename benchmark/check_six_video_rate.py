"""Reproduce the six-video animation-rate AUCs (mean 0.864 at 30 Hz, 0.851 at 60 Hz) from feature tables."""
import json
from pathlib import Path

import numpy as np

import dt32

root = Path(__file__).resolve().parent
data = json.loads((root / "six_video_rate.json").read_text(encoding="utf-8"))
rows = {r["id"]: r["features"] for r in json.loads((root / "features.json").read_text(encoding="utf-8"))}
assert data["feature_order"] == dt32.FEATURES
real = np.array([[rows[i][k] for k in dt32.FEATURES] for i in data["real_test_ids"]])

for rate in ("30", "60"):
    sim_train = np.concatenate([np.array(v) for v in data["development_training_features"][rate].values()])
    aucs = []
    for name, video in data["videos"].items():
        test_sim = np.array(video[rate]["features"])
        scores = []
        for idx in data["real_folds"]:
            keep = np.ones(len(real), dtype=bool)
            keep[idx] = False
            train = np.vstack([real[keep], sim_train])
            mean, sd = train.mean(0), train.std(0) + 1e-12
            w, b = dt32._logreg((train - mean) / sd, np.repeat([0, 1], [keep.sum(), len(sim_train)]))
            test = np.vstack([real[idx], test_sim])
            scores.append(dt32._auc(np.repeat([0, 1], [len(idx), len(test_sim)]), (test - mean) / sd @ w + b))
        assert abs(np.mean(scores) - video[rate]["auc"]) < 1e-12, (name, rate)
        aucs.append(np.mean(scores))
    assert abs(np.mean(aucs) - data["mean_auc"][rate]) < 1e-12
    print(f"{rate} Hz: mean AUC over six videos = {np.mean(aucs):.3f} (range {min(aucs):.3f}-{max(aucs):.3f})")
