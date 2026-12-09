"""Reproduce the window-level gait comparison (Table 5, Figures 5-6 of the article).

Recomputes the three Doppler features of the 19 synthetic-walk windows from their
receiver-format ADC records, checks them against
gait_window_features.json, and prints the measured bounds, in-range counts, means and the
speed-independent ratios, the classifier AUC and its bootstrap interval reported in the article. Measured raw records are not shared; the
measured side uses the derived window features in gait_window_features.json.
"""
import json
from pathlib import Path

import numpy as np

import dt32

here = Path(__file__).resolve().parent
iq = here.parent / "synthetic_iq" / "gait_comparison"
data = json.loads((here / "gait_window_features.json").read_text(encoding="utf-8"))
F = data["feature_order"]
sets = {"measured_test": np.array(data["windows"]["measured_test"])}
for name in ("synthetic_walk",):
    adc = np.load(iq / f"{name}.npz")["adc_slot1"]
    feats = np.array([[dt32.human_features(x.astype(float))[f] for f in F] for x in adc])
    np.testing.assert_allclose(feats, data["windows"][name], rtol=0, atol=1e-6)
    sets[name] = feats

lo, hi = np.quantile(sets["measured_test"], [0.025, 0.975], axis=0)
ratio = {k: np.column_stack([v[:, 1] / v[:, 0], v[:, 2] / v[:, 0]]) for k, v in sets.items()}
rlo, rhi = np.quantile(ratio["measured_test"], [0.025, 0.975], axis=0)
c = 299792458.0
for k in sets:
    x, r = sets[k], ratio[k]
    inside = [int(((x[:, i] >= lo[i]) & (x[:, i] <= hi[i])).sum()) for i in range(3)]
    inside_r = [int(((r[:, j] >= rlo[j]) & (r[:, j] <= rhi[j])).sum()) for j in range(2)]
    fc = 24.125e9 if k == "measured_test" else 24.15e9
    print(f"{k:17s} n={len(x):2d} means(Hz)={np.round(x.mean(0), 1)} medians(Hz)={np.round(np.median(x, 0), 1)} in-range={inside} "
          f"ratio means={np.round(r.mean(0), 2)} ratio in-range={inside_r} "
          f"speed from mean centroid={x[:, 0].mean() * c / (2 * fc):.2f} m/s")
print("measured 2.5-97.5 % bounds (Hz):", np.round(lo, 1), np.round(hi, 1))
print("ratio bounds:", np.round(rlo, 2), np.round(rhi, 2))

def oof_scores(Xr, Xs, folds=5, seed=0):
    """Out-of-fold logistic-regression scores, with the same folds as dt32.domain_auc."""
    X = np.vstack([Xr, Xs]); y = np.r_[np.zeros(len(Xr)), np.ones(len(Xs))]
    rng = np.random.default_rng(seed)
    idx = np.r_[rng.permutation(np.where(y == 0)[0]), rng.permutation(np.where(y == 1)[0])]
    fold = np.empty(len(y), int)
    for cls in (0, 1):
        for j, i in enumerate([i for i in idx if y[i] == cls]):
            fold[i] = j % folds
    score = np.zeros(len(y))
    for k in range(folds):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        w, b = dt32._logreg((X[tr] - mu) / sd, y[tr])
        score[te] = (X[te] - mu) / sd @ w + b
    return y, score


# Classifier separability with all eleven features: measured s02 test rows (features.json)
# against the synthetic walk, five-fold logistic regression as in dt32.domain_auc.
public = json.loads((here / "features.json").read_text(encoding="utf-8"))
real = np.array([[r["features"][f] for f in dt32.FEATURES] for r in public if r["group"] == "s02_test"])
np.testing.assert_allclose(real[:, [dt32.FEATURES.index(f) for f in F]], sets["measured_test"], rtol=0, atol=1e-6)
for name in ("synthetic_walk",):
    adc = np.load(iq / f"{name}.npz")["adc_slot1"]
    sim = np.array([[dt32.human_features(x.astype(float))[f] for f in dt32.FEATURES] for x in adc])
    y, score = oof_scores(real, sim)
    auc = dt32._auc(y, score)
    assert abs(auc - dt32.domain_auc(real, sim)) < 1e-12
    # 95 % interval: stratified bootstrap of the out-of-fold scores (windows of one walk are not
    # independent and fall in different folds, so this interval is, if anything, too narrow)
    rng = np.random.default_rng(1)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    yb = np.r_[np.zeros(len(i0)), np.ones(len(i1))]
    bs = [dt32._auc(yb, np.r_[score[rng.choice(i0, len(i0))], score[rng.choice(i1, len(i1))]]) for _ in range(5000)]
    folds = [dt32.domain_auc(real, sim, seed=sd) for sd in range(200)]
    print(f"AUC, measured test vs {name}: {auc:.3f} (95 % bootstrap {np.quantile(bs, .025):.2f}-{np.quantile(bs, .975):.2f}; "
          f"200 fold assignments: median {np.median(folds):.3f}, range {min(folds):.3f}-{max(folds):.3f})")
