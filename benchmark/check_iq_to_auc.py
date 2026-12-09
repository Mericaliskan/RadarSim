"""Regenerate the gait features from the shared synthetic I/Q records and reproduce the main AUCs.

Steps: synthetic CW signal (48 kHz, in-phase channel) -> receiver model in dt32.sim_to_files (gain, board
response, noise, ADC) -> 512 ms windows -> F1-F11 -> logistic-regression AUC against the measured s02 test rows.
Checks: pooled AUC 0.977, fold-calibrated source-video-held-out AUC 0.970, six-video means 0.864 / 0.851.
Runtime: a few minutes with NumPy only.
"""
import json
from pathlib import Path

import numpy as np

import dt32

here = Path(__file__).resolve().parent
iq = here.parent / "synthetic_iq"
read = lambda name: json.loads((here / name).read_text(encoding="utf-8"))
public = read("features.json")
historical = read("d4_historical_gait.json")
fold_ref = read("fold_calibrated_gait.json")
six = read("six_video_rate.json")
rows = {r["id"]: r["features"] for r in public}
real = np.array([[rows[i][k] for k in dt32.FEATURES] for i in historical["real_test_ids"]])


def features(signal, gain, seed):
    return np.array([[f[k] for k in dt32.FEATURES]
                     for f in (dt32.human_features(a) for a, _ in dt32.sim_to_files(signal, gain, seed=seed))])


# Historical runs: seven source videos, 56 complete windows
records = []
for path in sorted(iq.glob("historical/record_*.npz"), key=lambda p: int(p.stem.split("_")[1])):
    z = np.load(path)
    records.append((int(z["video_group"]), int(z["receiver_seed"]), z["i"]))
assert sorted(g for g, _, _ in records) == list(range(7))
calibration = [r["features"]["std_75_500_db"] for r in public if r["group"] == "s02_calibration"]
noise = np.median([dt32.band_std(dt32.synth(seed=500 + j)[0].astype(float)) for j in range(16)])
target = np.sqrt(np.median(10 ** (np.array(calibration) / 20)) ** 2 - noise ** 2)
band = {g: dt32.target_band_std(x) for g, _, x in records}
gain = target / np.median(np.concatenate(list(band.values())))
assert abs(gain / historical["pooled_receiver_gain"] - 1) < 1e-12
pooled = {g: features(x, gain, s) for g, s, x in records}
for g in range(7):
    ref = [r["features"] for r in historical["synthetic"] if r["video_group"] == g]
    np.testing.assert_allclose(pooled[g], ref, rtol=1e-9, atol=1e-9)
auc_pooled = dt32.domain_auc(real, np.concatenate([pooled[g] for g in range(7)]))
print(f"Historical pooled AUC (56 windows): {auc_pooled:.3f}")

# Fold-calibrated source-video holdout: the receiver gain is re-estimated without the held-out video
cols = historical["results"]["all"]["columns_zero_based"]
fold_features = {}
for fold in fold_ref["folds"]:
    held = fold["held"]
    g_fold = target / np.median(np.concatenate([band[g] for g in range(7) if g != held]))
    assert abs(g_fold / fold["gain"] - 1) < 1e-12
    fold_features[held] = {g: features(x, g_fold, s) for g, s, x in records}
    for g in range(7):
        np.testing.assert_allclose(fold_features[held][g], fold["synthetic_by_group"][str(g)], rtol=1e-9, atol=1e-9)
scores = []
for partition in fold_ref["partitions"]:
    for held, idx in enumerate(partition["real_test_row_indices"]):
        f = fold_features[held]
        keep = np.ones(len(real), dtype=bool)
        keep[idx] = False
        sim_train = np.concatenate([f[g] for g in range(7) if g != held])
        train = np.vstack([real[keep], sim_train])[:, cols]
        test = np.vstack([real[idx], f[held]])[:, cols]
        mean, sd = train.mean(0), train.std(0) + 1e-12
        w, b = dt32._logreg((train - mean) / sd, np.repeat([0, 1], [keep.sum(), len(sim_train)]))
        scores.append(dt32._auc(np.repeat([0, 1], [len(idx), len(f[held])]), (test - mean) / sd @ w + b))
assert abs(np.mean(scores) - fold_ref["results"]["all"]["mean"]) < 1e-12
print(f"Source-video-held-out AUC (fold-calibrated, 10 partitions): {np.mean(scores):.3f}")

# Six additional videos at 30 and 60 Hz animation import
real6 = np.array([[rows[i][k] for k in dt32.FEATURES] for i in six["real_test_ids"]])
for rate in ("30", "60"):
    sim_train = np.concatenate([np.array(v) for v in six["development_training_features"][rate].values()])
    aucs = []
    for name in six["videos"]:
        z = np.load(iq / "six_videos" / f"{name}_{rate}hz.npz")
        f = features(z["i"], float(z["receiver_gain"]), int(z["receiver_seed"]))
        np.testing.assert_allclose(f, six["videos"][name][rate]["features"], rtol=1e-9, atol=1e-9)
        s = []
        for idx in six["real_folds"]:
            keep = np.ones(len(real6), dtype=bool)
            keep[idx] = False
            train = np.vstack([real6[keep], sim_train])
            mean, sd = train.mean(0), train.std(0) + 1e-12
            w, b = dt32._logreg((train - mean) / sd, np.repeat([0, 1], [keep.sum(), len(sim_train)]))
            test = np.vstack([real6[idx], f])
            s.append(dt32._auc(np.repeat([0, 1], [len(idx), len(f)]), (test - mean) / sd @ w + b))
        aucs.append(np.mean(s))
    assert abs(np.mean(aucs) - six["mean_auc"][rate]) < 1e-12
    print(f"Six videos, {rate} Hz animation: mean AUC {np.mean(aucs):.3f}")
print("All checks passed.")
