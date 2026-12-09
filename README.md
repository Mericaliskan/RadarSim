# RadarSim – Applied Sciences reproducibility data

Data and analysis scripts accompanying the manuscript

> M. N. Çalışkan, M. T. Büyükakkaşlar, Z. Gürkaş-Aydın, **"RadarSim: Physics-Based 24 GHz Human-Gait Micro-Doppler Simulation in Unreal Engine"**, submitted to *Applied Sciences* (MDPI), 2026.

With this package, readers can re-run the window-level gait comparison reported in the article, regenerate its features from the synthetic records, and inspect the numbers behind the verification tables and figures. Earlier gait analyses (classifier benchmarks over more source videos) are included as supplementary material. Only NumPy is required.

## What is and is not included

| Included | Not included |
|---|---|
| Receiver-format synthetic windows of the article's gait comparison (synthetic walk) | RadarSim source code, shaders, Unreal plugin and project assets. RadarSim is a proprietary commercial product of Mamtaş Bilişim A.Ş. |
| Window-level Doppler features of the 77 measured test windows, and per-file features F1–F11 of all 154 measured s02 recordings, with anonymous IDs | Raw measured I/Q recordings, walking videos and pose tracks derived from the videos (personal data of the participants) |
| Analysis code: feature extraction, receiver model and classifier (`benchmark/dt32.py`) and check scripts | Lossless dielectric sphere test (not part of the article) |
| Numerical results of the verification tests and figure data | |
| Supplementary: synthetic CW records and results of earlier gait benchmarks | |

Source-video names, file names and local paths have been replaced by anonymous labels.

## Results reported in the article

| Article item | Files | Script |
|---|---|---|
| Table 5, Figures 5–6: window-level gait comparison (synthetic walk, measured test windows); classifier AUC 0.937 with its bootstrap interval | `benchmark/gait_window_features.json`, `synthetic_iq/gait_comparison/*.npz`, `benchmark/features.json` | `benchmark/check_gait_comparison.py` |
| Sphere vs Mie (PEC and lossy dielectric) | `verification/pec_sphere_mie.json`, `verification/lossy_dielectric_sphere_mie.json` | – |
| Plate RCS vs CST (Figure 3) | `verification/plate_rcs_vs_cst.csv` | – |
| Rotating plate spectrograms (Figure 2) | `verification/rotating_plate_spectrogram_{hann,blackman}.npz` | – |
| Built-in mannequin FMCW spectrogram (Figure 4) | `verification/manny_walk_fmcw_spectrogram.npz` | – |
| IF phase convention | `verification/pec_if_example/` | `check_pec_if.py` |
| Multi-joint numerical sensitivity and runtime (Table 4) | `benchmark/unreal_diagnostics_results.json` | – |

## Layout

```
benchmark/
  dt32.py                              feature extraction (F1-F11), receiver model, logistic regression, AUC
  gait_window_features.json            article: Doppler features of the measured and synthetic-walk windows
  check_gait_comparison.py             article: reproduces Table 5, the AUC 0.937 and its bootstrap interval
  features.json                        154 measured rows (77 calibration, 77 test) + 146 archival synthetic rows*
  unreal_diagnostics_results.json      article: numerical sensitivity and timing of the multi-joint scene
  -- supplementary (earlier gait benchmarks, not reported in the current article) --
  chronological_auc.json               real-real chronological diagnostic
  d4_historical_gait.json              56 pooled historical synthetic windows, pooled AUC 0.977
  fold_calibrated_gait.json            source-video holdout with fold-specific receiver gains, AUC 0.970
  six_video_rate.json                  six additional videos at 30/60 Hz, mean AUC 0.864 / 0.851
  controlled_and_point_scatterer_runs.json  controlled CW runs, point-scatterer comparison and sweeps
  pose_backend.json                    matched MediaPipe vs GVHMR comparison
  cw_visibility_results.json           fixed-gain depth-map (visibility) sweep
  check_*.py                           scripts that reproduce these values
synthetic_iq/
  gait_comparison/synthetic_walk.npz   article: 19 receiver-format windows of the video-driven walk
  historical/record_1..7.npz           supplementary: 48 kHz CW signal, one record per earlier source video
  six_videos/video_N_{30,60}hz.npz     supplementary: 2.56 s excerpts of six additional videos
verification/
  pec_sphere_mie.json                  5 cm PEC sphere vs Mie series (three meshes)
  lossy_dielectric_sphere_mie.json     5 cm lossy dielectric sphere (eps_r = 19 - j17) vs Mie series
  plate_rcs_vs_cst.csv                 plate RCS vs CST over 81 angles (figure data)
  rotating_plate_spectrogram_{hann,blackman}.npz   rotating-plate spectrograms (figure data)
  manny_walk_fmcw_spectrogram.npz      built-in walking animation, FMCW spectrogram (figure data)
  pec_if_example/                      tiny-facet GPU I/Q vs analytic IF phase (check_pec_if.py)
```

\* The 146 synthetic rows in `features.json` are an archival collection; the scripts use only the measured rows from this file.

## Reproducing the values

```bash
pip install -r requirements.txt
cd benchmark
python check_gait_comparison.py        # article: Table 5, AUC 0.937 and its bootstrap interval
# supplementary analyses
python check_chronological_auc.py
python check_historical_gait_auc.py
python check_fold_calibrated_gait.py
python check_six_video_rate.py
python check_iq_to_auc.py              # regenerates the supplementary AUCs from synthetic_iq/ (a few minutes)
cd ../verification/pec_if_example
python check_pec_if.py                 # IF phase convention example
```

The scripts stop with an error if a recomputed value differs from the stored one.

## Data formats

- `synthetic_iq/gait_comparison/*.npz`: `adc_slot1` and `adc_slot2` (19 × 24,576 integer ADC samples at 48 kHz) of the synthetic walk, the synthetic record after the receiver model, in the same format as the measured files. The features use `adc_slot1`.
- `synthetic_iq/historical/*.npz` and `synthetic_iq/six_videos/*.npz`: `i` and `q` (float64, 48 kHz), the RadarSim CW output before the receiver model; `dt32.sim_to_files` applies the receiver model (gain, board response, noise and ADC).

## Measured data

The measured set (s02) contains 154 half-second recordings from a CDM324 24 GHz CW module, an analogue amplifier board and a 32-bit, 48 kHz ADC. The participants were two of the authors, who walked toward and away from the radar over 0–15 m. Sorted by time tag, the first 77 files set the receiver gain of the synthetic records and the last 77 form the test reference. Only derived features are shared.

## Notes

- Comments in `dt32.py` are partly in Turkish; function names and the feature list (`dt32.FEATURES`) are in English.
- AUC values describe how easily synthetic and measured windows are separated (0.5 = indistinguishable); they are not a classification result for an application.
- The synthetic windows come from one walk and are not independent observations.

## License

- Code (`*.py`): MIT License, see `LICENSE`.
- Data (all other files): Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA.md`.

## Contact

Corresponding author: M. Talha Büyükakkaşlar (talhaakkas@gmail.com).
