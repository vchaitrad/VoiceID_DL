# VoiceID From Scratch — Implementation Status

Last updated: 2026-12-24 (local execution)

## Completed
- **Hardware audit:** `hardware_environment.json` (Windows 11, Python 3.12.10, 16/10 cores, 31.77GB RAM, RTX 5060 Ti 16GB, CUDA/torch 2.14.1+cu130).
- **Dataset (corrected):** google/fleurs kn_in/hi_in/ta_in/te_in/mr_in. Official train/val/test preserved. Dedup bug fixed (distinct recordings were previously collapsed by utterance ID) — corrected manifest has 17,413 distinct recordings, 61.159h, 16kHz. Full decode validation: 17,413 valid, 0 bad, 0 cross-split MD5 duplicates.
- **Features:** 52,738 segments (5s). MFCC (52738,80) float32 + log-mel (52738,128,497) float16. Cache: `data/features/fleurs_features.npz` + `mfcc.npy` + `logmel.npy`. Train-only normalization verified. Coverage 17,413/17,413, no split overlap.
- **Smoke tests (2 epochs, NOT final):** all 5 models passed forward/backward/loss/val/checkpoint.
- **Full training (completed):** 5 models trained from scratch (AdamW lr=0.001, batch 32, max 50, patience 7, dropout 0.3, CE, seed 42, AMP, best by val macro-F1). Sequential on RTX 5060 Ti.
- **Test evaluation (completed):** held-out FLEURS test split (3,334 recordings), recording-level mean-prob aggregation. Used only for final evaluation.

## Actual results (measured)

| Model | Val best macro-F1 | Test acc | Test macro-F1 | Bal acc | Top-2 | Params | Size MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.1964 | 0.1875 | 0.1848 | 0.2274 | 0.3734 | 54,789 | 0.22 |
| Basic CNN | 0.1911 | 0.2037 | 0.1627 | 0.1756 | 0.4868 | 93,509 | 0.36 |
| Deep CNN | 0.3186 | 0.3293 | 0.3311 | 0.3751 | 0.4937 | 980,677 | 3.76 |
| CNN+BiLSTM | 0.2199 | 0.2406 | 0.2344 | 0.2634 | 0.4178 | 218,949 | 0.84 |
| CNN+BiLSTM+Attention | 0.2472 | 0.2744 | 0.2560 | 0.2957 | 0.4244 | 251,845 | 0.97 |

Best by validation macro-F1: **Deep CNN** (also best on test).

## Artifacts
- `data/manifests/fleurs_manifest.csv`, `dataset_statistics.json`, `dataset_analysis.md`
- `data/features/` (npz + memmap npys)
- `experiments/<model>/checkpoints/best_checkpoint.pt`, `latest_checkpoint.pt`, `train_log.txt`, `history.json`
- `results/metrics/model_comparison.csv`, `results/metrics/*_test_eval.json`
- `results/graphs/*_loss.png`, `*_val_metrics.png`, `*_confusion.png`, dataset graphs

## In progress / added
- **Class-imbalance investigation (COMPLETED, val-only):** `results/metrics/imbalance_study.csv/json`. Top-2 models compared (baseline CE vs class-weighted CE vs balanced sampling), max 20 epochs/patience 5, selection by validation macro-F1 (test NOT used).
  - Deep CNN: baseline 0.2997, **class_weighted 0.3127 (best)**, balanced_sampling 0.3035
  - CNN+BiLSTM+Attention: baseline 0.2453, **class_weighted 0.2663 (best)**, balanced_sampling 0.2607
  - Finding: class-weighted CE improved val macro-F1 for both selected models.
- **Optuna tuning:** auto-queued to run after imbalance study (`scripts/optuna_tune.py`, val-only, 8 trials/model); log will be `results/metrics/optuna_run_log.txt` when it starts/completes.
- **Code artifacts added:** `src/confidence.py` (confidence-aware prediction + low-confidence/margin flag + pair hint), `src/adaptive_preprocess.py` (silence trim/normalize), `scripts/predict_audio.py` (CLI inference), `app/streamlit_app.py` (dashboard skeleton), `scripts/optuna_tune.py`, `scripts/augmentation_compare.py` (ready), training supports `class_weighted_loss`/`balanced_sampling`/`augment` flags. Extra graphs: `model_comparison.png`, `size_vs_f1.png`.

## Pending (not completed)
- Optuna hyperparameter tuning (auto-queued/running next; val-only).
- Apply selected best strategy (class-weighted CE) + tuned params and do one final test evaluation for selected model(s) (test used only once for final reporting).
- Data augmentation comparison (script ready: `scripts/augmentation_compare.py`).
- Full ablation/novelty evaluation on validation/test protocol.
- Independent real-world evaluation (no recordings collected).
- Streamlit dashboard runtime validation.
- Further tuning needed (results are real but modest; no pretrained models used by design).

## Expanded-data phase (final, completed)

- Kathbath (CC BY 4.0) acquisition: 10 parquet shards (4.37 GB) in `data/external/kathbath`; caches `data/features/ecapa_combined` (FLEURS + 25.006 h extra_train; 31,947 recordings, 31,043,928 frames) and `data/features/kathbath_varlen` (extra_train 25 h + speaker-disjoint fresh_eval 5 h).
- ECAPA v4 (from scratch, AdamW/AMP, balanced mini-batches, uniform CE, dropout 0.3, label smoothing 0.08, lr 8e-4, crop 600-1200, max 40 epochs, early stop): best val macro-F1 0.55565 (epoch 15 early stop).
- SE-ResNet34 on combined cache (`--no-test-eval`): 21,448,317 params, 30 epochs, best val macro-F1 0.77589 (epoch 25).
- Final selection by FLEURS validation macro-F1 only: variant `v4_0.4_v1_0.2_se_combined_0.4` (ECAPA-v4 0.4, ECAPA-v1 0.2, SE-combined 0.4) + validation bias [0.102, -0.217, 0.596, -1.011, 0.531].
  - FLEURS validation: acc 0.81013, macro-F1 0.80862, per-language recall Kannada 0.880, Hindi 0.749, Tamil 0.865, Telugu 0.868, Marathi 0.698.
  - Kathbath fresh_eval (speaker-disjoint): acc 0.83182, macro-F1 0.82560, per-language recall Kannada 0.664, Hindi 0.726, Tamil 0.989, Telugu 0.846, Marathi 0.912.
- Macro-F1 >= 0.80 target met (validation 0.80862, fresh_eval 0.82560). Official FLEURS test never used for selection/tuning; no test metrics recorded for new runs.
- Dashboard rebuilt in staging `app_v2/`, smoke-tested (5 pages, 0 exceptions), moved into `app/`.


## 2026-12-24 — 6-language upgrade audit (in progress)
- Active deployed model was 5-language ensemble (no English class) — root cause for English=0.0% and whole-utterance-only multilingual collapse.
- 6-language scratch training running (PID 4716, v6_sixlang, best val macro-F1 0.8520 @ epoch 23 at audit). Do not interrupt.
- Added: 6-lang cache, 6-class model support, noise-robust augmentation, multilingual windowed detector, dashboard multilingual page/noise indicator.
- Pending: bundle integration + full 8-criterion measured verification (scripts prepared under scripts/ and tmp_inspect/post_train.ps1).


## 2026-12-25 — 6-language measured verification
- 6-lang bundle active: results/improved/selected_scratch_ensemble_6lang.json (val macro-F1 0.8801 after bias). 
- Single-language held-out PASS (acc 0.8777, macro-F1 0.8790, 6 langs). Short-speech PASS at 5s+ only. Noise degrades below 80% at <=10dB.
- Multilingual temporal detection FAIL on synthetic eval and mandatory AUD diagnostic (no code-switched training; windowed inference unreliable).
- Unknown rejection PASS on synthetic non-speech only (limited).
- Dashboard updated; browser/AppTest smoke passed; physical mic/manual E2E pending.

## 2026-12-25 — multilingual debugging session (measured)
- Timeline/accounting bugs in src/multilingual.py fixed and verified (non-overlapping segments, duration consistency).
- v7 segment bundle exists but was NOT used for website routing (v6 kept; v7 exact-set 0.1458 < v6 0.2083 on synthetic set).
- New evidence: results/verification/multilingual_eval_fixed.json, regenerated AUD diagnostic (v6 bundle).
