# VoiceID From Scratch — Final Report (actual runs)

## Scope / constraints followed
- Project: `VoiceID_From_Scratch` (separate). No previous projects modified.
- No pretrained speech models/embeddings. No test-set tuning/selection. No fabricated metrics.
- Dataset: Google FLEURS `kn_in, hi_in, ta_in, te_in, mr_in` (official train/val/test preserved).
- Reused existing local HF cache; no unnecessary reinstalls/downloads.

## Data (measured)
- Corrected manifest: 17,413 distinct recordings, 61.159 hours, 16 kHz, 0 bad files, 0 cross-split MD5 duplicates.
- Splits (rec): train 12,341 / val 1,738 / test 3,334.
- Features: 52,738 5s segments. MFCC (52738,80) float32; Log-Mel (52738,128,497) float16. Train-only normalization.

## Optuna progress (final)
- Completed trials: **16/16** (8 Deep CNN + 8 CNN+BiLSTM+Attention). Current trial/epoch: none (finished).
- Best Optuna val macro-F1: Deep CNN **0.3162** (trial 2, params: lr=0.001557, dropout=0.3676, wd=3.49e-5, batch=16, n_blocks=4, base_filters=32). CNN+BiLSTM+Attention best **0.2169**.
- Optuna budget was limited (max 15 epochs, patience 4) and did **not** beat the original full-trained Deep CNN checkpoint (val macro-F1 0.3186).
- Artifacts: `experiments/optuna/*/trial_*/checkpoints/best_checkpoint.pt`, `results/metrics/optuna_results.json`, `optuna_run_log.txt`.

## Final model selection (by validation macro-F1 only)
- Selected final model: **Deep CNN (original full training checkpoint)**.
- Reason: highest validation macro-F1 among available valid checkpoints (0.3186). Test set was not used for selection.
- Checkpoint: `experiments/deep_cnn/checkpoints/best_checkpoint.pt`.

## Model comparison (final held-out test, recording-level aggregation; 3,334 test recordings)
| Model | Val best macro-F1 | Test Acc | Test Macro Precision | Test Macro Recall | Test Macro F1 | Balanced Acc | Top-2 Acc | Params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.1964 | 0.1875 | 0.1997 | 0.2274 | 0.1848 | 0.2274 | 0.3734 | 54,789 |
| Basic CNN | 0.1911 | 0.2037 | 0.1908 | 0.1756 | 0.1627 | 0.1756 | 0.4868 | 93,509 |
| Deep CNN (selected) | 0.3186 | 0.3293 | 0.3580 | 0.3751 | 0.3311 | 0.3751 | 0.4937 | 980,677 |
| CNN+BiLSTM | 0.2199 | 0.2406 | 0.2465 | 0.2634 | 0.2344 | 0.2634 | 0.4178 | 218,949 |
| CNN+BiLSTM+Attention | 0.2472 | 0.2744 | 0.2550 | 0.2957 | 0.2560 | 0.2957 | 0.4244 | 251,845 |

Source: `results/metrics/model_comparison.csv` and per-model `results/metrics/*_test_eval.json`.

## Class-imbalance investigation (validation only, completed)
- Compared baseline CE / class-weighted CE / balanced sampling for Deep CNN and CNN+BiLSTM+Attention (max 20 epochs, patience 5).
- Result (val macro-F1): Deep CNN baseline 0.2997, **class-weighted 0.3127 (best)**, balanced 0.3035. CNN+BiLSTM+Attention baseline 0.2453, **class-weighted 0.2663 (best)**, balanced 0.2607.
- Source: `results/metrics/imbalance_study.csv/json`.

## Novelty features (lightweight validation, no new training)
1. **Confidence-aware prediction** (`src/confidence.py`): validated on validation predictions (Deep CNN). Overall val segment acc 0.3233; confident (90.9%) acc 0.3363; ambiguous (9.1%) acc 0.1934. Threshold sweep saved in `results/metrics/novelty_validation.json`.
2. **Confusion-resolution hint** (`src/confidence.py`): functional example validated (Hindi vs Marathi ambiguous case returns hint). Real-val hint trigger count was 0 under current threshold/margin; heuristic only, does not override probabilities.
3. **Adaptive preprocessing** (`src/adaptive_preprocess.py`): functional test passed (silence trim reduced synthetic sample 64000->53280, normalization peak 1.0).

## Lightweight ablation (existing evidence, no retraining)
- Architecture ablation (test macro-F1): MLP 0.1848 < Basic CNN 0.1627 < CNN+BiLSTM 0.2344 < CNN+BiLSTM+Attention 0.2560 < Deep CNN 0.3311. Attention improved over plain CNN+BiLSTM (+0.0216 macro-F1).
- Imbalance ablation (val macro-F1): class-weighted CE gave best val macro-F1 for both tested models (see above).
- Optuna ablation: limited-budget tuning (16 trials) did not improve over original Deep CNN checkpoint.

## Dashboard
- `app/streamlit_app.py` compiles and Streamlit 1.68.0 is installed. It reads existing `results/metrics` and `results/graphs` artifacts.
- Not launched as a long-running server during this session; runtime smoke limited to compile/import environment check.

## Pending / not completed (documented)
- Apply class-weighted CE + Optuna-selected params to a final retrained Deep CNN and run one final test evaluation (not run; would require training).
- Data augmentation comparison (script ready; skipped per time budget).
- Full ablation with retraining / novelty ablation with retraining.
- Independent real-world recordings + evaluation.
- Full interactive dashboard user test.

## How to run inference (existing checkpoint)
`python scripts/predict_audio.py --audio path\to.wav --model deep_cnn`
