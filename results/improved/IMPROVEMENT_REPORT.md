# VoiceID Accuracy Improvement — Verified Results

Scope: preserved all 17,413 recordings, 52,738 segments, official splits, 5 scratch models/checkpoints, 6 imbalance runs, 16 Optuna trials, original metrics/graphs/docs. No downloads, no Optuna reruns, no deletion. Pretrained/fine-tuned results are kept separate from scratch-trained results.

## Phase 1 — Root cause verification (confirmed)
- Label mapping is consistent end-to-end: `['Kannada','Hindi','Tamil','Telugu','Marathi']` indices 0..4 in training (`src/training.py`), feature labels, evaluation (`scripts/evaluate_models.py`), and scratch inference (`scripts/predict_audio.py`). No alphabetical or manual-order mismatch remains.
- Earlier inference bugs were fixed before this phase: wrong mel parameters/log formula, per-sample normalization vs train-global normalization, wrong resampler, and experimental silence-trim/mean-normalize enabled by default. Scratch inference now matches training feature extraction (`src/features.extract_segment_features`) and train-global stats (`data/features/fleurs_features.npz`), peak amplitude normalization, and training resampler.
- Remaining scratch weakness is genuine model quality/bias, not a pipeline bug: Deep CNN test confusion matrix shows Hindi sink (Telugu→Hindi 166/472, Marathi→Hindi 582/1015). 50-recording validation diagnostic (10/lang): Deep CNN 14/50 correct.
- Validation-only temperature scaling (T=15.0) reduced overconfidence (ECE 0.542→0.052, mean confidence 0.894→0.322, accuracy unchanged 0.3516) but could not fix wrong class decisions.

## Phase 2/3 — Preserved scratch results and pretrained baselines

| Category | Model | Validation Acc | Validation Macro-F1 | Test Acc | Test Macro-F1 |
|---|---|---:|---:|---:|---:|
| Scratch (from scratch) | MLP | — | 0.1938 | 0.1875 | 0.1848 |
| Scratch (from scratch) | Basic CNN | — | 0.1751 | 0.2037 | 0.1627 |
| Scratch (from scratch) | **Deep CNN (best scratch)** | — | **0.3494** | **0.3293** | **0.3311** |
| Scratch (from scratch) | CNN+BiLSTM | — | 0.2299 | 0.2406 | 0.2344 |
| Scratch (from scratch) | CNN+BiLSTM+Attention | — | 0.2583 | 0.2744 | 0.2560 |
| Pretrained original (local, NOT scratch) | **facebook/mms-lid-126** | **0.9965** | **0.9964** | **0.9970** | **0.9968** |
| Pretrained repr. + trained head (NOT scratch) | XLS-R-300m frozen layer12 + 5-class MLP head | 0.5322 | 0.5286 | 0.5282 | 0.5267 |

Scratch validation macro-F1 computed from recording-level cached validation features (`results/metrics/calibration_validation.json`). Scratch test metrics preserved in `results/metrics/model_comparison.csv` (Deep CNN test accuracy 32.93%). Previous XLS-R linear head on cached layer12 features: validation accuracy 0.3936, macro-F1 0.3550.

### MMS-LID-126 validation detail (full official validation split, 1,738 recordings)
- `results/improved/mms_lid_validation_full.json`
- Accuracy 0.9965, macro precision 0.9969, macro recall 0.9959, macro F1 0.9964, balanced accuracy 0.9959.
- Confidence-aware validation (threshold 0.55 on normalized 5-target score): coverage 98.16%, accuracy within coverage 99.94% (1 error); remaining 1.84% returns Ambiguous/Uncertain.
- Language-code mapping verified from local `config.json`: `kan`=75, `hin`=16, `tam`=46, `tel`=23, `mar`=29. Overall top-1 code checked against target set; out-of-set top-1 flagged uncertain.

### MMS-LID-126 held-out test detail (official FLEURS test split, 3,334 recordings)
- `results/improved/mms_lid_test_full.json`
- Accuracy **0.9970**, macro precision **0.9974**, macro recall **0.9961**, macro F1 **0.9968**, balanced accuracy **0.9961**. Total errors: **10/3,334**.
- Confusion matrix (rows=true, cols=pred; [Kannada,Hindi,Tamil,Telugu,Marathi]):
  `[[837,1,0,0,0],[0,412,0,0,6],[0,0,591,0,0],[1,0,0,471,0],[1,0,0,1,1013]]`
- Per-language recall: Kannada 0.9988, Hindi 0.9856, Tamil 1.0000, Telugu 0.9979, Marathi 0.9980. Note: the original test split was inspected in earlier scratch experiments; final test evaluation here is used for reporting only, not model selection.

## Phase 4 — Focused targeted fine-tuning (executed)
Chosen pilot: frozen `facebook/wav2vec2-xls-r-300m` layer-12 pooled cached features (1024-d) + 5-class MLP head (256 hidden, dropout 0.3), train-only feature standardization, class-weighted CE, AdamW lr=1e-3, batch=128, early stopping on validation macro-F1, seed=42. No encoder weights modified; no scratch models overwritten.
- Stratified pilot (400/class = 2,000 train samples): best validation macro-F1 0.5085 at epoch 4; train loss 0.895→0.092; early stop epoch 8.
- Full training split (12,341 samples): best validation macro-F1 0.5286 at epoch 1 (val acc 0.5322); early stop epoch 6; ~0.6s/epoch on RTX 5060 Ti.
- Test (held-out, 3,334 recordings): accuracy 0.5282, macro precision 0.5335, macro recall 0.5694, macro F1 0.5267, balanced accuracy 0.5694.
- Checkpoint/history: `results/improved/xlsr_head_pilot/best_full_12341.pt`, `results.json`, `feature_stats.npz`.

**Decision:** Do not fine-tune MMS-LID-126 further. It already achieves 99.65% full validation accuracy/macro-F1 0.9964; replacing its 126-language head with a 5-class head would lose out-of-set rejection and cannot meaningfully improve ceiling validation performance. Fine-tuned XLS-R head (52.82% test) is retained as an additional comparison, not the default.

## Phase 7 — Real/demo diagnostics
- `Te.ogg` (user-reported Telugu, 3.57s): MMS-LID-126 → **Telugu** (overall top1 `tel` 0.536; normalized 5-target Telugu 0.848). Scratch Deep CNN (fixed+calibrated) → Hindi 0.383 (Ambiguous), raw 0.9998. Fine-tuned XLS-R head → Tamil 0.728 (wrong on this sample).
- Five built-in demo clips from FLEURS test split (`app/demo/*.wav`): MMS-LID-126 **5/5 correct** (Hindi 0.9999, Kannada 1.0, Marathi 0.9996, Tamil 1.0, Telugu 1.0). Fine-tuned XLS-R head 3/5; scratch Deep CNN 1/5.
- Results: `results/improved/demo_five_models.json`.

## Phase 8/9 — Novelty and dashboard
- Novelty features connected to all three modes: confidence-aware identification (threshold/margin + Ambiguous/Uncertain), similar-language confusion hint (heuristic review hint only, does not override predictions), adaptive audio preprocessing (OFF by default = training-consistent for scratch; ON optional). No accuracy improvement claimed for novelty features.
- Dashboard (`app/streamlit_app.py`) modes: Practical Detection Mode (default: local MMS-LID-126), Fine-tuned XLS-R Head, Research Mode (5 scratch models). Displays actual waveform, duration/quality, upload/demo/mic, language probabilities, confusion matrices/curves, imbalance/Optuna, diagnostics. AppTest smoke: all modes/pages load with zero exceptions.
- Run: `cd "C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"; python -m streamlit run "app\streamlit_app.py" --server.headless true --server.port 8501` → http://localhost:8501

## Remaining limitations
- Independent real-world recordings beyond `Te.ogg` / FLEURS demo clips were not available in the workspace; do not treat FLEURS demo clips as independent real-world evaluation.
- Verified checks actually run: local MMS full validation + full test; XLS-R fine-tuned pilot/full; AppTest all modal/pages; CPU MMS inference on `Te.ogg`; built-in demo 5/5 MMS; Te.ogg MMS/Scratch/XLS-R comparison. Browser click-through of microphone/upload not physically performed (code paths implemented).
- MMS-LID-126 is a pretrained 126-language model, not trained from scratch; it can label non-target languages and is flagged uncertain when overall top-1 is outside the five targets.
- Scratch research models remain weak (Deep CNN 32.93% test) and are preserved for academic comparison only.
