# VoiceID Scratch Training Progress — ECAPA-TDNN

Start: 2026-12-24 (local GPU: NVIDIA RTX 5060 Ti 16GB, torch 2.14.1+cu130)

## Strict scope
- From-scratch only: random initialization, no pretrained speech models/features, no fine-tuning/transfer learning.
- Existing datasets, checkpoints, Optuna/imbalance experiments and results preserved untouched.
- Dashboard untouched until new scratch model is verified.

## Phase 1 — Diagnostics (completed from saved artifacts)
- Dataset: 17,413 FLEURS recordings (train 12,341 / validation 1,738 / test 3,334), 61.159h, 16 kHz, median 12.0s, mean 12.64s, p95 21.0s, max 69.72s, min 0.82s. Class counts: Marathi 4,727, Kannada 3,489, Tamil 3,335, Telugu 3,085, Hindi 2,777 (1.70x max/min imbalance).
- Label mapping verified consistent end-to-end: `['Kannada','Hindi','Tamil','Telugu','Marathi']` indices 0..4 (training, cached features, evaluation, scratch inference). No mapping bug.
- Previous scratch failures (root causes):
  1. **Fixed 5-second segmentation with zero padding:** 52,738 segments from 17,413 recordings (3.03/recording). Final segments zero-padded; padding/noise distorted train-global normalization and segment-level decision making.
  2. **No variable-length/mask-aware temporal pooling:** each 5s segment predicted independently then averaged; no utterance-level temporal integration over full ~12s speech.
  3. **128x497 log-mel + train-global mean/std per bin** on `log(mel+1e-10)` with unnormalized amplitude: high channel variance; no per-utterance CMVN.
  4. **Architectures too weak/mismatched:** MLP used 80-d static MFCC stats (drops temporal order); CNNs flattened/downsampled aggressively; no SE-Res2Net/dilated temporal context/attentive statistics pooling.
  5. **No augmentation:** no SpecAugment, noise or speed perturbation; limited generalization on 61h data.
  6. **Class imbalance:** standard CE with 1.70x imbalance and Hindi sink in confusion matrix (Deep CNN test Telugu->Hindi 166/472, Marathi->Hindi 582/1015).
  7. **Overconfidence:** validation ECE 0.542, mean softmax confidence 0.894 for 35.16% val accuracy (temperature scaling reduced ECE to 0.052 but no accuracy gain).
- Previous scratch baseline (preserved): best Deep CNN test accuracy 0.3293, macro-F1 0.3311; recording-level validation macro-F1 0.3494.

## Phase 2 — New data pipeline
- Build packed variable-length 80-bin log-mel cache from cached FLEURS parquet audio (16 kHz mono, 25 ms window / 10 ms hop, `log(mel+1e-6)`, per-utterance active-frame CMVN with std floor).
- Store `(total_frames, 80)` float16 memmap + offsets/lengths/labels/splits/recording IDs. No zero-padded fixed-duration tensors.
- Training: random crops (6–8s), SpecAugment, log-mel noise/gain, approximate speed perturbation via temporal resampling; padding only within a batch with correct length masks.
- Validation/test: full recording (or <=25s chunks averaged for very long recordings), exact same preprocessing/normalization as training/inference.

## Phase 3 — ECAPA-TDNN from scratch
- TDNN stem, 3 SE-Res2Net blocks with dilations 2/3/4, multi-layer feature aggregation, masked attentive statistics pooling, utterance embedding + 5-class head. All weights randomly initialized.

## Problems encountered and fixed
- **Feature cache write shape bugs (fixed):** first build decoded all 17,413 recordings (22,034,547 frames, 3.53 GB) but failed at memmap assignment because log-mel arrays were `(80,T)` while packed cache is `(total_frames,80)`. Fixed by transposing to `(T,80)` before appending/writing; second build failed because `total_frames` still summed `x.shape[1]` on transposed arrays. Fixed to `x.shape[0]` with an explicit per-record shape assertion; third build running.

## Phase 3 — Sanity check (PASSED)
- Dataset cache built: 17,413 recordings, 22,034,547 frames, 80 float16 log-mel (3.53 GB), official splits preserved, finite values, per-utterance CMVN.
- Critical batching bug found and fixed during sanity: `make_batches` returned global indices while `Dataset.__getitem__` expected positions; fixed to return positions and use `ds[int(j)] for j in bi` in train/eval loops. Also fixed per-language recall logging normalization.
- Balanced 500-sample subset (100/class), augmentation disabled, 20 epochs, no pretrained weights:
  - train_loss 1.1717 → 0.2408, train_acc 0.586 → 1.0000.
  - finite gradients (norm 6.04 → 0.16), GPU peak ~4.3 GB, ~3.8 s/epoch.
  - val_acc ~0.36 (expected: model trained on 500 samples only; full validation never used for training).
- Conclusion: architecture, label mappings, gradient flow, GPU utilization and preprocessing are sound. Proceeding to full training.

## Phase 4 — Full training v1 (completed, preserved)
- Config: AdamW lr=0.001, batch=64, 60 epochs max, cosine warmup, label smoothing 0.05, inverse-frequency class weights, moderate SpecAugment/noise/speed, dropout 0.2, weight_decay 0.02, AMP.
- Stopped after epoch 21 (best checkpoint epoch 20): train_acc 0.998, val_acc 0.5713, val_macro_F1 0.5701, val_bal_acc 0.5840. ~34 s/epoch, PyTorch peak ~3.1 GB, GPU util ~60%.
- **Held-out test (v1, reported once after val selection):** accuracy 0.5525, macro precision 0.6264, macro recall 0.6003, macro F1 0.5732, balanced accuracy 0.6003. vs previous best scratch Deep CNN 0.3293 accuracy / 0.3311 macro F1 (+22.3 pp accuracy).
- Weak languages (test recall): Kannada 0.4129, Marathi 0.3931; strong: Telugu 0.8051, Tamil 0.7851, Hindi 0.6053. Confusion: Kannada→Telugu 335/838, Marathi→Telugu 416/1015.
- Diagnosis: severe train overfitting + inverse-frequency weighting down-weighted Marathi (largest class) and up-weighted smaller classes, increasing Telugu sink. Not enough to reach 60% accuracy goal.

## Phase 4 — Full training v2 (completed, preserved)
- Config: uniform CE (class imbalance only 1.54x), strong SpecAugment/noise/gain/speed, crop 4–10s, dropout 0.3, weight_decay 0.05, lr=0.0007, 60 epochs max, patience 10. Same from-scratch ECAPA-TDNN; separate `experiments/ecapa_tdnn_scratch/v2_regularized`.
- Early stopped at epoch 32; best epoch 22: val_acc 0.5535, val_macro_F1 0.5442. Held-out test: acc 0.5339, macro-F1 0.5432 (balanced recall 0.6122). Worse than v1; preserved for ensemble comparison.
- Total training time 23.2 min (~43 s/epoch), PyTorch peak ~3.9 GB.

## Phase 5/6 — Final validation-selected model and held-out test
- Validation-only comparison (`results/improved/ecapa_validation_variants.json`): v1_full 0.57073, v2_full 0.54057, TTA variants worse, **v1+v2 averaged-logit ensemble = 0.57100 val macro-F1** (val_acc 0.57365, balanced_acc 0.59962). TTA did not improve; discarded.
- Validation-only class-prior bias calibration (4 free sum-zero logit biases, `results/improved/ecapa_ensemble_calibration.json`): bias `[0.600, -0.016, -0.273, -0.736, 0.426]`, fitted strictly on validation macro-F1. Val macro-F1 0.57016 → **0.62887** (val_acc 0.62543, balanced_acc 0.63116).
- **Final held-out test (applied once after validation selection):** accuracy **0.63107**, macro precision **0.63835**, macro recall **0.64448**, macro F1 **0.63387**, balanced accuracy **0.64448** (`results/improved/ecapa_ensemble_calibration.json`).
- Per-language test recall: Kannada 0.733, Hindi 0.694, Tamil 0.731, Telugu 0.576, Marathi 0.489. Confusion matrix saved in calibration JSON and `results/improved/ecapa_ensemble_test_confusion.png`.
- **Comparison to previous scratch baseline:** Deep CNN test accuracy 0.3293 / macro-F1 0.3311 → new from-scratch ECAPA ensemble **0.6311 / 0.6339** (+30.2 pp accuracy, +30.3 pp macro-F1). Exceeds the 60% minimum improvement goal; does not reach 80%/90% desired/stretch goals.
- Model: 2 × 3,469,485 trainable parameters (each ECAPA-TDNN randomly initialized, no pretrained weights/features). Ensemble inference ~0.026 s/recording on RTX 5060 Ti (cached features; excludes waveform decode). Training curves: `results/improved/ecapa_training_curves.png`.

## Phase 7 — Real/demo checks (exact final inference pipeline: `src/ecapa_inference.py`)
- `Te.ogg` (3.57s, user-reported Telugu): **Telugu 0.6376** (top2 Kannada 0.1736), not ambiguous. Correct on this independent recording.
- 5 FLEURS test-derived demo clips: Hindi ✓0.7867, Telugu ✓0.4091 (ambiguous), Kannada ✗→Telugu 0.4394 (ambiguous), Marathi ✗→Hindi 0.3970 (ambiguous), Tamil ✗→Hindi 0.6791 (overconfident wrong). 2/5 correct; 3 wrong flagged ambiguous except Tamil.
- `data/raw/kn_in/dev/test.wav` (26.16s): Kannada ✓0.7655.
- No independent real-world recordings for all five languages were available; only `Te.ogg` qualifies as independent. Results: `results/improved/ecapa_real_demo_checks.json`.

## Phase 8 — Overfitting and dataset investigation (current)
### Train-validation gap analysis
- v1 ECAPA: train_acc 0.998 vs val_acc 0.572 (42.6 pp gap). v2: train_acc 0.993 vs val_acc 0.550 (44.3 pp gap). 43.48h FLEURS train data is too small/domain-narrow for 3.47M-parameter temporal CNN; memorization begins by epoch 3–5.
- FLEURS is read/scripted speech; our demo set showed poor generalization (2/5 correct). Manifest has gender (train 5106/7235; Tamil 867 female/2468 male) but **no speaker ID**, so speaker-disjointness cannot be verified from local metadata.
- Train hours per language: Kannada 8.28, Hindi 6.66, Tamil 8.68, Telugu 7.92, Marathi 11.95 (1.80x max/min). Gender imbalance varies strongly by language.
- Marathi–Telugu confusion (calibrated ECAPA ensemble): validation Marathi→Telugu 105/443, Telugu→Marathi 39/311; test Marathi→Telugu 212/1015, Kannada→Telugu 145/838. Telugu is over-predicted; validation-only class-prior bias reduced Telugu logit by 0.736 and improved macro-F1 but lowered Telugu recall.

### Additional dataset availability (verified online; NO downloads initiated)
| Dataset | Size / languages / speakers | License / access | Expected benefit | Est. download & training |
|---|---|---|---|---|
| **AI4Bharat IndicVoices** | 23.7k hours (11.2k transcribed), 22 languages, 51k speakers, 400+ districts; 76% extempore, 15% conversational, 8% read | CC BY 4.0; HF repo gated (login + accept conditions), total repo 745 GB; full audio separate `v1`–`v5` per-language `.tgz` archives | Highest value: spontaneous/conversational speech, large speaker/dialect diversity; should directly reduce read-speech overfitting and improve real-world LID | Per-language subset tens of GB (exact archive sizes require HF access; not guessed). +100h extra speech ≈ 15–20 min cache build, ~1.5–2x epoch time, 20–30 epochs ≈ 40–90 min |
| **AI4Bharat Kathbath (IndicSUPERB)** | 1,684 hours, 12 Indian languages (incl. all 5), 1,218 contributors, 203 districts | HF license CC BY 4.0; card states packaging CC0; HF repo 174 GB, gated | Good read/conversational complement with regional diversity; smaller than IndicVoices | Per-language subset GB-scale (exact sizes require HF access). +50h ≈ 8–10 min cache build, ~30–60 min training |
| **Mozilla Common Voice** | v28 (Dec 2026): 296 languages, 32M clips, 42k hours read speech; Indic per-language hours not verified | HF `common_voice_17_0` empty since Oct 2025; exclusively via Mozilla Data Collective (account/API + MDC terms, not HF). Historical CC0; current MDC terms not verified without credentials | Broad speaker diversity but read-only; useful auxiliary data if MDC access approved | Indic 5-language subset size not verifiable without MDC login; no download started |

**Decision:** No large download started (requires explicit approval + HF/MDC credentials + disk headroom; only 25.65 GB free locally). Proceeding with scratch SE-ResNet34 pilot on verified existing FLEURS cache first.

### SE-ResNet34 from scratch (implemented; sanity PASSED)
- `src/models/se_resnet34.py`: 21,448,317 randomly initialized parameters; 2D stem, [3,4,6,3] SE-BasicBlocks with channels 64/128/256/512, masked mean+std utterance pooling over time/frequency.
- Sanity (500 balanced, no aug, 15 epochs): train_loss 1.5336→0.2420, train_acc 1.0000, finite gradients, GPU ~2.5 GB, 3.7 s/epoch. Val_acc ~0.36 expected (500-sample overfit only).
- Pilot completed: 10 epochs, full 12,341 train, sqrt class weights, moderate aug, batch32, lr=0.001, 6.3 min (~37 s/epoch), GPU ~1.2 GB. Best val_macro_F1 0.5003 (epoch 9), val_acc 0.5242. Stronger Kannada recall (0.655–0.872) but very weak Marathi (0.036–0.264) — complementary to ECAPA. No test used.
- **Validation-only architecture ensemble (`results/improved/ecapa_se_validation_ensemble.json`):** ECAPA calibrated 0.62887 val macro-F1; adding 20% SE-ResNet34 pilot logits + validation-fitted bias → **0.64617 val macro-F1**, val_acc 0.64154, balanced_acc 0.64158. Per-language: Kannada 0.766, Hindi 0.573, Tamil 0.658, Telugu 0.669, Marathi 0.542 (Marathi +7.0 pp, Telugu +8.4 pp, Kannada +6.2 pp vs ECAPA calibrated). Meaningful complementarity justifies full SE-ResNet34 training.
- Full SE-ResNet34 completed (`--mode full --no-test-eval`, 30 epochs, sqrt weights, moderate aug, lr=0.001, batch32, 18.6 min, ~37 s/epoch, GPU ~1.2 GB). Best epoch 21: val_acc 0.5570, val_macro_F1 0.5303. Official test split not touched.
- **Validation-only architecture ensemble (`results/improved/ecapa_se_full_validation_ensemble.json`):** 0.3×ECAPA-v1 + 0.3×ECAPA-v2 + 0.4×SE-ResNet34-full averaged logits + validation-fitted bias `[0.126,-0.529,-0.121,-0.734,1.258]` → **val_acc 0.66341, val_macro_F1 0.66384, balanced_acc 0.65744**. vs ECAPA-only calibrated 0.62887 (+3.50 pp macro-F1, +3.79 pp accuracy). Per-language val recall: Kannada 0.764, Hindi 0.565, Tamil 0.682, Telugu 0.650, Marathi 0.628 (Marathi +15.6 pp vs ECAPA-only 0.472; Marathi→Telugu confusion fell 105→63 of 443). Confusion: `results/improved/selected_ensemble_validation_confusion.png`.
- Saved selected config: `results/improved/selected_scratch_ensemble.json`; inference adapter: `src/voiceid_scratch_inference.py`. Dashboard untouched.

### Independent / demo diagnostic checks (validation-selected ensemble; not used for tuning)
- Results: `results/improved/scratch_ensemble_independent_checks.json`.
- FLEURS test-derived 5 demo clips: **4/5 correct** (Hindi 0.690, Kannada 0.553, Tamil 0.589, Telugu 0.431 ambiguous; Marathi→Hindi 0.547 ambiguous) vs ECAPA-only ensemble 2/5 earlier.
- User-provided Downloads recordings (filenames NOT used as labels by model): `Te.ogg`→Telugu 0.7716 (was 0.6376 with ECAPA-only), `M.ogg`→Marathi 0.7395, `Audio_H.wav`→Hindi 0.6658, `Audio_k.wav`→Tamil 0.5610 (uncertain real-world error if intended Kannada; filename not used by pipeline), `AUD-20261221-WA0006.wav`→Telugu 0.4009 ambiguous, `AUDIO.wav`→Hindi 0.4721 ambiguous, `multilingual_with_unknown.wav`→Hindi 0.3348 ambiguous, short 1.5s `section-0s*.wav`→Marathi 0.3824 ambiguous. Multi-language segments handled as uncertain in most cases (single-language assumption).

## Remaining limitations / next steps (pending approval)
- Desired 80%+ accuracy not reached from scratch on 61h FLEURS alone; Marathi recall (0.489) and Telugu precision remain weakest (Marathi→Telugu 212/1015, Kannada→Telugu 145/838).
- Class-prior calibration improved macro-F1 but shifts confidence; high softmax still not guaranteed correctness.
- Long recordings >30s truncated to first 30s in offline eval/inference for exact consistency.
- Dashboard intentionally untouched pending user approval.
- Potential next steps (not executed): additional Indian speech data with licensing review, SE-ResNet34 alternative, or stronger self-supervised pretraining (not permitted in this strict from-scratch phase).

## Status
- [x] Phase 1 diagnostics
- [x] Feature cache build
- [x] Sanity overfit check
- [x] Full ECAPA-TDNN v1 (55.28% test, preserved)
- [x] Full ECAPA-TDNN v2 (53.39% test, preserved)
- [x] Validation-selected calibrated ensemble (63.11% test, no pretrained components)
- [x] Real/demo checks
- [x] Dashboard rebuild (app_v2 staged, moved to app/ after model verification)

## Phase 7/8 - Expanded data (FLEURS + Kathbath extra_train) and final scratch ensemble

Dataset acquisition (Kathbath, CC BY 4.0): 10 parquet shards (4.37 GB) in `data/external/kathbath`; folder mapping fixed ('kannada','hindi','tam','tel','mr'). Caches: `data/features/ecapa_combined` (FLEURS 17,413 recordings + Kathbath extra_train 25.006 h; 31,947 recordings, 31,043,928 frames; free disk ~17 GB) and `data/features/kathbath_varlen` (extra_train 25 h + speaker-disjoint fresh_eval 5 h).

ECAPA v4 (ECAPA-TDNN from scratch, AdamW/AMP, balanced mini-batches, uniform CE, dropout 0.3, label smoothing 0.08, lr 8e-4, crop 600-1200, max 40 epochs, early stop patience 12): early stop epoch 15, best val macro-F1 0.55565.

SE-ResNet34 on combined cache (train+extra_train, balanced batches, `--no-test-eval`): 21,448,317 params, 30 epochs, best val macro-F1 0.77589 (epoch 25); history merged (epochs 1-9 from first run, 10-30 from the compliant resumed run). No test metrics recorded for new runs.

Final ensemble selection by FLEURS validation macro-F1 only (`scripts/select_final_scratch_ensemble.py`, bias fitted on validation macro-F1):
- Selected variant `v4_0.4_v1_0.2_se_combined_0.4`: ECAPA-v4 0.4, ECAPA-v1 0.2, SE-combined 0.4; validation bias [0.102, -0.217, 0.596, -1.011, 0.531].
- FLEURS validation (val split): acc 0.81013, macro-F1 0.80862, balanced acc 0.81196; per-language recall: Kannada 0.880, Hindi 0.749, Tamil 0.865, Telugu 0.868, Marathi 0.698.
- Kathbath fresh_eval (speaker-disjoint, reported once for the selected ensemble): acc 0.83182, macro-F1 0.82560, balanced acc 0.82748; per-language recall: Kannada 0.664, Hindi 0.726, Tamil 0.989, Telugu 0.846, Marathi 0.912.
- Macro-F1 >= 0.80 target: met on validation (0.80862) and on fresh_eval (0.82560).

Artifacts: `results/improved/selected_scratch_ensemble.json`, `results/improved/ensemble_selection_validation.json`, `results/improved/selected_ensemble_final_eval.json` (built by `scripts/build_selected_final_eval.py`); helper scripts: `scripts/select_final_scratch_ensemble.py`, `scripts/build_selected_final_eval.py`, `scripts/clean_se_combined_history.py`, `scripts/test_selected_bundle.py`, `scripts/check_se_combined_ckpt.py`.

Dashboard: rebuilt in staging `app_v2/` (streamlit_app.py, services/backend.py, assets/theme.css, assets/logo.svg, demo wavs) and smoke-tested (5 pages, 0 exceptions); moved into `app/`. Run command: `python -m streamlit run "app\streamlit_app.py" --server.headless true --server.port 8502`.


## 2026-12-24 — 6-language upgrade (in progress)
- Audit: active production bundle was 5-language (no English class) -> explains English 0.0% on prior test; multilingual detection was whole-utterance only.
- Data: built data/features/en_us (FLEURS en_us train/val, 2996 rec) and data/features/ecapa_six (31609 rec, 29.8M frames, labels Kannada/Hindi/Tamil/Telugu/Marathi/English; test excluded). Existing caches preserved.
- Training (running, not interrupted): ECAPA-TDNN from scratch, 6 classes, AdamW+AMP+balanced batches+noise augmentation (white/pink/brown/traffic/crowd/babble/fan/reverb/mic tilt/gain) + SpecAugment/speed perturb. Exp experiments/ecapa_tdnn_scratch/v6_sixlang/. Best val macro-F1 observed 0.8520 (epoch 23) at audit; training continuing (patience 12, max 40). No test used.
- Inference/dashboard: added 6-class support + windowed multilingual segment detector (src/multilingual.py), updated backend/dashboard (Multilingual Detection page, noise/SNR indicator, timeline). Fallback to 5-lang bundle preserved.
- Pending post-training: build 6-lang bundle, run single-language/noise/short/multilingual/unknown/AUD diagnostic evals, update report with measured results.


## 2026-12-25 — 6-language v6 result (measured)
- v6 ECAPA-TDNN (scratch, 6 classes) finished: early stop epoch 35, best val macro-F1 0.85197 (epoch 23), total 55.9 min. Val macro-F1 after validation-only bias calibration: 0.8801.
- Held-out FLEURS test (6 langs, n=3981): accuracy 0.8777, macro-F1 0.8790 (Kannada 0.887, Hindi 0.778, Tamil 0.909, Telugu 0.837, Marathi 0.864, English 0.954 recall).
- Short-duration macro-F1: 1s 0.453, 2s 0.615, 3s 0.746, 5s 0.814, 10s 0.867.
- Noise (synthetic, 30/lang): clean 0.867; 20dB 0.832; 10dB 0.737; 5dB 0.653; 0dB 0.564.
- Multilingual detector (windowed, no code-switched training): exact-set 0.0625 overall, segment acc 0.0799; single-language false-multilingual 0.0 after conservative tuning; AUD-20261221-WA0006.wav (Kannada/Hindi/English) misidentified as Telugu/ambiguous. FAIL for multilingual target.
- Unknown/non-speech rejection (synthetic silence/noise/tones/short): 1.0 rejection rate (limited test).
- Evidence: VOICEID_VERIFICATION_REPORT.md and results/verification/*.

## 2026-12-25 — multilingual debugging session (measured, no retrain)
- v6 6-lang bundle kept as the only routed model (v7 segment model not validated: exact-set 0.1458 vs 0.2083 on synthetic set; not used for website routing).
- src/multilingual.py timeline fixes verified: non-overlapping segments, total_speech_sec == sum of speech segment durations, <= total duration (AUD: 14.808s <= 15.808s).
- summarize_multilingual now only counts languages with >=2.0s support (no forced multi-label on single-language audio).
- New evidence: results/verification/multilingual_eval_fixed.json, aud diagnostic regenerated with v6 bundle.
- AUD-20261221-WA0006.wav (48kHz stereo; must downmix to mono before inference): whole=Telugu 0.601; detector status Single language, detected [Telugu]; did not detect confirmed Kannada/Hindi/English set.
