# VOICEID_VERIFICATION_REPORT.md

**Date:** 2026-12-25  
**Status:** Completed verification run (measured). Some criteria FAIL/PENDING.

## Hard constraints respected
- No pretrained models/features, no fine-tuning/transfer learning. Models trained from scratch (random init).
- No hardcoded predictions / no filename-based identification.
- No fabricated metrics. All numbers below come from saved evaluation outputs.
- Existing 5-language checkpoints/results preserved (`results/improved/selected_scratch_ensemble.json`, prior experiments/caches untouched).
- Training process was not interrupted/restarted/duplicated.

## Audit findings (why previous result was wrong)
- **English 0.0% previously:** active bundle was 5-language only (`selected_scratch_ensemble.json`, components ecapa_v4/ecapa_v1/se_combined, labels Kannada/Hindi/Tamil/Telugu/Marathi, no English output). Fixed by training 6-class model and generating 6-lang bundle (`selected_scratch_ensemble_6lang.json`).
- **Multilingual clip collapsed to one label:** previous inference was whole-utterance single-label only. Added windowed multilingual detector (`src/multilingual.py`, VAD + 4s windows/1s hop + smoothing + merge + confidence-aware rejection). Detector still fails multilingual accuracy targets (see below).
- **Code-switched training supervision:** not implemented in v6 training (single-language utterances only).

## 6-language training (actual)
- Cache: `data/features/ecapa_six/manifest_cache.json` (31609 rec, 29,812,596 frames, 80-mel CMVN, 16k/25ms/10ms, test excluded). English = FLEURS en_us train/val only.
- Model: ECAPA-TDNN from scratch (`num_classes=6`, 3,469,742 params), AdamW, AMP, balanced batches, sqrt class weights, noise augmentation (white/pink/brown/low-rumble/hiss, babble-like modulated noise, reverberation-like smearing, gain/offset/freq tilt, narrowband hum) + SpecAugment/speed perturb.
- Run: `experiments/ecapa_tdnn_scratch/v6_sixlang/`, 40 max epochs, patience 12, early stop epoch 35, total 55.9 min. Best val macro-F1 0.85197 (epoch 23). No test used during training/selection.
- Bundle: `results/improved/selected_scratch_ensemble_6lang.json` (validation-only bias calibration). Validation macro-F1 after bias: 0.8801.
- **Estimated training speed:** ~76–124s/epoch observed (avg ~96s/epoch), 35 epochs = 55.9 min on RTX 5060 Ti.

## Dataset manifest / split audit

| Language | Train rec/hrs | Extra_train rec/hrs | Val rec/hrs | Held-out test rec | Source |
|---|---:|---:|---:|---:|---|
| Kannada | 2283 / 8.2800 | 2486 / 5.0024 | 368 / 1.3002 | 838 | FLEURS + Kathbath |
| Hindi | 2120 / 6.6557 | 3552 / 5.0014 | 239 / 0.7125 | 418 | FLEURS + Kathbath |
| Tamil | 2367 / 8.6784 | 3017 / 5.0013 | 377 / 1.2548 | 591 | FLEURS + Kathbath |
| Telugu | 2302 / 7.9164 | 2713 / 5.0004 | 311 / 0.8941 | 472 | FLEURS + Kathbath |
| Marathi | 3269 / 11.9487 | 2766 / 5.0005 | 443 / 1.5617 | 1015 | FLEURS + Kathbath |
| English | 2602 / 7.4908 | 0 / 0.0000 | 394 / 1.0459 | 647 | FLEURS en_us |

Evidence: `results/verification/sixlang_dataset_audit.csv`, `data/features/ecapa_six/manifest_cache.json`.

## Criterion 1 — Single-language identification (6 languages, held-out FLEURS test)
- **Overall accuracy:** 0.8777 (3493/3981 correct)
- **Macro precision:** 0.8887
- **Macro recall:** 0.8712
- **Macro F1:** 0.8790
- **Per-language (recall / precision, n):** Kannada 0.887 / 0.841 (838); Hindi 0.778 / 0.890 (418); Tamil 0.909 / 0.921 (591); Telugu 0.837 / 0.890 (472); Marathi 0.864 / 0.820 (1015); English 0.954 / 0.970 (647)
- **Confusion matrix (rows=true, cols=pred, order K/H/Ta/Te/M/E):** [[743,2,13,23,57,0],[8,325,4,5,73,3],[31,3,537,11,5,4],[24,3,10,395,30,10],[77,31,19,9,877,2],[0,1,0,1,28,617]]
- **Main confusions:** Marathi->Kannada (77), Hindi->Marathi (73), Kannada->Marathi (57), Tamil->Kannada (31).
- Evidence: `results/verification/single_language_test.json`, `results/verification/single_language_predictions.csv`.

## Criterion 3 — Short speech segment classification (held-out test crops, 30/lang)
| Duration | Accuracy | Macro F1 | n |
|---:|---:|---:|---:|
| 1s | 0.4500 | 0.4531 | 180 |
| 2s | 0.6167 | 0.6148 | 180 |
| 3s | 0.7500 | 0.7465 | 180 |
| 5s | 0.8111 | 0.8144 | 180 |
| 10s | 0.8667 | 0.8669 | 180 |

- Minimum reliable duration (>=80% macro-F1 in this eval): **~5 seconds**.
- Evidence: `results/verification/short_duration.json`.

## Criterion 4 — Code-switched speech training
- **Not implemented.** v6 training used single-language utterances only; no code-switched segment/frame supervision, no synthetic code-switched training examples.
- Multilingual handling is inference-time windowing only.
- Evidence: training command/log (`experiments/ecapa_tdnn_scratch/v6_sixlang/`), `scripts/train_ecapa.py`.

## Criterion 5 — Multilingual temporal detection
- Detector implemented: VAD speech/silence, 4s windows / 1s hop, per-window class probs, 5-window smoothing + min-run suppression, merge adjacent same-language, confidence-aware rejection, no forced single label when multiple confident languages detected.
- Synthetic held-out evaluation (48 clips: 30 pairs covering all 15 language pairs incl. required English pairs, 6 triples incl. Kannada+Hindi+English, 12 single-language controls; segments from held-out FLEURS test audio):
  - Exact-set accuracy overall: **0.2083** (multilingual only 0.2778)
  - Segment-level accuracy overall: **0.4340** (pair 0.5833, triple 0.3889, single 0.0833 by this strict segment-midpoint metric)
  - Boundary accuracy: **0.4524** of true switch points within 0.5s of a predicted label change
  - False language detections: multilingual clips 0.3611, single-language clips 1.0 (singles still get spurious extra labels from window-level confusions)
- **Interpretation:** timeline bugs fixed (non-overlapping segments, duration accounting consistent: total_speech_sec == sum of speech segment durations, <= total duration). Detection still far below 80% target; v7 segment model did not improve exact-set accuracy (0.1458 vs 0.2083) and was not used for routing (v6 kept).
- Evidence: `src/multilingual.py`, `results/verification/multilingual_eval.json`, `results/verification/multilingual_eval_rows.csv`.

## Criterion 6 — Noise robustness (held-out, synthetic noise, 30 clips/lang)
| SNR | Accuracy (avg over noise types) |
|---:|---:|
| clean | 0.8667 |
| 20 dB | 0.8322 |
| 10 dB | 0.7367 |
| 5 dB | 0.6533 |
| 0 dB | 0.5644 |

- Noise types: white, pink, babble-like, traffic-like, fan-like. Reverberation/mic variation included in training augmentation but not separately benchmarked here.
- Degrades with noise; below 80% at <=10 dB. No claim of robustness beyond measured numbers.
- Evidence: `results/verification/noise_robustness.json`, `results/verification/noise_robustness_rows.csv`.

## Criterion 7 — Unknown-language / non-speech rejection (limited)
- Synthetic rejection test (silence/white noise/pink noise/tones/very short): **rejection rate 1.0** (45/45), false accept 0.0.
- Limitation: no real unsupported-language speech samples, no real music dataset, no real environmental clips tested. Result is limited to synthetic/non-speech cases.
- Evidence: `results/verification/unknown_rejection.json`.

## Criterion 8 — Website functionality
- Updated dashboard (`app/streamlit_app.py`, `app/services/backend.py`): 6-language labels, upload, mic record, playback, waveform, single-language detection, multilingual detection page, timestamped segments, timeline, language distribution, noise/SNR indicator, confidence-aware output, adaptive preprocessing toggle, segment details, prediction history, genuine result display.
- AppTest: all pages including Multilingual Detection rendered with no exceptions (smoke). 
- Browser: localhost:8502 loaded and Multilingual Detection page rendered.
- Functional backend checks: Hindi demo -> Hindi 0.7846; silence/noise rejected; mixed clip returned segmented/ambiguous output.
- **Pending manual:** physical microphone interaction in real browser session, end-to-end upload in browser after 6-lang bundle (server restarted after fixes), responsive visual QA.
- Evidence: `tmp_inspect/smoke_app.py` run output (no exceptions), browser snapshots during session.

## Mandatory real-world diagnostic (AUD-20261221-WA0006.wav)
- File: `C:\Users\PowerX\Downloads\AUD-20261221-WA0006.wav` (15.808s). Confirmed languages (user): Kannada, Hindi, English. Not used for training/tuning.
- Whole-utterance: **Telugu 0.601** (wrong for confirmed set).
- Multilingual detector (non-overlapping timeline after bug fix): status Single language; detected [Telugu]. Segments: 0.0-1.0 Silence/Noise, 1.0-4.0 Ambiguous/Unknown (0.433), 4.0-10.0 Telugu (0.771), 10.0-11.0 Hindi (0.616), 11.0-12.0 Ambiguous/Unknown (0.456), 12.0-15.808 Telugu (0.667). Total speech accounted 14.808s (no overlap). **Did not reliably detect confirmed Kannada/Hindi/English set.**
- Evidence: `results/verification/aud_20261221_wa0006_diagnostic.json`.

## Acceptance criteria table

| Acceptance criterion | Expected result | Actual measured result | Evidence file | PASS / FAIL / PENDING |
|---|---|---|---|---|
| Single-language identification | Verified across six languages; >=80% acc/macro-F1 | Acc 0.8777, Macro-F1 0.8790 (FLEURS held-out test, 3981 clips, 6 langs). Hindi weakest recall 0.778. | `results/verification/single_language_test.json` | PASS (>=80% target met) |
| Six-language training | Actual six-class trained model | 6-class ECAPA checkpoint + 6-lang cache/bundle confirmed; English train/val/test present. Dashboard now supports 6-lang bundle. | `data/features/ecapa_six/manifest_cache.json`, `results/verification/sixlang_dataset_audit.csv`, `results/improved/selected_scratch_ensemble_6lang.json` | PASS |
| Short speech classification | Duration-wise evaluation | 1s F1 0.453, 2s 0.615, 3s 0.746, 5s 0.814, 10s 0.867. Reliable >=80% around 5s+. | `results/verification/short_duration.json` | PARTIAL (PASS at 5s+, FAIL at 1–3s) |
| Code-switched speech training | Verified multilingual supervision | No code-switched segment/frame supervision in training; single-language training only. | `scripts/train_ecapa.py`, training logs | FAIL |
| Multilingual temporal detection | Accurate timestamped detection | Exact-set 0.2083 overall (multilingual 0.2778), segment acc 0.4340, boundary ok 0.4524; fails 80% target. AUD diagnostic missed confirmed Kannada/Hindi/English set. | `results/verification/multilingual_eval.json`, `results/verification/aud_20261221_wa0006_diagnostic.json` | FAIL |
| Noise robustness | SNR-wise evaluation | Clean 0.867, 20dB 0.832, 10dB 0.737, 5dB 0.653, 0dB 0.564. | `results/verification/noise_robustness.json` | PARTIAL (degrades; <80% at <=10dB) |
| Unknown-language rejection | Verified rejection performance | Synthetic non-speech rejection 1.0 (45/45), false accept 0.0; no real unsupported-language speech/music evaluation. | `results/verification/unknown_rejection.json` | PENDING (limited evidence) |
| Website functionality | Actual functional testing | AppTest + browser load + backend functional checks passed; 6-lang UI/multilingual page present. Physical mic/manual browser E2E still pending. | `app/streamlit_app.py`, `app/services/backend.py`, smoke/browser checks | PENDING (partial) |
