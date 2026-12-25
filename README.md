<div align="center">

# VoiceID

### Confidence-Aware Spoken Language Identification Using Deep Learning

*Scratch-trained speech intelligence for multilingual environments*

**Kannada (ಕನ್ನಡ) · Hindi (हिन्दी) · Tamil (தமிழ்) · Telugu (తెలుగు) · Marathi (मराठी) · English**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-scratch--trained-ee4c2c)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-87.77%25-brightgreen)
![Macro F1](https://img.shields.io/badge/Macro%20F1-87.90%25-brightgreen)

<img src="docs/assets/screenshots/landing-page.png" alt="VoiceID landing page" width="850">

</div>

> **Project status (measured):** The final 6-language ECAPA-TDNN v6 scratch model achieves **87.77% accuracy** and **87.90% macro F1** on the held-out FLEURS test set (3,981 recordings). Multilingual/code-switched detection is **experimental** and does not yet meet the 80% target (see [Limitations](#limitations-and-future-scope)).

---

## Table of Contents

- [Introduction](#introduction)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Scope and Applications](#scope-and-applications)
- [Dataset](#dataset)
- [System Architecture](#system-architecture)
- [Preprocessing and Features](#preprocessing-and-features)
- [Models](#models)
- [Final Model](#final-model-ecapa-tdnn-v6)
- [Training and Tuning](#training-and-tuning)
- [Results](#results)
- [Robustness](#robustness)
- [Multilingual Detection](#multilingual-detection)
- [Contributions](#contributions)
- [Web Application](#web-application)
- [Installation](#installation-and-execution)
- [Project Structure](#project-structure)
- [Limitations](#limitations-and-future-scope)
- [References](#references-and-acknowledgements)

---

## Introduction

Spoken Language Identification (LID) determines **which language** is being spoken in an audio recording. It does not transcribe or translate. Many speech systems need this step before they can transcribe, route, index or assist.

India's linguistic diversity makes the problem useful and challenging: strong regional accents, shared phonetic patterns and frequent language switching. Background noise, microphone quality, clip duration and silence also degrade predictions.

VoiceID is **scratch-trained**: weights are randomly initialized and trained from project data, with no pretrained encoders, pretrained feature extractors, transfer learning or fine-tuning.

## Problem Statement

Real-world recordings vary in duration, speaker, channel quality, noise and language similarity. A practical system must learn language-specific acoustic representations, handle uncertainty, expose confidence and support interpretable analysis. This project builds a confidence-aware LID system for six languages, evaluated on clean, short and noisy audio, with an experimental extension for multilingual segment detection.

## Objectives

- Train deep learning models from random initialization.
- Learn acoustic representations from log-Mel/MFCC features.
- Compare MLP, CNN, CNN+BiLSTM, attention, SE-ResNet34 and ECAPA-TDNN architectures.
- Compare pretrained and scratch-trained approaches (historical reference only).
- Improve generalization with additional speech data.
- Provide optional adaptive preprocessing (silence trimming, normalization).
- Reject uncertain predictions using confidence and top-2 margin.
- Investigate multilingual speech-region detection.
- Evaluate under different duration and noise conditions.
- Deploy the selected model as a web application.

## Scope and Applications

| Language | Native script | Code | Family |
|---|---|---|---|
| Kannada | ಕನ್ನಡ | KN | Dravidian |
| Hindi | हिन्दी | HI | Indo-Aryan |
| Tamil | தமிழ் | TA | Dravidian |
| Telugu | తెలుగు | TE | Dravidian |
| Marathi | मराठी | MR | Indo-Aryan |
| English | English | EN | Germanic |

**Implemented:** single-language classification, audio upload and demo inference, confidence-aware output, adaptive preprocessing toggle, audio diagnostics, and experimental multilingual detection with timestamps.

**Out of scope:** unrestricted code-switching, speech-to-text, translation, speaker identification.

**Potential applications** (not claims of real-world use): traveller assistance, announcement analysis, multilingual customer support, call routing, tagging of educational and media audio, ASR language-pack selection, regional-language accessibility.

## Dataset

| Dataset | Role |
|---|---|
| [Google FLEURS](https://huggingface.co/datasets/google/fleurs) | Primary dataset, official train/validation/test splits |
| [AI4Bharat Kathbath](https://huggingface.co/datasets/ai4bharat/kathbath) | Additional Indian speech (`extra_train`) |

All audio is processed as 16 kHz mono.

### 6-language data (v6)

| Language | Train (rec / hrs) | Extra train (rec / hrs) | Val (rec / hrs) | Test (rec) | Source |
|---|---|---|---|---|---|
| Kannada | 2283 / 8.28 | 2486 / 5.00 | 368 / 1.30 | 838 | FLEURS + Kathbath |
| Hindi | 2120 / 6.66 | 3552 / 5.00 | 239 / 0.71 | 418 | FLEURS + Kathbath |
| Tamil | 2367 / 8.68 | 3017 / 5.00 | 377 / 1.25 | 591 | FLEURS + Kathbath |
| Telugu | 2302 / 7.92 | 2713 / 5.00 | 311 / 0.89 | 472 | FLEURS + Kathbath |
| Marathi | 3269 / 11.95 | 2766 / 5.00 | 443 / 1.56 | 1015 | FLEURS + Kathbath |
| English | 2602 / 7.49 | 0 / 0.00 | 394 / 1.05 | 647 | FLEURS en_us |

**Totals:** 35,590 recordings = 29,477 training (14,943 FLEURS + 14,534 Kathbath) + 2,132 validation + 3,981 test. Training audio: **76.04 hours**.

The earlier 5-language FLEURS-only baseline used 17,413 recordings (61.159 hours): train 12,341, val 1,738, test 3,334. Its results are reported separately.

| Language distribution | Hours per language |
|---|---|
| ![Language distribution](results/graphs/graph_language_distribution.png) | ![Hours per language](results/graphs/graph_hours_per_language.png) |
| **Split distribution** | **Duration distribution** |
| ![Split distribution](results/graphs/graph_split_distribution.png) | ![Duration distribution](results/graphs/graph_duration_distribution.png) |

> Speaker-disjointness is not fully verified (no speaker-ID field in the local FLEURS manifest). No claim of zero data leakage is made beyond the recorded split and manifest/cache checks. Indian-accented English coverage is limited.

## System Architecture

```mermaid
flowchart LR
    A[Audio upload / mic] --> B[Decode]
    B --> C[Resample 16 kHz mono]
    C --> D[Quality assessment]
    D --> E{Adaptive preprocessing?}
    E -- Off --> F[Evaluation-style waveform]
    E -- On --> G[Trim silence + normalize]
    F --> H{Mode}
    G --> H
    H -- Single --> I[Log-Mel + CMVN]
    H -- Multilingual --> J[VAD / fixed windows]
    J --> K[Per-segment Log-Mel]
    I --> L[ECAPA-TDNN v6]
    K --> L
    L --> M[Probabilities + bias calibration]
    M --> N[Confidence-aware decision]
    N --> O[Language / ambiguous]
    N --> P[Timestamped timeline]
    O --> Q[Dashboard + history]
    P --> Q
```

## Preprocessing and Features

1. Decode with `soundfile` (`librosa` fallback).
2. Average channels to mono and resample to 16 kHz.
3. Optional silence trimming and waveform normalization; VAD for multilingual mode.
4. STFT, 80-bin Mel filter bank, log compression `log(mel + 1e-6)`.
5. Per-utterance CMVN (std floor 0.5).

| Setting | Value |
|---|---|
| Sampling rate | 16 kHz |
| Frame / hop | 25 ms (`n_fft=400`) / 10 ms (`hop=160`) |
| Mel bins | 80 |
| Input shape | Variable-length `(80, T)`, masked |
| Maximum length | 3000 frames (~30 s) |

Early baselines used MFCC statistics (MLP) and a `log(mel + 1e-10)` variant.

## Models

```mermaid
flowchart TD
    A[1. Pretrained references: XLS-R, MMS-LID] --> B[2. Scratch baselines]
    B --> C[3. Optuna + imbalance study]
    C --> D[4. ECAPA-TDNN, SE-ResNet34]
    D --> E[5. Data expansion, 6-language v6]
    E --> F[6. Multilingual experiments v6, v7, v8]
    F --> G[7. Final selection + web app]
```

| Model | Input | Architecture | Parameters |
|---|---|---|---|
| MLP | 80-dim MFCC statistics | 80 → 256 → 128 → 5 | 54,789 |
| Basic CNN | Log-Mel (1,128,497) | 2 conv blocks (32, 64) + classifier | 93,509 |
| Deep CNN | Log-Mel (1,128,497) | 4 conv blocks (32–256) + classifier | 980,677 |
| CNN + BiLSTM | Log-Mel (1,128,497) | 3 conv blocks + BiLSTM(128) | 218,949 |
| CNN + BiLSTM + Attention | Log-Mel (1,128,497) | Above + attention pooling | 251,845 |
| SE-ResNet34 | Log-Mel (1,80,T) | SE blocks [3,4,6,3], masked mean+std pooling | 21,448,317 |
| **ECAPA-TDNN v6** | Log-Mel (80,T) | SE-Res2Net + attentive statistics pooling | 3,469,742 |

<details>
<summary><b>Experimental segment models (not deployed)</b></summary>

- **ECAPA-TDNN v7 (segment-trained):** did not improve on v6 (synthetic exact-set 14.58% vs 20.83%).
- **Temporal CNN-BiLSTM v8:** 3 Conv1d layers + 2-layer BiLSTM(192) + masked mean+std pooling. Exact-set 8.33%, segment accuracy 31.6% on 48 clips.

</details>

## Final Model: ECAPA-TDNN v6

**Why ECAPA-TDNN:** it handles variable-length speech with masked pooling, models time with dilated SE-Res2Net blocks and attentive statistics pooling, and gave the best 6-language result.

```text
Log-Mel (80, T)
  → Conv1d(80→384, k=5) + BN + ReLU
  → 3 × SE-Res2Net blocks (384 ch, scale 8, dilations 2/3/4)
  → Concat (1152) → Conv1d 1×1 + BN + ReLU
  → Attentive statistics pooling (2304)
  → BN → Linear(2304→256) → BN
  → Dropout(0.2) → Linear(256→6)
  → Softmax + class-prior bias → confidence/margin check
```

| Item | Value |
|---|---|
| Initialization | Random, no pretrained weights |
| Trainable parameters | 3,469,742 |
| Output classes | 6 |
| Epochs | 35 of 40 (early stop), best at 23 |
| Best val macro-F1 | 0.8520 (0.8801 after bias calibration) |
| GPU | NVIDIA RTX 5060 Ti (16 GB) |
| Bundle | `results/improved/selected_scratch_ensemble_6lang.json` |
| Checkpoint | `experiments/ecapa_tdnn_scratch/v6_sixlang/checkpoints/best_checkpoint.pt` |

## Training and Tuning

| Model family | Optimizer / LR | Batch | Stopping |
|---|---|---|---|
| MLP, CNN, Deep CNN | Adam, 1e-3 | 64 | 30 epochs, patience 8 |
| BiLSTM models | Adam, 5e-4 | 64 (32 with attention) | 30 epochs, patience 8 |
| SE-ResNet34 | AdamW, 1e-3 | 32 | max 30, best at 21 |
| ECAPA v6 | AdamW, 8e-4 with warmup/decay | Balanced | max 40, patience 12 |

**Regularization:** dropout, weight decay, SpecAugment, noise/gain and speed perturbation, sqrt class weights, early stopping on validation macro-F1. The test set was not used for ECAPA v6 selection.

**Hyperparameter search** (early 5-language baselines only):

- 16 Optuna trials. Best validation macro-F1: Deep CNN 0.3162, CNN+BiLSTM+Attention 0.2169. Neither beat the fully trained Deep CNN (0.3186).
- Imbalance study, Deep CNN: baseline 0.2997, class-weighted 0.3127, balanced sampling 0.3035.
- Imbalance study, CNN+BiLSTM+Attention: baseline 0.2453, class-weighted 0.2663, balanced sampling 0.2607.

The large gains came from fixing evaluation/inference issues, speech-specific architectures and more data.

### ECAPA v6 training curves

| Loss | Accuracy |
|---|---|
| ![Loss](docs/assets/graphs/ecapa_v6_loss.png) | ![Accuracy](docs/assets/graphs/ecapa_v6_accuracy.png) |
| **Macro F1** | **Learning rate** |
| ![Macro F1](docs/assets/graphs/ecapa_v6_macro_f1.png) | ![Learning rate](docs/assets/graphs/ecapa_v6_lr.png) |

<details>
<summary><b>Baseline training curves</b></summary>

| Model | Loss | Accuracy / F1 |
|---|---|---|
| MLP | ![](docs/assets/graphs/mlp_loss.png) | ![](docs/assets/graphs/mlp_metrics.png) |
| Basic CNN | ![](docs/assets/graphs/basic_cnn_loss.png) | ![](docs/assets/graphs/basic_cnn_metrics.png) |
| Deep CNN | ![](docs/assets/graphs/deep_cnn_loss.png) | ![](docs/assets/graphs/deep_cnn_metrics.png) |
| CNN + BiLSTM | ![](docs/assets/graphs/cnn_bilstm_loss.png) | ![](docs/assets/graphs/cnn_bilstm_metrics.png) |
| CNN + BiLSTM + Attention | ![](docs/assets/graphs/cnn_bilstm_attention_loss.png) | ![](docs/assets/graphs/cnn_bilstm_attention_metrics.png) |

</details>

## Results

### Held-out test (6 languages, 3,981 recordings)

| Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|
| **87.77%** (3493/3981) | 88.87% | 87.12% | **87.90%** |

| Language | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Kannada | 84.14% | 88.66% | 86.35% | 838 |
| Hindi | 89.04% | 77.75% | 83.01% | 418 |
| Tamil | 92.11% | 90.86% | 91.48% | 591 |
| Telugu | 88.96% | 83.69% | 86.25% | 472 |
| Marathi | 81.96% | 86.40% | 84.12% | 1015 |
| English | 97.01% | 95.36% | 96.18% | 647 |

**Main confusions:** Marathi→Kannada (77), Hindi→Marathi (73), Kannada→Marathi (57), Tamil→Kannada (31), Marathi→Hindi (31).

| Per-language metrics | Normalized confusion matrix |
|---|---|
| ![Per-language metrics](docs/assets/graphs/ecapa_v6_per_language_metrics.png) | ![Confusion matrix](docs/assets/graphs/ecapa_v6_confusion_matrix_normalized.png) |

### Scratch baselines (5 languages, held-out test)

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| MLP | 18.75% | 19.97% | 22.74% | 18.48% |
| Basic CNN | 20.37% | 19.08% | 17.56% | 16.27% |
| Deep CNN | 32.93% | 35.80% | 37.51% | 33.11% |
| CNN + BiLSTM | 24.06% | 24.65% | 26.34% | 23.44% |
| CNN + BiLSTM + Attention | 27.44% | 25.50% | 29.57% | 25.60% |

### Progression

Datasets and configurations differ, so this is not a controlled architecture comparison.

| Stage | Data | Result |
|---|---|---|
| ECAPA v1 | 5-lang FLEURS | Test acc 55.25%, F1 57.32% |
| ECAPA v2 | 5-lang FLEURS | Test acc 53.39%, F1 54.32% |
| Calibrated ECAPA ensemble | 5-lang FLEURS | Test acc 63.11%, F1 63.39% |
| ECAPA + SE ensemble | 5-lang + Kathbath | Val F1 80.86%, fresh-eval F1 82.56% |
| **ECAPA-TDNN v6** | 6-lang + Kathbath | **Test acc 87.77%, F1 87.90%** |

![Scratch progression](docs/assets/graphs/scratch_progression.png)

### Pretrained vs scratch (historical reference)

| Model | Category | Test accuracy |
|---|---|---|
| MMS-LID-126 | Pretrained (5-lang) | 99.70% |
| XLS-R frozen features + head | Pretrained representation (5-lang) | 52.82% |
| Deep CNN | Scratch (5-lang) | 32.93% |
| **ECAPA-TDNN v6** | Scratch (6-lang) | 87.77% |

> Setups differ; this is **not** a claim that the scratch model outperforms MMS. The deployed model uses no pretrained weights.

## Robustness

**Short audio** (30 clips per language):

| Duration | 1 s | 2 s | 3 s | 5 s | 10 s |
|---|---|---|---|---|---|
| Accuracy | 45.00% | 61.67% | 75.00% | 81.11% | 86.67% |
| Macro F1 | 45.31% | 61.48% | 74.65% | 81.44% | 86.69% |

**Synthetic noise** (white, pink, babble, traffic, fan):

| SNR | Clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| Accuracy | 86.67% | 83.22% | 73.67% | 65.33% | 56.44% |

| Short duration | Noise |
|---|---|
| ![Short duration](docs/assets/graphs/ecapa_v6_short_duration.png) | ![Noise robustness](docs/assets/graphs/ecapa_v6_noise_robustness.png) |

**Non-speech rejection:** 45/45 rejected (silence, white noise, pink noise, tone, very short clips). Synthetic only; unsupported languages, music and real environmental sounds were not tested.

## Multilingual Detection

A single whole-clip label hides language switches, so two experimental approaches produce timestamped segments:

- **Fixed window:** 4 s windows, 1 s hop, with smoothing and merging.
- **VAD regions:** each detected speech region is classified independently.

Low-confidence segments can be marked ambiguous/unknown.

| Evaluation (48 synthetic clips) | Exact-set | Segment accuracy |
|---|---|---|
| v6 fixed-window (earlier) | 6.25% | 7.99% |
| v6 fixed-window (post-fix) | **20.83%** | **43.40%** |
| v8 VAD-region | 8.33% | 31.60% |

![Multilingual evaluation](docs/assets/graphs/multilingual_eval_comparison.png)

**Successful demo** (pause-separated clip; one example, not general accuracy):

| Language | Time | Confidence |
|---|---|---|
| Kannada | 0.80–3.24 s | 59.29% |
| Marathi | 4.79–7.12 s | 77.64% |
| Tamil | 8.09–10.09 s | 92.57% |
| Telugu | 12.10–14.12 s | 57.78% |

## Contributions

Project-level contributions (not claims of globally novel algorithms):

- Scratch-trained speech models with no pretrained weights.
- Confidence and top-2 margin outputs that flag ambiguity between similar languages.
- Optional adaptive preprocessing with audio-quality diagnostics (RMS, clipping, silence %, SNR).
- Experimental VAD-based multilingual timelines.
- Probabilities, waveform/spectrogram views and prediction history.
- Documented, systematic model comparison and verification.

Unlike translation apps or voice assistants, VoiceID focuses only on identifying the language and analysing the audio. It does not transcribe or translate.

## Web Application

```mermaid
flowchart LR
    UI[web/static frontend] -->|HTTP/JSON| API[Starlette server :8505]
    API --> SVC[app/services/backend.py]
    SVC --> INF[Inference + multilingual]
    INF --> CKPT[Checkpoint + bundle]
    API --> HIST[prediction_history.json]
```

**Sections:** Workspace Overview, Detection Studio, Multilingual Detection, Audio Intelligence Lab, Experiments & Results, Architecture & Training, Prediction History, About.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Frontend |
| GET | `/api/health` | Health check |
| GET | `/api/model-info` | Model metadata |
| GET | `/api/metrics` | Evaluation metrics |
| GET | `/api/demos` | List demo audio |
| GET | `/api/demo-audio/{name}` | Serve demo audio |
| POST | `/api/predict` | Single-language prediction |
| POST | `/api/multilingual` | Multilingual detection |
| POST | `/api/audio-intel` | Diagnostics, waveform, spectrogram |
| GET | `/api/history` | Prediction history |
| POST | `/api/history/clear` | Clear history |
| GET | `/api/history/export` | Export JSON/CSV |
| DELETE | `/api/history/{id}` | Delete one item |

**Tech stack:** Python 3.12, PyTorch, torchaudio, librosa, soundfile, NumPy, SciPy, scikit-learn, pandas, Optuna, Starlette, Uvicorn, HTML/CSS/JS, Streamlit, Matplotlib, Plotly, PyYAML.

## Installation and Execution

```powershell
git clone https://github.com/vchaitrad/VoiceID_DL.git
cd VoiceID_DL
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If packages are missing: `pip install uvicorn starlette plotly`

**Web app** (open http://127.0.0.1:8505):

```powershell
python web/server.py
```

**Streamlit dashboard:**

```powershell
python -m streamlit run "app\streamlit_app.py" --server.headless true --server.port 8502
```

**Inference and evaluation:**

```powershell
python scripts/predict_audio.py --audio path\to.wav --model deep_cnn
python scripts/evaluate_models.py
```

Inference needs the selected bundle JSON and its checkpoint; raw datasets are not required. Retraining (`scripts/train_ecapa.py`, `train_model.py`, `train_se_resnet34.py`) needs prepared datasets and a GPU.

## Project Structure

```text
VoiceID_DL/
│
├── web/                                    # Main web application
│   ├── server.py                           # Starlette API
│   └── static/
│       ├── index.html                      # Page layout
│       ├── app.js                          # UI logic and API calls
│       └── styles.css                      # Styling
│
├── app/                                    # Streamlit dashboard
│   ├── streamlit_app.py                    # Dashboard entry point
│   ├── services/
│   │   └── backend.py                      # Shared audio and inference services
│   └── assets/
│       ├── logo.svg
│       └── theme.css
├── app_v2/                                 # Staging copy of the rebuilt dashboard
├── app_streamlit_backup/                   # Earlier dashboard backup
│
├── src/                                    # Core source code
│   ├── __init__.py
│   ├── preprocessing.py                    # Audio preprocessing
│   ├── adaptive_preprocess.py              # Silence trimming and normalization
│   ├── adaptive_audio.py                   # Adaptive audio experiment
│   ├── features.py                         # Feature extraction
│   ├── augmentation.py                     # Data augmentation
│   ├── training.py                         # Training loop and early stopping
│   ├── evaluation.py                       # Metrics and confusion matrix
│   ├── confidence.py                       # Confidence and ambiguity checks
│   ├── confusion_resolution.py             # Similar-language handling
│   ├── inference.py                        # Baseline inference
│   ├── ecapa_inference.py                  # Earlier 5-language ensemble
│   ├── voiceid_scratch_inference.py        # Deployed model inference
│   ├── multilingual.py                     # Segment-level detection
│   ├── mms_lid.py                          # Pretrained MMS reference
│   ├── xlsr_head.py                        # XLS-R reference
│   └── models/
│       ├── __init__.py
│       ├── mlp.py
│       ├── basic_cnn.py
│       ├── deep_cnn.py
│       ├── cnn_bilstm.py
│       ├── cnn_bilstm_attention.py
│       ├── temporal_cnn_bilstm.py
│       ├── se_resnet34.py
│       └── ecapa_tdnn.py                   # Final model
│
├── scripts/
│   │   # Data preparation
│   ├── prepare_dataset.py
│   ├── analyze_dataset.py
│   ├── download_fleurs_en_us_parquet.py
│   ├── download_fleurs_en_us_tsv.py
│   ├── inspect_en_us_parquet.py
│   ├── check_fleurs_english.py
│   │   # Features and caches
│   ├── extract_features.py
│   ├── verify_features.py
│   ├── merge_shards.py
│   ├── build_ecapa_features.py
│   ├── build_english_features.py
│   ├── build_kathbath_cache.py
│   ├── build_combined_cache.py
│   ├── build_six_lang_cache.py
│   ├── build_multilingual_train_cache.py
│   │   # Training and tuning
│   ├── train_model.py
│   ├── train_se_resnet34.py
│   ├── train_ecapa.py
│   ├── train_v8_temporal.py
│   ├── train_xlsr_head_pilot.py
│   ├── optuna_tune.py
│   ├── imbalance_study.py
│   ├── augmentation_compare.py
│   │   # Evaluation and diagnostics
│   ├── evaluate_models.py
│   ├── eval_architecture_ensemble_val.py
│   ├── eval_ecapa_ckpt.py
│   ├── eval_ecapa_ensemble_test.py
│   ├── eval_ecapa_variants.py
│   ├── eval_fresh_eval.py
│   ├── eval_mms_full.py
│   ├── eval_sixlang_more.py
│   ├── eval_sixlang_posttrain.py
│   ├── eval_v8.py
│   ├── eval_aud_diagnostic.py
│   ├── eval_aud_diagnostic_v7.py
│   ├── diagnose_predictions.py
│   ├── check_se_combined_ckpt.py
│   ├── test_selected_bundle.py
│   │   # Model selection, reporting and prediction
│   ├── calibrate_ecapa_ensemble.py
│   ├── select_final_scratch_ensemble.py
│   ├── build_selected_final_eval.py
│   ├── build_sixlang_bundle.py
│   ├── clean_se_combined_history.py
│   ├── generate_results.py
│   ├── install_dashboard_v2.py
│   └── predict_audio.py
│
├── configs/
│   └── config.json
├── data/
│   └── manifests/
│       └── fleurs_manifest.csv
├── experiments/                            # Training logs and histories
│   ├── mlp/
│   ├── basic_cnn/
│   ├── deep_cnn/
│   ├── cnn_bilstm/
│   ├── cnn_bilstm_attention/
│   ├── imbalance/
│   ├── se_resnet34_scratch/
│   ├── v8_temporal_scratch/
│   └── ecapa_tdnn_scratch/
│       ├── sanity/
│       ├── full/
│       ├── v2_regularized/
│       ├── v3_pilot/
│       ├── v3_balanced/
│       ├── v4_kathbath/
│       ├── v6_sixlang/                     # Final model run
│       └── v7_segment_multilingual/
├── results/
│   ├── metrics/
│   ├── graphs/
│   ├── improved/                           # Ensembles and selected bundles
│   ├── verification/                       # Test and robustness checks
│   └── history/                            # Prediction history
├── docs/
│   └── assets/
│       ├── architecture/                   # New architecture diagrams
│       ├── graphs/
│       └── screenshots/
│
├── README.md
├── requirements.txt
├── .gitignore
├── FINAL_REPORT.md
├── IMPLEMENTATION_STATUS.md
├── TRAINING_PROGRESS.md
├── VOICEID_VERIFICATION_REPORT.md
├── dataset_analysis.md
├── dataset_inventory.csv
├── dataset_statistics.json
├── hardware_environment.json
├── split_manifest.csv
└── rejected_samples.csv
```

## Limitations and Future Scope

**Limitations**

- Multilingual detection is weak (20.83% exact-set), with no code-switched training data. A real Kannada/Hindi/English clip was not detected reliably.
- Accuracy drops sharply below 3 seconds.
- Average accuracy falls below 80% at 10 dB SNR or lower.
- Confusion remains among Hindi, Marathi, Kannada and Telugu; Hindi has the lowest recall.
- English data is US English (FLEURS en_us).
- Unknown-input rejection was tested only on synthetic non-speech.

**Future scope:** real code-switched data, better boundary detection and calibration, noise/reverb evaluation, mobile/edge optimization, more diverse speakers.

## Conclusion

VoiceID covers the full pipeline from data preparation to web deployment. It progressed from a 32.93% Deep CNN baseline (5 languages) to a 6-language ECAPA-TDNN v6 model with 87.77% accuracy and 87.90% macro F1. Code-switching and short/noisy audio remain the main gaps.

## References and Acknowledgements

- Conneau et al., [FLEURS](https://arxiv.org/abs/2205.12446)
- AI4Bharat, [IndicSUPERB / Kathbath](https://ai4bharat.iitm.ac.in/indicsuperb/)
- Desplanques et al., [ECAPA-TDNN](https://arxiv.org/abs/2005.07143)
- He et al., [ResNet](https://arxiv.org/abs/1512.03385)
- Hu et al., [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)
- Gao et al., [Res2Net](https://arxiv.org/abs/1904.01169)
- Babu et al., [XLS-R](https://arxiv.org/abs/2111.09296)
- Pratap et al., [MMS](https://arxiv.org/abs/2305.13516)
- Tools: [PyTorch](https://pytorch.org/), [Starlette](https://www.starlette.io/), [Optuna](https://optuna.org/)

Thanks to the FLEURS and Kathbath dataset creators and the open-source PyTorch, audio and web communities.
