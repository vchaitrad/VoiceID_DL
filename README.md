# VoiceID — Intelligent Indian Spoken Language Identification Using Deep Learning

From-scratch project: train self-built neural models on the FLEURS
Kannada/Hindi/Tamil/Telugu/Marathi data (no pretrained speech encoders,
embeddings, MMS-LID-126, XLS-R, Whisper or wav2vec2).

## Layout

```
VoiceID_From_Scratch/
  app.py                 Streamlit dashboard (5 pages)
  hardware_environment.json
  configs/config.json
  data/raw/fleurs/       extracted WAV recordings (per language/split)
  data/manifests/fleurs_manifest.csv
  data/features/fleurs_features.npz
  src/                   preprocessing, features, models, training, evaluation, ...
  scripts/               entry points (prepare_dataset, analyze_dataset, extract_features, train_model, tune_hyperparameters, evaluate_models, run_ablation, evaluate_real_world, generate_results)
  checkpoints/ experiments/ results/
```

## Quick start (commands)

```bat
python scripts/prepare_dataset.py
python scripts/analyze_dataset.py
python scripts/extract_features.py
python scripts/train_model.py --max-epochs 15
python scripts/evaluate_models.py
streamlit run app.py
```

Resume a training job:

```bat
python scripts/train_model.py --max-epochs 50 --resume
```

All runs write logs, checkpoints (best + latest) and result files under
`experiments/<name>/` and `results/`.

## Hardware

See `hardware_environment.json`. GPU (CUDA) is used when available; CPU
fallback is implemented.

## Status

See `IMPLEMENTATION_STATUS.md`.
