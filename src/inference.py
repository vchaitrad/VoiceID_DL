"""Inference utilities: load model + feature caches, predict on
preprocessed audio segments."""
import os
import sys

import numpy as np
import torch

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
sys.path.insert(0, os.path.join(ROOT, 'src'))

from training import build_model  # noqa: E402
from preprocessing import preprocess_recording  # noqa: E402
import features as feat_mod  # noqa: E402

LANGUAGES = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']


def load_model(model_name, cfg, ckpt_path):
    model = build_model(model_name, cfg)
    state = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    return model


def load_feature_stats(npz_path):
    z = np.load(npz_path, allow_pickle=True)
    return {'mfcc_mean': z['mfcc_mean'], 'mfcc_std': z['mfcc_std'],
            'logmel_mean': z['logmel_mean'], 'logmel_std': z['logmel_std']}


def normalize_features(feat, stats, feature_key):
    if feature_key == 'mfcc':
        x = (feat - stats['mfcc_mean']) / stats['mfcc_std']
    else:
        flat = (feat.reshape(-1) - stats['logmel_mean']) / stats['logmel_std']
        x = flat.reshape(feat.shape)
    return x


def predict_from_features(model, x, feature_key='logmel'):
    model.eval()
    was_training = model.training
    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(np.asarray(x, dtype=np.float32))[None, ...]
        logits = model(tensor)
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred = int(np.argmax(probs))
    return logits[0].cpu().numpy(), probs, pred


def predict_audio(wav_path, model, cfg, npz_path, feature_key='logmel',
                  segment_sec=5.0):
    """Preprocess an audio file, extract features from its first
    segment, normalize and predict."""
    pre = preprocess_recording('rec', wav_path, segment_sec=segment_sec)
    if not pre['segments']:
        raise ValueError('no segments')
    seg = pre['segments'][0]
    audio = seg['audio']
    mfcc_feat, logmel = feat_mod.extract_segment_features(
        audio, n_mfcc=cfg.get('n_mfcc', 40), n_mels=cfg.get('n_mels', 128),
        n_fft=cfg.get('n_fft', 512), hop_length=cfg.get('hop_length', 160),
        win_length=cfg.get('win_length', 400), sr=16000)
    stats = load_feature_stats(npz_path)
    if feature_key == 'mfcc':
        x = normalize_features(mfcc_feat, stats, feature_key)
    else:
        x = normalize_features(logmel, stats, feature_key)
    logits, probs, pred = predict_from_features(model, x, feature_key)
    return {'recording_id': 'rec', 'probs': probs.tolist(),
            'predicted': LANGUAGES[pred], 'logits': logits.tolist()}
