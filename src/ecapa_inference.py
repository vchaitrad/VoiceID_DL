"""Final from-scratch ECAPA-TDNN ensemble inference adapter.
Exactly matches offline validation/test evaluation:
80-bin log-mel (25ms/10ms), active-frame CMVN, v1+v2 averaged logits,
validation-only class-prior bias, softmax. No pretrained models/features.
"""
import os, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(__file__))
import sys
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_ecapa_ckpt import load_ckpt, waveform_to_logmel
from confidence import predict_with_confidence

LANGS = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']
CKPT_DIR = os.path.join(ROOT, 'experiments', 'ecapa_tdnn_scratch')
CKPTS = [os.path.join(CKPT_DIR, 'full', 'checkpoints', 'best_checkpoint.pt'),
         os.path.join(CKPT_DIR, 'v2_regularized', 'checkpoints', 'best_checkpoint.pt')]
CALIB = os.path.join(ROOT, 'results', 'improved', 'ecapa_ensemble_calibration.json')


def load_ensemble(device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    models = []
    for p in CKPTS:
        if not os.path.exists(p):
            raise FileNotFoundError(f'Missing ECAPA checkpoint: {p}')
        m, st, cfg = load_ckpt(p, device)
        models.append(m)
    bias = np.array(json.load(open(CALIB))['bias'], dtype=np.float32)
    return {'models': models, 'bias': bias, 'device': device}


@torch.inference_mode()
def predict_waveform(wave, sr=16000, bundle=None, conf_threshold=0.55, conf_margin=0.10):
    if bundle is None:
        bundle = load_ensemble()
    models = bundle['models']; device = bundle['device']; bias = bundle['bias']
    x = waveform_to_logmel(wave, sr)  # (80,T)
    x = x[:, :3000]  # exact match to offline eval (max 30s)
    xt = torch.from_numpy(x[None]).to(device)
    mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=device)
    logits = 0.0
    for m in models:
        with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            out, _ = m(xt, mask)
        logits = logits + out.float().detach().cpu().numpy()[0]
    logits = logits / len(models) + bias
    z = logits - logits.max()
    probs = np.exp(z) / np.exp(z).sum()
    res = predict_with_confidence(probs, LANGS, threshold=conf_threshold, margin=conf_margin)
    order = np.argsort(probs)[::-1]
    return {
        'prediction': res['prediction'], 'confidence': res['confidence'], 'ambiguous': res['ambiguous'],
        'top2': [{'label': LANGS[i], 'prob': float(probs[i])} for i in order[:2]],
        'reason': res['reason'], 'pair_hint': res['pair_hint'],
        'mean_probs': {LANGS[i]: float(probs[i]) for i in range(5)},
        'model': 'ECAPA-TDNN scratch ensemble (v1+v2, class-prior calibrated on validation)',
        'device': device, 'feature_key': 'logmel80_cmvn_varlen',
        'note': 'Trained entirely from scratch on FLEURS train (no pretrained speech models/features). Score is softmax, not correctness guarantee.',
    }
