"""Validation-selected from-scratch inference ensemble.

Loads a selected ensemble JSON (default: results/improved/selected_scratch_ensemble.json).
Supports 5-language (legacy) and 6-language (Kannada/Hindi/Tamil/Telugu/Marathi/English) bundles.
Uses 80-bin log-mel CMVN, weighted logit averaging + validation-only class-prior bias.
No pretrained models/features.
"""
import os, json, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_ecapa_ckpt import load_ckpt, waveform_to_logmel
from models.se_resnet34 import SE_ResNet34
from confidence import predict_with_confidence

DEFAULT_SELECTED = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble.json')
DEFAULT_LANGS_5 = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']
DEFAULT_LANGS_6 = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi', 'English']


def load_bundle(device=None, selected_path=None):
    path = selected_path or DEFAULT_SELECTED
    cfg = json.load(open(path))
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    labels = cfg.get('labels') or cfg.get('langs')
    models = []
    for comp in cfg['components']:
        ckpt_path = os.path.join(ROOT, comp['checkpoint'])
        kind = comp.get('type', 'ecapa' if 'ecapa' in comp['name'].lower() else 'se')
        if kind == 'ecapa':
            m, st, c = load_ckpt(ckpt_path, device)
            if labels is None:
                labels = st.get('labels')
            ncls = int(c.get('num_classes', 5))
        else:
            st = torch.load(ckpt_path, map_location='cpu')
            c = st.get('cfg', {})
            ncls = int(c.get('num_classes', st.get('model_state_dict', {}).get('classifier.weight', torch.zeros(5,1)).shape[0]))
            m = SE_ResNet34(n_mels=80, num_classes=ncls, dropout=0.0).to(device)
            m.load_state_dict(st['model_state_dict']); m.eval()
            if labels is None:
                labels = st.get('labels')
        models.append((float(comp['weight']), m, ncls))
    ncls = models[0][2] if models else 5
    if labels is None:
        labels = DEFAULT_LANGS_6 if ncls == 6 else DEFAULT_LANGS_5
    bias = np.array(cfg.get('validation_bias', [0.0] * ncls), dtype=np.float32)
    if bias.shape[0] != ncls:
        # backward/forward safety: pad or trim
        b = np.zeros(ncls, dtype=np.float32)
        b[:min(ncls, bias.shape[0])] = bias[:min(ncls, bias.shape[0])]
        bias = b
    return {'models': [(w, m) for w, m, _ in models], 'bias': bias, 'device': device, 'cfg': cfg, 'langs': list(labels), 'num_classes': ncls}


@torch.inference_mode()
def predict_features(x, bundle, conf_threshold=0.55, conf_margin=0.10):
    """x: (80,T) float32 log-mel CMVN."""
    if x.ndim != 2:
        raise ValueError('expected (80,T)')
    xt = torch.from_numpy(x[None]).to(bundle['device'])
    mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=bundle['device'])
    logits = np.zeros(bundle['num_classes'], dtype=np.float32)
    for w, m in bundle['models']:
        with torch.amp.autocast('cuda', enabled=(bundle['device'] == 'cuda')):
            out, _ = m(xt, mask)
        logits += float(w) * out.float().detach().cpu().numpy()[0]
    logits = logits + bundle['bias']
    z = logits - logits.max()
    probs = np.exp(z) / np.exp(z).sum()
    langs = bundle['langs']
    res = predict_with_confidence(probs, langs, threshold=conf_threshold, margin=conf_margin)
    order = np.argsort(probs)[::-1]
    return {
        'prediction': res['prediction'], 'confidence': res['confidence'], 'ambiguous': res['ambiguous'],
        'reason': res['reason'], 'pair_hint': res['pair_hint'],
        'top2': [{'label': langs[i], 'prob': float(probs[i])} for i in order[:2]],
        'mean_probs': {langs[i]: float(probs[i]) for i in range(len(langs))},
        'logits': logits.astype(float).tolist(),
    }


@torch.inference_mode()
def predict_waveform(wave, sr=16000, bundle=None, conf_threshold=0.55, conf_margin=0.10, max_frames=3000):
    if bundle is None:
        bundle = load_bundle()
    x = waveform_to_logmel(wave, sr)[:, :max_frames]
    r = predict_features(x, bundle, conf_threshold=conf_threshold, conf_margin=conf_margin)
    r['model'] = 'VoiceID scratch ensemble (' + ', '.join(f"{c['name']} {c.get('weight',1.0):.2f}" for c in bundle['cfg'].get('components', [])) + ', val-calibrated)'
    r['device'] = bundle['device']
    r['feature_key'] = 'logmel80_cmvn_varlen'
    v = bundle['cfg'].get('validation_metrics', {})
    f1 = v.get('macro_f1')
    note = "Trained entirely from scratch; score is softmax, not a guarantee of correctness."
    if f1 is not None:
        note = f"Trained entirely from scratch; validation macro-F1 {float(f1):.4f}; score is softmax, not a guarantee of correctness."
    r['note'] = note
    return r
