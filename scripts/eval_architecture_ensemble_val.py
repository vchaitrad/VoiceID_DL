"""Validation-only comparison of scratch ECAPA-TDNN and SE-ResNet34 architectures.
No test split used. Fits only 4 free sum-zero logit biases on validation macro-F1.
"""
import os, sys, json
import numpy as np
import torch

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_ecapa_variants import CKPTS, metrics
from eval_ecapa_ckpt import load_ckpt
from models.se_resnet34 import SE_ResNet34, count_parameters

SE_PILOT = os.path.join(ROOT, 'experiments', 'se_resnet34_scratch', 'pilot_sqrt', 'checkpoints', 'best_checkpoint.pt')
SE_FULL = os.path.join(ROOT, 'experiments', 'se_resnet34_scratch', 'full_sqrt', 'checkpoints', 'best_checkpoint.pt')

def infer_logits(model, flat, offsets, lengths, indices, device):
    out = []
    for idx in indices:
        L = int(lengths[idx]); off = int(offsets[idx])
        x = np.asarray(flat[off:off + L], dtype=np.float32).T[:, :3000]
        xt = torch.from_numpy(x[None]).to(device)
        mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=device)
        with torch.inference_mode(), torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            logits, _ = model(xt, mask)
        out.append(logits.float().detach().cpu().numpy()[0])
    return np.stack(out)

def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def fit_bias(logits, y):
    bias = np.zeros(5, dtype=np.float64)
    best = metrics(softmax(logits), y)['macro_f1']
    grid = np.arange(-0.8, 0.81, 0.04)
    for _ in range(3):
        changed = False
        for c in range(5):
            best_c = bias[c]; best_val = best
            for v in grid:
                cand = bias.copy(); cand[c] = v; cand -= cand.mean()
                m = metrics(softmax(logits + cand), y)['macro_f1']
                if m > best_val + 1e-5:
                    best_val = m; best_c = v
            if abs(best_c - bias[c]) > 1e-6:
                bias = bias.copy(); bias[c] = best_c; bias -= bias.mean(); best = best_val; changed = True
        if not changed: break
    return bias

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cache = os.path.join(ROOT, 'data', 'features', 'ecapa_varlen')
    cfg0 = json.load(open(os.path.join(cache, 'manifest_cache.json')))
    flat = np.memmap(os.path.join(cache, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(cfg0['total_frames'], 80))
    offsets = np.load(os.path.join(cache, 'offsets.npy'))
    lengths = np.load(os.path.join(cache, 'lengths.npy'))
    labels = np.load(os.path.join(cache, 'labels.npy'))
    splits = np.load(os.path.join(cache, 'splits.npy'))
    val_idx = np.where(splits == 'validation')[0]
    y = labels[val_idx]

    LOG = {}
    for tag, p in CKPTS.items():
        m, st, cfg = load_ckpt(p, device)
        LOG[tag] = infer_logits(m, flat, offsets, lengths, val_idx, device)
        del m
    for tag, path in [('se_pilot', SE_PILOT), ('se_full', SE_FULL)]:
        if not os.path.exists(path): continue
        se_st = torch.load(path, map_location='cpu')
        se = SE_ResNet34(n_mels=80, num_classes=5, dropout=0.0).to(device)
        se.load_state_dict(se_st['model_state_dict']); se.eval()
        LOG[tag] = infer_logits(se, flat, offsets, lengths, val_idx, device)
        del se

    ecapa = 0.5 * LOG['v1'] + 0.5 * LOG['v2']
    saved_bias = np.array(json.load(open(os.path.join(ROOT, 'results', 'improved', 'ecapa_ensemble_calibration.json')))['bias'], dtype=np.float32)
    candidates = {'ecapa_saved_bias': (ecapa + saved_bias, saved_bias)}
    for se_tag in ['se_pilot', 'se_full']:
        if se_tag not in LOG: continue
        for w in [0.1, 0.2, 0.3, 0.4]:
            blended = (1 - w) * ecapa + w * LOG[se_tag]
            b = fit_bias(blended, y)
            candidates[f'blend_{se_tag}_{w:.1f}_fit_bias'] = (blended + b, b)
    if 'se_full' in LOG and 'se_pilot' in LOG:
        for w in [0.2, 0.3]:
            blended = (1 - w) * ecapa + (w * 0.5) * LOG['se_full'] + (w * 0.5) * LOG['se_pilot']
            b = fit_bias(blended, y)
            candidates[f'blend_both_{w:.1f}_fit_bias'] = (blended + b, b)
    out = {}
    for k, (lg, b) in candidates.items():
        mm = metrics(softmax(lg), y)
        out[k] = {'bias': [round(float(x), 3) for x in b], **mm}
        print('VAL', k, 'acc', round(mm['accuracy'], 5), 'macroF1', round(mm['macro_f1'], 5),
              'bal', round(mm['balanced_accuracy'], 5), flush=True)
        print('   per_lang', {kk: round(vv, 3) for kk, vv in mm['per_language_recall'].items()}, flush=True)
    p = os.path.join(ROOT, 'results', 'improved', 'ecapa_se_full_validation_ensemble.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), indent=2)
    best = max(out.items(), key=lambda kv: kv[1]['macro_f1'])
    print('BEST_VAL', best[0], round(best[1]['macro_f1'], 5), flush=True)
    print('saved', p, flush=True)

if __name__ == '__main__':
    main()
