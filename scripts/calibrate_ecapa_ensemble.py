"""Validation-only class-prior bias calibration for the from-scratch ECAPA-TDNN ensemble.
Optimizes 4 free additive logit biases (sum zero) on validation macro-F1 only,
then applies the fixed bias once to the held-out test split. No test tuning.
"""
import os, sys, json, time
import numpy as np
import torch

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_ecapa_variants import CKPTS, metrics
from eval_ecapa_ckpt import load_ckpt

def infer_logits(model, flat, offsets, lengths, indices, device):
    out = []
    for idx in indices:
        L = int(lengths[idx]); off = int(offsets[idx])
        x = np.asarray(flat[off:off + L], dtype=np.float32).T[:, :3000]
        xt = torch.from_numpy(x[None]).to(device)
        mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=device)
        with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            logits, _ = model(xt, mask)
        out.append(logits.float().detach().cpu().numpy()[0])
    return np.stack(out)

def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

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
    test_idx = np.where(splits == 'test')[0]
    yv = labels[val_idx]; yt = labels[test_idx]

    lv = []; lt = []
    for tag, path in CKPTS.items():
        model, st, cfg = load_ckpt(path, device)
        lv.append(infer_logits(model, flat, offsets, lengths, val_idx, device))
        lt.append(infer_logits(model, flat, offsets, lengths, test_idx, device))
        del model
    lv = np.mean(lv, axis=0); lt = np.mean(lt, axis=0)
    base_val = metrics(softmax(lv), yv)
    print('VAL before', round(base_val['accuracy'],5), round(base_val['macro_f1'],5), flush=True)

    # coordinate search on validation only; sum-zero bias (softmax-invariant shift removed)
    bias = np.zeros(5, dtype=np.float64)
    best = base_val['macro_f1']
    grid = np.arange(-0.8, 0.81, 0.04)
    for it in range(3):
        changed = False
        for c in range(5):
            best_c = bias[c]; best_val = best
            for v in grid:
                cand = bias.copy(); cand[c] = v; cand -= cand.mean()
                m = metrics(softmax(lv + cand), yv)['macro_f1']
                if m > best_val + 1e-5:
                    best_val = m; best_c = v
            if abs(best_c - bias[c]) > 1e-6:
                bias = bias.copy(); bias[c] = best_c; bias -= bias.mean()
                best = best_val; changed = True
        if not changed: break
    val_after = metrics(softmax(lv + bias), yv)
    test_before = metrics(softmax(lt), yt)
    test_after = metrics(softmax(lt + bias), yt)
    out = {'bias': bias.tolist(), 'selection': 'validation macro-F1 only',
           'val_before': base_val, 'val_after': val_after,
           'test_before': test_before, 'test_after': test_after}
    p = os.path.join(ROOT, 'results', 'improved', 'ecapa_ensemble_calibration.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), indent=2)
    print('BIAS', [round(float(x),3) for x in bias], flush=True)
    print('VAL after', round(val_after['accuracy'],5), round(val_after['macro_f1'],5), flush=True)
    print('TEST before', round(test_before['accuracy'],5), round(test_before['macro_f1'],5), flush=True)
    print('TEST after', round(test_after['accuracy'],5), round(test_after['macro_f1'],5), flush=True)
    print('TEST after per_lang', test_after['per_language_recall'], flush=True)
    print('TEST after confusion', test_after['confusion_matrix'], flush=True)
    print('saved', p, flush=True)

if __name__ == '__main__':
    main()
