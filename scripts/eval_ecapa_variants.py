"""Validation-only comparison of from-scratch ECAPA-TDNN inference variants.
Compares full-utterance, multi-crop TTA, and checkpoint probability averaging.
No test data used here.
"""
import os, sys, json, time
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, balanced_accuracy_score, confusion_matrix

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from train_ecapa import CACHE, LANGS
from eval_ecapa_ckpt import load_ckpt

CKPTS = {
    'v1': os.path.join(ROOT, 'experiments', 'ecapa_tdnn_scratch', 'full', 'checkpoints', 'best_checkpoint.pt'),
    'v2': os.path.join(ROOT, 'experiments', 'ecapa_tdnn_scratch', 'v2_regularized', 'checkpoints', 'best_checkpoint.pt'),
}

def metrics(probs, y):
    pred = probs.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(5)), average='macro', zero_division=0)
    return {'accuracy': float(accuracy_score(y, pred)), 'macro_precision': float(p),
            'macro_recall': float(r), 'macro_f1': float(f1),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'per_language_recall': {LANGS[c]: float(np.sum((y == c) & (pred == c)) / max(1, np.sum(y == c))) for c in range(5)},
            'confusion_matrix': confusion_matrix(y, pred, labels=list(range(5))).tolist()}

@torch.inference_mode()
def infer_probs(model, flat, offsets, lengths, indices, device, tta=False, batch_size=32):
    out = []
    for k, idx in enumerate(indices):
        L = int(lengths[idx]); off = int(offsets[idx])
        x = np.asarray(flat[off:off + L], dtype=np.float32).T  # (80,L)
        views = [x[:, :min(L, 3000)]]
        if tta and L >= 700:
            crop = 800
            for frac in [0.0, 0.25, 0.5, 0.75]:
                s = int(frac * max(0, L - crop))
                views.append(x[:, s:s + crop])
        ps = []
        for v in views:
            xt = torch.from_numpy(v[None]).to(device)
            mask = torch.ones(1, v.shape[1], dtype=torch.bool, device=device)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                logits, _ = model(xt, mask)
            ps.append(torch.softmax(logits.float(), dim=1).cpu().numpy()[0])
        out.append(np.mean(ps, axis=0))
        if (k + 1) % 500 == 0:
            print('infer', k + 1, '/', len(indices), flush=True)
    return np.stack(out)

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    flat = np.memmap(os.path.join(CACHE, 'logmel_flat.dat'), dtype=np.float16, mode='r',
                     shape=(json.load(open(os.path.join(CACHE, 'manifest_cache.json')))['total_frames'], 80))
    offsets = np.load(os.path.join(CACHE, 'offsets.npy'))
    lengths = np.load(os.path.join(CACHE, 'lengths.npy'))
    labels = np.load(os.path.join(CACHE, 'labels.npy'))
    splits = np.load(os.path.join(CACHE, 'splits.npy'))
    val_idx = np.where(splits == 'validation')[0]
    y = labels[val_idx]
    probs = {}
    for tag, path in CKPTS.items():
        if not os.path.exists(path):
            print('missing', tag, path, flush=True); continue
        model, st, cfg = load_ckpt(path, device)
        print('EVAL', tag, 'epoch', st.get('epoch'), 'best_f1', st.get('best_f1'), flush=True)
        probs[tag + '_full'] = infer_probs(model, flat, offsets, lengths, val_idx, device, tta=False)
        probs[tag + '_tta'] = infer_probs(model, flat, offsets, lengths, val_idx, device, tta=True)
        del model
    results = {k: metrics(v, y) for k, v in probs.items()}
    if 'v1_tta' in probs and 'v2_tta' in probs:
        results['ensemble_v1_v2_tta'] = metrics(0.5 * probs['v1_tta'] + 0.5 * probs['v2_tta'], y)
    if 'v1_full' in probs and 'v2_full' in probs:
        results['ensemble_v1_v2_full'] = metrics(0.5 * probs['v1_full'] + 0.5 * probs['v2_full'], y)
    for k, v in results.items():
        print('VAL', k, 'acc', round(v['accuracy'], 5), 'macroF1', round(v['macro_f1'], 5),
              'bal', round(v['balanced_accuracy'], 5), flush=True)
        print('   per_lang', {kk: round(vv, 3) for kk, vv in v['per_language_recall'].items()}, flush=True)
    outp = os.path.join(ROOT, 'results', 'improved', 'ecapa_validation_variants.json')
    json.dump(results, open(outp, 'w', encoding='utf-8'), indent=2)
    print('saved', outp, flush=True)
    best = max(results.items(), key=lambda kv: kv[1]['macro_f1'])
    print('BEST_VALIDATION_VARIANT', best[0], round(best[1]['macro_f1'], 5), flush=True)

if __name__ == '__main__':
    main()
