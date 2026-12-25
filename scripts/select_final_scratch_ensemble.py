"""Select final scratch ensemble by FLEURS validation macro-F1 only.
Reports Kathbath speaker-disjoint fresh_eval ONCE for the selected ensemble.
Does NOT use FLEURS test split.
"""
import os, sys, json
import numpy as np
import torch

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_ecapa_variants import metrics
from eval_ecapa_ckpt import load_ckpt
from models.se_resnet34 import SE_ResNet34
from eval_fresh_eval import infer_logits, softmax, load_component

CANDIDATES = {
    'ecapa_v1': ('experiments/ecapa_tdnn_scratch/full/checkpoints/best_checkpoint.pt', 'ecapa'),
    'ecapa_v2': ('experiments/ecapa_tdnn_scratch/v2_regularized/checkpoints/best_checkpoint.pt', 'ecapa'),
    'ecapa_v3': ('experiments/ecapa_tdnn_scratch/v3_balanced/checkpoints/best_checkpoint.pt', 'ecapa'),
    'ecapa_v4': ('experiments/ecapa_tdnn_scratch/v4_kathbath/checkpoints/best_checkpoint.pt', 'ecapa'),
    'se_full': ('experiments/se_resnet34_scratch/full_sqrt/checkpoints/best_checkpoint.pt', 'se'),
    'se_combined': ('experiments/se_resnet34_scratch/combined_sqrt/checkpoints/best_checkpoint.pt', 'se'),
}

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
    F = os.path.join(ROOT, 'data', 'features', 'ecapa_varlen')
    K = os.path.join(ROOT, 'data', 'features', 'kathbath_varlen')
    fc = json.load(open(os.path.join(F, 'manifest_cache.json')))
    kc = json.load(open(os.path.join(K, 'manifest_cache.json')))
    ff = np.memmap(os.path.join(F, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(fc['total_frames'], 80))
    foff = np.load(os.path.join(F, 'offsets.npy')); fleng = np.load(os.path.join(F, 'lengths.npy'))
    flab = np.load(os.path.join(F, 'labels.npy')); fspl = np.load(os.path.join(F, 'splits.npy'))
    kf = np.memmap(os.path.join(K, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(kc['total_frames'], 80))
    koff = np.load(os.path.join(K, 'offsets.npy')); kleng = np.load(os.path.join(K, 'lengths.npy'))
    klab = np.load(os.path.join(K, 'labels.npy')); kspl = np.load(os.path.join(K, 'splits.npy'))
    val_idx = np.where(fspl == 'validation')[0]
    fresh_idx = np.where(kspl == 'fresh_eval')[0]
    yv = flab[val_idx]; yf = klab[fresh_idx]

    LOG_V = {}; LOG_F = {}
    for tag, (rel, kind) in CANDIDATES.items():
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print('missing', tag, flush=True); continue
        comp = {'name': tag, 'checkpoint': rel, 'type': kind}
        m = load_component(comp, device)
        LOG_V[tag] = infer_logits(m, ff, foff, fleng, val_idx, device)
        LOG_F[tag] = infer_logits(m, kf, koff, kleng, fresh_idx, device)
        del m
        mval = metrics(softmax(LOG_V[tag]), yv)
        print('MODEL', tag, 'val_acc', round(mval['accuracy'], 5), 'val_f1', round(mval['macro_f1'], 5), flush=True)

    def blend(weights):
        lv = sum(w * LOG_V[k] for k, w in weights.items())
        return lv

    candidates = {}
    base = {'ecapa_v1': 0.3, 'ecapa_v2': 0.3, 'se_full': 0.4}
    candidates['previous_baseline'] = base
    if 'ecapa_v4' in LOG_V:
        for w4 in [0.2, 0.35, 0.5, 0.65, 0.8]:
            rem = 1 - w4
            c = {k: v * rem / sum(base.values()) for k, v in base.items()}
            c['ecapa_v4'] = w4
            candidates[f'v4_{w4:.2f}_prev'] = c
        if 'ecapa_v3' in LOG_V:
            for w3 in [0.15, 0.30]:
                c = {'ecapa_v4': 0.5, 'ecapa_v3': w3, 'se_full': 0.5 - w3}
                candidates[f'v4_0.50_v3_{w3:.2f}_se'] = c
    if 'se_combined' in LOG_V and 'ecapa_v4' in LOG_V:
        candidates['v4_0.5_se_combined_0.5'] = {'ecapa_v4': 0.5, 'se_combined': 0.5}
        candidates['v4_0.6_se_combined_0.4'] = {'ecapa_v4': 0.6, 'se_combined': 0.4}
        candidates['v4_0.4_v1_0.2_se_combined_0.4'] = {'ecapa_v4': 0.4, 'ecapa_v1': 0.2, 'se_combined': 0.4}

    results = []
    for name, w in candidates.items():
        if not all(k in LOG_V for k in w): continue
        lv = blend(w); b = fit_bias(lv, yv)
        mm = metrics(softmax(lv + b), yv)
        results.append({'name': name, 'weights': w, 'bias': [round(float(x),3) for x in b], 'val': mm})
        print('CAND', name, 'val_acc', round(mm['accuracy'], 5), 'val_f1', round(mm['macro_f1'], 5),
              'bal', round(mm['balanced_accuracy'], 5), flush=True)
    results.sort(key=lambda r: r['val']['macro_f1'], reverse=True)
    best = results[0]
    lf = sum(w * LOG_F[k] for k, w in best['weights'].items()) + np.array(best['bias'], dtype=np.float32)
    fresh = metrics(softmax(lf), yf)
    print('SELECTED', best['name'], 'val_f1', round(best['val']['macro_f1'], 5), flush=True)
    print('FRESH_EVAL (unseen speakers)', 'acc', round(fresh['accuracy'], 5), 'macroF1', round(fresh['macro_f1'], 5),
          'bal', round(fresh['balanced_accuracy'], 5), flush=True)
    print('FRESH per_lang', {k: round(v, 3) for k, v in fresh['per_language_recall'].items()}, flush=True)

    comps = []
    for k, w in best['weights'].items():
        rel, kind = CANDIDATES[k]
        comps.append({'name': k, 'checkpoint': rel, 'weight': round(float(w), 4), 'type': kind})
    out = {'selection': 'FLEURS validation macro-F1 only; fresh_eval reported once for selected ensemble',
           'variant': best['name'], 'components': comps,
           'validation_bias': best['bias'], 'labels': ['Kannada','Hindi','Tamil','Telugu','Marathi'],
           'validation_metrics': {k: v for k, v in best['val'].items() if k not in ('confusion_matrix',)},
           'fresh_eval_metrics': fresh,
           'feature_pipeline': '80-bin log-mel, sr=16000, 25ms/10ms, log(mel+1e-6), active-frame CMVN (std floor 0.5), max 3000 frames (30s)',
           'notes': 'All components randomly initialized and trained from scratch; no pretrained speech models/features. FLEURS test not used for selection.'}
    json.dump(out, open(os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble.json'), 'w', encoding='utf-8'), indent=2)
    json.dump(results, open(os.path.join(ROOT, 'results', 'improved', 'ensemble_selection_validation.json'), 'w', encoding='utf-8'), indent=2)
    print('saved selected_scratch_ensemble.json', flush=True)

if __name__ == '__main__':
    main()
