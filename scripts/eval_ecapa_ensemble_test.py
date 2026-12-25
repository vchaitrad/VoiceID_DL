"""Final held-out test evaluation of validation-selected ECAPA-TDNN ensemble (v1+v2 full-utterance).
Both checkpoints trained from scratch; no pretrained models/features.
"""
import os, sys, json, time
import numpy as np
import torch

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_ecapa_variants import CKPTS, infer_probs, metrics
from eval_ecapa_ckpt import load_ckpt

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cache = os.path.join(ROOT, 'data', 'features', 'ecapa_varlen')
    cfg0 = json.load(open(os.path.join(cache, 'manifest_cache.json')))
    flat = np.memmap(os.path.join(cache, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(cfg0['total_frames'], 80))
    offsets = np.load(os.path.join(cache, 'offsets.npy'))
    lengths = np.load(os.path.join(cache, 'lengths.npy'))
    labels = np.load(os.path.join(cache, 'labels.npy'))
    splits = np.load(os.path.join(cache, 'splits.npy'))
    test_idx = np.where(splits == 'test')[0]
    y = labels[test_idx]
    t0 = time.time()
    probs = {}
    for tag, path in CKPTS.items():
        model, st, cfg = load_ckpt(path, device)
        probs[tag] = infer_probs(model, flat, offsets, lengths, test_idx, device, tta=False)
        del model
    ens = 0.5 * probs['v1'] + 0.5 * probs['v2']
    out = {'selection': 'validation macro-F1 (v1_full 0.57073, v2_full 0.54057, ensemble 0.57100)',
           'test_v1': metrics(probs['v1'], y), 'test_v2': metrics(probs['v2'], y),
           'test_ensemble': metrics(ens, y), 'seconds': round(time.time()-t0,1),
           'inference_sec_per_recording': (time.time()-t0)/(2*len(test_idx))}
    p = os.path.join(ROOT, 'results', 'improved', 'ecapa_ensemble_test_eval.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), indent=2)
    for k in ['test_v1', 'test_v2', 'test_ensemble']:
        v = out[k]
        print(k, 'acc', round(v['accuracy'],5), 'macroF1', round(v['macro_f1'],5),
              'macroP', round(v['macro_precision'],5), 'macroR', round(v['macro_recall'],5),
              'bal', round(v['balanced_accuracy'],5), flush=True)
    print('ensemble per_lang', out['test_ensemble']['per_language_recall'], flush=True)
    print('ensemble confusion', out['test_ensemble']['confusion_matrix'], flush=True)
    print('saved', p, flush=True)

if __name__ == '__main__':
    main()
