"""Evaluate validation-selected scratch ensemble on FLEURS validation and
Kathbath speaker-disjoint fresh_eval (5h, unseen speakers). No FLEURS test use.
"""
import os, sys, json, time
import numpy as np
import torch

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_ecapa_variants import metrics
from eval_ecapa_ckpt import load_ckpt
from models.se_resnet34 import SE_ResNet34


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


def softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)


def load_component(comp, device):
    path = os.path.join(ROOT, comp['checkpoint'])
    kind = comp.get('type', 'ecapa' if 'ecapa' in comp['name'].lower() else 'se')
    if kind == 'ecapa':
        m, st, cfg = load_ckpt(path, device)
    else:
        st = torch.load(path, map_location='cpu')
        m = SE_ResNet34(n_mels=80, num_classes=5, dropout=0.0).to(device)
        m.load_state_dict(st['model_state_dict']); m.eval()
    return m


def main():
    cfg = json.load(open(os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble.json')))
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
    bias = np.array(cfg['validation_bias'], dtype=np.float32)
    models = [(c['weight'], load_component(c, device)) for c in cfg['components']]
    out = {}
    for tag, flat, off, leng, idx, y in [('fleurs_validation', ff, foff, fleng, val_idx, flab[val_idx]),
                                          ('kathbath_fresh_eval_unseen_speakers', kf, koff, kleng, fresh_idx, klab[fresh_idx])]:
        lg = np.zeros((len(idx), 5), dtype=np.float32)
        for w, m in models:
            lg += w * infer_logits(m, flat, off, leng, idx, device)
        lg = lg + bias
        out[tag] = metrics(softmax(lg), y)
        print(tag, 'n', len(idx), 'acc', round(out[tag]['accuracy'], 5),
              'macroF1', round(out[tag]['macro_f1'], 5), 'bal', round(out[tag]['balanced_accuracy'], 5), flush=True)
        print('  per_lang', {k: round(v, 3) for k, v in out[tag]['per_language_recall'].items()}, flush=True)
    out['selected_config'] = cfg
    p = os.path.join(ROOT, 'results', 'improved', 'selected_ensemble_final_eval.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), indent=2)
    print('saved', p, flush=True)

if __name__ == '__main__':
    main()
