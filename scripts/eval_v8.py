import os, sys, json, argparse
import numpy as np
import torch

ROOT = r"C:\Users\PowerX\Documents\Default Project/VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from models.temporal_cnn_bilstm import TemporalCNNBiLSTM
from train_v8_temporal import load_cache, make_fixed_val_samples, evaluate_model, LANGS, SIL, IGNORE, NCLASS, downsample_labels

def load_v8(ckpt_path, device='cpu'):
    st = torch.load(ckpt_path, map_location=device)
    cfg = st['cfg']
    model = TemporalCNNBiLSTM(**cfg).to(device)
    model.load_state_dict(st['model_state_dict'])
    model.eval()
    return model, st

@torch.no_grad()
def predict_frames(model, feat_np, device='cpu'):
    # feat_np: (T,80)
    x = torch.from_numpy(feat_np.T[None]).float().to(device)
    l = torch.tensor([feat_np.shape[0]], dtype=torch.long).to(device)
    logits = model(x, l)[0].cpu().numpy()  # (T',C)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    return pred, probs

def frames_to_segments(pred, probs, frame_sec=0.02):
    # pred: (T',)
    segs=[]; i=0; n=len(pred)
    while i<n:
        j=i+1
        while j<n and pred[j]==pred[i]: j+=1
        lab=int(pred[i])
        conf=float(np.mean(probs[i:j, lab])) if j>i else 0.0
        segs.append({'start':round(i*frame_sec,3),'end':round(j*frame_sec,3),'dur':round((j-i)*frame_sec,3),
                     'label': ('SIL' if lab==SIL else (LANGS[lab] if lab < len(LANGS) else str(lab))),
                     'label_idx': lab, 'conf': round(conf,4)})
        i=j
    # merge adjacent same
    merged=[]
    for s in segs:
        if merged and merged[-1]['label']==s['label']:
            merged[-1]['end']=s['end']; merged[-1]['dur']=round(merged[-1]['end']-merged[-1]['start'],3)
        else:
            merged.append(dict(s))
    return merged

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(ROOT,'experiments/v8_temporal_scratch/checkpoints/best_checkpoint.pt'))
    ap.add_argument('--cache-dir', default=os.path.join(ROOT,'data/features/ecapa_six'))
    ap.add_argument('--out', default=os.path.join(ROOT,'results/verification/v8_val_eval.json'))
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, st = load_v8(args.ckpt, device)
    man, flat, offsets, lengths, labels, splits, rec_ids = load_cache(args.cache_dir)
    val_idx = np.where(splits=='validation')[0]
    samples = make_fixed_val_samples(flat, offsets, lengths, labels, val_idx, n_per_pair=5, seed=42)
    res = evaluate_model(model, samples, device)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out,'w'), indent=2)
    print(json.dumps(res, indent=2))

if __name__=='__main__':
    main()
