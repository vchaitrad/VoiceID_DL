"""After v6 training finishes: evaluate val, fit validation-only bias, write 6-lang selected bundle.
Does NOT touch official FLEURS test.
"""
import os, json, sys, numpy as np, torch
ROOT = r"C:\Users\PowerX\Documents\Default Project/VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_ecapa_ckpt import load_ckpt
from train_ecapa import evaluate

CACHE = os.path.join(ROOT, 'data', 'features', 'ecapa_six')
CKPT = os.path.join(ROOT, 'experiments', 'ecapa_tdnn_scratch', 'v6_sixlang', 'checkpoints', 'best_checkpoint.pt')
OUT = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble_6lang.json')


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    manifest = json.load(open(os.path.join(CACHE, 'manifest_cache.json')))
    flat = np.memmap(os.path.join(CACHE, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(manifest['total_frames'], 80))
    offsets = np.load(os.path.join(CACHE, 'offsets.npy'))
    lengths = np.load(os.path.join(CACHE, 'lengths.npy'))
    labels = np.load(os.path.join(CACHE, 'labels.npy'))
    splits = np.load(os.path.join(CACHE, 'splits.npy'))
    langs = manifest.get('langs') or manifest.get('label_order')
    num_classes = len(langs)
    val_idx = np.where(splits == 'validation')[0]
    model, st, cfg = load_ckpt(CKPT, device)
    # collect logits on validation
    from train_ecapa import VarLenDataset, collate, make_batches
    ds = VarLenDataset(val_idx, flat, offsets, lengths, labels, 'eval', augment=False)
    batches = make_batches(val_idx, lengths, 32, shuffle=False)
    all_logits=[]; all_y=[]
    model.eval()
    with torch.no_grad():
        for bi in batches:
            x, mask, y = collate([ds[int(j)] for j in bi])
            x, mask = x.to(device), mask.to(device)
            with torch.amp.autocast('cuda', enabled=(device=='cuda')):
                logits,_ = model(x, mask)
            all_logits.append(logits.float().cpu().numpy())
            all_y.append(y.numpy())
    logits = np.concatenate(all_logits); y = np.concatenate(all_y)
    # fit simple validation bias (grid-search per-class offsets) - cheap coordinate search
    def score(bias):
        p = (logits + bias[None,:]).argmax(1)
        from sklearn.metrics import f1_score
        return f1_score(y, p, average='macro', labels=list(range(num_classes)), zero_division=0)
    bias = np.zeros(num_classes, dtype=np.float64)
    best = score(bias)
    for _ in range(3):
        improved = False
        for c in range(num_classes):
            best_delta = 0.0
            for delta in np.linspace(-1.5, 1.5, 61):
                b2 = bias.copy(); b2[c] += delta
                # keep sum zero
                b2 = b2 - b2.mean()
                s = score(b2)
                if s > best + 1e-6:
                    best = s; best_delta = delta; improved = True
            bias[c] += best_delta
            bias = bias - bias.mean()
    val_macro_f1 = float(best)
    # final metrics
    pred = (logits + bias[None,:]).argmax(1)
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix
    p,r,f1,_ = precision_recall_fscore_support(y,pred,labels=list(range(num_classes)),average='macro',zero_division=0)
    per_recall = {langs[c]: float(((y==c)&(pred==c)).sum()/max(1,(y==c).sum())) for c in range(num_classes)}
    cm = confusion_matrix(y,pred,labels=list(range(num_classes))).tolist()
    metrics = {'accuracy': float(accuracy_score(y,pred)), 'macro_precision': float(p), 'macro_recall': float(r), 'macro_f1': float(f1), 'balanced_accuracy': float(balanced_accuracy_score(y,pred)), 'per_language_recall': per_recall, 'confusion_matrix': cm, 'n': int(len(y))}
    bundle = {
        'selected_by': 'fleurs_validation_macro_f1_only',
        'labels': langs,
        'langs': langs,
        'components': [{'name': 'ECAPA-v6-sixlang', 'type': 'ecapa', 'weight': 1.0, 'checkpoint': 'experiments/ecapa_tdnn_scratch/v6_sixlang/checkpoints/best_checkpoint.pt', 'val_macro_f1': float(st.get('best_f1', val_macro_f1))}],
        'validation_bias': [round(float(x), 6) for x in bias.tolist()],
        'validation_metrics': metrics,
        'note': 'Single 6-language ECAPA-TDNN trained from scratch on FLEURS train/val + Kathbath extra_train (no test). Bias fit on validation only. Official FLEURS test not used for selection/tuning.'
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(bundle, open(OUT,'w',encoding='utf-8'), indent=2)
    print('saved', OUT)
    print('val macro_f1', metrics['macro_f1'])
    print('per_language_recall', per_recall)

if __name__ == '__main__':
    main()
