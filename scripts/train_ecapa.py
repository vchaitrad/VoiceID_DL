"""Train from-scratch ECAPA-TDNN on variable-length FLEURS log-mel cache.
No pretrained models/features. Supports mandatory small-subset sanity check and full training.
"""
import os, sys, json, time, math, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, balanced_accuracy_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = r"C:\Users\PowerX\Documents\Default Project/VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'src'))
from models.ecapa_tdnn import ECAPA_TDNN, count_parameters

CACHE = os.path.join(ROOT, 'data', 'features', 'ecapa_varlen')
DEFAULT_LANGS = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']
LANGS = list(DEFAULT_LANGS)


class VarLenDataset(Dataset):
    def __init__(self, indices, flat, offsets, lengths, labels, split, augment=False,
                 crop_min=600, crop_max=800, max_eval_frames=3000, aug_strength='moderate'):
        self.indices = np.asarray(indices)
        self.flat = flat; self.offsets = offsets; self.lengths = lengths
        self.labels = labels; self.split = split; self.augment = augment
        self.crop_min = crop_min; self.crop_max = crop_max
        self.max_eval_frames = max_eval_frames; self.aug_strength = aug_strength

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        L = int(self.lengths[idx]); off = int(self.offsets[idx])
        x = np.asarray(self.flat[off:off + L], dtype=np.float32).T.copy()  # (80,L)
        y = int(self.labels[idx])
        if self.augment:
            crop = int(random.randint(self.crop_min, self.crop_max))
            if L > crop:
                s = random.randint(0, L - crop)
                x = x[:, s:s + crop]
                valid = crop
            else:
                valid = L
                if L < crop:
                    x = np.pad(x, ((0, 0), (0, crop - L)))
            strong = (self.aug_strength == 'strong')
            # approx speed perturbation: temporal resampling (0.9/1.1)
            if random.random() < (0.50 if strong else 0.30):
                factor = random.choice([0.9, 1.1])
                new_len = max(64, int(valid * factor))
                xi = np.arange(new_len, dtype=np.float32) * (valid / new_len)
                xp = np.empty((x.shape[0], new_len), dtype=np.float32)
                for f in range(x.shape[0]):
                    xp[f] = np.interp(xi, np.arange(valid, dtype=np.float32), x[f, :valid])
                crop_x = x.shape[1]
                if new_len < crop_x:
                    x = np.pad(xp, ((0, 0), (0, crop_x - new_len)))
                else:
                    x = xp[:, :crop_x]
                valid = min(new_len, crop_x)
            # SpecAugment (time + freq masks) within valid region
            F, T = x.shape
            if random.random() < (0.95 if strong else 0.8):
                nm = 3 if strong else 2
                max_w = min(140 if strong else 55, max(5, valid // (8 if strong else 10)))
                for _ in range(nm):
                    w = random.randint(1, max_w)
                    s = random.randint(0, max(0, valid - w))
                    x[:, s:s + w] = 0.0
            if random.random() < (0.80 if strong else 0.5):
                nm = 3 if strong else 2
                fw = 18 if strong else 10
                for _ in range(nm):
                    w = random.randint(1, fw)
                    s = random.randint(0, F - w)
                    x[s:s + w, :valid] = 0.0
            # additive noise (white/pink/brown-like via spectral tilt) + band-limited noise
            if random.random() < (0.85 if strong else 0.55):
                n = np.random.normal(0, 1.0, size=(F, valid)).astype(np.float32)
                tilt = random.choice(['white', 'pink', 'brown', 'lowrumble', 'hiss'])
                freqs = np.linspace(1.0, float(F), F, dtype=np.float32)[:, None]
                if tilt == 'pink':
                    n = n / np.sqrt(freqs)
                elif tilt == 'brown':
                    n = n / freqs
                elif tilt == 'lowrumble':
                    n = n * np.exp(-freqs / max(8.0, F * 0.15))
                elif tilt == 'hiss':
                    n = n * np.exp(-(F - freqs) / max(8.0, F * 0.2))
                n = n / (np.std(n) + 1e-6)
                snr_db = random.uniform(0, 20) if strong else random.uniform(5, 25)
                sig_power = float(np.std(x[:, :valid]) + 1e-6)
                noise_power = sig_power / (10 ** (snr_db / 20.0))
                x[:, :valid] += (noise_power * n).astype(np.float32)
            # simulated crowd/babble/background conversation: modulated band noise bursts
            if random.random() < (0.45 if strong else 0.25):
                n = np.random.normal(0, 1.0, size=(F, valid)).astype(np.float32)
                freqs = np.linspace(0, 1, F, dtype=np.float32)[:, None]
                band = np.exp(-((freqs - random.uniform(0.2, 0.6)) ** 2) / (2 * random.uniform(0.03, 0.12) ** 2))
                mod = 0.4 + 0.6 * np.abs(np.sin(np.linspace(0, random.uniform(2, 8) * np.pi, valid, dtype=np.float32)))[None, :]
                n = n * band * mod
                n = n / (np.std(n) + 1e-6)
                snr_db = random.uniform(3, 18)
                sig_power = float(np.std(x[:, :valid]) + 1e-6)
                x[:, :valid] += (sig_power / (10 ** (snr_db / 20.0)) * n).astype(np.float32)
            # room reverberation-like temporal smearing in log-mel domain
            if random.random() < (0.35 if strong else 0.18):
                rt = random.randint(3, min(18, max(4, valid // 20)))
                kernel = np.exp(-np.arange(rt, dtype=np.float32) / max(1.0, rt / 3.0))
                kernel = kernel / kernel.sum()
                rev = np.zeros_like(x[:, :valid])
                for k in range(rt):
                    rev[:, k:] += kernel[k] * x[:, :valid - k]
                mix = random.uniform(0.15, 0.45)
                x[:, :valid] = (1 - mix) * x[:, :valid] + mix * rev
            # microphone / channel variation: gain, offset, random frequency tilt
            if random.random() < (0.85 if strong else 0.6):
                gain = random.uniform(0.7, 1.3)
                offset = random.uniform(-0.35, 0.35)
                tilt = np.linspace(random.uniform(-0.2, 0.2), random.uniform(-0.2, 0.2), F, dtype=np.float32)[:, None]
                x[:, :valid] = x[:, :valid] * gain + offset + tilt
            # occasional narrowband interference (fan/electrical hum-like)
            if random.random() < (0.25 if strong else 0.12):
                center = random.randint(0, F - 1)
                width = random.randint(1, max(2, F // 20))
                lo = max(0, center - width); hi = min(F, center + width)
                hum = random.uniform(0.05, 0.3) * np.sin(np.linspace(0, random.uniform(4, 20) * np.pi, valid, dtype=np.float32))[None, :]
                x[lo:hi, :valid] += hum.astype(np.float32)
        else:
            valid = min(L, self.max_eval_frames)
            x = x[:, :valid]
        return torch.from_numpy(x), y, valid


def make_batches(indices, lengths, batch_size, shuffle=True):
    # Return positions into `indices` (not global flat indices) so Dataset.__getitem__ maps correctly.
    indices = np.asarray(indices)
    pos = np.arange(len(indices))
    lens = lengths[indices]
    if shuffle:
        order = np.argsort(lens + np.random.uniform(-100, 100, size=len(lens)))
        pos = pos[order]
        batches = [pos[i:i + batch_size] for i in range(0, len(pos), batch_size)]
        random.shuffle(batches)
    else:
        order = np.argsort(lens)
        pos = pos[order]
        batches = [pos[i:i + batch_size] for i in range(0, len(pos), batch_size)]
    return batches


def make_balanced_batches(indices, labels, batch_size, shuffle=True, num_classes=5):
    indices = np.asarray(indices)
    pos_by_lab = {c: np.where(labels[indices] == c)[0] for c in range(num_classes)}
    per_cls = max(1, batch_size // num_classes)
    if shuffle:
        for c in range(num_classes): np.random.shuffle(pos_by_lab[c])
    lens = [len(pos_by_lab[c]) for c in range(num_classes)]
    nb = max(1, min((l // per_cls) for l in lens if l > 0))
    batches = []
    for i in range(nb):
        parts = []
        for c in range(num_classes):
            pool = pos_by_lab[c]
            if len(pool) == 0:
                continue
            start = (i * per_cls) % len(pool)
            take = [pool[(start + k) % len(pool)] for k in range(per_cls)]
            parts.append(np.array(take))
        b = np.concatenate(parts)
        if shuffle: np.random.shuffle(b)
        batches.append(b)
    if shuffle: np.random.shuffle(batches)
    return batches


def collate(batch):
    max_t = max(b[2] for b in batch)
    F = batch[0][0].shape[0]
    x = np.zeros((len(batch), F, max_t), dtype=np.float32)
    mask = np.zeros((len(batch), max_t), dtype=np.bool_)
    ys = []
    for i, (xi, y, valid) in enumerate(batch):
        t = min(xi.shape[1], max_t)
        x[i, :, :t] = xi[:, :t]
        mask[i, :valid] = True
        ys.append(y)
    return torch.from_numpy(x), torch.from_numpy(mask), torch.tensor(ys, dtype=torch.long)


@torch.no_grad()
def evaluate(model, flat, offsets, lengths, labels, indices, device, batch_size=32, amp=True, num_classes=5, lang_names=None):
    lang_names = lang_names or LANGS
    model.eval()
    ds = VarLenDataset(indices, flat, offsets, lengths, labels, 'eval', augment=False)
    batches = make_batches(indices, lengths, batch_size, shuffle=False)
    all_probs = []; all_y = []
    loss_sum = 0.0; n = 0
    crit = nn.CrossEntropyLoss()
    for bi in batches:
        x, mask, y = collate([ds[int(j)] for j in bi])
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        with torch.amp.autocast('cuda', enabled=(amp and device == 'cuda')):
            logits, _ = model(x, mask)
        loss = crit(logits.float(), y)
        loss_sum += float(loss.item()) * len(y); n += len(y)
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        all_y.append(y.cpu().numpy())
    probs = np.concatenate(all_probs); ys = np.concatenate(all_y)
    pred = probs.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(ys, pred, labels=list(range(num_classes)), average='macro', zero_division=0)
    per_recall = {lang_names[c]: float(np.sum((ys == c) & (pred == c)) / max(1, np.sum(ys == c))) for c in range(num_classes)}
    return {'loss': loss_sum / max(n, 1), 'accuracy': float(accuracy_score(ys, pred)),
            'macro_precision': float(p), 'macro_recall': float(r), 'macro_f1': float(f1),
            'balanced_accuracy': float(balanced_accuracy_score(ys, pred)),
            'per_language_recall': per_recall,
            'confusion_matrix': confusion_matrix(ys, pred, labels=list(range(num_classes))).tolist(),
            'n': int(len(ys))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['sanity', 'full'], required=True)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--channels', type=int, default=384)
    ap.add_argument('--no-augment', action='store_true')
    ap.add_argument('--out-subdir', default='full')
    ap.add_argument('--weight-mode', choices=['inverse','sqrt','none'], default='inverse')
    ap.add_argument('--dropout', type=float, default=0.2)
    ap.add_argument('--weight-decay', type=float, default=0.02)
    ap.add_argument('--label-smoothing', type=float, default=0.05)
    ap.add_argument('--crop-min', type=int, default=600)
    ap.add_argument('--crop-max', type=int, default=800)
    ap.add_argument('--aug-strength', choices=['moderate','strong'], default='moderate')
    ap.add_argument('--eval-tag', default='eval')
    ap.add_argument('--balanced-batches', action='store_true', help='Equal classes per mini-batch')
    ap.add_argument('--no-test-eval', action='store_true', help='Never touch official test split')
    ap.add_argument('--cache-dir', default=CACHE, help='Feature cache directory')
    ap.add_argument('--patience', type=int, default=10, help='Early stopping patience (epochs without val macro-F1 improvement)')
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    cache = args.cache_dir
    manifest = json.load(open(os.path.join(cache, 'manifest_cache.json')))
    flat = np.memmap(os.path.join(cache, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(manifest['total_frames'], 80))
    offsets = np.load(os.path.join(cache, 'offsets.npy'))
    lengths = np.load(os.path.join(cache, 'lengths.npy'))
    labels = np.load(os.path.join(cache, 'labels.npy'))
    splits = np.load(os.path.join(cache, 'splits.npy'))
    train_idx = np.where(np.isin(splits, ['train', 'extra_train']))[0]
    val_idx = np.where(splits == 'validation')[0]
    test_idx = np.where(splits == 'test')[0]
    num_classes = int(labels.max()) + 1
    global LANGS
    if 'langs' in manifest:
        LANGS = list(manifest['langs'])
    elif 'label_order' in manifest:
        LANGS = list(manifest['label_order'])
    elif num_classes == len(DEFAULT_LANGS):
        LANGS = list(DEFAULT_LANGS)
    else:
        LANGS = [f'class_{i}' for i in range(num_classes)]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.mode == 'sanity':
        # balanced 100/class, no augmentation
        sel = np.concatenate([np.where(labels[train_idx] == c)[0][:100] for c in range(num_classes)])
        train_idx_use = train_idx[sel]
        out_dir = os.path.join(ROOT, 'experiments', 'ecapa_tdnn_scratch', args.out_subdir)
        epochs = args.epochs or 20
        bs = 32; augment = False; patience = 20
    else:
        train_idx_use = train_idx
        out_dir = os.path.join(ROOT, 'experiments', 'ecapa_tdnn_scratch', args.out_subdir)
        epochs = args.epochs or 60
        bs = args.batch_size; augment = not args.no_augment; patience = args.patience
    os.makedirs(os.path.join(out_dir, 'checkpoints'), exist_ok=True)

    counts = np.bincount(labels[train_idx], minlength=num_classes)
    if args.weight_mode == 'inverse':
        w = np.array([len(train_idx) / (num_classes * max(1, c)) for c in counts], dtype=np.float64)
    elif args.weight_mode == 'sqrt':
        w = np.sqrt(np.array([len(train_idx) / (num_classes * max(1, c)) for c in counts], dtype=np.float64))
    else:
        w = np.ones(num_classes, dtype=np.float64)
    w = w / w.mean()
    weights = torch.tensor(w, dtype=torch.float32, device=device)
    model = ECAPA_TDNN(n_mels=80, channels=args.channels, scale=8, emb_dim=256, num_classes=num_classes, dropout=args.dropout).to(device)
    params = count_parameters(model)
    print('ECAPA_TDNN params', params, 'device', device, 'train_split', len(train_idx_use), 'val', len(val_idx), flush=True)
    print(model, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = epochs * math.ceil(len(train_idx_use) / bs)
    warmup = max(1, int(0.05 * total_steps))
    def lr_lambda(step):
        if step < warmup: return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp = device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    ckpt_best = os.path.join(out_dir, 'checkpoints', 'best_checkpoint.pt')
    ckpt_latest = os.path.join(out_dir, 'checkpoints', 'latest_checkpoint.pt')
    log_path = os.path.join(out_dir, 'train_log.txt')
    hist_path = os.path.join(out_dir, 'history.json')
    history = json.load(open(hist_path))['history'] if (args.resume and os.path.exists(hist_path)) else []
    best_f1 = -1.0; no_imp = 0; start_epoch = 0
    if args.resume and os.path.exists(ckpt_latest):
        st = torch.load(ckpt_latest, map_location='cpu')
        model.load_state_dict(st['model_state_dict']); opt.load_state_dict(st['optimizer_state_dict'])
        sched.load_state_dict(st['scheduler_state_dict']); start_epoch = int(st['epoch'])
        best_f1 = float(st.get('best_f1', -1.0))
        print('RESUMED from epoch', start_epoch, 'best_f1', best_f1, flush=True)

    t_start = time.time()
    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()
        model.train()
        ds = VarLenDataset(train_idx_use, flat, offsets, lengths, labels, 'train', augment=augment,
                               crop_min=args.crop_min, crop_max=args.crop_max, aug_strength=args.aug_strength)
        if args.balanced_batches:
            batches = make_balanced_batches(train_idx_use, labels, bs, shuffle=True, num_classes=num_classes)
        else:
            batches = make_batches(train_idx_use, lengths, bs, shuffle=True)
        tot_loss = 0.0; nb = 0; correct = 0; seen = 0; grad_norm = 0.0
        for bi in batches:
            x, mask, y = collate([ds[int(j)] for j in bi])
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=amp):
                logits, _ = model(x, mask)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
            scaler.step(opt); scaler.update(); sched.step()
            tot_loss += float(loss.item()); nb += 1
            correct += int((logits.argmax(1) == y).sum().item()); seen += len(y)
        train_loss = tot_loss / max(nb, 1); train_acc = correct / max(seen, 1)
        val = evaluate(model, flat, offsets, lengths, labels, val_idx, device, batch_size=32, amp=amp, num_classes=num_classes, lang_names=LANGS)
        ep_sec = time.time() - t0
        elapsed = time.time() - t_start
        eta = (epochs - epoch) * ep_sec
        gpu_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1) if amp else 0.0
        rec = {'epoch': epoch, 'train_loss': round(train_loss, 5), 'train_accuracy': round(train_acc, 5),
               'val_loss': round(val['loss'], 5), 'val_accuracy': round(val['accuracy'], 5),
               'val_macro_f1': round(val['macro_f1'], 5), 'val_macro_precision': round(val['macro_precision'], 5),
               'val_macro_recall': round(val['macro_recall'], 5), 'val_balanced_accuracy': round(val['balanced_accuracy'], 5),
               'per_language_recall': val['per_language_recall'], 'grad_norm': round(grad_norm, 3),
               'lr': opt.param_groups[0]['lr'], 'epoch_sec': round(ep_sec, 1), 'gpu_mem_mb': gpu_mb,
               'eta_min': round(eta / 60, 1)}
        history.append(rec)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        json.dump({'model': 'ECAPA_TDNN_scratch', 'params': params, 'history': history,
                   'best_val_macro_f1': max(best_f1, val['macro_f1'])}, open(hist_path, 'w', encoding='utf-8'), indent=2)
        print(f"EPOCH {epoch}/{epochs} train_loss {train_loss:.4f} train_acc {train_acc:.4f} val_loss {val['loss']:.4f} val_acc {val['accuracy']:.4f} val_f1 {val['macro_f1']:.4f} grad {grad_norm:.2f} lr {opt.param_groups[0]['lr']:.2e} ep_s {ep_sec:.1f} gpu_MB {gpu_mb} eta_min {eta/60:.1f}", flush=True)
        print('  per_lang_recall', {k: round(v, 3) for k, v in val['per_language_recall'].items()}, flush=True)
        if val['macro_f1'] > best_f1:
            best_f1 = val['macro_f1']; no_imp = 0
            torch.save({'epoch': epoch, 'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'best_f1': best_f1, 'cfg': {'channels': args.channels, 'emb_dim': 256, 'num_classes': num_classes, 'dropout': args.dropout},
                        'labels': LANGS}, ckpt_best)
        else:
            no_imp += 1
        torch.save({'epoch': epoch, 'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'optimizer_state_dict': opt.state_dict(), 'scheduler_state_dict': sched.state_dict(),
                    'best_f1': best_f1}, ckpt_latest)
        if args.mode == 'sanity' and epoch >= 12 and train_acc > 0.95 and train_loss < 0.1:
            print('SANITY OVERFIT CONFIRMED', flush=True); break
        if args.mode == 'full' and no_imp >= patience:
            print('EARLY STOP at epoch', epoch, flush=True); break

    if args.mode == 'full' and os.path.exists(ckpt_best) and not args.no_test_eval:
        st = torch.load(ckpt_best, map_location='cpu')
        model.load_state_dict(st['model_state_dict'])
        test = evaluate(model, flat, offsets, lengths, labels, test_idx, device, batch_size=32, amp=amp, num_classes=num_classes, lang_names=LANGS)
        # single-recording latency estimate
        t0 = time.time()
        _ = evaluate(model, flat, offsets, lengths, labels, test_idx[:64], device, batch_size=32, amp=amp, num_classes=num_classes, lang_names=LANGS)
        lat = (time.time() - t0) / 64
        os.makedirs(os.path.join(ROOT, 'results', 'improved'), exist_ok=True)
        out = {'model': 'ECAPA_TDNN_scratch', 'params': params, 'best_epoch': st['epoch'],
               'best_val_macro_f1': best_f1, 'test': test, 'inference_sec_per_recording': lat,
               'train_counts': counts.tolist(), 'train_seconds': round(time.time() - t_start, 1)}
        json.dump(out, open(os.path.join(ROOT, 'results', 'improved', 'ecapa_' + args.eval_tag + '_eval.json'), 'w', encoding='utf-8'), indent=2)
        print('FINAL TEST', {k: round(v, 5) if isinstance(v, float) else v for k, v in test.items() if k not in ('confusion_matrix', 'per_language_recall')}, flush=True)
    print('DONE', args.mode, 'best_val_f1', round(best_f1, 5), 'total_min', round((time.time() - t_start) / 60, 1), flush=True)

if __name__ == '__main__':
    main()
