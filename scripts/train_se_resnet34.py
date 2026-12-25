"""Train SE-ResNet34 from scratch on verified variable-length 80-bin Log-Mel cache.
Modes: sanity (500-sample overfit), pilot (short full-split run), full (max 60 epochs).
No pretrained models/features. Test split used only after mode='full' best checkpoint selection.
"""
import os, sys, json, time, math, argparse, random
import numpy as np
import torch
import torch.nn as nn

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from train_ecapa import CACHE, LANGS, VarLenDataset, make_batches, make_balanced_batches, collate, evaluate
from models.se_resnet34 import SE_ResNet34, count_parameters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['sanity', 'pilot', 'full'], required=True)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--weight-mode', choices=['inverse', 'sqrt', 'none'], default='sqrt')
    ap.add_argument('--dropout', type=float, default=0.2)
    ap.add_argument('--weight-decay', type=float, default=0.02)
    ap.add_argument('--label-smoothing', type=float, default=0.05)
    ap.add_argument('--crop-min', type=int, default=600)
    ap.add_argument('--crop-max', type=int, default=800)
    ap.add_argument('--aug-strength', choices=['moderate', 'strong'], default='moderate')
    ap.add_argument('--out-subdir', default=None)
    ap.add_argument('--no-test-eval', action='store_true', help='Never touch official test split')
    ap.add_argument('--cache-dir', default=CACHE, help='Feature cache directory')
    ap.add_argument('--balanced-batches', action='store_true')
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    cdir = args.cache_dir
    flat = np.memmap(os.path.join(cdir, 'logmel_flat.dat'), dtype=np.float16, mode='r',
                     shape=(json.load(open(os.path.join(cdir, 'manifest_cache.json')))['total_frames'], 80))
    offsets = np.load(os.path.join(cdir, 'offsets.npy'))
    lengths = np.load(os.path.join(cdir, 'lengths.npy'))
    labels = np.load(os.path.join(cdir, 'labels.npy'))
    splits = np.load(os.path.join(cdir, 'splits.npy'))
    train_idx = np.where((splits == 'train') | (splits == 'extra_train'))[0]
    val_idx = np.where(splits == 'validation')[0]
    test_idx = np.where(splits == 'test')[0]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.mode == 'sanity':
        sel = np.concatenate([np.where(labels[train_idx] == c)[0][:100] for c in range(5)])
        train_idx_use = train_idx[sel]
        out_dir = os.path.join(ROOT, 'experiments', 'se_resnet34_scratch', 'sanity')
        epochs = args.epochs or 15; bs = 32; augment = False; patience = 15
    elif args.mode == 'pilot':
        train_idx_use = train_idx
        out_dir = os.path.join(ROOT, 'experiments', 'se_resnet34_scratch', args.out_subdir or 'pilot')
        epochs = args.epochs or 12; bs = args.batch_size; augment = True; patience = 5
    else:
        train_idx_use = train_idx
        out_dir = os.path.join(ROOT, 'experiments', 'se_resnet34_scratch', args.out_subdir or 'full')
        epochs = args.epochs or 60; bs = args.batch_size; augment = True; patience = 10
    os.makedirs(os.path.join(out_dir, 'checkpoints'), exist_ok=True)

    counts = np.bincount(labels[train_idx], minlength=5)
    if args.weight_mode == 'inverse':
        w = np.array([len(train_idx) / (5 * max(1, c)) for c in counts], dtype=np.float64)
    elif args.weight_mode == 'sqrt':
        w = np.sqrt(np.array([len(train_idx) / (5 * max(1, c)) for c in counts], dtype=np.float64))
    else:
        w = np.ones(5, dtype=np.float64)
    w = w / w.mean()
    weights = torch.tensor(w, dtype=torch.float32, device=device)

    model = SE_ResNet34(n_mels=80, num_classes=5, dropout=args.dropout).to(device)
    params = count_parameters(model)
    print('SE_ResNet34_scratch params', params, 'device', device, 'train_split', len(train_idx_use),
          'val', len(val_idx), 'mode', args.mode, flush=True)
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
        print('RESUMED from epoch', start_epoch, flush=True)

    t_start = time.time()
    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time(); model.train()
        ds = VarLenDataset(train_idx_use, flat, offsets, lengths, labels, 'train', augment=augment,
                           crop_min=args.crop_min, crop_max=args.crop_max, aug_strength=args.aug_strength)
        batches = make_balanced_batches(train_idx_use, labels, bs, shuffle=True) if args.balanced_batches else make_batches(train_idx_use, lengths, bs, shuffle=True)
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
        val = evaluate(model, flat, offsets, lengths, labels, val_idx, device, batch_size=32, amp=amp)
        ep_sec = time.time() - t0; eta = (epochs - epoch) * ep_sec
        gpu_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1) if amp else 0.0
        rec = {'epoch': epoch, 'train_loss': round(train_loss, 5), 'train_accuracy': round(train_acc, 5),
               'val_loss': round(val['loss'], 5), 'val_accuracy': round(val['accuracy'], 5),
               'val_macro_f1': round(val['macro_f1'], 5), 'val_macro_precision': round(val['macro_precision'], 5),
               'val_macro_recall': round(val['macro_recall'], 5), 'val_balanced_accuracy': round(val['balanced_accuracy'], 5),
               'per_language_recall': val['per_language_recall'], 'grad_norm': round(grad_norm, 3),
               'lr': opt.param_groups[0]['lr'], 'epoch_sec': round(ep_sec, 1), 'gpu_mem_mb': gpu_mb,
               'eta_min': round(eta / 60, 1)}
        history.append(rec)
        with open(log_path, 'a', encoding='utf-8') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        json.dump({'model': 'SE_ResNet34_scratch', 'params': params, 'history': history,
                   'best_val_macro_f1': max(best_f1, val['macro_f1'])}, open(hist_path, 'w', encoding='utf-8'), indent=2)
        print(f"EPOCH {epoch}/{epochs} train_loss {train_loss:.4f} train_acc {train_acc:.4f} val_loss {val['loss']:.4f} val_acc {val['accuracy']:.4f} val_f1 {val['macro_f1']:.4f} grad {grad_norm:.2f} lr {opt.param_groups[0]['lr']:.2e} ep_s {ep_sec:.1f} gpu_MB {gpu_mb} eta_min {eta/60:.1f}", flush=True)
        print('  per_lang_recall', {k: round(v, 3) for k, v in val['per_language_recall'].items()}, flush=True)
        if val['macro_f1'] > best_f1:
            best_f1 = val['macro_f1']; no_imp = 0
            torch.save({'epoch': epoch, 'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'best_f1': best_f1, 'cfg': {'num_classes': 5, 'dropout': args.dropout}, 'labels': LANGS,
                        'params': params}, ckpt_best)
        else:
            no_imp += 1
        torch.save({'epoch': epoch, 'model_state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'optimizer_state_dict': opt.state_dict(), 'scheduler_state_dict': sched.state_dict(),
                    'best_f1': best_f1}, ckpt_latest)
        if args.mode == 'sanity' and epoch >= 10 and train_acc > 0.95 and train_loss < 0.15:
            print('SANITY OVERFIT CONFIRMED', flush=True); break
        if no_imp >= patience:
            print('EARLY STOP at epoch', epoch, flush=True); break

    if args.mode == 'full' and os.path.exists(ckpt_best) and not args.no_test_eval:
        st = torch.load(ckpt_best, map_location='cpu')
        model.load_state_dict(st['model_state_dict'])
        test = evaluate(model, flat, offsets, lengths, labels, test_idx, device, batch_size=32, amp=amp)
        out = {'model': 'SE_ResNet34_scratch', 'params': params, 'best_epoch': st['epoch'],
               'best_val_macro_f1': best_f1, 'test': test, 'train_seconds': round(time.time() - t_start, 1)}
        json.dump(out, open(os.path.join(ROOT, 'results', 'improved', 'se_resnet34_scratch_eval.json'), 'w', encoding='utf-8'), indent=2)
        print('FINAL TEST', {k: round(v, 5) if isinstance(v, float) else v for k, v in test.items() if k not in ('confusion_matrix', 'per_language_recall')}, flush=True)
    print('DONE', args.mode, 'best_val_f1', round(best_f1, 5), 'total_min', round((time.time() - t_start) / 60, 1), flush=True)

if __name__ == '__main__':
    main()
