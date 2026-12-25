import os, sys, json, time, math, random, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = r"C:\Users\PowerX\Documents\Default Project/VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'src'))
from models.temporal_cnn_bilstm import TemporalCNNBiLSTM

LANGS = ['Kannada','Hindi','Tamil','Telugu','Marathi','English']
SIL = 6  # non-speech/silence
NCLASS = 7
IGNORE = -100
SR = 16000
HOP = 160  # 10ms
FRAME_SEC = HOP / SR


def load_cache(cache_dir):
    man = json.load(open(os.path.join(cache_dir, 'manifest_cache.json')))
    flat = np.memmap(os.path.join(cache_dir, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(man['total_frames'], 80))
    offsets = np.load(os.path.join(cache_dir, 'offsets.npy'))
    lengths = np.load(os.path.join(cache_dir, 'lengths.npy'))
    labels = np.load(os.path.join(cache_dir, 'labels.npy'))
    splits = np.load(os.path.join(cache_dir, 'splits.npy'))
    rec_ids = np.load(os.path.join(cache_dir, 'rec_ids.npy'))
    return man, flat, offsets, lengths, labels, splits, rec_ids


def get_feat(flat, offsets, lengths, idx):
    o = int(offsets[idx]); l = int(lengths[idx])
    return np.asarray(flat[o:o+l], dtype=np.float32)  # (T,80)


def rms_energy(feat):
    # proxy for speech activity from logmel: use mean across mel bins
    m = feat.mean(axis=1)
    # normalize to 0..1
    lo, hi = np.percentile(m, 10), np.percentile(m, 90)
    if hi - lo < 1e-6:
        return np.ones(len(m), dtype=bool)
    return m > (lo + 0.2 * (hi - lo))


def make_frame_labels(n_frames, segments, boundary_mask_frames=20):
    # segments: list of (start_frame, end_frame, label) in mel-frame units
    y = np.full(n_frames, SIL, dtype=np.int64)
    for s, e, lab in segments:
        s = max(0, int(s)); e = min(n_frames, int(e))
        if e > s:
            y[s:e] = lab
    # mask boundaries
    for i in range(len(segments) - 1):
        boundary = int(segments[i][1])
        lo = max(0, boundary - boundary_mask_frames)
        hi = min(n_frames, boundary + boundary_mask_frames)
        y[lo:hi] = IGNORE
    return y


def downsample_labels(y, factor=2):
    # y: (T,) with IGNORE possible
    T = len(y)
    out_len = (T + factor - 1) // factor
    out = np.full(out_len, IGNORE, dtype=np.int64)
    for i in range(out_len):
        chunk = y[i*factor:(i+1)*factor]
        valid = chunk[chunk != IGNORE]
        if len(valid) == 0:
            out[i] = IGNORE
        else:
            # majority
            vals, counts = np.unique(valid, return_counts=True)
            out[i] = vals[np.argmax(counts)]
    return out


def add_noise(feat, rng, snr_db=None):
    # feat: (T,80) logmel. Add noise in logmel domain crudely.
    x = feat.copy()
    if snr_db is None:
        snr_db = rng.choice([5, 10, 15, 20])
    noise = rng.randn(*x.shape).astype(np.float32)
    # scale noise relative to signal std
    sig = x.std() + 1e-6
    noise = noise / (noise.std() + 1e-6) * sig * (10 ** (-snr_db / 20.0))
    # colored-ish: smooth along time
    k = rng.randint(1, 5)
    if k > 1:
        kernel = np.ones(k, dtype=np.float32) / k
        for b in range(x.shape[1]):
            noise[:, b] = np.convolve(noise[:, b], kernel, mode='same')
    return x + noise.astype(np.float32)


def sample_crop(feat, max_frames, rng):
    T = feat.shape[0]
    if T <= max_frames:
        return feat, 0
    s = rng.randint(0, T - max_frames + 1)
    return feat[s:s+max_frames], s


class CodeSwitchDataset(Dataset):
    def __init__(self, flat, offsets, lengths, labels, indices, rng_seed=0,
                 max_frames=600, mode='train', augment=True):
        self.flat = flat
        self.offsets = offsets
        self.lengths = lengths
        self.labels = labels
        self.indices = np.array(indices)
        self.max_frames = max_frames
        self.mode = mode
        self.augment = augment
        self.rng = np.random.RandomState(rng_seed)
        # per-language index lists
        self.by_lang = {i: self.indices[labels[self.indices] == i] for i in range(len(LANGS))}
        for i in range(len(LANGS)):
            if len(self.by_lang[i]) == 0:
                # fallback: use any
                self.by_lang[i] = self.indices

    def __len__(self):
        # fixed virtual length
        return 20000 if self.mode == 'train' else 2000

    def _get_one(self, lang_idx):
        pool = self.by_lang[lang_idx]
        idx = pool[self.rng.randint(0, len(pool))]
        return get_feat(self.flat, self.offsets, self.lengths, idx)

    def _make_pure(self):
        lang = int(self.rng.randint(0, len(LANGS)))
        feat = self._get_one(lang)
        # random crop length 1-6s
        n = int(self.rng.randint(100, min(self.max_frames, max(120, feat.shape[0]+1))))
        feat, _ = sample_crop(feat, n, self.rng)
        y = np.full(feat.shape[0], lang, dtype=np.int64)
        # mark low-energy as silence
        sil = ~rms_energy(feat)
        y[sil] = SIL
        return feat, y

    def _make_mixed(self, n_parts=None):
        if n_parts is None:
            n_parts = 2 if self.rng.rand() < 0.75 else 3
        langs = self.rng.choice(len(LANGS), size=n_parts, replace=False).tolist()
        self.rng.shuffle(langs)
        parts = []
        segs = []
        cur = 0
        for i, lang in enumerate(langs):
            feat = self._get_one(lang)
            # 1-4s
            n = int(self.rng.randint(100, 400))
            feat, _ = sample_crop(feat, min(n, feat.shape[0]), self.rng)
            parts.append(feat)
            segs.append((cur, cur + feat.shape[0], lang))
            cur += feat.shape[0]
            if i < n_parts - 1:
                # pause 0-0.5s
                gap = int(self.rng.randint(0, 50))
                if gap > 0:
                    parts.append(np.zeros((gap, 80), dtype=np.float32))
                    cur += gap
        x = np.concatenate(parts, axis=0)
        # crop to max_frames
        if x.shape[0] > self.max_frames:
            # random crop but try to keep a boundary
            s = self.rng.randint(0, x.shape[0] - self.max_frames + 1)
            x = x[s:s+self.max_frames]
            # adjust segs
            new_segs = []
            for ss, ee, lab in segs:
                ss2 = ss - s; ee2 = ee - s
                if ee2 <= 0 or ss2 >= self.max_frames:
                    continue
                new_segs.append((max(0, ss2), min(self.max_frames, ee2), lab))
            segs = new_segs
        y = make_frame_labels(x.shape[0], segs, boundary_mask_frames=15)
        # apply silence detection only where not labeled as speech? keep speech labels; mark silence gaps
        # silence gaps already zeroed but labeled SIL by make_frame_labels default; good
        # but also mark low-energy within speech as SIL only if very low
        # (skip to avoid corrupting labels)
        return x, y

    def __getitem__(self, i):
        r = self.rng.rand()
        if r < 0.35:
            x, y = self._make_pure()
        else:
            x, y = self._make_mixed()
        if self.augment and self.mode == 'train':
            if self.rng.rand() < 0.5:
                x = add_noise(x, self.rng, snr_db=float(self.rng.choice([5,10,15,20])))
            # gain
            if self.rng.rand() < 0.3:
                x = x * float(self.rng.uniform(0.8, 1.2))
        # ensure min length
        if x.shape[0] < 40:
            pad = 40 - x.shape[0]
            x = np.pad(x, ((0,pad),(0,0)))
            y = np.pad(y, (0,pad), constant_values=IGNORE)
        y_ds = downsample_labels(y, factor=2)
        return torch.from_numpy(x.T).float(), torch.from_numpy(y_ds).long(), x.shape[0]


def collate_fn(batch):
    xs, ys, lens = zip(*batch)
    max_t = max(x.shape[1] for x in xs)
    max_y = max(y.shape[0] for y in ys)
    B = len(xs)
    X = torch.zeros(B, xs[0].shape[0], max_t)
    Y = torch.full((B, max_y), IGNORE, dtype=torch.long)
    L = torch.zeros(B, dtype=torch.long)
    for i, (x, y, l) in enumerate(batch):
        X[i, :, :x.shape[1]] = x
        Y[i, :y.shape[0]] = y
        L[i] = l
    return X, Y, L


def make_fixed_val_samples(flat, offsets, lengths, labels, val_indices, n_per_pair=5, seed=42):
    rng = np.random.RandomState(seed)
    by_lang = {i: val_indices[labels[val_indices] == i] for i in range(len(LANGS))}
    samples = []
    def get_one(lang):
        pool = by_lang[lang]
        return get_feat(flat, offsets, lengths, pool[rng.randint(0, len(pool))])
    # pairs - all 15
    for a in range(len(LANGS)):
        for b in range(a+1, len(LANGS)):
            for _ in range(n_per_pair):
                fa = get_one(a); fb = get_one(b)
                la = int(rng.randint(100, 350)); lb = int(rng.randint(100, 350))
                fa,_ = sample_crop(fa, min(la, fa.shape[0]), rng)
                fb,_ = sample_crop(fb, min(lb, fb.shape[0]), rng)
                gap = int(rng.randint(0, 40))
                x = np.concatenate([fa, np.zeros((gap,80),dtype=np.float32), fb], axis=0)
                segs = [(0, fa.shape[0], a), (fa.shape[0]+gap, fa.shape[0]+gap+fb.shape[0], b)]
                y = make_frame_labels(x.shape[0], segs, boundary_mask_frames=15)
                samples.append({'x':x, 'y':y, 'kind':'pair', 'langs':[a,b]})
    # triples
    triples = [(0,1,5),(2,3,5),(4,1,5),(0,2,4),(1,3,4),(0,3,5)]
    for t in triples:
        for _ in range(n_per_pair):
            parts=[]; segs=[]; cur=0
            for lang in t:
                f = get_one(lang); n = int(rng.randint(100,300))
                f,_ = sample_crop(f, min(n,f.shape[0]), rng)
                segs.append((cur, cur+f.shape[0], lang)); parts.append(f); cur+=f.shape[0]
                gap=int(rng.randint(0,30)); parts.append(np.zeros((gap,80),dtype=np.float32)); cur+=gap
            x=np.concatenate(parts,axis=0)
            y=make_frame_labels(x.shape[0], segs, boundary_mask_frames=15)
            samples.append({'x':x,'y':y,'kind':'triple','langs':list(t)})
    # pure single
    for lang in range(len(LANGS)):
        for _ in range(n_per_pair):
            f = get_one(lang); n = int(rng.randint(150, 500))
            f,_ = sample_crop(f, min(n,f.shape[0]), rng)
            y = make_frame_labels(f.shape[0], [(0,f.shape[0],lang)], boundary_mask_frames=0)
            sil = ~rms_energy(f); y[sil] = SIL
            samples.append({'x':f,'y':y,'kind':'single','langs':[lang]})
    return samples


@torch.no_grad()
def evaluate_model(model, samples, device, batch_size=16):
    model.eval()
    cm = np.zeros((len(LANGS), len(LANGS)), dtype=np.int64)
    total=0; correct=0
    exact=0; exact_n=0
    seg_correct=0; seg_total=0
    for i in range(0, len(samples), batch_size):
        batch = samples[i:i+batch_size]
        max_t = max(s['x'].shape[0] for s in batch)
        X = torch.zeros(len(batch), 80, max_t)
        L = torch.zeros(len(batch), dtype=torch.long)
        for j,s in enumerate(batch):
            X[j,:,:s['x'].shape[0]] = torch.from_numpy(s['x'].T)
            L[j]=s['x'].shape[0]
        logits = model(X.to(device), L.to(device))  # (B,T',C)
        pred = logits.argmax(dim=-1).cpu().numpy()
        for j,s in enumerate(batch):
            y_ds = downsample_labels(s['y'], factor=2)
            n = min(len(y_ds), pred.shape[1])
            pj = pred[j,:n]
            yj = y_ds[:n]
            mask = (yj != IGNORE) & (yj != SIL)
            total += int(mask.sum())
            correct += int((pj[mask] == yj[mask]).sum())
            for t in np.where(mask)[0]:
                yt = int(yj[t]); pt = int(pj[t])
                if 0 <= yt < len(LANGS) and 0 <= pt < len(LANGS):
                    cm[yt, pt] += 1
            for (ss,se,lab) in _segments_from_y(s['y']):
                mid = (ss+se)//2
                mi = mid//2
                if mi < n:
                    seg_total += 1
                    if int(pj[mi]) == lab:
                        seg_correct += 1
            counts = {}
            for t in range(n):
                if yj[t] == IGNORE or yj[t] == SIL: continue
                if pj[t] == SIL or pj[t] == IGNORE: continue
                counts[int(pj[t])] = counts.get(int(pj[t]), 0) + 1
            pred_set = {k for k,v in counts.items() if v*0.02 >= 1.0}
            true_set = set(int(x) for x in s['langs'])
            exact_n += 1
            if pred_set == true_set:
                exact += 1
    f1s = []
    for c in range(len(LANGS)):
        tp = cm[c,c]
        fp = cm[:,c].sum() - tp
        fn = cm[c,:].sum() - tp
        prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
        rec = tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0
        f1s.append(f1)
    return {
        'frame_acc': float(correct/max(1,total)),
        'frame_macro_f1': float(np.mean(f1s)),
        'frame_f1_per_lang': {LANGS[i]: float(f1s[i]) for i in range(len(LANGS))},
        'segment_acc': float(seg_correct/max(1,seg_total)),
        'exact_set_acc': float(exact/max(1,exact_n)),
        'n_samples': len(samples),
    }


def _segments_from_y(y):
    segs=[]; i=0; n=len(y)
    while i < n:
        lab = int(y[i])
        j=i+1
        while j<n and int(y[j])==lab: j+=1
        if lab != SIL and lab != IGNORE:
            segs.append((i,j,lab))
        i=j
    return segs


def train_one_epoch(model, loader, opt, scaler, device, epoch):
    model.train()
    ce = nn.CrossEntropyLoss(ignore_index=IGNORE)
    total_loss=0; total=0; correct=0; nsteps=0
    t0=time.time()
    for X,Y,L in loader:
        X=X.to(device); Y=Y.to(device); L=L.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):
            logits = model(X,L)
            Tm = logits.shape[1]
            if Y.shape[1] < Tm:
                Yp = torch.full((Y.shape[0],Tm), IGNORE, dtype=torch.long, device=device)
                Yp[:,:Y.shape[1]] = Y
                Y = Yp
            elif Y.shape[1] > Tm:
                Y = Y[:,:Tm]
            loss = ce(logits.reshape(-1,NCLASS), Y.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update()
        total_loss += float(loss.item())
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            mask = Y != IGNORE
            total += int(mask.sum().item())
            correct += int(((pred==Y)&mask).sum().item())
        nsteps += 1
    return {'loss': total_loss/max(1,nsteps), 'frame_acc': correct/max(1,total), 'sec': time.time()-t0}


def save_ckpt(path, model, opt, scaler, epoch, best, cfg):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'model_state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),
                'scaler_state_dict':scaler.state_dict(),'epoch':epoch,'best':best,'cfg':cfg,
                'arch':'temporal_cnn_bilstm','langs':LANGS,'nclass':NCLASS}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-dir', default=os.path.join(ROOT,'data/features/ecapa_six'))
    ap.add_argument('--out', default=os.path.join(ROOT,'experiments/v8_temporal_scratch'))
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--max-frames', type=int, default=600)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--smoke-only', action='store_true')
    ap.add_argument('--overfit-only', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', device)
    man, flat, offsets, lengths, labels, splits, rec_ids = load_cache(args.cache_dir)
    train_idx = np.where(np.isin(splits, ['train','extra_train']))[0]
    val_idx = np.where(splits == 'validation')[0]
    print('train recs', len(train_idx), 'val recs', len(val_idx))

    cfg = {'n_mels':80,'cnn_channels':128,'lstm_hidden':128,'lstm_layers':2,'num_classes':NCLASS,'dropout':0.3}
    model = TemporalCNNBiLSTM(**cfg).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print('params', nparams)

    val_samples = make_fixed_val_samples(flat, offsets, lengths, labels, val_idx, n_per_pair=5, seed=42)
    print('val samples', len(val_samples))

    # smoke test
    ds_smoke = CodeSwitchDataset(flat, offsets, lengths, labels, train_idx[:200], rng_seed=0, max_frames=args.max_frames, mode='train')
    dl_smoke = DataLoader(ds_smoke, batch_size=4, shuffle=True, collate_fn=collate_fn)
    X,Y,L = next(iter(dl_smoke))
    X=X.to(device); Y=Y.to(device); L=L.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=='cuda'))
    with torch.amp.autocast('cuda', enabled=(device.type=='cuda')):
        logits = model(X,L)
        Tm = min(logits.shape[1], Y.shape[1])
        loss = nn.CrossEntropyLoss(ignore_index=IGNORE)(logits[:,:Tm].reshape(-1,NCLASS), Y[:,:Tm].reshape(-1))
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    print('smoke ok loss', float(loss.item()), 'logits', tuple(logits.shape))

    # tiny overfit on fixed subset
    print('tiny overfit...')
    model2 = TemporalCNNBiLSTM(**cfg).to(device)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=2e-3)
    scaler2 = torch.amp.GradScaler('cuda', enabled=(device.type=='cuda'))
    ds_tmp = CodeSwitchDataset(flat, offsets, lengths, labels, train_idx[:300], rng_seed=123, max_frames=400, mode='train', augment=False)
    fixed = [ds_tmp[i] for i in range(64)]
    class _Fixed(torch.utils.data.Dataset):
        def __len__(self): return len(fixed)
        def __getitem__(self, i): return fixed[i]
    dl_over = DataLoader(_Fixed(), batch_size=8, shuffle=True, collate_fn=collate_fn)
    for ep in range(40):
        st = train_one_epoch(model2, dl_over, opt2, scaler2, device, ep)
        if (ep+1) % 10 == 0:
            print('overfit ep', ep+1, 'loss', round(st['loss'],4), 'frame_acc', round(st['frame_acc'],4))
    print('overfit final frame_acc', round(st['frame_acc'],4))
    if args.smoke_only:
        print('SMOKE ONLY DONE'); return
    if args.overfit_only:
        print('OVERFIT ONLY DONE'); return

    os.makedirs(args.out, exist_ok=True)
    ckpt_dir = os.path.join(args.out, 'checkpoints'); os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(args.out, 'train_log.jsonl')
    ds_train = CodeSwitchDataset(flat, offsets, lengths, labels, train_idx, rng_seed=42, max_frames=args.max_frames, mode='train', augment=True)
    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    model = TemporalCNNBiLSTM(**cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type=='cuda'))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = -1.0; best_ep = -1; noimp=0
    history=[]
    start_ep=0
    last_ck = os.path.join(ckpt_dir, 'last_checkpoint.pt')
    best_ck = os.path.join(ckpt_dir, 'best_checkpoint.pt')
    if args.resume and os.path.exists(last_ck):
        st = torch.load(last_ck, map_location=device)
        model.load_state_dict(st['model_state_dict']); opt.load_state_dict(st['optimizer_state_dict'])
        scaler.load_state_dict(st['scaler_state_dict']); start_ep = st['epoch']+1; best=st.get('best',-1); best_ep=start_ep-1
        print('resumed from epoch', start_ep)
    for ep in range(start_ep, args.epochs):
        tr = train_one_epoch(model, dl_train, opt, scaler, device, ep)
        val = evaluate_model(model, val_samples, device)
        sched.step()
        score = 0.5*val['frame_macro_f1'] + 0.5*val['segment_acc']
        row = {'epoch': ep+1, **tr, **{f'val_{k}':v for k,v in val.items() if k!='frame_f1_per_lang'}, 'score': score}
        history.append(row)
        with open(log_path,'a',encoding='utf-8') as f: f.write(json.dumps(row, ensure_ascii=False)+'\n')
        print(f"EPOCH {ep+1}/{args.epochs} loss={tr['loss']:.4f} tr_frame_acc={tr['frame_acc']:.4f} val_frame_f1={val['frame_macro_f1']:.4f} val_seg_acc={val['segment_acc']:.4f} val_exact={val['exact_set_acc']:.4f} score={score:.4f} sec={tr['sec']:.1f}")
        save_ckpt(last_ck, model,opt,scaler,ep,best,cfg)
        if score > best:
            best=score; best_ep=ep+1; noimp=0
            save_ckpt(best_ck, model,opt,scaler,ep,best,cfg)
            json.dump({'best_score':best,'best_epoch':best_ep,'val':val}, open(os.path.join(args.out,'best_metrics.json'),'w'), indent=2)
            print('  saved best')
        else:
            noimp+=1
            if noimp >= args.patience:
                print('early stop at epoch', ep+1)
                break
    json.dump({'history':history,'best_score':best,'best_epoch':best_ep,'cfg':cfg,'nparams':nparams}, open(os.path.join(args.out,'history.json'),'w'), indent=2)
    print('DONE best_score', best, 'best_epoch', best_ep)

if __name__ == '__main__':
    main()
