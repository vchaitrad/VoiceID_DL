"""Memory-safe merge of feature shards into final cache.

Computes train-only normalization stats via streaming, then writes
normalized arrays to disk using memmap (no full float32 copy in RAM).
"""
import os, glob, numpy as np

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
SHARD_DIR = os.path.join(ROOT, 'data', 'features', 'shards')
OUT_NPZ = os.path.join(ROOT, 'data', 'features', 'fleurs_features.npz')
OUT_MFCC = os.path.join(ROOT, 'data', 'features', 'mfcc.npy')
OUT_LOGMEL = os.path.join(ROOT, 'data', 'features', 'logmel.npy')

shards = sorted(glob.glob(os.path.join(SHARD_DIR, '*.npz')))
print('shards', len(shards))

# Pass 1: gather metadata and compute train stats
total = 0
train_count = 0
mfcc_sum = None
mfcc_sumsq = None
logmel_sum = None
logmel_sumsq = None
n_mels = None
t_dim = None
meta_ids=[]; meta_rec=[]; meta_lang=[]; meta_split=[]

for sp in shards:
    z = np.load(sp, allow_pickle=True)
    mfcc = z['mfcc']
    logmel = z['logmel']
    splits = z['splits']
    ids=z['ids']; rec=z['rec_ids']; langs=z['langs']
    n = len(ids)
    total += n
    if n_mels is None:
        n_mels = logmel.shape[1]
        t_dim = logmel.shape[2]
        mfcc_sum = np.zeros(mfcc.shape[1], dtype=np.float64)
        mfcc_sumsq = np.zeros(mfcc.shape[1], dtype=np.float64)
        logmel_sum = np.zeros(n_mels, dtype=np.float64)
        logmel_sumsq = np.zeros(n_mels, dtype=np.float64)
    train_mask = splits == 'train'
    mt = mfcc[train_mask].astype(np.float64)
    if len(mt):
        mfcc_sum += mt.sum(axis=0)
        mfcc_sumsq += (mt*mt).sum(axis=0)
    lt = logmel[train_mask].astype(np.float32)  # (n, mels, t)
    if len(lt):
        # sum over n and t for per-mel-bin stats
        logmel_sum += lt.sum(axis=(0,2)).astype(np.float64)
        logmel_sumsq += (lt.astype(np.float64)**2).sum(axis=(0,2))
        train_count += lt.shape[0] * lt.shape[2]  # count per mel bin
    meta_ids.append(ids); meta_rec.append(rec); meta_lang.append(langs); meta_split.append(splits)
    print('pass1', os.path.basename(sp), 'n', n)

ids=np.concatenate(meta_ids); rec_ids=np.concatenate(meta_rec); langs=np.concatenate(meta_lang); splits=np.concatenate(meta_split)
# train counts
train_n = int((splits=='train').sum())
mfcc_mean = (mfcc_sum / max(train_n,1)).astype(np.float32)
mfcc_var = (mfcc_sumsq / max(train_n,1) - (mfcc_sum/max(train_n,1))**2)
mfcc_std = np.sqrt(np.maximum(mfcc_var, 1e-8)).astype(np.float32)
logmel_mean = (logmel_sum / max(train_count,1)).astype(np.float32)
logmel_var = (logmel_sumsq / max(train_count,1) - (logmel_sum/max(train_count,1))**2)
logmel_std = np.sqrt(np.maximum(logmel_var, 1e-8)).astype(np.float32)

print('total', total, 'train_n', train_n, 'train_count_per_mel', train_count)
print('mfcc_mean', mfcc_mean.shape, 'logmel_mean', logmel_mean.shape)

# Pass 2: write normalized memmaps
mfcc_mm = np.lib.format.open_memmap(OUT_MFCC, mode='w+', dtype=np.float32, shape=(total, mfcc_mean.shape[0]))
logmel_mm = np.lib.format.open_memmap(OUT_LOGMEL, mode='w+', dtype=np.float16, shape=(total, n_mels, t_dim))

offset=0
for sp in shards:
    z = np.load(sp, allow_pickle=True)
    mfcc = z['mfcc'].astype(np.float32)
    logmel = z['logmel'].astype(np.float32)
    n=len(mfcc)
    mfcc_mm[offset:offset+n] = ((mfcc - mfcc_mean) / mfcc_std).astype(np.float32)
    # normalize logmel in chunks to limit RAM
    mean = logmel_mean.reshape(1,-1,1)
    std = logmel_std.reshape(1,-1,1)
    # process in subchunks
    step = 1024
    for i in range(0, n, step):
        j=min(i+step, n)
        logmel_mm[offset+i:offset+j] = ((logmel[i:j] - mean) / std).astype(np.float16)
    offset += n
    print('pass2', os.path.basename(sp), 'offset', offset, flush=True)

mfcc_mm.flush(); logmel_mm.flush()
del mfcc_mm, logmel_mm

# Save final npz metadata + reference (load via memmap npy files)
np.savez(OUT_NPZ,
         mfcc_path='mfcc.npy',
         logmel_path='logmel.npy',
         mfcc_mean=mfcc_mean, mfcc_std=mfcc_std,
         logmel_mean=logmel_mean, logmel_std=logmel_std,
         ids=ids, rec_ids=rec_ids, langs=langs, splits=splits,
         n_total=np.array(total), n_mels=np.array(n_mels), t_dim=np.array(t_dim))
print('saved meta', OUT_NPZ)
print('mfcc.npy', os.path.getsize(OUT_MFCC)/1024/1024, 'MB')
print('logmel.npy', os.path.getsize(OUT_LOGMEL)/1024/1024, 'MB')
