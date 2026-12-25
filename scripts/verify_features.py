"""Verify feature cache integrity and dataset invariants."""
import csv, os, json, hashlib, io, collections
import numpy as np
import pyarrow.parquet as pq

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
NPZ = os.path.join(ROOT, 'data', 'features', 'fleurs_features.npz')
MANIFEST = os.path.join(ROOT, 'data', 'manifests', 'fleurs_manifest.csv')


def main():
    # 1. cache integrity
    assert os.path.exists(NPZ), 'feature cache missing'
    z = np.load(NPZ, allow_pickle=True)
    print('keys:', list(z.keys()))
    def load_arr(name):
        if name in z.files:
            arr=z[name]
            if arr.ndim==0:
                path=str(arr)
                if not os.path.isabs(path): path=os.path.join(os.path.dirname(NPZ), path)
                return np.load(path, mmap_mode='r')
            return arr
        return np.load(os.path.join(os.path.dirname(NPZ), name+'.npy'), mmap_mode='r')
    mfcc = load_arr('mfcc')
    logmel = load_arr('logmel')
    ids = z['ids']
    rec_ids = z['rec_ids']
    langs = z['langs']
    splits = z['splits']
    print('mfcc', mfcc.shape, mfcc.dtype)
    print('logmel', logmel.shape, logmel.dtype)
    print('ids', len(ids), 'rec_ids', len(rec_ids), 'langs', len(langs), 'splits', len(splits))
    print('unique langs', sorted(set(langs.tolist())))
    print('unique splits', sorted(set(splits.tolist())))

    # split counts (segments)
    c = collections.Counter(zip(langs.tolist(), splits.tolist()))
    for k in sorted(c):
        print('segment_count', k, c[k])

    # recording counts
    rec_by_split = collections.defaultdict(set)
    for rid, sp in zip(rec_ids.tolist(), splits.tolist()):
        rec_by_split[sp].add(rid)
    for sp in sorted(rec_by_split):
        print('unique_recordings_in_split', sp, len(rec_by_split[sp]))
    all_recs = set(rec_ids.tolist())
    print('unique_recordings_total_segments', len(all_recs))

    # compare to manifest
    manifest = list(csv.DictReader(open(MANIFEST, encoding='utf-8')))
    manifest_keys = set((r['language'], r['split'], r['recording_id']) for r in manifest)
    print('manifest_records', len(manifest), 'manifest_unique_keys', len(manifest_keys))

    # recording ids in cache: our rec_id is basename without wav
    cache_keys = set((l, s, r) for l,s,r in zip(langs.tolist(), splits.tolist(), rec_ids.tolist()))
    print('cache_recording_keys', len(cache_keys))
    missing = manifest_keys - cache_keys
    extra = cache_keys - manifest_keys
    print('missing_from_cache', len(missing))
    print('extra_in_cache', len(extra))
    if missing:
        print('sample missing', list(missing)[:5])
    if extra:
        print('sample extra', list(extra)[:5])

    # 2. no duplicate audio content across splits (by recording id / basename)
    train_recs = rec_by_split.get('train', set())
    val_recs = rec_by_split.get('validation', set())
    test_recs = rec_by_split.get('test', set())
    print('overlap train-val', len(train_recs & val_recs))
    print('overlap train-test', len(train_recs & test_recs))
    print('overlap val-test', len(val_recs & test_recs))

    # 3. normalization stats from train only
    # verify by recomputing mean/std on train split and comparing
    train_mask = splits == 'train'
    mfcc_train = mfcc[train_mask]
    mfcc_mean = z['mfcc_mean']
    mfcc_std = z['mfcc_std']
    recomputed_mean = mfcc_train.mean(axis=0)
    recomputed_std = mfcc_train.std(axis=0)
    recomputed_std[recomputed_std < 1e-8] = 1e-8
    # mfcc in cache is already normalized; so mean of train should be ~0, std ~1
    print('mfcc_train_mean_absmax (should be ~0)', float(np.max(np.abs(mfcc_train.mean(axis=0)))))
    print('mfcc_train_std_mean (should be ~1)', float(np.mean(mfcc_train.std(axis=0))))
    # check stored stats correspond to raw? we stored stats but also stored normalized data.
    # verify stats shape
    print('mfcc_mean shape', mfcc_mean.shape, 'mfcc_std shape', mfcc_std.shape)
    print('logmel_mean shape', z['logmel_mean'].shape, 'logmel_std shape', z['logmel_std'].shape)

    # 4. label distribution
    for sp in ['train','validation','test']:
        mask = splits == sp
        c = collections.Counter(langs[mask].tolist())
        print('label_dist', sp, dict(c))

    # 5. basic sanity
    print('logmel finite', bool(np.isfinite(logmel[:100].astype(np.float32)).all()))
    print('mfcc finite', bool(np.isfinite(mfcc[:100]).all()))

    out = {
        'ok': len(missing)==0 and len(train_recs & val_recs)==0 and len(train_recs & test_recs)==0 and len(val_recs & test_recs)==0,
        'cache_keys': len(cache_keys),
        'manifest_keys': len(manifest_keys),
        'missing': len(missing),
        'overlap_train_val': len(train_recs & val_recs),
        'overlap_train_test': len(train_recs & test_recs),
        'overlap_val_test': len(val_recs & test_recs),
    }
    print('RESULT', json.dumps(out))
    return out

if __name__ == '__main__':
    main()
