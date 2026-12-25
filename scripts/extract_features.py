"""Extract MFCC-stat and log-mel features for all FLEURS segments.

Resumable/sharded: saves one shard per (lang,split). On restart, skips
completed shards. Merges at end and computes train-only normalization.
"""
import csv, glob, io, os, sys
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
sys.path.insert(0, os.path.join(ROOT, 'src'))
from preprocessing import resample_to_target, normalize_amplitude, segment_audio, TARGET_SR, DEFAULT_SEGMENT_SEC  # noqa
import features as feat_mod  # noqa

MANIFEST = os.path.join(ROOT, 'data', 'manifests', 'fleurs_manifest.csv')
OUT_NPZ = os.path.join(ROOT, 'data', 'features', 'fleurs_features.npz')
SHARD_DIR = os.path.join(ROOT, 'data', 'features', 'shards')
N_MELS = 128
LANGS = {'kn_in': 'Kannada', 'hi_in': 'Hindi', 'ta_in': 'Tamil', 'te_in': 'Telugu', 'mr_in': 'Marathi'}


def find_parquet_files():
    pattern = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', '**', 'parquet-data', '*', '*.parquet')
    return sorted(set(glob.glob(pattern, recursive=True)))


def split_from_name(name):
    low = name.lower()
    if 'validation' in low: return 'validation'
    if 'test' in low: return 'test'
    if 'train' in low: return 'train'
    return None


def load_manifest_keys():
    keys = set()
    if not os.path.exists(MANIFEST):
        return None
    with open(MANIFEST, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            keys.add((r['language'], r['split'], r['recording_id']))
    return keys


def extract_shard(pf_path, lang_code, split, wanted):
    pf = pq.ParquetFile(pf_path)
    seen = set()
    mfcc_list=[]; logmel_list=[]; ids=[]; rec_ids=[]; langs=[]; splits=[]
    count=0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg)
        for row in tbl.to_pylist():
            audio = row.get('audio')
            if not isinstance(audio, dict) or not audio.get('bytes'):
                continue
            path_in = audio.get('path') or row.get('path') or ''
            basename = os.path.basename(path_in) if path_in else str(row.get('id')) + '.wav'
            rec_id = basename.replace('.wav','')
            language = row.get('language')
            key = (language, split, rec_id)
            if wanted is not None and key not in wanted:
                continue
            if key in seen:
                continue
            seen.add(key)
            try:
                data, sr = sf.read(io.BytesIO(bytes(audio['bytes'])), dtype='float32')
                if data.ndim > 1: data = data.mean(axis=1)
                if sr != TARGET_SR:
                    data = resample_to_target(data, sr, TARGET_SR); sr = TARGET_SR
                data = normalize_amplitude(data.astype(np.float32))
                segs = segment_audio(data, seg_sec=DEFAULT_SEGMENT_SEC, sr=sr)
            except Exception:
                continue
            for i, seg in enumerate(segs):
                if len(seg) == 0: continue
                mfcc_feat, logmel = feat_mod.extract_segment_features(seg, n_mfcc=40, n_mels=N_MELS, n_fft=512, hop_length=160, win_length=400, sr=16000)
                mfcc_list.append(mfcc_feat.astype(np.float32))
                logmel_list.append(logmel.astype(np.float16))
                ids.append(f"{language}_{rec_id}_seg{i}")
                rec_ids.append(rec_id)
                langs.append(language)
                splits.append(split)
            count += 1
            if count % 1000 == 0:
                print(f'  {lang_code} {split} recordings {count} segments {len(ids)}', flush=True)
    if not ids:
        return None
    return {
        'mfcc': np.stack(mfcc_list).astype(np.float32),
        'logmel': np.stack(logmel_list).astype(np.float16),
        'ids': np.array(ids),
        'rec_ids': np.array(rec_ids),
        'langs': np.array(langs),
        'splits': np.array(splits),
    }


def main():
    os.makedirs(SHARD_DIR, exist_ok=True)
    wanted = load_manifest_keys()
    files = find_parquet_files()
    by_lang = {}
    for f in files:
        parts = f.replace('\\', '/').split('/')
        lang = parts[-2] if len(parts) >= 2 else None
        if lang not in LANGS:
            continue
        by_lang.setdefault(lang, []).append(f)

    shard_paths = []
    for lang in sorted(by_lang):
        for f in by_lang[lang]:
            split = split_from_name(os.path.basename(f))
            shard = os.path.join(SHARD_DIR, f'{lang}_{split}.npz')
            shard_paths.append(shard)
            if os.path.exists(shard):
                print('skip existing shard', shard, flush=True)
                continue
            print('extracting', lang, split, flush=True)
            data = extract_shard(f, lang, split, wanted)
            if data is None:
                print('no data for', lang, split)
                continue
            np.savez(shard, **data)
            print('saved shard', shard, 'segments', len(data['ids']), flush=True)

    # merge
    print('merging shards...', flush=True)
    all_mfcc=[]; all_logmel=[]; all_ids=[]; all_rec=[]; all_lang=[]; all_split=[]
    for sp in shard_paths:
        if not os.path.exists(sp):
            continue
        z = np.load(sp, allow_pickle=True)
        all_mfcc.append(z['mfcc'])
        all_logmel.append(z['logmel'])
        all_ids.append(z['ids'])
        all_rec.append(z['rec_ids'])
        all_lang.append(z['langs'])
        all_split.append(z['splits'])
        print('loaded shard', os.path.basename(sp), 'segments', len(z['ids']), flush=True)

    mfcc = np.concatenate(all_mfcc, axis=0)
    logmel = np.concatenate(all_logmel, axis=0)
    ids = np.concatenate(all_ids, axis=0)
    rec_ids = np.concatenate(all_rec, axis=0)
    langs = np.concatenate(all_lang, axis=0)
    splits = np.concatenate(all_split, axis=0)
    print('total segments', len(ids), 'mfcc', mfcc.shape, 'logmel', logmel.shape, flush=True)

    # normalization from train only
    train_mask = splits == 'train'
    if not np.any(train_mask):
        train_mask = np.ones(len(splits), dtype=bool)
    mfcc_mean = mfcc[train_mask].mean(axis=0)
    mfcc_std = mfcc[train_mask].std(axis=0)
    mfcc_std[mfcc_std < 1e-8] = 1e-8
    logmel_train = logmel[train_mask].astype(np.float32)
    logmel_mean = logmel_train.mean(axis=(0,2))
    logmel_std = logmel_train.std(axis=(0,2))
    logmel_std[logmel_std < 1e-8] = 1e-8

    mfcc = ((mfcc - mfcc_mean) / mfcc_std).astype(np.float32)
    mean = logmel_mean.reshape(1,-1,1).astype(np.float32)
    std = logmel_std.reshape(1,-1,1).astype(np.float32)
    logmel = ((logmel.astype(np.float32) - mean) / std).astype(np.float16)

    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez(OUT_NPZ,
             mfcc=mfcc, logmel=logmel,
             mfcc_mean=mfcc_mean.astype(np.float32), mfcc_std=mfcc_std.astype(np.float32),
             logmel_mean=logmel_mean.astype(np.float32), logmel_std=logmel_std.astype(np.float32),
             ids=ids, rec_ids=rec_ids, langs=langs, splits=splits)
    print('saved', OUT_NPZ, flush=True)
    print('shapes', mfcc.shape, logmel.shape, flush=True)

if __name__ == '__main__':
    main()
