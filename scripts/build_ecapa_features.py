"""Build packed variable-length 80-bin log-mel cache from cached FLEURS parquets.
From-scratch pipeline: 16kHz mono, 25ms window, 10ms hop, log(mel+1e-6),
per-utterance active-frame CMVN (std floor 0.5). No pretrained features.
"""
import os, glob, io, json, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import librosa

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
OUT = os.path.join(ROOT, "data", "features", "ecapa_varlen")
MANIFEST = os.path.join(ROOT, "data", "manifests", "fleurs_manifest.csv")
SR = 16000; N_FFT = 400; HOP = 160; WIN = 400; N_MELS = 80

def build():
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, "manifest_cache.json")
    if os.path.exists(done):
        print("cache already built", done, flush=True)
        return
    m = pd.read_csv(MANIFEST, dtype=str)
    want = {(str(r['language']), str(r['split']), str(r['recording_id'])): r for _, r in m.iterrows()}
    pattern = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', '**', 'parquet-data', '*', '*.parquet')
    files = sorted(set(glob.glob(pattern, recursive=True)))
    feats_list = []; meta = []; t0 = time.time(); decoded = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=['audio', 'language'])
            for row in tbl.to_pylist():
                a = row.get('audio')
                if not isinstance(a, dict) or not a.get('bytes'):
                    continue
                lang = str(row.get('language'))
                split = 'validation' if 'validation' in os.path.basename(f).lower() else ('test' if 'test' in os.path.basename(f).lower() else 'train')
                rid = os.path.basename(a.get('path', '')).replace('.wav', '')
                key = (lang, split, rid)
                if key not in want:
                    continue
                try:
                    wave, sr = sf.read(io.BytesIO(bytes(a['bytes'])), dtype='float32')
                    if wave.ndim > 1:
                        wave = wave.mean(axis=1)
                    if sr != SR:
                        wave = librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=SR)
                        sr = SR
                    wave = np.asarray(wave, dtype=np.float32)
                    if wave.size == 0 or not np.isfinite(wave).all():
                        continue
                    peak = float(np.max(np.abs(wave)))
                    if peak > 0:
                        wave = wave / peak
                    mel = librosa.feature.melspectrogram(y=wave, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                                          win_length=WIN, n_mels=N_MELS, power=2.0)
                    x = np.log(mel + 1e-6).astype(np.float32)
                    rms = librosa.feature.rms(y=wave, frame_length=WIN, hop_length=HOP, center=True)[0]
                    if len(rms) != x.shape[1]:
                        rms = np.pad(rms, (0, x.shape[1] - len(rms)))[:x.shape[1]]
                    active = rms > max(1e-5, float(rms.max()) * 0.02)
                    if active.sum() < 10:
                        active = np.ones(x.shape[1], dtype=bool)
                    mean = x[:, active].mean(axis=1, keepdims=True)
                    std = x[:, active].std(axis=1, keepdims=True)
                    std = np.maximum(std, 0.5)
                    x = ((x - mean) / std).astype(np.float16)
                    feats_list.append(x.T.copy())  # store (frames, 80) to match packed memmap
                    meta.append({'recording_id': rid, 'language': lang, 'split': split,
                                 'length': int(x.shape[1]), 'duration_sec': float(len(wave) / SR)})
                    decoded += 1
                except Exception as e:
                    print('skip', key, type(e).__name__, str(e)[:80], flush=True)
        print('file', os.path.basename(f), 'decoded', decoded, 'elapsed', round(time.time() - t0, 1), flush=True)

    total_frames = int(sum(x.shape[0] for x in feats_list))  # feats_list stores (T,80)
    print('total recordings', len(feats_list), 'total_frames', total_frames, 'GB', round(total_frames * N_MELS * 2 / 1e9, 2), flush=True)
    flat = np.memmap(os.path.join(OUT, 'logmel_flat.dat'), dtype=np.float16, mode='w+', shape=(total_frames, N_MELS))
    offsets = np.zeros(len(feats_list), dtype=np.int64)
    lengths = np.zeros(len(feats_list), dtype=np.int32)
    pos = 0
    for i, x in enumerate(feats_list):
        t = x.shape[0]
        assert t == meta[i]['length'] and x.shape[1] == N_MELS
        flat[pos:pos + t] = x
        offsets[i] = pos; lengths[i] = t
        pos += t
    flat.flush(); del flat
    del feats_list
    np.save(os.path.join(OUT, 'offsets.npy'), offsets)
    np.save(os.path.join(OUT, 'lengths.npy'), lengths)
    np.save(os.path.join(OUT, 'labels.npy'), np.array([['Kannada','Hindi','Tamil','Telugu','Marathi'].index(r['language']) for r in meta], dtype=np.int64))
    np.save(os.path.join(OUT, 'splits.npy'), np.array([r['split'] for r in meta]))
    np.save(os.path.join(OUT, 'langs.npy'), np.array([r['language'] for r in meta]))
    np.save(os.path.join(OUT, 'rec_ids.npy'), np.array([r['recording_id'] for r in meta]))
    np.save(os.path.join(OUT, 'durations.npy'), np.array([r['duration_sec'] for r in meta], dtype=np.float32))
    json.dump({'n': len(meta), 'total_frames': total_frames, 'sr': SR, 'n_fft': N_FFT,
               'hop_length': HOP, 'win_length': WIN, 'n_mels': N_MELS,
               'normalization': 'per-utterance active-frame CMVN, std floor 0.5',
               'seconds': round(time.time() - t0, 1)}, open(done, 'w', encoding='utf-8'), indent=2)
    print('DONE', len(meta), 'sec', round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    build()
