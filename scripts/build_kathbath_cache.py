"""Extract balanced Kathbath subset into packed variable-length 80-bin log-mel cache.
Speaker-disjoint fresh_eval split per language; extra_train capped at 5h/language.
Uses identical preprocessing to FLEURS ECAPA cache (16kHz mono, 25ms/10ms, CMVN).
"""
import os, glob, io, json, time, random, shutil
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import librosa

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
SRC = os.path.join(ROOT, 'data', 'external', 'kathbath')
OUT = os.path.join(ROOT, 'data', 'features', 'kathbath_varlen')
FOLDER_MAP = {'kannada': ('kn', 'Kannada'), 'hindi': ('hi', 'Hindi'), 'tamil': ('ta', 'Tamil'), 'telugu': ('te', 'Telugu'), 'marathi': ('mr', 'Marathi')}
LANGS = {v[0]: v[1] for v in FOLDER_MAP.values()}
LANGS_LIST = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']
SR = 16000; N_FFT = 400; HOP = 160; WIN = 400; N_MELS = 80
MAX_TRAIN_H = 5.0; MAX_EVAL_H = 1.0
random.seed(42); np.random.seed(42)

def to_logmel(wave, sr):
    if sr != SR:
        wave = librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=SR)
    wave = np.asarray(wave, dtype=np.float32)
    if wave.size == 0 or not np.isfinite(wave).all(): return None
    peak = float(np.max(np.abs(wave)))
    if peak > 0: wave = wave / peak
    mel = librosa.feature.melspectrogram(y=wave, sr=SR, n_fft=N_FFT, hop_length=HOP,
                                          win_length=WIN, n_mels=N_MELS, power=2.0)
    x = np.log(mel + 1e-6).astype(np.float32)
    rms = librosa.feature.rms(y=wave, frame_length=WIN, hop_length=HOP, center=True)[0]
    if len(rms) != x.shape[1]: rms = np.pad(rms, (0, x.shape[1] - len(rms)))[:x.shape[1]]
    active = rms > max(1e-5, float(rms.max()) * 0.02)
    if active.sum() < 10: active = np.ones(x.shape[1], dtype=bool)
    mean = x[:, active].mean(axis=1, keepdims=True)
    std = np.maximum(x[:, active].std(axis=1, keepdims=True), 0.5)
    return (((x - mean) / std).astype(np.float16)).T.copy()  # (T,80)

def main():
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, 'manifest_cache.json')
    if os.path.exists(done):
        print('already built', done, flush=True); return
    files = sorted(glob.glob(os.path.join(SRC, '*', '*.parquet')))
    print('parquet files', len(files), 'free_GB', round(shutil.disk_usage(ROOT).free/1e9, 2), flush=True)
    by_lang = {}
    for f in files:
        folder = os.path.basename(os.path.dirname(f))
        if folder not in FOLDER_MAP: continue
        code, name = FOLDER_MAP[folder]
        tbl = pq.read_table(f, columns=['fname','audio_filepath','lang','duration','gender','speaker_id'])
        rows = tbl.to_pylist()
        for r in rows:
            if r.get('lang') != code: continue
            try: dur = float(r.get('duration') or 0)
            except: continue
            if dur < 1.0 or dur > 30.0: continue
            by_lang.setdefault(name, []).append((f, r, dur))
    print('rows by lang', {k: len(v) for k,v in by_lang.items()}, flush=True)

    selected = []
    eval_speakers = {}
    for lang in LANGS_LIST:
        rows = by_lang.get(lang, [])
        speakers = sorted(set(str(r[1].get('speaker_id')) for r in rows))
        random.shuffle(speakers)
        n_eval = max(5, int(0.2 * len(speakers)))
        eval_sp = set(speakers[:n_eval]); eval_speakers[lang] = sorted(eval_sp)
        tr = [r for r in rows if str(r[1].get('speaker_id')) not in eval_sp]
        ev = [r for r in rows if str(r[1].get('speaker_id')) in eval_sp]
        random.shuffle(tr); random.shuffle(ev)
        h_tr = 0.0; h_ev = 0.0; n_tr = 0; n_ev = 0
        for f, r, dur in tr:
            if h_tr >= MAX_TRAIN_H: break
            selected.append((lang, 'extra_train', f, r, dur)); h_tr += dur/3600; n_tr += 1
        for f, r, dur in ev:
            if h_ev >= MAX_EVAL_H: break
            selected.append((lang, 'fresh_eval', f, r, dur)); h_ev += dur/3600; n_ev += 1
        print(lang, 'speakers', len(speakers), 'eval_sp', len(eval_sp), 'train', n_tr, round(h_tr,2),'h',
              'eval', n_ev, round(h_ev,2),'h', flush=True)

    feats = []; meta = []; t0 = time.time()
    by_file = {}
    for lang, split, f, r, dur in selected:
        if f not in by_file:
            pf = pq.ParquetFile(f)
            by_file[f] = {str(x['fname']): x for x in pf.read(columns=['fname','audio_filepath']).to_pylist()}
        rec = r.get('fname')
        a = by_file[f].get(rec, {}).get('audio_filepath')
        if not isinstance(a, dict) or not a.get('bytes'): continue
        try:
            wave, sr = sf.read(io.BytesIO(bytes(a['bytes'])), dtype='float32')
            if wave.ndim > 1: wave = wave.mean(axis=1)
            x = to_logmel(wave, sr)
            if x is None: continue
            feats.append(x)
            meta.append({'recording_id': str(rec).replace('.m4a','').replace('.flac','').replace('.wav',''),
                         'language': lang, 'split': split, 'speaker_id': str(r.get('speaker_id')),
                         'gender': str(r.get('gender')), 'length': int(x.shape[0]),
                         'duration_sec': float(len(wave)/SR)})
        except Exception as e:
            pass
        if len(feats) % 1000 == 0:
            print('decoded', len(feats), 'elapsed', round(time.time()-t0,1), flush=True)

    total_frames = int(sum(x.shape[0] for x in feats))
    print('total', len(feats), 'frames', total_frames, 'GB', round(total_frames*N_MELS*2/1e9,2), flush=True)
    flat = np.memmap(os.path.join(OUT, 'logmel_flat.dat'), dtype=np.float16, mode='w+', shape=(total_frames, N_MELS))
    offsets = np.zeros(len(feats), dtype=np.int64); lengths = np.zeros(len(feats), dtype=np.int32)
    pos = 0
    for i, x in enumerate(feats):
        t = x.shape[0]; flat[pos:pos+t] = x; offsets[i] = pos; lengths[i] = t; pos += t
    flat.flush(); del flat; del feats
    np.save(os.path.join(OUT, 'offsets.npy'), offsets)
    np.save(os.path.join(OUT, 'lengths.npy'), lengths)
    np.save(os.path.join(OUT, 'labels.npy'), np.array([LANGS_LIST.index(m['language']) for m in meta], dtype=np.int64))
    np.save(os.path.join(OUT, 'splits.npy'), np.array([m['split'] for m in meta]))
    np.save(os.path.join(OUT, 'langs.npy'), np.array([m['language'] for m in meta]))
    np.save(os.path.join(OUT, 'rec_ids.npy'), np.array([m['recording_id'] for m in meta]))
    np.save(os.path.join(OUT, 'speaker_ids.npy'), np.array([m['speaker_id'] for m in meta]))
    np.save(os.path.join(OUT, 'durations.npy'), np.array([m['duration_sec'] for m in meta], dtype=np.float32))
    pd.DataFrame(meta).to_csv(os.path.join(OUT, 'kathbath_manifest.csv'), index=False, encoding='utf-8')
    stats = {'source': 'ai4bharat/Kathbath (CC BY 4.0; speaker-disjoint split)',
             'n': len(meta), 'total_frames': total_frames, 'seconds': round(time.time()-t0,1),
             'hours_by_lang_split': {lang: {sp: round(sum(m['duration_sec'] for m in meta if m['language']==lang and m['split']==sp)/3600,3)
                                           for sp in ['extra_train','fresh_eval']} for lang in LANGS_LIST},
             'speakers_by_lang': {lang: len(set(m['speaker_id'] for m in meta if m['language']==lang)) for lang in LANGS_LIST},
             'free_GB': round(shutil.disk_usage(ROOT).free/1e9,2)}
    json.dump(stats, open(done, 'w', encoding='utf-8'), indent=2)
    print('DONE', stats['hours_by_lang_split'], 'speakers', stats['speakers_by_lang'], 'free_GB', stats['free_GB'], flush=True)

if __name__ == '__main__':
    main()
