"""Comprehensive post-training evaluation for the 6-language VoiceID model.
Runs after v6 training completes. Uses only held-out data (no train/validation).
Outputs JSON reports under results/verification/.
"""
import os, sys, json, io, math, random, glob, time
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch

ROOT = r"C:\Users\PowerX\Documents/Default Project/VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_ecapa_ckpt import load_ckpt, waveform_to_logmel
from voiceid_scratch_inference import load_bundle, predict_features
from multilingual import detect_multilingual, detect_speech_regions
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix, classification_report

LANGS6 = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi', 'English']
OUT = os.path.join(ROOT, 'results', 'verification')
os.makedirs(OUT, exist_ok=True)
random.seed(42); np.random.seed(42)


def load_6_bundle():
    path = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble_6lang.json')
    return load_bundle(selected_path=path)


def read_wav_bytes(path_or_bytes, sr=16000):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        bio = io.BytesIO(path_or_bytes)
        wave, s = sf.read(bio, dtype='float32')
    else:
        wave, s = sf.read(path_or_bytes, dtype='float32')
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if s != sr:
        wave = librosa.resample(wave.astype(np.float32), orig_sr=s, target_sr=sr)
    return wave.astype(np.float32), sr


def collect_fleurs_test_5lang():
    """Use existing combined cache test rows for 5 langs (official FLEURS test)."""
    d = os.path.join(ROOT, 'data', 'features', 'ecapa_combined')
    man = json.load(open(os.path.join(d, 'manifest_cache.json')))
    flat = np.memmap(os.path.join(d, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(man['total_frames'], 80))
    offsets = np.load(os.path.join(d, 'offsets.npy'))
    lengths = np.load(os.path.join(d, 'lengths.npy'))
    labels = np.load(os.path.join(d, 'labels.npy'))
    splits = np.load(os.path.join(d, 'splits.npy'))
    langs5 = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']
    idx = np.where(splits == 'test')[0]
    items = []
    for i in idx:
        o = int(offsets[i]); l = int(lengths[i])
        x = np.asarray(flat[o:o+l], dtype=np.float32).T.copy()
        items.append({'x': x, 'y': int(labels[i]), 'lang': langs5[int(labels[i])], 'source': 'fleurs_test'})
    return items


def collect_english_test():
    """Decode English FLEURS test parquet (held out, never used)."""
    cache_root = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface')
    files = []
    for dp, dn, fn in os.walk(cache_root):
        for f in fn:
            if f.endswith('.parquet') and os.path.basename(dp) == 'en_us' and 'test-' in f and 'parquet-data' in dp:
                files.append(os.path.join(dp, f))
    items = []
    for f in files:
        pf = pd.read_parquet(f, columns=['audio', 'language'])
        for _, row in pf.iterrows():
            a = row['audio']
            if not isinstance(a, dict) or not a.get('bytes'):
                continue
            wave, sr = read_wav_bytes(bytes(a['bytes']))
            # same preprocessing as training/inference
            x = waveform_to_logmel(wave, sr)[:, :3000]
            items.append({'x': x, 'y': 5, 'lang': 'English', 'source': 'fleurs_test_en_us'})
    return items


def eval_single_language(bundle):
    items5 = collect_fleurs_test_5lang()
    items_en = collect_english_test()
    items = items5 + items_en
    y_true = []; y_pred = []; rows = []
    for it in items:
        r = predict_features(it['x'], bundle, conf_threshold=0.55, conf_margin=0.10)
        pred = r['prediction']
        pred_idx = LANGS6.index(pred) if pred in LANGS6 else -1
        y_true.append(it['y'])
        y_pred.append(pred_idx)
        rows.append({'true': it['lang'], 'pred': pred, 'confidence': r['confidence'], 'source': it['source']})
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    valid = y_pred >= 0
    acc = float(accuracy_score(y_true[valid], y_pred[valid]))
    p,r,f1,_ = precision_recall_fscore_support(y_true, np.where(y_pred<0, 0, y_pred), labels=list(range(6)), average='macro', zero_division=0)
    cm = confusion_matrix(y_true, np.where(y_pred<0, 0, y_pred), labels=list(range(6))).tolist()
    per = {}
    for i, lang in enumerate(LANGS6):
        mask = y_true == i
        per[lang] = {
            'n': int(mask.sum()),
            'recall': float(((y_pred == i) & mask).sum() / max(1, mask.sum())),
            'precision': float(((y_pred == i) & mask).sum() / max(1, (y_pred == i).sum())),
        }
    report = {'accuracy': acc, 'macro_precision': float(p), 'macro_recall': float(r), 'macro_f1': float(f1), 'confusion_matrix': cm, 'labels': LANGS6, 'per_language': per, 'n_total': int(len(y_true)), 'n_english_test': int(sum(1 for it in items if it['lang']=='English'))}
    json.dump(report, open(os.path.join(OUT,'single_language_test.json'),'w'), indent=2)
    # also save rows summary counts
    pd.DataFrame(rows).to_csv(os.path.join(OUT,'single_language_predictions.csv'), index=False)
    return report


def make_noisy(wave, sr, noise_type, snr_db):
    wave = wave.astype(np.float32)
    sig_power = float(np.mean(wave**2) + 1e-9)
    if noise_type == 'white':
        noise = np.random.randn(len(wave)).astype(np.float32)
    elif noise_type == 'pink':
        # Voss-McCartney-ish simple pink via filtered white
        white = np.random.randn(len(wave)).astype(np.float32)
        # 1/f filter approximation
        X = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(len(wave), 1/sr)
        freqs[0] = 1
        X = X / np.sqrt(freqs)
        noise = np.fft.irfft(X, n=len(wave)).astype(np.float32)
    elif noise_type == 'babble':
        # synthetic babble: sum of random modulated tones/noise bursts
        noise = np.zeros(len(wave), dtype=np.float32)
        for _ in range(6):
            n = np.random.randn(len(wave)).astype(np.float32)
            mod = 0.3 + 0.7*np.abs(np.sin(np.linspace(0, random.uniform(2,10)*np.pi, len(wave))))
            noise += n*mod
        noise = noise / (np.std(noise)+1e-6)
    elif noise_type == 'traffic':
        t = np.arange(len(wave))/sr
        noise = 0.6*np.random.randn(len(wave)).astype(np.float32)
        noise += 0.4*np.sin(2*np.pi*60*t).astype(np.float32)
        noise += 0.2*np.sin(2*np.pi*120*t).astype(np.float32)
        # lowpass-ish by cumulative smoothing
        k=200
        noise = np.convolve(noise, np.ones(k)/k, mode='same').astype(np.float32)
    elif noise_type == 'fan':
        t = np.arange(len(wave))/sr
        noise = 0.3*np.random.randn(len(wave)).astype(np.float32)
        noise += 0.7*np.sin(2*np.pi*120*t + 0.1*np.sin(2*np.pi*2*t)).astype(np.float32)
        noise = np.convolve(noise, np.ones(50)/50, mode='same').astype(np.float32)
    else:
        noise = np.random.randn(len(wave)).astype(np.float32)
    noise_power = float(np.mean(noise**2) + 1e-9)
    target_noise_power = sig_power / (10**(snr_db/10))
    noise = noise * math.sqrt(target_noise_power / noise_power)
    out = wave + noise
    peak = max(1e-6, float(np.max(np.abs(out))))
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)


def eval_noise_robustness(bundle, n_per_lang=40):
    # use test features for clean; for noisy we need waveforms - decode from parquets
    # build a small sample of waveforms per language from test split
    samples = []  # (wave,sr,lang,y)
    # 5 langs from combined cache? no waveforms stored. Need to decode from FLEURS test parquets.
    # Collect from FLEURS test parquets for all 6
    cache_root = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface')
    lang_map = {'Kannada':'kn_in','Hindi':'hi_in','Tamil':'ta_in','Telugu':'te_in','Marathi':'mr_in','English':'en_us'}
    for lang, code in lang_map.items():
        files=[]
        for dp,dn,fn in os.walk(cache_root):
            for f in fn:
                if f.endswith('.parquet') and os.path.basename(dp)==code and 'test-' in f and 'parquet-data' in dp:
                    files.append(os.path.join(dp,f))
        count=0
        for f in files:
            pf = pd.read_parquet(f, columns=['audio'])
            for _, row in pf.iterrows():
                a=row['audio']
                if not isinstance(a,dict) or not a.get('bytes'): continue
                wave,sr = read_wav_bytes(bytes(a['bytes']))
                if len(wave) < sr*1.0: continue
                samples.append({'wave':wave,'sr':sr,'lang':lang,'y':LANGS6.index(lang)})
                count+=1
                if count>=n_per_lang: break
            if count>=n_per_lang: break
    noise_types = ['white','pink','babble','traffic','fan']
    snrs = [20,10,5,0]
    rows=[]
    for it in samples:
        # clean
        x = waveform_to_logmel(it['wave'], it['sr'])[:, :3000]
        r = predict_features(x, bundle, conf_threshold=0.55, conf_margin=0.10)
        rows.append({'lang':it['lang'],'condition':'clean','noise':'none','snr_db':None,'pred':r['prediction'],'correct':r['prediction']==it['lang']})
        for noise in noise_types:
            for snr in snrs:
                noisy = make_noisy(it['wave'], it['sr'], noise, snr)
                x = waveform_to_logmel(noisy, it['sr'])[:, :3000]
                r = predict_features(x, bundle, conf_threshold=0.55, conf_margin=0.10)
                rows.append({'lang':it['lang'],'condition':'noisy','noise':noise,'snr_db':snr,'pred':r['prediction'],'correct':r['prediction']==it['lang']})
    df = pd.DataFrame(rows)
    summary = []
    for (noise, snr), g in df[df['condition']=='noisy'].groupby(['noise','snr_db']):
        summary.append({'noise':noise,'snr_db':int(snr),'accuracy':float(g['correct'].mean()),'n':int(len(g))})
    clean_acc = float(df[df['condition']=='clean']['correct'].mean())
    by_snr = df[df['condition']=='noisy'].groupby('snr_db')['correct'].mean().to_dict()
    report = {'clean_accuracy': clean_acc, 'n_per_lang': n_per_lang, 'by_noise_snr': summary, 'by_snr': {str(k):float(v) for k,v in by_snr.items()}, 'noise_types': noise_types, 'snrs': snrs}
    json.dump(report, open(os.path.join(OUT,'noise_robustness.json'),'w'), indent=2)
    df.to_csv(os.path.join(OUT,'noise_robustness_rows.csv'), index=False)
    return report


def main():
    bundle = load_6_bundle()
    print('loaded bundle', bundle['langs'])
    print('== single language ==')
    single = eval_single_language(bundle)
    print('single acc', single['accuracy'], 'macro_f1', single['macro_f1'])
    print('== noise ==')
    noise = eval_noise_robustness(bundle, n_per_lang=30)
    print('clean', noise['clean_accuracy'], 'by_snr', noise['by_snr'])
    # write manifest
    json.dump({'single': single, 'noise': noise}, open(os.path.join(OUT,'summary_partial.json'),'w'), indent=2)

if __name__ == '__main__':
    main()
