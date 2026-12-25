"""Evaluate a saved from-scratch ECAPA-TDNN checkpoint on official val/test splits.
Uses exact training/inference preprocessing (80-bin log-mel, 25ms/10ms, active CMVN).
"""
import os, sys, json, argparse, time
import numpy as np
import torch
import librosa

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from train_ecapa import CACHE, LANGS, evaluate
sys.path.insert(0, os.path.join(ROOT, 'src'))
from models.ecapa_tdnn import ECAPA_TDNN, count_parameters


def load_ckpt(path, device):
    st = torch.load(path, map_location='cpu')
    cfg = st.get('cfg', {'channels': 384, 'emb_dim': 256, 'num_classes': 5})
    ncls = int(cfg.get('num_classes', 5))
    model = ECAPA_TDNN(n_mels=80, channels=cfg.get('channels', 384), emb_dim=cfg.get('emb_dim', 256),
                       num_classes=ncls, dropout=0.0).to(device)
    model.load_state_dict(st['model_state_dict']); model.eval()
    return model, st, cfg


def waveform_to_logmel(wave, sr=16000):
    if sr != 16000:
        wave = librosa.resample(np.asarray(wave, dtype=np.float32), orig_sr=sr, target_sr=16000)
    wave = np.asarray(wave, dtype=np.float32)
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak > 0: wave = wave / peak
    mel = librosa.feature.melspectrogram(y=wave, sr=16000, n_fft=400, hop_length=160,
                                          win_length=400, n_mels=80, power=2.0)
    x = np.log(mel + 1e-6).astype(np.float32)
    rms = librosa.feature.rms(y=wave, frame_length=400, hop_length=160, center=True)[0]
    if len(rms) != x.shape[1]: rms = np.pad(rms, (0, x.shape[1] - len(rms)))[:x.shape[1]]
    active = rms > max(1e-5, float(rms.max()) * 0.02)
    if active.sum() < 10: active = np.ones(x.shape[1], dtype=bool)
    mean = x[:, active].mean(axis=1, keepdims=True)
    std = np.maximum(x[:, active].std(axis=1, keepdims=True), 0.5)
    return ((x - mean) / std).astype(np.float32)


@torch.inference_mode()
def predict_waveform(model, wave, sr=16000, device='cuda', window=2500, overlap=500, lang_names=None):
    lang_names = lang_names or LANGS
    x = waveform_to_logmel(wave, sr)  # (80,T)
    T = x.shape[1]
    starts = [0] if T <= window else list(range(0, max(1, T - window), window - overlap)) + [max(0, T - window)]
    starts = sorted(set(starts))
    probs = []
    for s in starts:
        seg = x[:, s:s + window]
        xt = torch.from_numpy(seg[None]).to(device)
        mask = torch.ones(1, seg.shape[1], dtype=torch.bool, device=device)
        with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            logits, _ = model(xt, mask)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy()[0])
    p = np.mean(probs, axis=0)
    order = np.argsort(p)[::-1]
    ncls = len(p)
    names = lang_names if len(lang_names) == ncls else [f'class_{i}' for i in range(ncls)]
    return {'prediction': names[int(order[0])], 'confidence': float(p[order[0]]),
            'probs': {names[i]: float(p[i]) for i in range(ncls)},
            'top2': [{'label': names[int(i)], 'prob': float(p[int(i)])} for i in order[:2]],
            'n_windows': len(starts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--tag', default='eval')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, st, cfg = load_ckpt(args.checkpoint, device)
    flat = np.memmap(os.path.join(CACHE, 'logmel_flat.dat'), dtype=np.float16, mode='r',
                     shape=(json.load(open(os.path.join(CACHE, 'manifest_cache.json')))['total_frames'], 80))
    offsets = np.load(os.path.join(CACHE, 'offsets.npy'))
    lengths = np.load(os.path.join(CACHE, 'lengths.npy'))
    labels = np.load(os.path.join(CACHE, 'labels.npy'))
    splits = np.load(os.path.join(CACHE, 'splits.npy'))
    val_idx = np.where(splits == 'validation')[0]
    test_idx = np.where(splits == 'test')[0]
    t0 = time.time()
    val = evaluate(model, flat, offsets, lengths, labels, val_idx, device, batch_size=32, amp=True)
    test = evaluate(model, flat, offsets, lengths, labels, test_idx, device, batch_size=32, amp=True)
    lat = (time.time() - t0) / (len(val_idx) + len(test_idx))
    out = {'checkpoint': args.checkpoint, 'best_epoch': st.get('epoch'), 'best_val_macro_f1': st.get('best_f1'),
           'params': count_parameters(model), 'cfg': cfg, 'val': val, 'test': test,
           'inference_sec_per_recording': lat}
    p = os.path.join(ROOT, 'results', 'improved', f'ecapa_{args.tag}_eval.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), indent=2)
    print('VAL', {k: round(v, 5) if isinstance(v, float) else v for k, v in val.items() if k not in ('confusion_matrix', 'per_language_recall')}, flush=True)
    print('TEST', {k: round(v, 5) if isinstance(v, float) else v for k, v in test.items() if k not in ('confusion_matrix', 'per_language_recall')}, flush=True)
    print('per_lang_test', test['per_language_recall'], flush=True)
    print('confusion_test', test['confusion_matrix'], flush=True)
    print('saved', p, flush=True)

if __name__ == '__main__':
    main()
