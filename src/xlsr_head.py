"""Running inference for frozen XLS-R-300m layer-12 pooled features + trained 5-class head.
Uses cached HF weights and the saved head checkpoint from results/improved/xlsr_head_pilot.
Pretrained speech representation; NOT trained from scratch.
"""
import os, json
import numpy as np
import torch
import torch.nn as nn
import librosa
from transformers import AutoModel

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results", "improved", "xlsr_head_pilot")
CKPT = os.path.join(OUT, "best_full_12341.pt")
STATS = os.path.join(OUT, "feature_stats.npz")
MODEL_NAME = "facebook/wav2vec2-xls-r-300m"
LANGS = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']
SR = 16000
WIN = 3 * SR


class Head(nn.Module):
    def __init__(self, d=1024, hid=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 5))
    def forward(self, x):
        return self.net(x)


def load_model(device=None):
    if not os.path.exists(CKPT) or not os.path.exists(STATS):
        raise FileNotFoundError(f"Missing XLS-R head checkpoint/stats in {OUT}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True).to(device).eval()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    head = Head().to(device).eval(); head.load_state_dict(ck["state_dict"])
    st = np.load(STATS)
    return {"encoder": encoder, "head": head, "mean": st["mean"].astype(np.float32),
            "std": st["std"].astype(np.float32), "device": device, "checkpoint": CKPT}


def prepare_windows(audio, sr=16000):
    audio = np.asarray(audio, dtype=np.float32)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR).astype(np.float32)
    if len(audio) == 0:
        raise ValueError("Empty audio")
    wins = []
    frame = SR // 50
    for start in range(0, len(audio), WIN):
        seg = audio[start:min(start + WIN, len(audio))]
        if len(seg) < frame:
            continue
        n = len(seg) // frame
        fr = seg[:n * frame].reshape(n, frame)
        level = fr.std(axis=1)
        active = np.flatnonzero(level > max(1e-5, level.max() * 0.01))
        if active.size >= 5:
            if len(seg) < WIN:
                seg = np.pad(seg, (0, WIN - len(seg)))
            wins.append(seg[:WIN])
    if not wins:
        seg = audio[:WIN]
        if len(seg) < WIN:
            seg = np.pad(seg, (0, WIN - len(seg)))
        wins = [seg]
    return wins


@torch.inference_mode()
def predict_waveform_mms_head(wave, sr=16000, bundle=None, apply_adaptive=False,
                              conf_threshold=0.55, conf_margin=0.10):
    from confidence import predict_with_confidence
    from adaptive_preprocess import trim_silence, normalize_wave
    from preprocessing import normalize_amplitude, resample_to_target
    if bundle is None:
        bundle = load_model()
    wave = np.asarray(wave, dtype=np.float32)
    if sr != SR:
        wave = resample_to_target(wave, sr, SR); sr = SR
    orig = wave.copy()
    proc = normalize_wave(trim_silence(orig, SR)) if apply_adaptive else normalize_amplitude(orig.copy())
    wins = prepare_windows(proc, SR)
    device = bundle["device"]
    x = np.stack([(w - w.mean()) / (w.std() + 1e-5) for w in wins]).astype(np.float32)
    xt = torch.from_numpy(x).to(device)
    out = bundle["encoder"](input_values=xt, attention_mask=torch.ones_like(xt), output_hidden_states=True)
    feats = out.hidden_states[12].mean(1).float().cpu().numpy()
    feats = (feats - bundle["mean"]) / bundle["std"]
    logits = bundle["head"](torch.from_numpy(feats).to(device)).float()
    probs = torch.softmax(logits, dim=1).cpu().numpy().mean(axis=0)
    from training import LANGUAGES
    res = predict_with_confidence(probs, LANGUAGES, threshold=conf_threshold, margin=conf_margin)
    return {
        "prediction": res["prediction"], "confidence": res["confidence"], "ambiguous": res["ambiguous"],
        "top2": res["top2"], "reason": res["reason"], "pair_hint": res["pair_hint"],
        "mean_probs": {LANGS[i]: float(probs[i]) for i in range(5)},
        "n_segments": len(wins), "feature_key": "xlsr_layer12_pooled_1024",
        "model": "Frozen XLS-R-300m + trained 5-class MLP head",
        "checkpoint": bundle["checkpoint"], "device": device,
        "applied_adaptive_preprocess": bool(apply_adaptive), "temperature": None,
        "note": "Pretrained XLS-R representation + 5-class head trained on FLEURS train; NOT from scratch.",
    }
