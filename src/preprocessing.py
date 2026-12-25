"""Reusable audio preprocessing pipeline for VoiceID.

Operations: decode, stereo-to-mono, resample to 16 kHz, invalid audio
detection, silence analysis, amplitude normalization, duration analysis,
padding and segmentation (5-second segments), audio quality verification.
"""
import math
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000
DEFAULT_SEGMENT_SEC = 5.0


def load_audio(path):
    """Load a wav file, return (mono float32 array, sample rate)."""
    data, sr = sf.read(path, always_2d=True)
    if data.ndim > 1:
        mono = data.mean(axis=1)
    else:
        mono = data[:, 0]
    return mono.astype(np.float32), int(sr)


def resample_to_target(audio, sr, target_sr=TARGET_SR):
    if sr == target_sr:
        return audio
    from math import gcd
    g = gcd(int(sr), int(target_sr))
    up = int(target_sr) // g
    down = int(sr) // g
    return resample_poly(audio.astype(np.float64), up, down).astype(np.float32)


def to_mono(audio):
    if audio.ndim > 1:
        return audio.mean(axis=1)
    return audio[:, 0] if audio.ndim == 2 else audio


def normalize_amplitude(audio):
    """Peak normalization to [-1, 1]."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak
    return audio


def quality_report(audio, sr):
    """Duration, silence ratio, RMS and clipping ratio."""
    n = len(audio)
    duration = n / float(sr) if sr > 0 else 0.0
    if n == 0:
        return {'duration_sec': 0.0, 'silence_ratio': 1.0, 'rms': 0.0,
                'clipping_ratio': 0.0, 'sample_rate': int(sr)}
    absx = np.abs(audio.astype(np.float64))
    if n:
        rms = float(np.sqrt(np.mean((audio.astype(np.float64) ** 2))))
        maxabs = float(absx.max())
        clip = float(np.mean(absx >= 0.99 * maxabs)) if maxabs > 0 else 0.0
        silence = float(np.mean(absx < 1e-6))
    else:
        rms, clip, silence = 0.0, 0.0, 1.0
    return {'duration_sec': duration, 'silence_ratio': silence,
            'rms': rms, 'clipping_ratio': clip, 'sample_rate': int(sr)}


def segment_audio(audio, seg_sec=DEFAULT_SEGMENT_SEC, sr=TARGET_SR, pad_value=0.0):
    """Split audio into fixed-length (seg_sec) segments.

    Recordings longer than seg_sec produce multiple segments; the final
    segment is padded to seg_sec if needed. Short recordings are padded
    to seg_sec.
    """
    seg_len = int(round(seg_sec * sr))
    n = max(1, int(math.ceil(len(audio) / seg_len))) if len(audio) > 0 else 1
    segments = []
    for i in range(n):
        start = i * seg_len
        end = min(start + seg_len, len(audio))
        seg = audio[start:end]
        if len(seg) < seg_len:
            pad = np.full(seg_len - len(seg), pad_value, dtype=audio.dtype)
            seg = np.concatenate([seg, pad])
        segments.append(seg)
    return segments


def preprocess_recording(rec_id, wav_path, segment_sec=DEFAULT_SEGMENT_SEC,
                         resample=True, normalize=True):
    """Load, resample, normalize and segment a wav file.

    Returns dict with 'rec_id', 'quality', and 'segments' (list of dicts
    with seg_id, rec_id, index, start_sec, duration_sec, audio).
    """
    audio, sr = load_audio(wav_path)
    if resample and sr != TARGET_SR:
        audio = resample_to_target(audio, sr, TARGET_SR)
        sr = TARGET_SR
    if normalize:
        audio = normalize_amplitude(audio)
    q = quality_report(audio, sr)
    segs = segment_audio(audio, seg_sec=segment_sec, sr=sr)
    seg_info = []
    for i, seg in enumerate(segs):
        seg_info.append({
            'seg_id': '%s_seg%d' % (rec_id, i),
            'rec_id': rec_id,
            'index': i,
            'start_sec': i * segment_sec,
            'duration_sec': len(seg) / float(sr),
            'audio': seg,
        })
    return {'rec_id': rec_id, 'quality': q, 'segments': seg_info}


def iter_preprocessed(manifest_rows, segment_sec=DEFAULT_SEGMENT_SEC):
    """Yield (record_info, preproc_dict) for each manifest row."""
    for row in manifest_rows:
        path = row['wav_path']
        if not os.path.exists(path):
            continue
        try:
            pre = preprocess_recording(row['recording_id'], path,
                                       segment_sec=segment_sec)
        except Exception:
            continue
        yield row, pre
