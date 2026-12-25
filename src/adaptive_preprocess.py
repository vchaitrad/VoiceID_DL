"""Adaptive preprocessing: simple VAD/trim + normalization helpers."""
import numpy as np

def trim_silence(wave, sr, frame_ms=30, energy_percentile=20, pad_ms=150):
    frame = max(1, int(sr * frame_ms / 1000))
    if len(wave) < frame:
        return wave
    energies = np.array([float(np.mean(wave[i:i+frame]**2)) for i in range(0, len(wave)-frame+1, frame)])
    thresh = np.percentile(energies, energy_percentile) * 1.5
    mask = energies > thresh
    if not mask.any():
        return wave
    idx = np.where(mask)[0]
    start = max(0, idx[0]*frame - int(sr*pad_ms/1000))
    end = min(len(wave), (idx[-1]+1)*frame + int(sr*pad_ms/1000))
    trimmed = wave[start:end]
    return trimmed if len(trimmed) >= sr//2 else wave

def normalize_wave(wave):
    wave = np.asarray(wave, dtype=np.float32)
    if wave.size == 0: return wave
    wave = wave - np.mean(wave)
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / (peak + 1e-8)
    return wave
