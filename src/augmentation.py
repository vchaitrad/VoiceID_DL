"""Data augmentation utilities (Experiment E7).

Techniques: time masking, frequency masking, background noise
addition, small speed perturbation, time shifting and volume
variation. Augmentation is applied to training data only.
"""
import numpy as np


def time_mask(x, p=0.1, n_masks=1, rng=None):
    """Zero out random contiguous time segments of a (C, T) spectrogram."""
    x = np.array(x)
    if rng is None:
        rng = np.random.default_rng()
    for _ in range(n_masks):
        t = x.shape[1]
        start = int(rng.integers(0, max(1, t - 1)))
        end = min(t, start + max(1, int(t * p)))
        x[:, start:end] = 0.0
    return x


def freq_mask(x, p=0.1, n_masks=1, rng=None):
    """Zero out random frequency bands of a (C, T) spectrogram."""
    x = np.array(x)
    if rng is None:
        rng = np.random.default_rng()
    c = x.shape[0]
    for _ in range(n_masks):
        start = int(rng.integers(0, max(1, c - 1)))
        end = min(c, start + max(1, int(c * p)))
        x[start:end, :] = 0.0
    return x


def add_background_noise(audio, sr, noise_level=0.1, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n = len(audio)
    noise = rng.normal(0, noise_level, n)
    return audio + noise


def speed_perturb(audio, rate=0.95):
    """Resample audio by rate (simple linear time scaling)."""
    n = int(len(audio) * rate)
    return audio[:n]


def time_shift(audio, max_shift=0.1):
    shift = int(max_shift * len(audio))
    return np.roll(audio, shift)


def volume_variation(audio, gain_range=(0.8, 1.2)):
    lo, hi = gain_range
    gain = np.random.uniform(lo, hi) if hasattr(np.random, 'uniform') else lo
    return audio * gain
