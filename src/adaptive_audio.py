"""Adaptive audio processing (Novelty 3).

Audio quality assessment based on duration, silence ratio, RMS
amplitude, clipping ratio, speech sufficiency and estimated noise
conditions, plus adaptive preprocessing actions.
"""
import sys
import os

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
sys.path.insert(0, os.path.join(ROOT, 'src'))

from preprocessing import load_audio, quality_report  # noqa: E402


def assess_audio(wav_path):
    """Assess audio quality and return an info dict."""
    audio, sr = load_audio(wav_path)
    q = quality_report(audio, sr)
    info = {
        'duration_sec': q['duration_sec'],
        'silence_ratio': q['silence_ratio'],
        'rms': q['rms'],
        'clipping_ratio': q['clipping_ratio'],
        'sample_rate': q['sample_rate'],
    }
    info['speech_sufficiency'] = bool(info['duration_sec'] >= 1.0)
    if info['silence_ratio'] > 0.5:
        info['noise_condition'] = 'likely_no_speech'
    elif info['silence_ratio'] > 0.2:
        info['noise_condition'] = 'noisy'
    else:
        info['noise_condition'] = 'clean'
    return info


def adaptive_preprocess(info, segment_sec=5.0):
    """Return adaptive preprocessing configuration/actions."""
    actions = []
    seg_sec = segment_sec
    if info['duration_sec'] < 1.0:
        actions.append('request_longer_audio')
    if info['silence_ratio'] > 0.5:
        actions.append('trim_silence')
    if abs(info['rms']) < 1e-6:
        actions.append('volume_normalization')
    if info['clipping_ratio'] > 0.01:
        actions.append('light_noise_reduction')
    if info['sample_rate'] != 16000:
        actions.append('resample_to_16000')
    return {
        'segment_sec': seg_sec,
        'resample_to_16000': info['sample_rate'] != 16000,
        'normalize_amplitude': True,
        'trim_silence': 'trim_silence' in actions,
        'actions': actions,
    }
