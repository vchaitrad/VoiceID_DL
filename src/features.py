"""Acoustic feature extraction without pretrained models.

MFCC: 40 coefficients, mean and standard deviation features.
Log-Mel spectrogram: sr=16000, FFT size=512, window length=400,
hop length=160, mel bins=128.
"""
import numpy as np
import librosa


def compute_mfcc_features(audio, n_mfcc=40, sr=16000, n_fft=512, hop_length=160, win_length=400):
    """Return (2*n_mfcc,) feature vector: mean and std of each MFCC coeff."""
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft,
                                hop_length=hop_length, win_length=win_length)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    return feat.astype(np.float32)


def compute_logmel_features(audio, n_mels=128, n_fft=512, hop_length=160,
                             win_length=400, sr=16000):
    """Return (n_mels, T) log-mel spectrogram for a 16 kHz audio segment."""
    D = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length,
                            win_length=win_length, center=False))
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels,
                                    fmin=0, fmax=sr / 2)
    mel = mel_basis @ D
    logmel = np.log(mel + 1e-10)
    return logmel.astype(np.float32)


def extract_segment_features(audio, n_mfcc=40, n_mels=128, n_fft=512,
                             hop_length=160, win_length=400, sr=16000):
    """Compute both feature sets for a single audio segment."""
    mfcc_feat = compute_mfcc_features(audio, n_mfcc=n_mfcc, sr=sr,
                                      n_fft=n_fft, hop_length=hop_length,
                                      win_length=win_length)
    logmel = compute_logmel_features(audio, n_mels=n_mels, n_fft=n_fft,
                                      hop_length=hop_length,
                                      win_length=win_length, sr=sr)
    return mfcc_feat, logmel
