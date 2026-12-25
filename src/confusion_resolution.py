"""Novelty 1: similar-language confusion resolution.

Identifies frequently confused language pairs from validation
confusion matrices, and resolves ambiguous samples by reclassifying
their speech segments and aggregating segment predictions.
"""
import os
import sys

import numpy as np

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
sys.path.insert(0, os.path.join(ROOT, 'src'))

LANGUAGES = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']


def identify_confusion_pairs(cm, min_count=3, max_pairs=5):
    """Return list of (i, j) language index pairs with high counts."""
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] >= min_count:
                pairs.append((i, j))
    return pairs[:max_pairs]


def segment_predictions(model, wav_paths, cfg, npz_path, feature_key='logmel',
                        segment_sec=5.0):
    """For each wav path, preprocess into segments, predict each segment
    (first segment used) and return per-recording predicted language indices."""
    from inference import predict_audio
    out = []
    for p in wav_paths:
        try:
            res = predict_audio(p, model, cfg, npz_path, feature_key=feature_key,
                                segment_sec=segment_sec)
            out.append(LANGUAGES.index(res['predicted']))
        except Exception:
            out.append(None)
    return out


def top2_margin(probs):
    probs = np.asarray(probs)
    order = np.argsort(-probs)
    top1 = probs[order[0]]
    top2 = probs[order[1]] if len(order) > 1 else 0.0
    return float(top1 - top2)


def resolve_ambiguous(model, rows, cfg, npz_path, feature_key='logmel',
                      margin=0.1):
    """rows: list of dicts with 'wav_path', 'pred', 'probs'.

    For rows where top-1 and top-2 probabilities are close (margin <
    margin), reclassify using segment-level majority vote.
    """
    resolved = []
    stats = {'original': 0, 'resolved': 0, 'changed': 0}
    for r in rows:
        stats['original'] += 1
        probs = np.array(r['probs'])
        if top2_margin(probs) > margin:
            resolved.append(r['pred'])
            continue
        try:
            res_list = segment_predictions(model, [r['wav_path']], cfg,
                                            npz_path, feature_key=feature_key)
            votes = {}
            for p in res_list:
                if p is not None:
                    votes[p] = votes.get(p, 0) + 1
            if votes:
                pred = max(votes, key=votes.get)
                stats['resolved'] += 1
                if pred != r['pred']:
                    stats['changed'] += 1
                resolved.append(pred)
                continue
        except Exception:
            pass
        resolved.append(r['pred'])
    return resolved, stats
