"""Confidence-aware prediction and confusion-resolution utilities."""
import numpy as np

PAIR_PRIORS = {
    # common confusions observed in Indian language ID; used only as a tie-break hint when confidence is low
    ("Hindi","Marathi"): "Review Hindi vs Marathi (closely related Indo-Aryan)",
    ("Kannada","Telugu"): "Review Kannada vs Telugu (closely related Dravidian)",
    ("hi_in","mr_in"): "Review Hindi vs Marathi",
    ("kn_in","te_in"): "Review Kannada vs Telugu",
}

def predict_with_confidence(probs, class_names, threshold=0.55, margin=0.10):
    """Return prediction with confidence handling.
    probs: 1D array of class probabilities.
    """
    probs = np.asarray(probs, dtype=float)
    idx = np.argsort(probs)[::-1]
    top1, top2 = idx[0], idx[1]
    p1, p2 = float(probs[top1]), float(probs[top2])
    pred = class_names[top1]
    conf = p1
    ambiguous = (p1 < threshold) or ((p1 - p2) < margin)
    alt = class_names[top2]
    reason = "confident"
    if ambiguous:
        reason = "low_confidence_or_margin"
        pair = tuple(sorted([pred, alt]))
        # confusion-resolution hint (does not override probability, only annotates)
        hint = PAIR_PRIORS.get(pair)
    else:
        hint = None
    return {
        "prediction": pred,
        "confidence": conf,
        "ambiguous": bool(ambiguous),
        "top2": [{"label": pred, "prob": p1}, {"label": alt, "prob": p2}],
        "reason": reason,
        "pair_hint": hint,
    }
