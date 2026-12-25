"""Evaluation metrics: confusion matrix, accuracy, macro/weighted
precision/recall/F1, balanced accuracy and top-2 accuracy."""
import numpy as np


def confusion_matrix(y_true, y_pred, num_classes=5):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def metrics_from_confusion(cm, num_classes=5):
    total = int(np.sum(cm))
    acc = float(np.trace(cm) / total) if total > 0 else 0.0
    precisions = []
    recalls = []
    f1s = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
    col_sums = np.sum(cm, axis=0) if total > 0 else np.zeros(num_classes)
    row_sums = np.sum(cm, axis=1) if total > 0 else np.zeros(num_classes)
    return {
        'accuracy': acc,
        'macro_precision': float(np.mean(precisions)) if precisions else 0.0,
        'macro_recall': float(np.mean(recalls)) if recalls else 0.0,
        'macro_f1': float(np.mean(f1s)) if f1s else 0.0,
        'weighted_precision': float(np.sum(np.array(precisions) * col_sums)) / max(total, 1),
        'weighted_recall': float(np.sum(np.array(recalls) * row_sums)) / max(total, 1),
        'weighted_f1': float(np.sum(np.array(f1s) * col_sums)) / max(total, 1),
        'balanced_accuracy': float(np.mean(recalls)) if recalls else 0.0,
        'confusion_matrix': cm.tolist(),
    }


def top2_accuracy_from_logits(logits, y_true, num_classes=5):
    n = logits.shape[0]
    cnt = 0
    for i in range(n):
        order = np.argsort(-np.asarray(logits[i]))[:2]
        if y_true[i] in order.tolist():
            cnt += 1
    return float(cnt / n) if n > 0 else 0.0


def evaluate_predictions(y_true, y_pred, num_classes=5):
    cm = confusion_matrix(y_true, y_pred, num_classes)
    m = metrics_from_confusion(cm, num_classes)
    m['top2_accuracy'] = 0.0
    return m


def per_language_metrics(y_true, y_pred, labels, num_classes=5):
    """Per-language precision/recall/F1 and support."""
    out = {}
    for c in range(num_classes):
        idx = [i for i in range(len(y_true)) if y_true[i] == c]
        tp = sum(1 for i in idx if y_pred[i] == c)
        fp = sum(1 for i in range(len(y_true)) if y_true[i] != c and y_pred[i] == c)
        fn = sum(1 for i in idx if y_pred[i] != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        out[labels[c]] = {'precision': prec, 'recall': rec, 'f1': f1,
                           'support': len(idx)}
    return out
