"""Merge the duplicated SE-ResNet34 (combined_sqrt) training history.

Two concurrent runs wrote to experiments/se_resnet34_scratch/combined_sqrt:
- Run A: continuous (epochs 1..24, early stop), launched without --no-test-eval
  (but never reached the official test evaluation).
- Run B: resumed from the epoch-9 checkpoint (epochs 10..~24/30), launched with
  --no-test-eval.

The merged history keeps epochs 1..9 from Run A (first occurrence) and epochs
>=10 from Run B (last occurrence), then rewrites train_log.txt and history.json.
"""
import json, os

BASE = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch/experiments/se_resnet34_scratch/combined_sqrt"
LOG = os.path.join(BASE, 'train_log.txt')

entries = {}
order = []
with open(LOG, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        ep = e['epoch']
        if ep not in entries:
            entries[ep] = e
            order.append(ep)
        else:
            # epochs >= 10 come from the compliant resumed run (last occurrence)
            if ep >= 10:
                entries[ep] = e

merged = [entries[ep] for ep in sorted(entries)]
with open(LOG, 'w', encoding='utf-8') as f:
    for e in merged:
        f.write(json.dumps(e) + '\n')

hist = {
    'model': 'SE_ResNet34_scratch',
    'params': 21448317,
    'history': merged,
    'best_val_macro_f1': max(e['val_macro_f1'] for e in merged),
}
with open(os.path.join(BASE, 'history.json'), 'w', encoding='utf-8') as f:
    json.dump(hist, f, indent=1)
print('merged epochs:', [e['epoch'] for e in merged])
print('best val_macro_f1:', hist['best_val_macro_f1'])
