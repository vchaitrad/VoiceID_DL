"""Build results/improved/selected_ensemble_final_eval.json from the final selection.

Reads results/improved/selected_scratch_ensemble.json (written by
select_final_scratch_ensemble.py) and mirrors:
  - 'fleurs_validation': validation metrics (selection used FLEURS val only)
  - 'kathbath_fresh_eval_unseen_speakers': speaker-disjoint fresh_eval metrics
The official FLEURS test split is never read here.
"""
import os, json

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sel_path = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble.json')
out_path = os.path.join(ROOT, 'results', 'improved', 'selected_ensemble_final_eval.json')
cfg = json.load(open(sel_path, encoding='utf-8'))
out = {
    'variant': cfg['variant'],
    'selection': cfg['selection'],
    'components': cfg['components'],
    'fleurs_validation': {k: v for k, v in cfg['validation_metrics'].items()},
    'kathbath_fresh_eval_unseen_speakers': {k: v for k, v in cfg['fresh_eval_metrics'].items()},
}
json.dump(out, open(out_path, 'w', encoding='utf-8'), indent=2)
print('wrote', out_path)
