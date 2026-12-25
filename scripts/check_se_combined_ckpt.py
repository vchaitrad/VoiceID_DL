import os, sys, json
import numpy as np
sys.path.insert(0, r"C:\Users\PowerX/Documents/Default Project/VoiceID_From_Scratch/scripts")
sys.path.insert(0, r"C:\Users\PowerX/Documents/Default Project/VoiceID_From_Scratch/src")
from eval_fresh_eval import infer_logits, softmax, load_component
from eval_ecapa_variants import metrics

ROOT = r"C:\Users\PowerX\Documents\Default Project/VoiceID_From_Scratch"
rel = 'experiments/se_resnet34_scratch/combined_sqrt/checkpoints/best_checkpoint.pt'
comp = {'name': 'se_combined', 'checkpoint': rel, 'type': 'se'}
m = load_component(comp, 'cuda')
F = os.path.join(ROOT, 'data', 'features', 'ecapa_varlen')
fc = json.load(open(os.path.join(F, 'manifest_cache.json')))
ff = np.memmap(os.path.join(F, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(fc['total_frames'], 80))
off = np.load(os.path.join(F, 'offsets.npy')); lng = np.load(os.path.join(F, 'lengths.npy'))
lab = np.load(os.path.join(F, 'labels.npy')); spl = np.load(os.path.join(F, 'splits.npy'))
idx = np.where(spl == 'validation')[0]
y = lab[idx]
lg = infer_logits(m, ff, off, lng, idx, 'cuda')
mm = metrics(softmax(lg), y)
print('se_combined best ckpt val: acc', round(mm['accuracy'],5), 'macro_f1', round(mm['macro_f1'],5))
print('per_lang', {k: round(v,3) for k,v in mm['per_language_recall'].items()})
