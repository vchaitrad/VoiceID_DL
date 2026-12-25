"""Augmentation comparison (Deep CNN). Uses validation macro-F1 only. Test NOT used."""
import os, json
ROOT=r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
import sys
sys.path.insert(0, os.path.join(ROOT,'src'))
from training import train_experiment

FEATURE_NPZ=os.path.join(ROOT,'data','features','fleurs_features.npz')
base=json.load(open(os.path.join(ROOT,'configs','config.json')))
cfg=base.copy(); cfg.update({'n_mels':128,'n_time':497,'filters':[32,64,128,256,256],'feature_key':'logmel'})
rows=[]
for name, aug in [('baseline_no_aug', False), ('with_augmentation', True)]:
    c=cfg.copy(); c['augment']=aug
    out=os.path.join(ROOT,'experiments','augmentation',f'deep_cnn__{name}')
    res=train_experiment(f'deep_cnn__{name}','deep_cnn',c,FEATURE_NPZ,out,max_epochs=20,patience=5,resume=True,smoke=False)
    rows.append({'model':'deep_cnn','condition':name,'best_val_macro_f1':res.get('best_metric'),'epochs':len(res.get('history',[]))})
    print(rows[-1], flush=True)
    with open(os.path.join(ROOT,'results','metrics','augmentation_comparison.json'),'w') as f: json.dump(rows,f,indent=2)
print('done')
