import os, json, time, csv, copy
import numpy as np
import torch
ROOT=r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
import sys
sys.path.insert(0, os.path.join(ROOT,'src'))
from training import train_experiment, build_model, MemmapDataset, _load_feature_array, LANGUAGES
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, balanced_accuracy_score

FEATURE_NPZ=os.path.join(ROOT,'data','features','fleurs_features.npz')

def eval_val_macro_f1(name, model_name, cfg, ckpt_path):
    z=np.load(FEATURE_NPZ, allow_pickle=True)
    labels=np.array([LANGUAGES.index(l) for l in z['langs']])
    splits=np.array(z['splits'])
    feats=_load_feature_array(z, FEATURE_NPZ, cfg['feature_key'])
    val_idx=np.where(splits=='validation')[0]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=build_model(model_name, cfg)
    state=torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    model.to(device); model.eval()
    preds=[]; ys=[]
    with torch.no_grad():
        for i in range(0,len(val_idx),64):
            bi=val_idx[i:i+64]
            x=torch.tensor(np.asarray(feats[bi]), dtype=torch.float32).to(device)
            with torch.amp.autocast('cuda', enabled=(device=='cuda')):
                logits=model(x)
            p=torch.softmax(logits.float(),dim=1).argmax(1).cpu().numpy()
            preds.extend(p.tolist()); ys.extend(labels[bi].tolist())
    p,r,f1,_=precision_recall_fscore_support(ys,preds,average='macro',zero_division=0)
    acc=accuracy_score(ys,preds); bal=balanced_accuracy_score(ys,preds)
    return {'val_macro_f1':float(f1),'val_acc':float(acc),'val_bal_acc':float(bal),'val_macro_precision':float(p),'val_macro_recall':float(r)}

base=json.load(open(os.path.join(ROOT,'configs','config.json')))
# top 2 by val macro-F1 from completed runs
models=[
 ('deep_cnn','deep_cnn', {'n_mels':128,'n_time':497,'filters':[32,64,128,256,256],'feature_key':'logmel'}),
 ('cnn_bilstm_attention','cnn_bilstm_attention', {'n_mels':128,'n_time':497,'filters':[32,64],'lstm_hidden':128,'lstm_layers':1,'feature_key':'logmel'}),
]
conditions=[
 ('baseline_ce', {}),
 ('class_weighted_ce', {'class_weighted_loss':True}),
 ('balanced_sampling', {'balanced_sampling':True}),
]
rows=[]
for exp_name, model_name, mcfg in models:
    for cond_name, ccfg in conditions:
        cfg=base.copy(); cfg.update(mcfg); cfg.update(ccfg)
        out_dir=os.path.join(ROOT,'experiments','imbalance',f'{exp_name}__{cond_name}')
        os.makedirs(out_dir, exist_ok=True)
        print('===', exp_name, cond_name, flush=True)
        res=train_experiment(f'{exp_name}__{cond_name}', model_name, cfg, FEATURE_NPZ, out_dir, max_epochs=20, patience=5, resume=True, smoke=False)
        ck=os.path.join(out_dir,'checkpoints','best_checkpoint.pt')
        metrics=eval_val_macro_f1(exp_name, model_name, cfg, ck) if os.path.exists(ck) else {}
        row={'model':exp_name,'condition':cond_name, **metrics, 'epochs':len(res.get('history',[])), 'best_val_macro_f1_train':res.get('best_metric')}
        rows.append(row)
        print(row, flush=True)
        with open(os.path.join(ROOT,'results','metrics','imbalance_study.json'),'w') as f: json.dump(rows,f,indent=2)
# csv
keys=['model','condition','val_macro_f1','val_macro_precision','val_macro_recall','val_acc','val_bal_acc','epochs','best_val_macro_f1_train']
os.makedirs(os.path.join(ROOT,'results','metrics'),exist_ok=True)
with open(os.path.join(ROOT,'results','metrics','imbalance_study.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=keys); w.writeheader()
    for r in rows: w.writerow({k:r.get(k,'') for k in keys})
print('saved imbalance study')
