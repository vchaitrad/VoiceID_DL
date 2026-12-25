"""Evaluate trained models on validation/test splits and generate plots."""
import os, json, time, csv
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score, balanced_accuracy_score

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
import sys
sys.path.insert(0, os.path.join(ROOT,'src'))
from training import build_model, MemmapDataset, _load_feature_array, LANGUAGES

FEATURE_NPZ = os.path.join(ROOT,'data','features','fleurs_features.npz')
EXPERIMENTS = ['mlp','basic_cnn','deep_cnn','cnn_bilstm','cnn_bilstm_attention']
MODEL_CFGS = {
    'mlp': {'model':'mlp','cfg':{'input_dim':80,'feature_key':'mfcc'}},
    'basic_cnn': {'model':'basic_cnn','cfg':{'n_mels':128,'n_time':497,'filters':[32,64,128],'feature_key':'logmel'}},
    'deep_cnn': {'model':'deep_cnn','cfg':{'n_mels':128,'n_time':497,'filters':[32,64,128,256,256],'feature_key':'logmel'}},
    'cnn_bilstm': {'model':'cnn_bilstm','cfg':{'n_mels':128,'n_time':497,'filters':[32,64],'lstm_hidden':128,'lstm_layers':1,'feature_key':'logmel'}},
    'cnn_bilstm_attention': {'model':'cnn_bilstm_attention','cfg':{'n_mels':128,'n_time':497,'filters':[32,64],'lstm_hidden':128,'lstm_layers':1,'feature_key':'logmel'}},
}


def load_base():
    z=np.load(FEATURE_NPZ, allow_pickle=True)
    labels=np.array([LANGUAGES.index(l) for l in z['langs']])
    splits=np.array(z['splits'])
    rec_ids=np.array(z['rec_ids'])
    return z, labels, splits, rec_ids


def predict(model, feats, indices, device, batch_size=64):
    model.eval()
    preds=[]; probs=[]
    with torch.no_grad():
        for i in range(0,len(indices),batch_size):
            batch_idx=indices[i:i+batch_size]
            x=torch.tensor(np.asarray(feats[batch_idx]), dtype=torch.float32).to(device)
            with torch.amp.autocast('cuda', enabled=(device=='cuda')):
                logits=model(x)
            p=torch.softmax(logits.float(), dim=1).cpu().numpy()
            preds.extend(p.argmax(axis=1).tolist())
            probs.extend(p.tolist())
    return np.array(preds), np.array(probs)


def aggregate_by_recording(rec_ids_subset, preds, probs, labels_subset):
    # majority/mean-prob aggregation per recording
    by_rec={}
    for rid, pred, prob, y in zip(rec_ids_subset, preds, probs, labels_subset):
        by_rec.setdefault(rid, {'probs':[], 'y':y})
        by_rec[rid]['probs'].append(prob)
    rids=[]; y_true=[]; y_pred=[]; top2=[]
    for rid,v in by_rec.items():
        meanp=np.mean(np.array(v['probs']), axis=0)
        pred=int(np.argmax(meanp))
        top2p=np.argsort(meanp)[-2:]
        rids.append(rid); y_true.append(int(v['y'])); y_pred.append(pred)
        top2.append(int(v['y']) in top2p)
    return np.array(y_true), np.array(y_pred), np.array(top2)


def eval_one(name, base_cfg):
    z, labels, splits, rec_ids = load_base()
    cfg=base_cfg.copy()
    # merge defaults
    defaults={'num_classes':5,'dropout':0.3,'seed':42}
    for k,v in defaults.items(): cfg.setdefault(k,v)
    feature_key=cfg['feature_key']
    feats=_load_feature_array(z, FEATURE_NPZ, feature_key)
    test_idx=np.where(splits=='test')[0]
    val_idx=np.where(splits=='validation')[0]
    ckpt=os.path.join(ROOT,'experiments',name,'checkpoints','best_checkpoint.pt')
    if not os.path.exists(ckpt):
        return None
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=build_model(MODEL_CFGS[name]['model'], cfg)
    state=torch.load(ckpt, map_location=device)
    model.load_state_dict(state['model_state_dict'])
    model.to(device)
    # val
    val_preds,val_probs=predict(model,feats,val_idx,device)
    val_true=labels[val_idx]
    # test
    test_preds,test_probs=predict(model,feats,test_idx,device)
    test_true=labels[test_idx]
    test_rec=rec_ids[test_idx]
    # recording-level aggregation for test
    y_true_rec,y_pred_rec,top2 = aggregate_by_recording(test_rec,test_preds,test_probs,test_true)
    acc=accuracy_score(y_true_rec,y_pred_rec)
    macro_p,macro_r,macro_f1,_=precision_recall_fscore_support(y_true_rec,y_pred_rec,average='macro',zero_division=0)
    w_p,w_r,w_f1,_=precision_recall_fscore_support(y_true_rec,y_pred_rec,average='weighted',zero_division=0)
    bal=balanced_accuracy_score(y_true_rec,y_pred_rec)
    top2acc=float(np.mean(top2))
    cm=confusion_matrix(y_true_rec,y_pred_rec,labels=list(range(5)))
    report=classification_report(y_true_rec,y_pred_rec,target_names=LANGUAGES,zero_division=0,output_dict=True)
    # per language
    per_lang={}
    for i,lang in enumerate(LANGUAGES):
        per_lang[lang]=report.get(lang,{})
    # param count
    params=sum(p.numel() for p in model.parameters())
    # model size
    size_mb=os.path.getsize(ckpt)/1024/1024
    # inference latency (sample)
    t0=time.time(); _=predict(model,feats,test_idx[:64],device); 
    if device=='cuda': torch.cuda.synchronize()
    latency=(time.time()-t0)/min(64,len(test_idx))
    result={
        'model':name,
        'val_best_macro_f1_ckpt': float(state.get('best_metric',0)),
        'test_accuracy_recording': float(acc),
        'test_macro_precision': float(macro_p),
        'test_macro_recall': float(macro_r),
        'test_macro_f1': float(macro_f1),
        'test_weighted_precision': float(w_p),
        'test_weighted_recall': float(w_r),
        'test_weighted_f1': float(w_f1),
        'test_balanced_accuracy': float(bal),
        'test_top2_accuracy': float(top2acc),
        'test_confusion_matrix': cm.tolist(),
        'per_language': per_lang,
        'param_count': int(params),
        'model_size_mb': float(size_mb),
        'inference_latency_sec_per_segment': float(latency),
        'n_test_recordings': int(len(y_true_rec)),
    }
    return result


def main():
    os.makedirs(os.path.join(ROOT,'results','metrics'), exist_ok=True)
    rows=[]
    for name in EXPERIMENTS:
        cfg = MODEL_CFGS[name]['cfg'].copy()
        # load base config
        base=json.load(open(os.path.join(ROOT,'configs','config.json')))
        base.update(cfg)
        print('evaluating', name)
        try:
            r=eval_one(name, base)
        except Exception as e:
            print('ERROR', name, e)
            r={'model':name,'error':str(e)}
        if r:
            rows.append(r)
            with open(os.path.join(ROOT,'results','metrics',f'{name}_test_eval.json'),'w') as f: json.dump(r,f,indent=2)
    # summary csv
    keys=['model','val_best_macro_f1_ckpt','test_accuracy_recording','test_macro_precision','test_macro_recall','test_macro_f1','test_weighted_f1','test_balanced_accuracy','test_top2_accuracy','param_count','model_size_mb','inference_latency_sec_per_segment','n_test_recordings','error']
    with open(os.path.join(ROOT,'results','metrics','model_comparison.csv'),'w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k:r.get(k,'') for k in keys})
    print('saved model_comparison.csv')
    for r in rows:
        print(r.get('model'), 'test_acc', r.get('test_accuracy_recording'), 'test_macro_f1', r.get('test_macro_f1'))

if __name__=='__main__':
    main()
