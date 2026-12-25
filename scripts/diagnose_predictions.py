import os, io, json, glob, csv, random, numpy as np, pandas as pd, soundfile as sf, torch
ROOT=r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
import sys
sys.path.insert(0, os.path.join(ROOT,'src'))
sys.path.insert(0, os.path.join(ROOT,'scripts'))
from training import build_model, _load_feature_array, LANGUAGES
from predict_audio import predict_waveform, MODEL_CFGS

random.seed(42)
# select 10 validation recordings per language from manifest
manifest=list(csv.DictReader(open(os.path.join(ROOT,'data','manifests','fleurs_manifest.csv'),encoding='utf-8')))
by_lang={}
for r in manifest:
    if r['split']!='validation': continue
    by_lang.setdefault(r['language'],[]).append(r)
selected=[]
for lang in ['Kannada','Hindi','Tamil','Telugu','Marathi']:
    rows=by_lang.get(lang,[])
    random.shuffle(rows)
    selected.extend(rows[:10])
print('selected', len(selected))
# find audio bytes from parquet cache
want={(r['language'], r['split'], r['recording_id']):r for r in selected}
found={}
pattern=os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', '**', 'parquet-data', '*', '*.parquet')
files=sorted(set(glob.glob(pattern, recursive=True)))
for f in files:
    parts=f.replace('\\','/').split('/')
    lang_code=parts[-2] if len(parts)>=2 else None
    base=os.path.basename(f).lower()
    if 'dev' not in base and 'validation' not in base: continue
    code_map={'kn_in':'Kannada','hi_in':'Hindi','ta_in':'Tamil','te_in':'Telugu','mr_in':'Marathi'}
    lang=code_map.get(lang_code)
    if lang not in ['Kannada','Hindi','Tamil','Telugu','Marathi']: continue
    df=pd.read_parquet(f, columns=['audio','language'])
    for _,row in df.iterrows():
        audio=row['audio']
        if not isinstance(audio, dict): continue
        rec_id=os.path.basename(audio.get('path','')).replace('.wav','')
        key=(lang,'validation',rec_id)
        if key in want and key not in found:
            b=audio.get('bytes')
            if b is None: continue
            found[key]=bytes(b)
    if len(found)==len(want): break
print('found audio', len(found), 'of', len(want))

# offline pipeline (cached features) for same rec_ids
z=np.load(os.path.join(ROOT,'data','features','fleurs_features.npz'), allow_pickle=True)
labels=np.array([LANGUAGES.index(l) for l in z['langs']])
splits=np.array(z['splits'])
rec_ids=np.array(z['rec_ids'])
# build index by (lang, rec_id)
idx_by={}
for i,(l,s,rid) in enumerate(zip(z['langs'],splits,rec_ids)):
    if str(s)!='validation': continue
    idx_by.setdefault((str(l),str(rid)),[]).append(i)

# load deep_cnn model
model_name='deep_cnn'
cfg=MODEL_CFGS[model_name]['cfg'].copy(); cfg.update({'num_classes':5,'dropout':0.3,'seed':42})
ck=os.path.join(ROOT,'experiments',model_name,'checkpoints','best_checkpoint.pt')
device='cuda' if torch.cuda.is_available() else 'cpu'
model=build_model(MODEL_CFGS[model_name]['model'], cfg)
state=torch.load(ck,map_location=device); model.load_state_dict(state['model_state_dict']); model.to(device).eval()
feat_key=cfg['feature_key']
feats=_load_feature_array(z, os.path.join(ROOT,'data','features','fleurs_features.npz'), feat_key)

rows=[]
for r in selected:
    key=(r['language'], r['split'], r['recording_id'])
    b=found.get(key)
    if b is None:
        rows.append({'recording_id':r['recording_id'],'actual':r['language'],'error':'audio_not_found'}); continue
    wave,sr=sf.read(io.BytesIO(b), dtype='float32')
    if wave.ndim>1: wave=wave.mean(axis=1)
    # dashboard/backend inference
    res=predict_waveform(wave, sr=sr, model_name='deep_cnn', apply_adaptive=False)
    # offline cached-feature inference
    idxs=idx_by.get((r['language'], r['recording_id']), [])
    offline=None
    if idxs:
        x=torch.tensor(np.asarray(feats[idxs]), dtype=torch.float32).to(device)
        with torch.no_grad():
            logits=model(x).float(); probs=torch.softmax(logits,dim=1).cpu().numpy()
        mean=probs.mean(axis=0)
        offline={ 'pred': LANGUAGES[int(np.argmax(mean))], 'probs': {LANGUAGES[i]:float(mean[i]) for i in range(5)}, 'nseg':len(idxs)}
    rows.append({
        'recording_id': r['recording_id'],
        'actual': r['language'],
        'pred_dashboard': res['prediction'],
        'confidence': res['confidence'],
        'ambiguous': res['ambiguous'],
        'n_segments': res['n_segments'],
        'duration_sec': round(len(wave)/sr,3),
        'probs': res['mean_probs'],
        'pred_offline_cached': (offline['pred'] if offline else None),
        'offline_probs': (offline['probs'] if offline else None),
        'offline_nseg': (offline['nseg'] if offline else None),
        'match_offline': (res['prediction']==offline['pred'] if offline else None),
        'correct': res['prediction']==r['language'],
    })
    print(r['language'], '->', res['prediction'], 'conf', round(res['confidence'],3), 'offline', (offline['pred'] if offline else None), 'ok', res['prediction']==r['language'])

# summary
correct=sum(1 for x in rows if x.get('correct'))
print('correct', correct, '/', len(rows))
# confusion
cm={}
for x in rows:
    if 'pred_dashboard' not in x: continue
    a=x['actual']; p=x['pred_dashboard']
    cm.setdefault(a,{})
    cm[a][p]=cm[a].get(p,0)+1
print('confusion', json.dumps(cm, ensure_ascii=False))
os.makedirs(os.path.join(ROOT,'results','metrics'), exist_ok=True)
with open(os.path.join(ROOT,'results','metrics','diagnostic_50_val.json'),'w',encoding='utf-8') as f: json.dump(rows,f,indent=2,ensure_ascii=False)
print('saved diagnostic_50_val.json')
