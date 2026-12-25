import os, io, json, glob, time, numpy as np, pandas as pd, soundfile as sf, torch, librosa
import pyarrow.parquet as pq
from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, balanced_accuracy_score, confusion_matrix

ROOT=r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
OUT=os.path.join(ROOT,'results','improved'); os.makedirs(OUT,exist_ok=True)
MMS_DIR=r"C:\Users\PowerX\Desktop\DLPNEW\models\mms-lid-126"
LANGS=['Kannada','Hindi','Tamil','Telugu','Marathi']
CODE2NAME={'kan':'Kannada','hin':'Hindi','tam':'Tamil','tel':'Telugu','mar':'Marathi'}
NAME2CODE={v:k for k,v in CODE2NAME.items()}
CODE_MAP={'kn_in':'Kannada','hi_in':'Hindi','ta_in':'Tamil','te_in':'Telugu','mr_in':'Marathi'}
device='cuda' if torch.cuda.is_available() else 'cpu'
extractor=Wav2Vec2FeatureExtractor.from_pretrained(MMS_DIR,local_files_only=True)
model=AutoModelForAudioClassification.from_pretrained(MMS_DIR,local_files_only=True,use_safetensors=True).to(device).eval()
cfg=json.load(open(os.path.join(MMS_DIR,'config.json')))
id2label={int(k):v for k,v in cfg['id2label'].items()}; label2id={v:k for k,v in id2label.items()}

# Load wanted recordings by split from corrected manifest
manifest=list(pd.read_csv(os.path.join(ROOT,'data','manifests','fleurs_manifest.csv'),dtype=str).to_dict('records'))
wanted={}
for r in manifest:
    if str(r['split']) in ('validation','test'):
        wanted[(str(r['language']), str(r['split']), str(r['recording_id']))]=r
print('wanted',len(wanted),flush=True)

pattern=os.path.join(os.path.expanduser('~'),'.cache','huggingface','**','parquet-data','*','*.parquet')
files=sorted(set(glob.glob(pattern,recursive=True)))

def collect(split):
    audio_by={}
    for f in files:
        parts=f.replace('\\','/').split('/')
        code=parts[-2] if len(parts)>=2 else ''
        lang=CODE_MAP.get(code)
        if lang is None: continue
        base=os.path.basename(f).lower()
        if split=='validation' and ('validation' not in base and 'dev' not in base): continue
        if split=='test' and 'test' not in base: continue
        try:
            pf=pq.ParquetFile(f)
        except Exception:
            continue
        for rg in range(pf.num_row_groups):
            tbl=pf.read_row_group(rg,columns=['audio'])
            for row in tbl.to_pylist():
                a=row.get('audio')
                if not isinstance(a,dict) or not a.get('bytes'): continue
                rid=os.path.basename(a.get('path','')).replace('.wav','')
                key=(lang,split,rid)
                if key in wanted:
                    audio_by[key]=bytes(a['bytes'])
    return audio_by

@torch.inference_mode()
def predict_bytes(b):
    wave,sr=sf.read(io.BytesIO(b),dtype='float32')
    if wave.ndim>1: wave=wave.mean(axis=1)
    if sr!=16000: wave=librosa.resample(wave.astype(np.float32),orig_sr=sr,target_sr=16000); sr=16000
    if len(wave)==0: return None
    # split into <=15s windows, weighted average
    win=15*16000
    chunks=[wave[i:i+win] for i in range(0,len(wave),win)]
    total=0; scores=np.zeros(len(id2label),dtype=np.float64)
    for ch in chunks:
        if len(ch)<1600: continue
        inp=extractor(ch,sampling_rate=16000,return_tensors='pt')
        lg=model(input_values=inp.input_values.to(device),attention_mask=inp.attention_mask.to(device)).logits[0].float()
        p=torch.softmax(lg,dim=-1).cpu().numpy()
        scores+=p*len(ch); total+=len(ch)
    if total==0: return None
    scores/=total
    target={name:float(scores[label2id[code]]) for code,name in CODE2NAME.items()}
    overall_code=id2label[int(np.argmax(scores))]
    return {'target':target,'overall_top':overall_code,'overall_top_prob':float(scores.max())}

for split in ['validation','test']:
    t0=time.time(); aud=collect(split); print(split,'audio found',len(aud),flush=True)
    rows=[]; y_true=[]; y_pred=[]; probs=[]
    for i,(key,r) in enumerate(wanted.items()):
        if key[1]!=split: continue
        b=aud.get(key)
        if b is None: continue
        res=predict_bytes(b)
        if res is None: continue
        prob_vec=[res['target'][l] for l in LANGS]
        pred=LANGS[int(np.argmax(prob_vec))]
        y_true.append(key[0]); y_pred.append(pred); probs.append(prob_vec)
        rows.append({'recording_id':key[2],'actual':key[0],'pred':pred,'correct':pred==key[0],
                     'target_probs':res['target'],'overall_top':res['overall_top'],'overall_top_prob':res['overall_top_prob']})
        if (i+1)%250==0: print(split,'processed',i+1,'elapsed',round(time.time()-t0,1),flush=True)
    y_true=np.array(y_true); y_pred=np.array(y_pred); probs=np.array(probs)
    p,r,f1,_=precision_recall_fscore_support(y_true,y_pred,labels=LANGS,average='macro',zero_division=0)
    acc=accuracy_score(y_true,y_pred); bal=balanced_accuracy_score(y_true,y_pred)
    cm_full=confusion_matrix(y_true,y_pred,labels=LANGS)
    per={LANGS[i]:{'recall':float(cm_full[i,i]/max(1,cm_full[i].sum())),'support':int(cm_full[i].sum()),'errors':int(cm_full[i].sum()-cm_full[i,i])} for i in range(len(LANGS))}
    cm=cm_full.tolist()
    out={'model':'facebook/mms-lid-126 (local pretrained)','split':split,'n':len(y_true),
         'accuracy':float(acc),'macro_precision':float(p),'macro_recall':float(r),'macro_f1':float(f1),
         'balanced_accuracy':float(bal),'per_language':per,'confusion_matrix':cm,'labels':LANGS,
         'seconds':round(time.time()-t0,1),'rows':rows}
    json.dump(out,open(os.path.join(OUT,f'mms_lid_{split}_full.json'),'w',encoding='utf-8'),indent=2)
    print(split,'RESULT acc',round(acc,4),'macroF1',round(f1,4),'P',round(p,4),'R',round(r,4),'bal',round(bal,4),'time',round(time.time()-t0,1),flush=True)
