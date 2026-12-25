"""Additional verification: short-duration, multilingual temporal detection, unknown rejection,
and dataset manifest audit. Run after 6-lang bundle exists.
"""
import os, sys, json, io, math, random
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch

ROOT = r"C:\Users\PowerX\Documents\Default Project/VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_ecapa_ckpt import waveform_to_logmel
from voiceid_scratch_inference import load_bundle, predict_features
from multilingual import detect_multilingual
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

LANGS6 = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi', 'English']
OUT = os.path.join(ROOT, 'results', 'verification')
os.makedirs(OUT, exist_ok=True)
random.seed(42); np.random.seed(42)


def read_wav_bytes(path_or_bytes, sr=16000):
    if isinstance(path_or_bytes, (bytes, bytearray)):
        bio = io.BytesIO(path_or_bytes)
        wave, s = sf.read(bio, dtype='float32')
    else:
        wave, s = sf.read(path_or_bytes, dtype='float32')
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if s != sr:
        wave = librosa.resample(wave.astype(np.float32), orig_sr=s, target_sr=sr)
    return wave.astype(np.float32), sr


def collect_test_waveforms(n_per_lang=50):
    cache_root = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface')
    lang_map = {'Kannada':'kn_in','Hindi':'hi_in','Tamil':'ta_in','Telugu':'te_in','Marathi':'mr_in','English':'en_us'}
    samples = []
    for lang, code in lang_map.items():
        files=[]
        for dp,dn,fn in os.walk(cache_root):
            for f in fn:
                if f.endswith('.parquet') and os.path.basename(dp)==code and 'test-' in f and 'parquet-data' in dp:
                    files.append(os.path.join(dp,f))
        count=0
        for f in files:
            pf = pd.read_parquet(f, columns=['audio'])
            for _, row in pf.iterrows():
                a=row['audio']
                if not isinstance(a,dict) or not a.get('bytes'): continue
                wave,sr = read_wav_bytes(bytes(a['bytes']))
                if len(wave) < sr*1.0: continue
                samples.append({'wave':wave,'sr':sr,'lang':lang,'y':LANGS6.index(lang)})
                count+=1
                if count>=n_per_lang: break
            if count>=n_per_lang: break
    return samples


def eval_short_segments(bundle, samples):
    durations = [1.0,2.0,3.0,5.0,10.0]
    rows=[]
    for dur in durations:
        y_true=[]; y_pred=[]
        for it in samples:
            need = int(dur*it['sr'])
            w = it['wave']
            if len(w) < need:
                # pad with zeros to test "insufficient/short" behavior
                seg = np.pad(w, (0, need-len(w)))
            else:
                # center crop
                start = max(0, (len(w)-need)//2)
                seg = w[start:start+need]
            x = waveform_to_logmel(seg, it['sr'])[:, :3000]
            r = predict_features(x, bundle, conf_threshold=0.55, conf_margin=0.10)
            pred = r['prediction']
            y_true.append(it['y'])
            y_pred.append(LANGS6.index(pred) if pred in LANGS6 else -1)
            rows.append({'lang':it['lang'],'dur':dur,'pred':pred,'correct':pred==it['lang'],'confidence':r['confidence']})
        y_true=np.array(y_true); y_pred=np.array(y_pred)
        valid = y_pred>=0
        acc = float((y_pred==y_true).mean())
        p,r,f1,_ = precision_recall_fscore_support(y_true, np.where(y_pred<0,0,y_pred), labels=list(range(6)), average='macro', zero_division=0)
        rows.append({'summary_dur':dur,'accuracy':acc,'macro_f1':float(f1)})
        print('dur',dur,'acc',acc,'macro_f1',float(f1))
    df=pd.DataFrame([r for r in rows if 'summary_dur' not in r])
    summary = df.groupby('dur').agg(accuracy=('correct','mean'), macro_f1=('correct','mean')).reset_index() # placeholder
    # proper macro f1 per duration
    summ=[]
    for dur in durations:
        sub=df[df['dur']==dur]
        y_true=sub['lang'].map({l:i for i,l in enumerate(LANGS6)}).values
        y_pred=sub['pred'].map({l:i for i,l in enumerate(LANGS6)}).fillna(-1).astype(int).values
        p,r,f1,_=precision_recall_fscore_support(y_true,np.where(y_pred<0,0,y_pred),labels=list(range(6)),average='macro',zero_division=0)
        summ.append({'duration_sec':dur,'accuracy':float((y_pred==y_true).mean()),'macro_f1':float(f1),'n':int(len(sub))})
    json.dump({'by_duration':summ}, open(os.path.join(OUT,'short_duration.json'),'w'), indent=2)
    df.to_csv(os.path.join(OUT,'short_duration_rows.csv'), index=False)
    return summ


def synth_multilingual_clips(samples, out_dir):
    """Create synthetic multilingual test clips from held-out test samples."""
    os.makedirs(out_dir, exist_ok=True)
    by_lang = {}
    for s in samples:
        by_lang.setdefault(s['lang'], []).append(s)
    rng = np.random.RandomState(42)
    clips = []
    def pick(lang):
        return by_lang[lang][rng.randint(0,len(by_lang[lang]))]
    def take(wave, sr, sec):
        n=int(sec*sr)
        if len(wave) >= n:
            st=rng.randint(0, len(wave)-n+1)
            return wave[st:st+n]
        return np.pad(wave,(0,n-len(wave)))

    # required pairs
    pairs = [('Kannada','English'),('Hindi','English'),('Tamil','English'),('Telugu','English'),('Marathi','English')]
    # all 15 pairs
    for i in range(len(LANGS6)):
        for j in range(i+1,len(LANGS6)):
            pairs.append((LANGS6[i],LANGS6[j]))
    # dedupe preserve order
    seen=set(); uniq=[]
    for p in pairs:
        if p not in seen: uniq.append(p); seen.add(p)
    pairs = uniq

    for a,b in pairs:
        for rep in range(2):
            wa = take(pick(a)['wave'],16000, random.uniform(2.5,4.0))
            wb = take(pick(b)['wave'],16000, random.uniform(2.5,4.0))
            gap = np.zeros(int(0.2*16000), dtype=np.float32)
            wave = np.concatenate([wa,gap,wb])
            name = f"pair_{a}_{b}_{rep}.wav"
            sf.write(os.path.join(out_dir,name), wave, 16000)
            segs = [{'start':0.0,'end':len(wa)/16000,'lang':a},{'start':(len(wa)+len(gap))/16000,'end':len(wave)/16000,'lang':b}]
            clips.append({'file':name,'kind':'pair','langs':[a,b],'segments':segs,'duration':len(wave)/16000})
    # three-language
    triples = [('Kannada','Hindi','English'),('Tamil','Telugu','English'),('Marathi','Hindi','English')]
    for t in triples:
        for rep in range(2):
            parts=[]; segs=[]; pos=0.0
            for lang in t:
                w = take(pick(lang)['wave'],16000, random.uniform(2.0,3.5))
                parts.append(w)
                segs.append({'start':pos,'end':pos+len(w)/16000,'lang':lang})
                pos += len(w)/16000
                gap = np.zeros(int(0.2*16000), dtype=np.float32)
                parts.append(gap); pos += len(gap)/16000
            wave=np.concatenate(parts)
            name=f"triple_{'_'.join(t)}_{rep}.wav"
            sf.write(os.path.join(out_dir,name), wave, 16000)
            clips.append({'file':name,'kind':'triple','langs':list(t),'segments':segs,'duration':len(wave)/16000})
    # single-language controls
    for lang in LANGS6:
        for rep in range(2):
            w = take(pick(lang)['wave'],16000, random.uniform(4.0,8.0))
            name=f"single_{lang}_{rep}.wav"
            sf.write(os.path.join(out_dir,name), wave, 16000)
            clips.append({'file':name,'kind':'single','langs':[lang],'segments':[{'start':0.0,'end':len(w)/16000,'lang':lang}],'duration':len(w)/16000})
    manifest = {'n':len(clips),'clips':clips}
    json.dump(manifest, open(os.path.join(out_dir,'manifest.json'),'w'), indent=2)
    return manifest


def eval_multilingual(bundle):
    samples = collect_test_waveforms(n_per_lang=20)
    out_dir = os.path.join(ROOT,'data','eval_multilingual_synth')
    manifest = synth_multilingual_clips(samples, out_dir)
    results=[]
    for clip in manifest['clips']:
        wave,sr = read_wav_bytes(os.path.join(out_dir, clip['file']))
        out = detect_multilingual(wave, sr, bundle, window_sec=4.0, hop_sec=1.0, conf_threshold=0.60, conf_margin=0.10)
        pred_langs = [l for l in out['summary'].get('detected_languages',[]) if l in LANGS6]
        true_langs = clip['langs']
        exact_set = set(pred_langs)==set(true_langs)
        # segment-level accuracy (coarse): sample midpoints
        correct=0; total=0
        for seg in clip['segments']:
            mid=(seg['start']+seg['end'])/2
            # find predicted segment containing mid
            pred='Unknown'
            for ps in out['segments']:
                if ps['start']<=mid<=ps['end']+0.01:
                    pred = ps.get('prediction')
                    break
            # map ambiguous
            if pred == seg['lang']: correct+=1
            total+=1
        results.append({'file':clip['file'],'kind':clip['kind'],'true_langs':true_langs,'pred_langs':pred_langs,'exact_set':exact_set,'segment_acc':correct/max(1,total),'n_segments':total})
    df=pd.DataFrame(results)
    report={
        'n_clips':len(df),
        'exact_set_accuracy_overall': float(df['exact_set'].mean()),
        'exact_set_accuracy_multilingual': float(df[df['kind']!='single']['exact_set'].mean()),
        'single_language_false_multilingual_rate': float((~df[df['kind']=='single']['exact_set']).mean()) if False else None,
        'single_correct_not_forced_multilingual': float(df[df['kind']=='single']['exact_set'].mean()),
        'segment_level_accuracy_overall': float(df['segment_acc'].mean()),
        'by_kind': df.groupby('kind').agg(exact_set_accuracy=('exact_set','mean'), segment_acc=('segment_acc','mean'), n=('file','count')).reset_index().to_dict(orient='records'),
    }
    # better false-multilingual rate
    single = df[df['kind']=='single']
    report['single_language_false_multilingual_rate'] = float((single['pred_langs'].apply(len) > 1).mean()) if len(single) else None
    json.dump({'report':report,'rows':results}, open(os.path.join(OUT,'multilingual_eval.json'),'w'), indent=2)
    df.to_csv(os.path.join(OUT,'multilingual_eval_rows.csv'), index=False)
    return report


def eval_unknown_rejection(bundle):
    # silence, white noise, very short, low-energy noise, random tones
    rows=[]
    sr=16000
    def test_wave(wave, name, expected_reject=True):
        r = detect_multilingual(wave, sr, bundle, window_sec=3.0, hop_sec=1.0)
        whole = r.get('whole_utterance') or {}
        pred = whole.get('prediction') or r['summary'].get('status')
        rejected = pred in ('Silence/Noise','Insufficient Speech','Ambiguous/Unknown','Unknown')
        rows.append({'name':name,'expected_reject':expected_reject,'pred':pred,'rejected':rejected,'status':r['summary'].get('status')})
    # silence
    for i in range(10):
        test_wave(np.zeros(sr*3, dtype=np.float32), f'silence_{i}')
    # white noise
    rng=np.random.RandomState(0)
    for i in range(10):
        test_wave((rng.randn(sr*3)*0.01).astype(np.float32), f'white_noise_{i}')
    # pink noise
    for i in range(10):
        white=rng.randn(sr*3).astype(np.float32)
        X=np.fft.rfft(white); freqs=np.fft.rfftfreq(len(white),1/sr); freqs[0]=1
        pink=np.fft.irfft(X/np.sqrt(freqs), n=len(white)).astype(np.float32)*0.01
        test_wave(pink, f'pink_noise_{i}')
    # very short
    for i in range(10):
        test_wave((rng.randn(int(sr*0.3))*0.01).astype(np.float32), f'very_short_{i}')
    # pure tone (music-like proxy)
    t=np.arange(sr*3)/sr
    for f0 in [220,440,880,1000,300]:
        test_wave((0.1*np.sin(2*np.pi*f0*t)).astype(np.float32), f'tone_{f0}')
    df=pd.DataFrame(rows)
    report={'n':len(df),'rejection_rate':float(df['rejected'].mean()),'false_accept_rate':float((~df['rejected']).mean()),'by_name_prefix':{}}
    df['prefix']=df['name'].str.replace(r'_[0-9]+$','',regex=True).str.replace(r'_[0-9]+hz$','',regex=True)
    for k,g in df.groupby('prefix'):
        report['by_name_prefix'][k]={'n':int(len(g)),'rejection_rate':float(g['rejected'].mean())}
    json.dump(report, open(os.path.join(OUT,'unknown_rejection.json'),'w'), indent=2)
    df.to_csv(os.path.join(OUT,'unknown_rejection_rows.csv'), index=False)
    return report


def main():
    bundle = load_bundle(selected_path=os.path.join(ROOT,'results','improved','selected_scratch_ensemble_6lang.json'))
    print('bundle langs', bundle['langs'])
    samples = collect_test_waveforms(n_per_lang=30)
    print('samples', len(samples))
    print('== short ==')
    short = eval_short_segments(bundle, samples)
    print(short)
    print('== multilingual ==')
    multi = eval_multilingual(bundle)
    print(multi)
    print('== unknown ==')
    unk = eval_unknown_rejection(bundle)
    print(unk)

if __name__=='__main__':
    main()
