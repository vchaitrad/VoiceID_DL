"""Build synthetic code-switched/multilingual training cache from training split only.
Creates short labeled segments (pure + code-switched boundary segments) for segment-level training.
No test/validation data used. No pretrained models.
"""
import os, json, numpy as np, random
ROOT=r'C:\Users\PowerX\Documents/Default Project/VoiceID_From_Scratch'
SRC=os.path.join(ROOT,'data','features','ecapa_six')
OUT=os.path.join(ROOT,'data','features','ecapa_six_multilingual_train')
random.seed(42); np.random.seed(42)

LANGS=['Kannada','Hindi','Tamil','Telugu','Marathi','English']

manifest=json.load(open(os.path.join(SRC,'manifest_cache.json')))
flat=np.memmap(os.path.join(SRC,'logmel_flat.dat'),dtype=np.float16,mode='r',shape=(manifest['total_frames'],80))
offsets=np.load(os.path.join(SRC,'offsets.npy'))
lengths=np.load(os.path.join(SRC,'lengths.npy'))
labels=np.load(os.path.join(SRC,'labels.npy'))
splits=np.load(os.path.join(SRC,'splits.npy'))

# training indices only
train_idx=np.where(np.isin(splits,['train','extra_train']))[0]
val_idx=np.where(splits=='validation')[0]
by_lang={i:train_idx[labels[train_idx]==i] for i in range(len(LANGS))}

# also keep original val as-is by copying? We'll just create train segments; val will be reused from ecapa_six
# We'll build a new cache containing: original train segments (short crops pre-cut) + mixed segments, and copy validation as-is.

rng=np.random.RandomState(42)

def get_feat(idx):
    o=int(offsets[idx]); l=int(lengths[idx])
    return np.asarray(flat[o:o+l], dtype=np.float32)  # (T,80)

def crop(feat, frames):
    T=feat.shape[0]
    if T>=frames:
        s=rng.randint(0,T-frames+1)
        return feat[s:s+frames]
    # pad
    out=np.zeros((frames,feat.shape[1]),dtype=np.float32)
    out[:T]=feat
    return out

segments=[] # (feat(T,80), label, split)

# 1) pure short crops from training data (1-5s ~= 100-500 frames)
pure_idx = rng.choice(train_idx, size=min(20000,len(train_idx)), replace=False)
for idx in pure_idx:
    y=int(labels[idx])
    feat=get_feat(idx)
    T=feat.shape[0]
    for frames in [200, 400]:
        if T>=int(frames*0.6):
            segments.append((crop(feat,frames).astype(np.float16), y, 'train'))

# 2) synthetic code-switched: concatenate two languages then cut windows
pairs=[]
for i in range(len(LANGS)):
    for j in range(i+1,len(LANGS)):
        pairs.append((i,j))
# ensure required English pairs included naturally
for rep in range(120):  # per pair
    for a,b in pairs:
        ia = by_lang[a][rng.randint(0,len(by_lang[a]))]
        ib = by_lang[b][rng.randint(0,len(by_lang[b]))]
        fa=get_feat(ia); fb=get_feat(ib)
        la = rng.randint(150,500)  # 1.5-5s
        lb = rng.randint(150,500)
        sa=crop(fa,la); sb=crop(fb,lb)
        gap = np.zeros((rng.randint(0,30),80),dtype=np.float32) # 0-0.3s pause
        mixed = np.concatenate([sa,gap,sb],axis=0)
        # emit labeled windows from the mixed utterance
        win=300 # 3s
        hop=150
        for start in range(0, max(1, mixed.shape[0]-win+1), hop):
            w=mixed[start:start+win]
            if w.shape[0] < 100: continue
            # determine label by majority frames
            # map frames to source
            a_end = la
            b_start = la + gap.shape[0]
            # count overlap
            end = start + w.shape[0]
            a_ov = max(0, min(end,a_end)-start)
            b_ov = max(0, end - max(start,b_start))
            if a_ov==0 and b_ov==0:
                continue
            if a_ov >= b_ov*1.2:
                lab=a
            elif b_ov >= a_ov*1.2:
                lab=b
            else:
                # boundary window - label by dominant
                lab = a if a_ov>=b_ov else b
            # pad/crop to fixed win
            if w.shape[0] < win:
                pad=np.zeros((win,80),dtype=np.float32); pad[:w.shape[0]]=w; w=pad
            segments.append((w.astype(np.float16), int(lab), 'train'))

# 3) three-language combos
triples=[(0,1,5),(2,3,5),(4,1,5),(0,2,4),(1,3,4),(0,3,5)]
for rep in range(80):
    for t in triples:
        parts=[]; spans=[]; pos=0
        for lang in t:
            ia = by_lang[lang][rng.randint(0,len(by_lang[lang]))]
            fa=crop(get_feat(ia), rng.randint(150,350))
            spans.append((pos,pos+fa.shape[0],lang)); pos+=fa.shape[0]; parts.append(fa)
            gap=np.zeros((rng.randint(0,20),80),dtype=np.float32); parts.append(gap); pos+=gap.shape[0]
        mixed=np.concatenate(parts,axis=0)
        win=300; hop=150
        for start in range(0, max(1, mixed.shape[0]-win+1), hop):
            w=mixed[start:start+win]
            end=start+w.shape[0]
            best_lang=None; best_ov=-1
            for s0,s1,lang in spans:
                ov=max(0,min(end,s1)-max(start,s0))
                if ov>best_ov: best_ov=ov; best_lang=lang
            if best_lang is None or best_ov < 50: continue
            if w.shape[0] < win:
                pad=np.zeros((win,80),dtype=np.float32); pad[:w.shape[0]]=w; w=pad
            segments.append((w.astype(np.float16), int(best_lang), 'train'))

# add validation from original cache (unchanged)
for idx in val_idx:
    y=int(labels[idx]); feat=get_feat(idx)
    segments.append((feat.astype(np.float16), y, 'validation'))

random.shuffle(segments)
print('total segments', len(segments))
# write cache
os.makedirs(OUT, exist_ok=True)
total_frames=sum(s[0].shape[0] for s in segments)
print('total frames', total_frames)
flat_out=np.memmap(os.path.join(OUT,'logmel_flat.dat'),dtype=np.float16,mode='w+',shape=(total_frames,80))
offsets_out=np.zeros(len(segments),dtype=np.int64)
lengths_out=np.zeros(len(segments),dtype=np.int32)
labels_out=np.zeros(len(segments),dtype=np.int64)
splits_out=[]
langs_out=[]
pos=0
for i,(feat,y,sp) in enumerate(segments):
    t=feat.shape[0]
    flat_out[pos:pos+t]=feat
    offsets_out[i]=pos; lengths_out[i]=t; labels_out[i]=y
    splits_out.append(sp); langs_out.append(LANGS[y])
    pos+=t
flat_out.flush(); del flat_out
np.save(os.path.join(OUT,'offsets.npy'),offsets_out)
np.save(os.path.join(OUT,'lengths.npy'),lengths_out)
np.save(os.path.join(OUT,'labels.npy'),labels_out)
np.save(os.path.join(OUT,'splits.npy'),np.array(splits_out))
np.save(os.path.join(OUT,'langs.npy'),np.array(langs_out))
np.save(os.path.join(OUT,'rec_ids.npy'),np.array([f'mix_{i}' for i in range(len(segments))]))
np.save(os.path.join(OUT,'durations.npy'),(lengths_out*0.01).astype(np.float32))
man={'n':len(segments),'total_frames':int(total_frames),'langs':LANGS,'label_order':LANGS,'sr':16000,'n_fft':400,'hop_length':160,'win_length':400,'n_mels':80,'normalization':'per-utterance active-frame CMVN, std floor 0.5','note':'Training segments: pure short crops from train/extra_train + synthetic 2/3-language code-switched windows (train-only sources). Validation copied from ecapa_six validation (untouched). No test.'}
json.dump(man, open(os.path.join(OUT,'manifest_cache.json'),'w'), indent=2)
print('DONE')
