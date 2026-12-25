"""Pretrained MMS-LID-126 inference (local weights only). Not trained from scratch."""
import os, json
import numpy as np
import torch
import librosa
from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

ROOT=os.path.dirname(os.path.dirname(__file__))
# local model locations (checked in order)
CANDIDATE_DIRS=[
    os.path.join(os.path.expanduser('~'), 'Desktop', 'DLPNEW', 'models', 'mms-lid-126'),
    os.path.join(os.path.expanduser('~'), 'Desktop', 'DLPR', 'models', 'mms-lid-126'),
    os.path.join(os.path.expanduser('~'), 'Desktop', 'models', 'mms-lid-126'),
    os.path.join(os.path.expanduser('~'), 'Desktop', 'Indian_Spoken_Language_ID', 'models', 'mms-lid-126'),
]
TARGET_CODES={'kan':'Kannada','hin':'Hindi','tam':'Tamil','tel':'Telugu','mar':'Marathi'}
NAMES=TARGET_CODES

def find_model_dir():
    for p in CANDIDATE_DIRS:
        if os.path.exists(os.path.join(p,'config.json')) and os.path.exists(os.path.join(p,'model.safetensors')):
            return p
    return None

def load_model(model_dir=None, device=None):
    model_dir=model_dir or find_model_dir()
    if not model_dir:
        raise FileNotFoundError('Local MMS-LID-126 model not found. Checked: ' + '; '.join(CANDIDATE_DIRS))
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    extractor=Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    model=AutoModelForAudioClassification.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).to(device).eval()
    cfg=json.load(open(os.path.join(model_dir,'config.json')))
    id2label={int(k):v for k,v in cfg['id2label'].items()}
    label2id={v:k for k,v in id2label.items()}
    return {'extractor':extractor,'model':model,'id2label':id2label,'label2id':label2id,'device':device,'model_dir':model_dir}

@torch.inference_mode()
def predict_waveform_mms(wave, sr=16000, bundle=None, apply_adaptive=False, conf_threshold=0.55, conf_margin=0.10):
    from confidence import predict_with_confidence
    from adaptive_preprocess import trim_silence, normalize_wave
    from preprocessing import normalize_amplitude, resample_to_target
    if bundle is None:
        bundle=load_model()
    wave=np.asarray(wave, dtype=np.float32)
    if sr!=16000:
        wave=resample_to_target(wave, sr, 16000); sr=16000
    orig=wave.copy()
    proc = normalize_wave(trim_silence(orig,16000)) if apply_adaptive else normalize_amplitude(orig.copy())
    if len(proc) < 1600:
        proc = normalize_amplitude(orig.copy())
    extractor=bundle['extractor']; model=bundle['model']; device=bundle['device']
    inputs=extractor(proc, sampling_rate=16000, return_tensors='pt')
    logits=model(input_values=inputs.input_values.to(device), attention_mask=inputs.attention_mask.to(device)).logits[0].float().cpu()
    probs=torch.softmax(logits,dim=-1).numpy()
    id2label=bundle['id2label']; label2id=bundle['label2id']
    target_probs={name: float(probs[label2id[code]]) for code,name in TARGET_CODES.items()}
    # normalized over 5 targets for display alongside overall top
    s=sum(target_probs.values())
    target_probs_norm={k:(v/s if s>0 else 0.0) for k,v in target_probs.items()}
    top_overall_idx=int(np.argmax(probs)); top_overall_code=id2label[top_overall_idx]; top_overall_prob=float(probs[top_overall_idx])
    res=predict_with_confidence(np.array([target_probs_norm[k] for k in ['Kannada','Hindi','Tamil','Telugu','Marathi']]),
                                ['Kannada','Hindi','Tamil','Telugu','Marathi'], threshold=conf_threshold, margin=conf_margin)
    # but also report overall top-1
    overall_name=TARGET_CODES.get(top_overall_code, top_overall_code)
    # if overall top is outside our 5, mark uncertain
    outside = top_overall_code not in TARGET_CODES
    return {
        'prediction': overall_name if not outside else overall_name,
        'confidence': float(target_probs_norm[res['prediction']]) if res['prediction'] in target_probs_norm else top_overall_prob,
        'ambiguous': bool(res['ambiguous'] or outside),
        'top2': res['top2'],
        'reason': ('outside_target_top1:'+top_overall_code) if outside else res['reason'],
        'pair_hint': res['pair_hint'],
        'mean_probs': target_probs_norm,
        'raw_target_probs': target_probs,
        'overall_top1_code': top_overall_code,
        'overall_top1_prob': top_overall_prob,
        'n_segments': 1,
        'feature_key': 'waveform_16k',
        'model': 'mms-lid-126 (pretrained, local)',
        'checkpoint': bundle['model_dir'],
        'device': device,
        'applied_adaptive_preprocess': bool(apply_adaptive),
        'temperature': None,
        'note': 'Pretrained MMS-LID-126 (Facebook). Not trained from scratch. Scores shown as normalized over 5 target languages; overall top-1 also reported.'
    }
