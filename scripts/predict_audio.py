"""Inference for a wav file using a trained checkpoint.
Matches training feature extraction and train-global normalization.
"""
import os, json, argparse, numpy as np
import torch, librosa
ROOT=os.path.dirname(os.path.dirname(__file__))
import sys
sys.path.insert(0, os.path.join(ROOT,'src'))
from training import build_model, LANGUAGES
from confidence import predict_with_confidence
from adaptive_preprocess import trim_silence, normalize_wave
from features import extract_segment_features
from preprocessing import resample_to_target, normalize_amplitude

FEATURE_NPZ = os.path.join(ROOT,'data','features','fleurs_features.npz')

MODEL_CFGS = {
    'mlp': {'model':'mlp','cfg':{'input_dim':80,'feature_key':'mfcc'}},
    'basic_cnn': {'model':'basic_cnn','cfg':{'n_mels':128,'n_time':497,'filters':[32,64,128],'feature_key':'logmel'}},
    'deep_cnn': {'model':'deep_cnn','cfg':{'n_mels':128,'n_time':497,'filters':[32,64,128,256,256],'feature_key':'logmel'}},
    'cnn_bilstm': {'model':'cnn_bilstm','cfg':{'n_mels':128,'n_time':497,'filters':[32,64],'lstm_hidden':128,'lstm_layers':1,'feature_key':'logmel'}},
    'cnn_bilstm_attention': {'model':'cnn_bilstm_attention','cfg':{'n_mels':128,'n_time':497,'filters':[32,64],'lstm_hidden':128,'lstm_layers':1,'feature_key':'logmel'}},
}

def _load_norm(feature_key):
    z=np.load(FEATURE_NPZ, allow_pickle=True)
    if feature_key=='mfcc':
        return {'mean': z['mfcc_mean'].astype(np.float32), 'std': z['mfcc_std'].astype(np.float32)}
    return {'mean': z['logmel_mean'].astype(np.float32), 'std': z['logmel_std'].astype(np.float32)}

def _prepare_segments(wave, sr=16000, segment_sec=5):
    seg_len=int(segment_sec*sr)
    segs=[]
    if len(wave)==0:
        wave=np.zeros(seg_len, dtype=np.float32)
    for start in range(0, max(1, len(wave)-seg_len+1), seg_len):
        seg = wave[start:start+seg_len]
        if len(seg) < seg_len:
            seg = np.pad(seg, (0, seg_len-len(seg)))
        segs.append(seg.astype(np.float32))
    if not segs:
        seg=np.pad(wave,(0,max(0,seg_len-len(wave)))).astype(np.float32)
        segs=[seg[:seg_len]]
    # if audio shorter than one segment but non-empty, we already padded in loop logic
    if len(wave) < seg_len and len(segs)==1:
        pass
    return segs

def extract_features_for_model(wave, model_name, sr=16000):
    spec=MODEL_CFGS[model_name]
    feature_key=spec['cfg']['feature_key']
    norm=_load_norm(feature_key)
    segs=_prepare_segments(wave, sr=sr, segment_sec=5)
    feats=[]; metas=[]
    for i, seg in enumerate(segs):
        mfcc_feat, logmel = extract_segment_features(seg, n_mfcc=40, n_mels=128, n_fft=512, hop_length=160, win_length=400, sr=sr)
        if feature_key=='mfcc':
            x=(mfcc_feat - norm['mean']) / (norm['std'] + 1e-8)
            x=x.astype(np.float32)
        else:
            # logmel shape (n_mels, T)
            mean=norm['mean'].reshape(-1,1)
            std=norm['std'].reshape(-1,1)
            x=((logmel.astype(np.float32) - mean) / (std + 1e-8)).astype(np.float16).astype(np.float32)
        feats.append(x)
        metas.append({'segment_index':i,'start_sec':i*5,'end_sec':i*5+5})
    return np.stack(feats), metas, feature_key

def _load_temperature(model_name):
    p=os.path.join(ROOT,'results','metrics','calibration_validation.json')
    if not os.path.exists(p):
        return 1.0
    try:
        d=json.load(open(p))
        # prefer per-model key, fallback to deep_cnn
        key=f'temperature_scaling_{model_name}'
        if key in d: return float(d[key].get('best_temperature',1.0))
        if 'temperature_scaling_deep_cnn' in d and model_name=='deep_cnn':
            return float(d['temperature_scaling_deep_cnn'].get('best_temperature',1.0))
    except Exception:
        return 1.0
    return 1.0

def predict_waveform(wave, sr=16000, model_name='deep_cnn', checkpoint=None, apply_adaptive=False, conf_threshold=0.55, conf_margin=0.10, temperature=None):
    wave = np.asarray(wave, dtype=np.float32)
    if sr != 16000:
        wave = resample_to_target(wave, sr, 16000)
        sr = 16000
    orig = wave.astype(np.float32)
    # Training-consistent default: peak normalize only, no silence trimming.
    # Adaptive mode is optional/experimental and may change predictions.
    if apply_adaptive:
        proc = normalize_wave(trim_silence(orig, 16000))
    else:
        proc = normalize_amplitude(orig.copy())
    feats, metas, feature_key = extract_features_for_model(proc, model_name, sr=16000)
    cfg=MODEL_CFGS[model_name]['cfg'].copy(); cfg.update({'num_classes':5,'dropout':0.3,'seed':42})
    ck=checkpoint or os.path.join(ROOT,'experiments',model_name,'checkpoints','best_checkpoint.pt')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=build_model(MODEL_CFGS[model_name]['model'], cfg)
    state=torch.load(ck, map_location=device)
    model.load_state_dict(state['model_state_dict']); model.to(device).eval()
    x=torch.tensor(feats, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits=model(x).float()
        temp = float(temperature) if temperature is not None else _load_temperature(model_name)
        if temp <= 0: temp = 1.0
        seg_probs=torch.softmax(logits/temp,dim=1).cpu().numpy()
        raw_seg_probs=torch.softmax(logits,dim=1).cpu().numpy()
    mean_probs=seg_probs.mean(axis=0)
    raw_mean_probs=raw_seg_probs.mean(axis=0)
    res=predict_with_confidence(mean_probs, LANGUAGES, threshold=conf_threshold, margin=conf_margin)
    # per-segment
    seg_results=[]
    for i,p in enumerate(seg_probs):
        seg_results.append({'segment_index':i,'start_sec':metas[i]['start_sec'],'end_sec':metas[i]['end_sec'],
                            'prediction':LANGUAGES[int(np.argmax(p))],'score':float(np.max(p)),
                            'probs':{LANGUAGES[j]:float(p[j]) for j in range(len(LANGUAGES))}})
    return {
        'prediction': res['prediction'],
        'confidence': res['confidence'],
        'ambiguous': res['ambiguous'],
        'top2': res['top2'],
        'reason': res['reason'],
        'pair_hint': res['pair_hint'],
        'mean_probs': {LANGUAGES[i]: float(mean_probs[i]) for i in range(len(LANGUAGES))},
        'raw_mean_probs': {LANGUAGES[i]: float(raw_mean_probs[i]) for i in range(len(LANGUAGES))},
        'temperature': temp,
        'segment_results': seg_results,
        'n_segments': len(seg_results),
        'feature_key': feature_key,
        'model': model_name,
        'checkpoint': ck,
        'device': device,
        'applied_adaptive_preprocess': bool(apply_adaptive),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--audio', required=True)
    ap.add_argument('--model', default='deep_cnn')
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--no-adaptive', action='store_true')
    args=ap.parse_args()
    wave, sr = librosa.load(args.audio, sr=16000, mono=True)
    res=predict_waveform(wave, sr=16000, model_name=args.model, checkpoint=args.checkpoint, apply_adaptive=(not args.no_adaptive))
    print(json.dumps(res, indent=2))

if __name__=='__main__':
    main()
