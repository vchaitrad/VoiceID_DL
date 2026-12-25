import os, sys, json, numpy as np
ROOT=r'C:\Users\PowerX\Documents/Default Project/VoiceID_From_Scratch'
sys.path.insert(0, os.path.join(ROOT,'src'))
sys.path.insert(0, os.path.join(ROOT,'scripts'))
import soundfile as sf, librosa
from voiceid_scratch_inference import load_bundle
from multilingual import detect_multilingual

AUDIO = r"C:\Users\PowerX\Downloads\AUD-20261221-WA0006.wav"
OUT = os.path.join(ROOT,'results','verification')
os.makedirs(OUT, exist_ok=True)

bundle = load_bundle(selected_path=os.path.join(ROOT,'results','improved','selected_scratch_ensemble_6lang_segment.json'))
wave, sr = sf.read(AUDIO, dtype='float32')
if wave.ndim>1: wave=wave.mean(axis=1)
if sr!=16000: wave=librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=16000); sr=16000
res = detect_multilingual(wave, sr, bundle, window_sec=3.0, hop_sec=1.0, conf_threshold=0.55, conf_margin=0.10)
# also whole utterance
from voiceid_scratch_inference import predict_waveform
whole = predict_waveform(wave, sr, bundle=bundle)
report = {
    'file': AUDIO,
    'duration_sec': len(wave)/sr,
    'whole_utterance': whole,
    'multilingual': res,
    'note': 'Diagnostic only. Confirmed languages by user: Kannada, Hindi, English. Not used for training/tuning.'
}
json.dump(report, open(os.path.join(OUT,'aud_20261221_wa0006_diagnostic_v7.json'),'w'), indent=2)
print('duration', len(wave)/sr)
print('whole:', whole['prediction'], whole['confidence'])
print('summary:', res['summary'])
for s in res['segments']:
    print(s['start'], s['end'], s['prediction'], s.get('confidence_mean', s.get('confidence')))

