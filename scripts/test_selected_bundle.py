import os, sys
ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from voiceid_scratch_inference import load_bundle, predict_waveform
b = load_bundle()
print('bundle models:', [(w, m.__class__.__name__) for w, m in b['models']])
print('bias:', b['bias'])
import soundfile as sf
wav, sr = sf.read(os.path.join(ROOT, 'app', 'demo', 'hi_in_demo.wav'))
res = predict_waveform(wav.astype('float32'), sr=sr, bundle=b)
print('pred:', res['prediction'], res['confidence'], res['top2'])
for k in ['Kannada','Hindi','Tamil','Telugu','Marathi']:
    print(k, round(res['mean_probs'][k], 3))
