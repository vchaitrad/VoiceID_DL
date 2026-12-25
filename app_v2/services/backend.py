"""Backend services for VoiceID v2 dashboard (from-scratch inference only)."""
import os, sys, io, json, time, html
import numpy as np
import soundfile as sf
import librosa
import plotly.graph_objects as go

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
APP = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from voiceid_scratch_inference import load_bundle, predict_waveform as predict_selected, LANGS
from confidence import predict_with_confidence
from adaptive_preprocess import trim_silence, normalize_wave
from preprocessing import resample_to_target, normalize_amplitude

LANG_NATIVE = {'Kannada': 'ಕನ್ನಡ', 'Hindi': 'हिन्दी', 'Tamil': 'தமிழ்', 'Telugu': 'తెలుగు', 'Marathi': 'मराठी'}
LANG_COLOR = {'Kannada': '#8B5CF6', 'Hindi': '#22D3EE', 'Tamil': '#F59E0B', 'Telugu': '#22C55E', 'Marathi': '#EF4444'}
PLOTLY_TEMPLATE = go.layout.Template(layout=go.Layout(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#F8FAFC', size=12),
    xaxis=dict(gridcolor='rgba(148,163,184,0.14)', zerolinecolor='rgba(148,163,184,0.2)'),
    yaxis=dict(gridcolor='rgba(148,163,184,0.14)', zerolinecolor='rgba(148,163,184,0.2)')))

def safe_name(name):
    return html.escape(str(name or ''))

def read_audio(data_bytes):
    try:
        wave, sr = sf.read(io.BytesIO(data_bytes), dtype='float32')
        if wave.ndim > 1: wave = wave.mean(axis=1)
        if sr != 16000: wave = resample_to_target(wave.astype(np.float32), sr, 16000); sr = 16000
        return wave.astype(np.float32), sr, None
    except Exception as e:
        try:
            wave, sr = librosa.load(io.BytesIO(data_bytes), sr=16000, mono=True)
            return wave.astype(np.float32), 16000, None
        except Exception as e2:
            return None, None, f'{e} | {e2}'

def quality(wave, sr):
    if wave is None or len(wave) == 0:
        return {'duration_sec': 0.0, 'peak': 0.0, 'rms': 0.0, 'clipping_pct': 0.0, 'silence_pct': 100.0}
    peak = float(np.max(np.abs(wave)))
    rms = float(np.sqrt(np.mean(wave ** 2)))
    clip = float(np.mean(np.abs(wave) >= 0.99) * 100)
    frame = max(1, int(sr * 0.03))
    energies = np.array([float(np.mean(wave[i:i+frame]**2)) for i in range(0, max(1, len(wave)-frame+1), frame)])
    thr = np.percentile(energies, 30) * 1.5 if energies.size else 0.0
    silence = float(np.mean(energies <= thr) * 100) if energies.size else 100.0
    return {'duration_sec': len(wave)/sr, 'peak': peak, 'rms': rms, 'clipping_pct': clip, 'silence_pct': silence}

def waveform_figure(wave, sr, title='Actual audio waveform', segments=False):
    # real min/max envelope downsampling so peaks survive
    max_bins = 1800
    n = len(wave)
    if n == 0:
        return go.Figure()
    bins = min(max_bins, n)
    edges = np.linspace(0, n, bins + 1).astype(int)
    xs, mins, maxs = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = wave[a:max(b, a+1)]
        xs.append(((a + b) / 2) / sr)
        mins.append(float(seg.min())); maxs.append(float(seg.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs + xs[::-1], y=maxs + mins[::-1], fill='toself',
                             fillcolor='rgba(34,211,238,0.28)', line=dict(color='#22D3EE', width=0.6),
                             name='Amplitude envelope', hovertemplate='%{x:.2f}s<br>%{y:.3f}<extra></extra>'))
    if segments:
        for s in range(5, int(len(wave)/sr)+1, 5):
            fig.add_vline(x=s, line=dict(color='rgba(139,92,246,0.55)', dash='dot', width=1),
                          annotation_text=f'{s}s', annotation_position='top right')
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, height=250,
                      xaxis_title='Seconds', yaxis_title='Amplitude', margin=dict(l=45,r=15,t=40,b=40),
                      showlegend=False)
    return fig

def probs_figure(probs, title='Language score distribution'):
    vals = [float(probs.get(k, 0.0)) for k in LANGS]
    fig = go.Figure(go.Bar(x=LANGS, y=vals,
                           marker_color=[LANG_COLOR[k] for k in LANGS],
                           text=[f'{v*100:.1f}%' for v in vals], textposition='outside',
                           hovertemplate='%{x}<br>%{y:.2%}<extra></extra>'))
    fig.add_hline(y=0.2, line=dict(color='#94A3B8', dash='dash', width=1),
                  annotation_text='20% uniform chance', annotation_position='right')
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, height=320,
                      yaxis=dict(range=[0, 1.05], title='Softmax score'), margin=dict(l=45,r=15,t=40,b=40))
    return fig

def process_for_inference(wave, sr, adaptive=False):
    if sr != 16000: wave = resample_to_target(wave.astype(np.float32), sr, 16000); sr = 16000
    if adaptive:
        return normalize_wave(trim_silence(wave.astype(np.float32), 16000)).astype(np.float32)
    return wave.astype(np.float32)

def run_inference(wave, sr, bundle, adaptive=False, threshold=0.55, margin=0.10):
    proc = process_for_inference(wave, sr, adaptive=adaptive)
    t0 = time.time()
    res = predict_selected(proc, sr=16000, bundle=bundle, conf_threshold=threshold, conf_margin=margin)
    res['inference_sec'] = time.time() - t0
    res['adaptive_preprocessing'] = bool(adaptive)
    res['processed_duration_sec'] = len(proc)/16000
    return res

def segment_analysis(wave, sr, bundle, seg_sec=5):
    rows = []
    if sr != 16000: wave = resample_to_target(wave.astype(np.float32), sr, 16000); sr = 16000
    seg_len = int(seg_sec * sr)
    for i, start in enumerate(range(0, max(1, len(wave)), seg_len)):
        seg = wave[start:start+seg_len]
        if len(seg) < int(0.2 * sr): continue
        r = predict_selected(seg, sr=16000, bundle=bundle)
        rows.append({'segment': i, 'start_sec': round(start/sr, 2), 'end_sec': round(min(len(wave), start+seg_len)/sr, 2),
                     'prediction': r['prediction'], 'score': round(r['confidence'], 4),
                     'ambiguous': r['ambiguous'], 'top2': r['top2'][1]['label']})
    return rows

def confusion_dataframe(cm):
    import pandas as pd
    df = pd.DataFrame(cm, index=LANGS, columns=LANGS)
    return df
