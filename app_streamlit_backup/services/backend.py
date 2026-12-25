"""Backend services for VoiceID dashboard (from-scratch inference only)."""
import os, sys, io, json, time, html
import numpy as np
import soundfile as sf
import librosa
import plotly.graph_objects as go

ROOT = r"C:\Users\PowerX\Documents\Default Project/VoiceID_From_Scratch"
APP = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from voiceid_scratch_inference import load_bundle as load_bundle_impl, predict_waveform as predict_selected, DEFAULT_SELECTED
from confidence import predict_with_confidence
from adaptive_preprocess import trim_silence, normalize_wave
from preprocessing import resample_to_target, normalize_amplitude
from multilingual import detect_multilingual, detect_multilingual_vad

DEFAULT_LANGS = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi', 'English']
LANG_NATIVE = {'Kannada': 'ಕನ್ನಡ', 'Hindi': 'हिन्दी', 'Tamil': 'தமிழ்', 'Telugu': 'తెలుగు', 'Marathi': 'मराठी', 'English': 'English'}
LANG_COLOR = {'Kannada': '#8B5CF6', 'Hindi': '#22D3EE', 'Tamil': '#F59E0B', 'Telugu': '#22C55E', 'Marathi': '#EF4444', 'English': '#3B82F6',
              'Ambiguous/Unknown': '#94A3B8', 'Silence/Noise': '#475569', 'Insufficient Speech': '#64748B'}
PLOTLY_TEMPLATE = go.layout.Template(layout=go.Layout(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#F8FAFC', size=12),
    xaxis=dict(gridcolor='rgba(148,163,184,0.14)', zerolinecolor='rgba(148,163,184,0.2)'),
    yaxis=dict(gridcolor='rgba(148,163,184,0.14)', zerolinecolor='rgba(148,163,184,0.2)')))

SELECTED_6 = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble_6lang.json')
SELECTED_5 = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble.json')


def langs_for_bundle(bundle):
    if bundle and isinstance(bundle, dict):
        return list(bundle.get('langs') or DEFAULT_LANGS)
    return list(DEFAULT_LANGS)


def active_selected_path():
    if os.path.exists(SELECTED_6):
        return SELECTED_6
    return SELECTED_5


def load_bundle(device=None, selected_path=None):
    path = selected_path or active_selected_path()
    b = load_bundle_impl(device=device, selected_path=path)
    b['selected_path'] = path
    return b


def safe_name(name):
    return html.escape(str(name or ''))


def read_audio(data_bytes):
    try:
        wave, sr = sf.read(io.BytesIO(data_bytes), dtype='float32')
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != 16000:
            wave = resample_to_target(wave.astype(np.float32), sr, 16000); sr = 16000
        return wave.astype(np.float32), sr, None
    except Exception as e:
        try:
            wave, sr = librosa.load(io.BytesIO(data_bytes), sr=16000, mono=True)
            return wave.astype(np.float32), 16000, None
        except Exception as e2:
            return None, None, f'{e} | {e2}'


def quality(wave, sr):
    if wave is None or len(wave) == 0:
        return {'duration_sec': 0.0, 'peak': 0.0, 'rms': 0.0, 'clipping_pct': 0.0, 'silence_pct': 100.0, 'snr_est_db': -99.0, 'noise_level': 'Unknown'}
    peak = float(np.max(np.abs(wave)))
    rms = float(np.sqrt(np.mean(wave ** 2)))
    clip = float(np.mean(np.abs(wave) >= 0.99) * 100)
    frame = max(1, int(sr * 0.03))
    energies = np.array([float(np.mean(wave[i:i+frame]**2)) for i in range(0, max(1, len(wave)-frame+1), frame)])
    thr = np.percentile(energies, 30) * 1.5 if energies.size else 0.0
    silence = float(np.mean(energies <= thr) * 100) if energies.size else 100.0
    # rough SNR estimate: speech frames vs noise floor frames
    if energies.size:
        speech_e = energies[energies > thr]
        noise_e = energies[energies <= thr]
        speech_p = float(np.mean(speech_e)) if speech_e.size else rms**2
        noise_p = float(np.percentile(energies, 10)) if energies.size else 1e-9
        noise_p = max(noise_p, 1e-9)
        snr = 10 * np.log10(max(speech_p, 1e-9) / noise_p)
    else:
        snr = -99.0
    if snr >= 20:
        level = 'Clean'
    elif snr >= 10:
        level = 'Moderate noise'
    elif snr >= 0:
        level = 'Noisy'
    else:
        level = 'Very noisy / unclear'
    return {'duration_sec': len(wave)/sr, 'peak': peak, 'rms': rms, 'clipping_pct': clip, 'silence_pct': silence,
            'snr_est_db': float(snr), 'noise_level': level}


def waveform_figure(wave, sr, title='Actual audio waveform', segments=None):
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
    if segments is True:
        for s in range(5, int(len(wave) / sr) + 1, 5):
            fig.add_vline(x=s, line=dict(color='rgba(139,92,246,0.55)', dash='dot', width=1),
                          annotation_text=f'{s}s', annotation_position='top right')
    elif segments:
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            s = float(seg.get('start', 0)); e = float(seg.get('end', 0))
            lab = seg.get('prediction', '')
            color = LANG_COLOR.get(lab, '#94A3B8')
            fig.add_vrect(x0=s, x1=e, fillcolor=color, opacity=0.12, line_width=0,
                          annotation_text=lab if (e-s) > 0.4 else '', annotation_position='top left')
            fig.add_vline(x=s, line=dict(color='rgba(148,163,184,0.35)', dash='dot', width=1))
        if segments:
            last = segments[-1]
            if isinstance(last, dict):
                fig.add_vline(x=float(last.get('end', 0)), line=dict(color='rgba(148,163,184,0.35)', dash='dot', width=1))
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, height=260,
                      xaxis_title='Seconds', yaxis_title='Amplitude', margin=dict(l=45,r=15,t=40,b=40),
                      showlegend=False)
    return fig


def timeline_figure(segments, title='Detected language timeline'):
    if not segments:
        return go.Figure()
    labels = []
    starts = []
    ends = []
    colors = []
    texts = []
    for s in segments:
        lab = s.get('prediction', 'Unknown')
        st = float(s.get('start', 0)); en = float(s.get('end', st))
        labels.append(lab); starts.append(st); ends.append(en)
        colors.append(LANG_COLOR.get(lab, '#94A3B8'))
        conf = s.get('confidence_mean', s.get('confidence', 0.0))
        texts.append(f"{lab}<br>{st:.2f}-{en:.2f}s<br>conf {float(conf):.2f}")
    fig = go.Figure()
    for lab, st, en, color, text in zip(labels, starts, ends, colors, texts):
        fig.add_trace(go.Bar(x=[en-st], y=['Timeline'], base=[st], orientation='h', name=lab,
                             marker_color=color, text=lab if (en-st) > 0.35 else '', textposition='inside',
                             hovertext=text, hoverinfo='text', showlegend=False))
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, height=180, barmode='stack',
                      xaxis_title='Seconds', yaxis=dict(showticklabels=False), margin=dict(l=30,r=15,t=40,b=40))
    return fig


def probs_figure(probs, title='Language score distribution', langs=None):
    langs = list(langs or DEFAULT_LANGS)
    vals = [float(probs.get(k, 0.0)) for k in langs]
    fig = go.Figure(go.Bar(x=langs, y=vals,
                           marker_color=[LANG_COLOR.get(k, '#94A3B8') for k in langs],
                           text=[f'{v*100:.1f}%' for v in vals], textposition='outside',
                           hovertemplate='%{x}<br>%{y:.2%}<extra></extra>'))
    fig.add_hline(y=1.0/max(1,len(langs)), line=dict(color='#94A3B8', dash='dash', width=1),
                  annotation_text='uniform chance', annotation_position='right')
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, height=320,
                      yaxis=dict(range=[0, 1.05], title='Softmax score'), margin=dict(l=45,r=15,t=40,b=40))
    return fig


def process_for_inference(wave, sr, adaptive=False):
    if sr != 16000:
        wave = resample_to_target(wave.astype(np.float32), sr, 16000); sr = 16000
    if adaptive:
        return normalize_wave(trim_silence(wave.astype(np.float32), 16000)).astype(np.float32)
    return wave.astype(np.float32)


def run_inference(wave, sr, bundle, adaptive=False, threshold=0.55, margin=0.10):
    proc = process_for_inference(wave, sr, adaptive=adaptive)
    t0 = time.time()
    res = predict_selected(proc, sr=16000, bundle=bundle, conf_threshold=threshold, conf_margin=margin)
    res['inference_sec'] = time.time() - t0
    res['adaptive_preprocessing'] = bool(adaptive)
    res['processed_duration_sec'] = len(proc) / 16000
    return res


def run_multilingual(wave, sr, bundle, adaptive=False, threshold=0.55, margin=0.10, window_sec=3.0, hop_sec=1.0, mode='fixed_window'):
    proc = process_for_inference(wave, sr, adaptive=adaptive)
    t0 = time.time()
    if mode == 'vad_region':
        out = detect_multilingual_vad(proc, sr=16000, bundle=bundle, conf_threshold=threshold, conf_margin=margin)
    else:
        out = detect_multilingual(proc, sr=16000, bundle=bundle, window_sec=window_sec, hop_sec=hop_sec,
                                  conf_threshold=threshold, conf_margin=margin)
    out['inference_sec'] = time.time() - t0
    out['adaptive_preprocessing'] = bool(adaptive)
    out['processed_duration_sec'] = len(proc) / 16000
    out['mode'] = mode
    return out

def segment_analysis(wave, sr, bundle, seg_sec=5):
    rows = []
    if sr != 16000:
        wave = resample_to_target(wave.astype(np.float32), sr, 16000); sr = 16000
    seg_len = int(seg_sec * sr)
    for i, start in enumerate(range(0, max(1, len(wave)), seg_len)):
        seg = wave[start:start+seg_len]
        if len(seg) < int(0.2 * sr):
            continue
        r = predict_selected(seg, sr=16000, bundle=bundle)
        rows.append({'segment': i, 'start_sec': round(start/sr, 2), 'end_sec': round(min(len(wave), start+seg_len)/sr, 2),
                     'prediction': r['prediction'], 'score': round(r['confidence'], 4),
                     'ambiguous': r['ambiguous'], 'top2': r['top2'][1]['label'] if len(r.get('top2',[]))>1 else ''})
    return rows

def confusion_dataframe(cm, langs=None):
    import pandas as pd
    langs = list(langs or DEFAULT_LANGS)
    return pd.DataFrame(cm, index=langs, columns=langs)

