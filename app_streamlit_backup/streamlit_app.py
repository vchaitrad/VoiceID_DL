"""VoiceID v2 — premium from-scratch Indian spoken language identification dashboard."""
import os, sys, io, glob, json, csv, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import librosa

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
APP = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(APP, 'services'))
from backend import (ROOT as BROOT, APP as BAPP, DEFAULT_LANGS, LANG_NATIVE, LANG_COLOR,
                     safe_name, read_audio, quality, waveform_figure, probs_figure,
                     process_for_inference, run_inference, run_multilingual, segment_analysis, confusion_dataframe,
                     PLOTLY_TEMPLATE, timeline_figure, langs_for_bundle)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from preprocessing import normalize_amplitude
from models.ecapa_tdnn import ECAPA_TDNN, count_parameters as ecapa_params
from models.se_resnet34 import SE_ResNet34, count_parameters as se_params
from eval_ecapa_ckpt import waveform_to_logmel

st.set_page_config(page_title='VoiceID — Indian Language ID', layout='wide',
                   initial_sidebar_state='expanded')
css = open(os.path.join(APP, 'assets', 'theme.css'), encoding='utf-8').read()
st.markdown(f'<style>{css}</style>', unsafe_allow_html=True)
logo = open(os.path.join(APP, 'assets', 'logo.svg'), encoding='utf-8').read().replace('\n', '')

@st.cache_resource
def get_bundle():
    from backend import load_bundle
    return load_bundle()

LANGS = langs_for_bundle(get_bundle())

@st.cache_data
def load_json(path):
    with open(path, encoding='utf-8') as f: return json.load(f)

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

def artifact(path, loader=load_json):
    if not os.path.exists(path):
        st.warning(f'Not available: `{path}`')
        return None
    try: return loader(path)
    except Exception as e:
        st.error(f'Could not load `{path}`: {e}')
        return None

def hero():
    st.markdown(f'''<div class="voiceid-hero">{logo}
    <h1>VoiceID — Intelligent Indian Spoken Language Identification</h1>
    <p>Discover the language behind every voice. Research prototype · trained entirely from scratch · no pretrained speech models</p>
    <span class="voiceid-chip">Kannada ಕನ್ನಡ</span><span class="voiceid-chip">Hindi हिन्दी</span>
    <span class="voiceid-chip">Tamil தமிழ்</span><span class="voiceid-chip">Telugu తెలుగు</span>
    <span class="voiceid-chip">Marathi मराठी</span>
      <span class="lang-pill"><span class="dot" style="background:#3B82F6"></span>English</span></div>''', unsafe_allow_html=True)
    st.markdown('<div class="voiceid-divider"></div>', unsafe_allow_html=True)

def init_state():
    st.session_state.setdefault('history', [])
    st.session_state.setdefault('last_result', None)
    st.session_state.setdefault('last_audio_name', None)

init_state()
_sel6 = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble_6lang.json')
_sel5 = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble.json')
sel = artifact(_sel6 if os.path.exists(_sel6) else _sel5)
hero()
page = st.sidebar.radio('Navigation', ['Detection Studio', 'Multilingual Detection', 'Audio Intelligence Lab',
                                       'Experiments & Results', 'Architecture & Training', 'About / Limitations'])
st.sidebar.caption('VoiceID · Research prototype · Scratch-only weights')

if page == 'Detection Studio':
    st.header('Language Detection Studio')
    if sel:
        st.info(f"**Selected scratch model:** {len(sel['components'])} randomly initialized models "
                f"(validation macro-F1 {sel['validation_metrics']['macro_f1']:.4f}, no pretrained speech features).")
    else:
        st.error('Selected model config not available; inference disabled.')

    colA, colB = st.columns([1, 1.05])
    with colA:
        adaptive = st.checkbox('Adaptive audio preprocessing (experimental: silence trim + peak/mean normalize)', value=False,
                               help='OFF = exact validation pipeline. ON = experimental novelty mode; may change predictions.')
        threshold = st.slider('Confidence threshold', 0.20, 0.90, 0.55, 0.01)
        margin = st.slider('Top-2 margin', 0.00, 0.40, 0.10, 0.01)
        st.markdown('<div class="voiceid-caption">Single-language clip assumption. Mixed-language audio is not reliably supported.</div>', unsafe_allow_html=True)
    with colB:
        demo_dir = os.path.join(APP, 'demo')
        demos = sorted(glob.glob(os.path.join(demo_dir, '*.wav')))
        te = r'C:\Users\PowerX\Downloads\Te.ogg'
        if os.path.exists(te): demos = [te] + demos
        demo_choice = st.selectbox('Built-in / local demo recordings', ['(none)'] + [os.path.basename(d) for d in demos])
        up = st.file_uploader('Drop or browse an audio file', type=['wav','ogg','mp3','flac','m4a','webm'])
        mic = st.audio_input('Record with microphone') if hasattr(st, 'audio_input') else None

    audio_bytes = None; audio_name = None; demo_truth = None
    if mic is not None:
        audio_bytes = mic.getvalue(); audio_name = 'microphone_input.wav'
    elif up is not None:
        audio_bytes = up.getvalue(); audio_name = up.name
    elif demo_choice != '(none)':
        p = te if demo_choice == os.path.basename(te) else os.path.join(demo_dir, demo_choice)
        if os.path.exists(p):
            audio_bytes = open(p, 'rb').read(); audio_name = demo_choice
            code_map = {'kn_in':'Kannada','hi_in':'Hindi','ta_in':'Tamil','te_in':'Telugu','mr_in':'Marathi'}
            if demo_choice == 'Te.ogg': demo_truth = 'Telugu (user-reported)'
            elif '_' in demo_choice: demo_truth = code_map.get(demo_choice.split('_')[0] + '_' + demo_choice.split('_')[1])

    if audio_bytes:
        st.subheader(f'Input: {safe_name(audio_name)}')
        if demo_truth: st.caption(f'Reference label (demo source, NOT used by model): {demo_truth}')
        st.audio(audio_bytes)
        wave, sr, err = read_audio(audio_bytes)
        if err:
            st.error(f'Unsupported or corrupted audio: {err}')
        elif wave is None or len(wave) == 0:
            st.error('Empty audio.')
        else:
            q = quality(wave, sr)
            c1,c2,c3,c4 = st.columns(4)
            c1.metric('Duration', f"{q['duration_sec']:.2f} s")
            c2.metric('Sample rate', f'{sr} Hz')
            c3.metric('Peak / RMS', f"{q['peak']:.3f} / {q['rms']:.4f}")
            c4.metric('Clipping / Silence', f"{q['clipping_pct']:.1f}% / {q['silence_pct']:.1f}%")
            st.plotly_chart(waveform_figure(wave, sr, 'Actual audio waveform (min/max envelope, zoom & pan)', segments=True), use_container_width=True)
            if q['duration_sec'] < 1.0: st.warning('Very short audio (<1s); reliability is low. Try a longer clear recording.')
            if q['silence_pct'] > 95: st.warning('Audio appears mostly silent.')
            if q['clipping_pct'] > 5: st.warning('Possible clipping detected.')

            if st.button('Analyze audio', type='primary', disabled=(sel is None)):
                with st.status('Running real inference pipeline...', expanded=True) as status:
                    st.write('1/6 Reading and decoding audio...')
                    st.write('2/6 Computing quality indicators...')
                    st.write('3/6 Preprocessing (16 kHz mono, 80-bin log-mel, active CMVN)...')
                    try:
                        bundle = get_bundle()
                        st.write('4/6 Running validation-selected scratch ensemble...')
                        res = run_inference(wave, sr, bundle, adaptive=adaptive, threshold=threshold, margin=margin)
                        st.write('5/6 Checking confidence, margin and language confusion...')
                        seg_rows = segment_analysis(wave, sr, bundle) if q['duration_sec'] <= 60 else []
                        st.write('6/6 Recording session history...')
                        status.update(label=f'Analysis complete in {res["inference_sec"]:.2f}s', state='complete')
                    except Exception as e:
                        status.update(label='Inference failed', state='error')
                        st.exception(e); res = None; seg_rows = []
                if res:
                    st.session_state['last_result'] = res
                    st.session_state['last_audio_name'] = audio_name
                    st.session_state['last_segments'] = seg_rows
                    st.session_state['history'].insert(0, {
                        'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'file': audio_name,
                        'prediction': res['prediction'], 'confidence': round(res['confidence'], 4),
                        'ambiguous': res['ambiguous'], 'top2_margin': round(res['top2'][0]['prob']-res['top2'][1]['prob'], 4),
                        'duration_sec': round(q['duration_sec'], 2), 'inference_sec': round(res['inference_sec'], 3),
                        'adaptive': adaptive})
                    st.session_state['history'] = st.session_state['history'][:100]

    res = st.session_state.get('last_result')
    if res:
        st.subheader('Prediction')
        m1,m2,m3,m4 = st.columns(4)
        m1.metric('Predicted language', f"{res['prediction']} ({LANG_NATIVE.get(res['prediction'],'')})")
        m2.metric('Softmax score', f"{res['confidence']*100:.2f}%")
        m3.metric('Confidence status', 'Ambiguous / Retry' if res['ambiguous'] else 'Confident')
        m4.metric('Inference time', f"{res['inference_sec']:.2f} s")
        st.caption('Score is a model softmax value (not calibrated probability of correctness). High confidence does not guarantee correctness.')
        if res['ambiguous']: st.warning('Uncertain prediction. Try a longer, clearer single-language recording; do not rely on this result.')
        st.plotly_chart(probs_figure(res['mean_probs']), use_container_width=True)
        st.subheader('Connected novelty modules')
        n1,n2,n3 = st.columns(3)
        with n1:
            st.markdown('**Confidence-aware identification**')
            st.json({'top1': res['top2'][0], 'top2': res['top2'][1],
                     'margin': round(res['top2'][0]['prob']-res['top2'][1]['prob'], 4),
                     'ambiguous': res['ambiguous'], 'status': res['reason']})
            st.caption('Threshold/margin rule; not a correctness guarantee.')
        with n2:
            st.markdown('**Similar-language confusion analysis**')
            hint = res.get('pair_hint')
            st.json({'top_two': [x['label'] for x in res['top2']], 'heuristic_hint': hint})
            st.caption('Heuristic review hint only; never overrides model probabilities.')
        with n3:
            st.markdown('**Adaptive audio processing**')
            st.json({'applied': res.get('adaptive_preprocessing'), 'original_duration_sec': round(q['duration_sec'],2),
                     'processed_duration_sec': round(res.get('processed_duration_sec', q['duration_sec']),2),
                     'peak': round(q['peak'],3), 'silence_pct': round(q['silence_pct'],1)})
            st.caption('Experimental trim/normalize; OFF matches validation pipeline.')
        seg_rows = st.session_state.get('last_segments', [])
        if seg_rows:
            st.subheader('Segment-level language analysis (5s windows, real predictions)')
            st.dataframe(pd.DataFrame(seg_rows), use_container_width=True)

    st.subheader('Prediction history (session)')
    hist = st.session_state['history']
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True)
        c1,c2 = st.columns(2)
        c1.download_button('Export history CSV', pd.DataFrame(hist).to_csv(index=False), file_name='voiceid_history.csv')
        if c2.button('Clear history'):
            st.session_state['history'] = []; st.session_state['last_result'] = None; st.rerun()
    else:
        st.info('No analyses yet.')


elif page == 'Multilingual Detection':
    st.markdown('## Multilingual Detection (Experimental)')
    st.caption('Experimental windowed inference using the scratch v6 model. Low-confidence/ambiguous segments are rejected (not forced). No hardcoded languages.')
    st.caption('Segment-level language detection with timestamps. Supports single-language and mixed-language audio. Unsupported/noisy/silent/ambiguous segments are labeled explicitly.')
    bundle = get_bundle()
    langs = langs_for_bundle(bundle)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        mode_label = st.selectbox('Detection mode', ['Fixed windows (default)', 'VAD speech-region segmentation (experimental)'])
        mode = 'vad_region' if mode_label.startswith('VAD') else 'fixed_window'
    with c2:
        window_sec = st.slider('Window (sec)', 2.0, 4.0, 3.0, 0.5, disabled=(mode=='vad_region'))
        hop_sec = st.slider('Hop (sec)', 0.5, 2.0, 1.0, 0.5, disabled=(mode=='vad_region'))
    with c3:
        conf = st.slider('Confidence threshold', 0.30, 0.90, 0.55, 0.01)
    with c4:
        margin = st.slider('Margin threshold', 0.01, 0.40, 0.10, 0.01)
    adaptive = st.toggle('Adaptive noise-aware preprocessing', value=True)
    if mode == 'vad_region':
        st.caption('VAD mode: splits on detected speech pauses, then classifies each speech region with v6. Best for pause-separated clips; not validated for continuous code-switching.')
    up = st.file_uploader('Upload audio (wav/mp3/ogg/flac/webm/m4a)', type=['wav','mp3','ogg','flac','webm','m4a'], key='multi_up')
    demo_dir = os.path.join(APP, 'demo')
    demo_files = sorted(glob.glob(os.path.join(demo_dir, '*.wav')))
    demo = st.selectbox('Or choose demo', ['(none)'] + [os.path.basename(x) for x in demo_files], key='multi_demo')
    audio_bytes = None
    name = None
    if up is not None:
        audio_bytes = up.getvalue(); name = up.name
    elif demo != '(none)':
        name = demo
        audio_bytes = open(os.path.join(demo_dir, demo), 'rb').read()
    if audio_bytes:
        st.audio(audio_bytes)
        wave, sr, err = read_audio(audio_bytes)
        if err:
            st.error(f'Could not read audio: {err}')
        else:
            q = quality(wave, sr)
            m1,m2,m3,m4 = st.columns(4)
            m1.metric('Duration', f"{q['duration_sec']:.2f}s")
            m2.metric('RMS', f"{q['rms']:.4f}")
            m3.metric('Noise level', q['noise_level'])
            m4.metric('Est. SNR', f"{q['snr_est_db']:.1f} dB")
            with st.spinner('Detecting language segments...'):
                out = run_multilingual(wave, sr, bundle, adaptive=adaptive, threshold=conf, margin=margin, window_sec=window_sec, hop_sec=hop_sec, mode=mode)
            summary = out.get('summary', {})
            st.markdown('### Result')
            st.caption(f"Mode used: {'VAD speech-region segmentation' if out.get('mode')=='vad_region' else 'Fixed windows'} | model: {bundle.get('name','v6')}")
            s1,s2,s3,s4 = st.columns(4)
            s1.metric('Status', summary.get('status', 'Unknown'))
            s2.metric('Detected languages', ', '.join(summary.get('detected_languages', [])) or 'None')
            s3.metric('Speech (sec)', f"{summary.get('total_speech_sec', 0.0):.2f}")
            s4.metric('Inference (sec)', f"{out.get('inference_sec', 0.0):.2f}")
            with st.expander('Debug (temporary): actual inference', expanded=True):
                st.write({'mode_param_passed': mode, 'mode_used_backend': out.get('mode'), 'params': out.get('params'), 'checkpoint': (bundle.get('components') or [{}])[0].get('checkpoint'), 'selected_path': bundle.get('selected_path')})
                st.write('Speech regions / windows (raw):')
                st.dataframe(pd.DataFrame(out.get('windows', [])))
                st.write('Summary:')
                st.json(summary)
            if summary.get('is_multilingual'):
                st.info('Multiple languages detected. Segments are shown below with timestamps; no single-language label is forced.')
            elif out.get('whole_utterance'):
                w = out['whole_utterance']
                label = w.get('prediction', 'Unknown')
                st.success(f"Whole-utterance prediction: **{label}** (confidence {w.get('confidence',0.0):.2%})" + (" — ambiguous/low confidence" if w.get('ambiguous') else ""))
                if w.get('pair_hint'):
                    st.warning(w['pair_hint'])
            # timeline + waveform
            st.plotly_chart(timeline_figure(out.get('segments', [])), use_container_width=True)
            st.plotly_chart(waveform_figure(wave, sr, title='Waveform with detected segments', segments=out.get('segments', [])), use_container_width=True)
            # segment table
            seg_rows = []
            for seg in out.get('segments', []):
                seg_rows.append({
                    'Start (s)': seg.get('start'), 'End (s)': seg.get('end'), 'Duration (s)': seg.get('duration'),
                    'Prediction': seg.get('prediction'), 'Confidence': round(float(seg.get('confidence_mean', seg.get('confidence', 0.0))), 4),
                    'Ambiguous': seg.get('ambiguous', False), 'Reason': seg.get('reason', ''),
                    'Top-2': ', '.join([f"{t['label']} {t['prob']:.2%}" for t in seg.get('top2', [])])
                })
            if seg_rows:
                st.markdown('### Segment-level predictions')
                st.dataframe(pd.DataFrame(seg_rows), use_container_width=True)
            # distribution
            dist = summary.get('distribution_sec', {})
            if dist:
                fig = go.Figure(go.Bar(x=list(dist.keys()), y=list(dist.values()),
                                       marker_color=[LANG_COLOR.get(k,'#94A3B8') for k in dist.keys()]))
                fig.update_layout(template=PLOTLY_TEMPLATE, title='Detected language time distribution (seconds)', height=300,
                                  yaxis_title='Seconds', margin=dict(l=45,r=15,t=40,b=40))
                st.plotly_chart(fig, use_container_width=True)
            with st.expander('Window-level details'):
                st.dataframe(pd.DataFrame(out.get('windows', [])), use_container_width=True)
            st.caption('Note: multilingual detection is segment/window-based and confidence-aware. It may label uncertain regions as Ambiguous/Unknown instead of forcing a language.')
    else:
        st.info('Upload an audio file or choose a demo to run multilingual detection.')

elif page == 'Audio Intelligence Lab':
    st.header('Audio Intelligence Lab')
    demos = sorted(glob.glob(os.path.join(APP, 'demo', '*.wav')))
    te = r'C:\Users\PowerX\Downloads\Te.ogg'
    if os.path.exists(te): demos = [te] + demos
    choice = st.selectbox('Choose audio for analysis', ['(none)'] + [os.path.basename(d) for d in demos])
    up = st.file_uploader('Or upload audio', type=['wav','ogg','mp3','flac','m4a'])
    data = None; name = None
    if up is not None: data = up.getvalue(); name = up.name
    elif choice != '(none)':
        p = te if choice == os.path.basename(te) else os.path.join(APP, 'demo', choice)
        if os.path.exists(p): data = open(p,'rb').read(); name = choice
    if data:
        wave, sr, err = read_audio(data)
        if err or wave is None:
            st.error(f'Cannot read audio: {err}')
        else:
            st.caption(f'Analyzing {safe_name(name)} · {len(wave)/sr:.2f}s')
            proc = process_for_inference(wave, sr, adaptive=False)
            proc_norm = normalize_amplitude(proc.copy())
            q0, q1 = quality(wave, sr), quality(proc_norm, sr)
            st.plotly_chart(waveform_figure(wave, sr, 'Original waveform'), use_container_width=True)
            st.plotly_chart(waveform_figure(proc_norm, sr, 'Amplitude-normalized waveform (analysis only)'), use_container_width=True)
            c1,c2,c3,c4 = st.columns(4)
            c1.metric('Original peak', f"{q0['peak']:.3f}"); c2.metric('Normalized peak', f"{q1['peak']:.3f}")
            c3.metric('Original RMS', f"{q0['rms']:.4f}"); c4.metric('Silence %', f"{q0['silence_pct']:.1f}%")
            # computed features from exact inference path
            x = waveform_to_logmel(proc, sr)  # (80,T)
            fig = go.Figure(go.Heatmap(z=x, colorscale='Viridis', showscale=False))
            fig.update_layout(template=PLOTLY_TEMPLATE, title='Computed 80-bin Log-Mel spectrogram (used by inference)',
                              xaxis_title='Frames (10 ms)', yaxis_title='Mel bin', height=340)
            st.plotly_chart(fig, use_container_width=True)
            # analysis-only MFCC and spectrum
            mfcc = librosa.feature.mfcc(y=proc, sr=16000, n_mfcc=20, n_fft=400, hop_length=160)
            fig = go.Figure(go.Heatmap(z=mfcc, colorscale='Cividis', showscale=False))
            fig.update_layout(template=PLOTLY_TEMPLATE, title='MFCC heatmap (analysis only; not used by selected model)',
                              xaxis_title='Frames', yaxis_title='MFCC coefficient', height=270)
            st.plotly_chart(fig, use_container_width=True)
            spec = np.abs(np.fft.rfft(proc * np.hanning(len(proc))))
            freqs = np.fft.rfftfreq(len(proc), 1/16000)
            fig = go.Figure(go.Scatter(x=freqs, y=20*np.log10(spec+1e-9), line=dict(color='#22D3EE')))
            fig.update_layout(template=PLOTLY_TEMPLATE, title='Frequency spectrum (analysis only)',
                              xaxis_title='Hz', yaxis_title='dB', xaxis_range=[0,8000], height=260)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('''**How it works:** raw audio is one-dimensional amplitude over time. A Mel spectrogram is a time–frequency grid;
            MFCCs compactly summarize spectral envelope; our from-scratch CNNs learn language patterns along time with attentive pooling.''')
    else:
        st.info('Select or upload audio to view computed waveform and features.')

elif page == 'Experiments & Results':
    st.header('Experimental Results (genuine saved artifacts)')
    st.subheader('Original five scratch models — held-out FLEURS test (recording-level)')
    orig = artifact(os.path.join(ROOT, 'results', 'metrics', 'model_comparison.csv'), load_csv)
    if orig is not None:
        cols = [c for c in ['model','val_best_macro_f1_ckpt','test_accuracy_recording','test_macro_precision','test_macro_recall','test_macro_f1','test_balanced_accuracy'] if c in orig.columns]
        st.dataframe(orig[cols], use_container_width=True)
        fig = go.Figure()
        for col, nm in [('test_accuracy_recording','Accuracy'),('test_macro_precision','Macro Precision'),('test_macro_recall','Macro Recall'),('test_macro_f1','Macro F1')]:
            if col in orig.columns: fig.add_trace(go.Bar(x=orig['model'], y=orig[col], name=nm))
        fig.add_hline(y=0.2, line=dict(color='#94A3B8', dash='dash'), annotation_text='20% uniform chance')
        fig.update_layout(template=PLOTLY_TEMPLATE, barmode='group', height=380, yaxis_title='Score')
        st.plotly_chart(fig, use_container_width=True)
        st.download_button('Download original comparison CSV', orig.to_csv(index=False), file_name='voiceid_scratch_comparison.csv')

    st.subheader('Newer scratch ECAPA / SE-ResNet34 / ensembles (selection by FLEURS validation macro-F1 only)')
    rows = []
    selpath = os.path.join(ROOT, 'results', 'improved', 'selected_scratch_ensemble.json')
    if os.path.exists(selpath):
        sel = load_json(selpath)
        v = sel['validation_metrics']
        rows.append({'model': sel['variant'], 'split': 'fleurs_validation', 'accuracy': v['accuracy'], 'macro_f1': v['macro_f1'], 'balanced_accuracy': v['balanced_accuracy']})
    ex = os.path.join(ROOT, 'results', 'improved', 'ensemble_selection_validation.json')
    if os.path.exists(ex):
        for r in load_json(ex):
            v = r['val']
            rows.append({'model': r['name'], 'split': 'fleurs_validation', 'accuracy': v['accuracy'], 'macro_f1': v['macro_f1'], 'balanced_accuracy': v['balanced_accuracy']})
    sf_path = os.path.join(ROOT, 'results', 'improved', 'selected_ensemble_final_eval.json')
    if os.path.exists(sf_path):
        sf = load_json(sf_path)
        if 'kathbath_fresh_eval_unseen_speakers' in sf:
            m = sf['kathbath_fresh_eval_unseen_speakers']
            rows.append({'model': sf.get('variant', 'selected'), 'split': 'kathbath_fresh_eval_unseen_speakers', 'accuracy': m['accuracy'], 'macro_f1': m['macro_f1'], 'balanced_accuracy': m['balanced_accuracy']})
    if rows: st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader('Confusion matrices & training curves')
    gdir = os.path.join(ROOT, 'results', 'graphs')
    idir = os.path.join(ROOT, 'results', 'improved')
    imgs = sorted(glob.glob(os.path.join(gdir, '*.png')) + glob.glob(os.path.join(idir, '*.png')))
    filt = st.selectbox('Graph filter', ['all','confusion','loss','metrics','curves','ecapa','se_resnet34'])
    for p in imgs:
        if filt != 'all' and filt not in os.path.basename(p).lower(): continue
        st.image(p, caption=os.path.basename(p), use_container_width=True)

    st.subheader('Class imbalance & Optuna (preserved scratch experiments)')
    imp = artifact(os.path.join(ROOT,'results','metrics','imbalance_study.csv'), load_csv)
    if imp is not None: st.dataframe(imp, use_container_width=True)
    opt = artifact(os.path.join(ROOT,'results','metrics','optuna_results.json'))
    if opt is not None: st.json(opt)

elif page == 'Architecture & Training':
    st.header('Model Architecture & Training (scratch-only)')
    e = ECAPA_TDNN(n_mels=80, channels=384, scale=8, emb_dim=256, num_classes=5, dropout=0.2)
    s = SE_ResNet34(n_mels=80, num_classes=5, dropout=0.2)
    c1,c2 = st.columns(2)
    c1.metric('ECAPA-TDNN params', f'{ecapa_params(e):,}')
    c2.metric('SE-ResNet34 params', f'{se_params(s):,}')
    st.caption('All parameters randomly initialized; no pretrained speech encoders or feature extractors.')
    with st.expander('ECAPA-TDNN real module definition'):
        st.code(str(e), language='text')
    with st.expander('SE-ResNet34 real module definition'):
        st.code(str(s), language='text')
    st.subheader('Verified feature & training pipeline')
    st.markdown('''
    - Input: 16 kHz mono audio → 80-bin log-mel (25 ms window, 10 ms hop, `log(mel+1e-6)`), per-utterance active-frame CMVN (std floor 0.5), variable length with padding masks, max 30 s for exact offline/inference consistency.
    - Training: AdamW, mixed precision (AMP), random 6–12 s crops, SpecAugment, log-mel noise/gain, approximate speed perturbation, balanced mini-batches, label smoothing, cosine warmup schedule, early stopping on validation macro-F1.
    - Official FLEURS train/val/test preserved; Kathbath extra_train (speaker-disjoint from fresh_eval) added only to training in the expanded run.
    ''')
    if sel:
        st.subheader('Selected checkpoint components')
        st.json(sel['components'])
    for tag, sub in [('ECAPA v3 (FLEURS-only)','v3_balanced'),('ECAPA v4 (FLEURS+Kathbath)','v4_kathbath'),
                     ('ECAPA v1','full'),('ECAPA v2','v2_regularized'),('SE-ResNet34 full','full_sqrt'),('SE-ResNet34 combined (FLEURS+Kathbath extra)','combined_sqrt')]:
        hp = os.path.join(ROOT, 'experiments', *(['ecapa_tdnn_scratch', sub] if 'SE' not in tag else ['se_resnet34_scratch', sub]), 'history.json')
        if not os.path.exists(hp): continue
        h = json.load(open(hp, encoding='utf-8'))['history']
        df = pd.DataFrame(h)
        with st.expander(f'{tag} — {len(h)} epochs, best val macro-F1 {df["val_macro_f1"].max():.4f}'):
            st.dataframe(df[['epoch','train_loss','train_accuracy','val_loss','val_accuracy','val_macro_f1']], use_container_width=True)

elif page == 'About / Limitations':
    st.header('About VoiceID')
    st.markdown('''
    **VoiceID** is an academic research prototype for Indian spoken language identification (Kannada, Hindi, Tamil, Telugu, Marathi, English).
    Every deployed model in this dashboard was trained **entirely from scratch** with randomly initialized weights — no pretrained speech models, transfer learning or pretrained feature extractors.
    ''')
    st.subheader('Data')
    st.markdown('- Google FLEURS: 17,413 recordings (12,341 train / 1,738 val / 3,334 test), 61.159 h, 16 kHz.')
    st.markdown('- AI4Bharat Kathbath (CC BY 4.0): 25 h balanced extra training + 5 h speaker-disjoint fresh evaluation, 5 h/1 h per language.')
    st.subheader('Honest limitations')
    st.markdown('''
    - This is **not** a production language identification service.
    - Single-language assumption: mixed-language or code-switched recordings are not reliably handled; uncertain cases are flagged.
    - Softmax scores are not calibrated probabilities of being correct; use the Ambiguous/Retry flag.
    - Performance varies by speaker, dialect, channel and duration; short/noisy clips are unreliable.
    - Official FLEURS test results above were measured earlier for the original scratch models; newer selection used validation and a fresh speaker-disjoint Kathbath evaluation.
    ''')
    st.subheader('Run command')
    st.code('cd "C:\\Users\\PowerX\\Documents\\Default Project\\VoiceID_From_Scratch"\n'
            'python -m streamlit run "app\\streamlit_app.py" --server.headless true --server.port 8502', language='powershell')
