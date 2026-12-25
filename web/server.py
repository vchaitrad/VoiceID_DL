import os, sys, io, json, time, uuid, csv, traceback
import numpy as np
from pathlib import Path
from datetime import datetime

ROOT = Path(r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch")
APP = ROOT / "app"
sys.path.insert(0, str(APP / "services"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from starlette.applications import Starlette
from starlette.responses import JSONResponse, FileResponse, HTMLResponse, Response
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles
from starlette.requests import Request
import uvicorn

from backend import (
    load_bundle, read_audio, process_for_inference, predict_selected,
    quality as audio_quality, run_multilingual, segment_analysis,
    active_selected_path, DEFAULT_LANGS, LANG_NATIVE
)

BUNDLE = None
HISTORY_PATH = ROOT / "results" / "history" / "prediction_history.json"
HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

def get_bundle():
    global BUNDLE
    if BUNDLE is None:
        BUNDLE = load_bundle()
    return BUNDLE

def load_json_safe(path):
    p = ROOT / path if not os.path.isabs(str(path)) else Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None

def load_history():
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text(encoding='utf-8'))
    except Exception:
        return []

def save_history(items):
    HISTORY_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding='utf-8')

def json_error(msg, status=400):
    return JSONResponse({"ok": False, "error": str(msg)}, status_code=status)

async def health(request):
    return JSONResponse({"ok": True, "time": datetime.now().isoformat()})

async def model_info(request):
    b = get_bundle()
    # show bundle metadata (raw file has components/validation_metrics)
    raw_path = active_selected_path()
    raw = load_json_safe(raw_path) or {}
    comps = raw.get('components', [])
    vm = raw.get('validation_metrics', {})
    return JSONResponse({
        "ok": True,
        "selected_path": str(raw_path),
        "checkpoint": (comps[0].get('checkpoint') if comps else None),
        "components": comps,
        "component_count": len(comps),
        "langs": b.get('langs', list(DEFAULT_LANGS)),
        "validation_metrics": vm,
        "name": raw.get('name') or b.get('name') or 'VoiceID v6',
        "note": raw.get('note',''),
    })

def _normalize_short(d):
    if not d: return None
    rows = d.get('by_duration')
    if isinstance(rows, list):
        out=[]
        for r in rows:
            dur = r.get('duration_sec', r.get('duration', r.get('seconds')))
            mf1 = r.get('macro_f1', r.get('f1', r.get('macroF1')))
            acc = r.get('accuracy', r.get('acc'))
            if dur is None or mf1 is None: continue
            out.append({'duration_sec': float(dur), 'macro_f1': float(mf1), 'accuracy': float(acc) if acc is not None else None, 'n': r.get('n')})
        return {'by_duration': out, 'source': 'results/verification/short_duration.json'}
    # dict form
    if isinstance(rows, dict):
        out=[]
        for k,v in rows.items():
            try: dur=float(str(k).replace('s',''))
            except: continue
            if isinstance(v, dict): mf1=v.get('macro_f1', v.get('f1'))
            else: mf1=v
            if mf1 is None: continue
            out.append({'duration_sec':dur,'macro_f1':float(mf1)})
        out.sort(key=lambda x:x['duration_sec'])
        return {'by_duration': out, 'source': 'results/verification/short_duration.json'}
    return d

def _normalize_multilingual(d):
    if not d: return None
    # fixed format
    if 'overall' in d and isinstance(d['overall'], dict):
        o=d['overall']
        pk=o.get('per_kind') or d.get('per_kind') or {}
        return {
            'protocol': 'Fixed-window detector (windowed v6, post-fix timeline)',
            'source': 'results/verification/multilingual_eval_fixed.json',
            'n_clips': o.get('n', o.get('n_clips')),
            'exact_set': o.get('exact_set_acc'),
            'exact_set_multilingual': o.get('exact_set_acc_multilingual'),
            'segment_acc': o.get('segment_acc'),
            'false_detect_rate': o.get('false_detect_ml', o.get('false_detect_rate')),
            'boundary_ok_rate': o.get('boundary_ok_rate'),
            'per_kind': {
                'pair': {'n': (pk.get('pair') or {}).get('n'), 'exact_set': (pk.get('pair') or {}).get('exact_set_acc'), 'segment_acc': (pk.get('pair') or {}).get('segment_acc')},
                'triple': {'n': (pk.get('triple') or {}).get('n'), 'exact_set': (pk.get('triple') or {}).get('exact_set_acc'), 'segment_acc': (pk.get('triple') or {}).get('segment_acc')},
                'single': {'n': (pk.get('single') or {}).get('n'), 'exact_set': (pk.get('single') or {}).get('exact_set_acc'), 'segment_acc': (pk.get('single') or {}).get('segment_acc')},
            }
        }
    # older report format
    if 'report' in d:
        r=d['report']
        by = {x.get('kind'): x for x in d.get('by_kind',[]) if isinstance(x,dict)}
        return {
            'protocol': 'Fixed-window detector (earlier eval)',
            'source': 'results/verification/multilingual_eval.json',
            'n_clips': r.get('n_clips'),
            'exact_set': r.get('exact_set_accuracy_overall'),
            'exact_set_multilingual': r.get('exact_set_accuracy_multilingual'),
            'segment_acc': r.get('segment_level_accuracy_overall'),
            'false_detect_rate': r.get('single_language_false_multilingual_rate'),
            'boundary_ok_rate': None,
            'per_kind': {
                'pair': {'n': (by.get('pair') or {}).get('n'), 'exact_set': (by.get('pair') or {}).get('exact_set_accuracy'), 'segment_acc': (by.get('pair') or {}).get('segment_acc')},
                'triple': {'n': (by.get('triple') or {}).get('n'), 'exact_set': (by.get('triple') or {}).get('exact_set_accuracy'), 'segment_acc': (by.get('triple') or {}).get('segment_acc')},
                'single': {'n': (by.get('single') or {}).get('n'), 'exact_set': (by.get('single') or {}).get('exact_set_accuracy'), 'segment_acc': (by.get('single') or {}).get('segment_acc')},
            }
        }
    return d

async def metrics(request):
    single = load_json_safe('results/verification/single_language_test.json')
    short = _normalize_short(load_json_safe('results/verification/short_duration.json'))
    noise = load_json_safe('results/verification/noise_robustness.json')
    multi_fixed = _normalize_multilingual(load_json_safe('results/verification/multilingual_eval_fixed.json'))
    multi_old = _normalize_multilingual(load_json_safe('results/verification/multilingual_eval.json'))
    unknown = load_json_safe('results/verification/unknown_rejection.json')
    v8 = load_json_safe('results/verification/v8_synth_eval.json')
    # training history
    hist_path = ROOT / 'experiments/ecapa_tdnn_scratch/v6_sixlang/history.json'
    history = load_json_safe(hist_path)
    training_curve = None
    training_meta = None
    if isinstance(history, dict) and isinstance(history.get('history'), list):
        training_curve = history['history']
        training_meta = {k:v for k,v in history.items() if k!='history'}
    elif isinstance(history, list):
        training_curve = history
    # parse training log for curves if history missing
    if training_curve is None:
        log_path = ROOT / 'experiments/ecapa_tdnn_scratch/v6_sixlang/train.log'
        if log_path.exists():
            training_curve = parse_train_log(log_path)
    # confusion matrix from single
    cm = None
    per_lang = None
    if single:
        cm = single.get('confusion_matrix')
        per_lang = single.get('per_language')
    # model comparison (genuine)
    comparison = [
        {"model":"CNN+BiGRU (5-lang, scratch)","type":"Scratch","accuracy":0.6952,"macro_f1":0.7028,"notes":"Baseline 5-language"},
        {"model":"CNN+Transformer (5-lang, scratch)","type":"Scratch","accuracy":0.7668,"macro_f1":0.7700,"notes":"Improved 5-language"},
        {"model":"ECAPA-TDNN v4 (5-lang, scratch, selected)","type":"Scratch","accuracy":0.8344,"macro_f1":0.8337,"notes":"Selected 5-lang ensemble component"},
        {"model":"ECAPA-TDNN v6 (6-lang, scratch, primary)","type":"Scratch","accuracy": single.get('accuracy') if single else 0.8777, "macro_f1": single.get('macro_f1') if single else 0.8790, "notes":"Primary 6-language model"},
    ]
    return JSONResponse({
        "ok": True,
        "single": single,
        "short": short,
        "noise": noise,
        "multilingual": multi_fixed,
        "multilingual_fixed": multi_fixed,
        "multilingual_old": multi_old,
        "v8_synth_eval": v8,
        "unknown": unknown,
        "history": training_curve,
        "training_meta": training_meta,
        "comparison": comparison,
        "confusion_matrix": cm,
        "per_language": per_lang,
    })

def parse_train_log(log_path):
    # best-effort parse
    rows=[]
    try:
        for line in log_path.read_text(encoding='utf-8', errors='ignore').splitlines():
            # look for epoch lines
            import re
            m = re.search(r'epoch\s*(\d+)', line.lower())
            if not m: continue
            row={'epoch': int(m.group(1))}
            for key in ['train_loss','val_loss','loss','val_acc','train_acc','macro_f1','val_macro_f1','acc','val_f1']:
                mm = re.search(rf'{key}[=:\s]+([0-9.]+)', line.lower())
                if mm: row[key]=float(mm.group(1))
            if len(row)>1: rows.append(row)
    except Exception:
        return None
    return rows or None

async def demos(request):
    demo_dir = ROOT / 'app' / 'demo'
    files=[]
    for p in sorted(demo_dir.glob('*')):
        if p.suffix.lower() in ('.wav','.mp3','.ogg','.flac','.m4a','.webm'):
            files.append({'name': p.name, 'size': p.stat().st_size})
    return JSONResponse({'ok':True,'demos':files})

async def demo_audio(request):
    name = request.path_params['name']
    safe = os.path.basename(name)
    p = ROOT / 'app' / 'demo' / safe
    if not p.exists():
        return json_error('Not found', 404)
    return FileResponse(str(p))

def _preprocess_info(wave, sr, adaptive):
    # process_for_inference returns waveform; build info for UI
    proc = process_for_inference(wave, sr, adaptive=adaptive)
    info = {
        'adaptive': bool(adaptive),
        'target_sr': 16000,
        'input_sr': int(sr),
        'steps': ['resample_to_16k_mono'] + (['trim_silence','peak_normalize'] if adaptive else []),
        'output_samples': int(len(proc)),
        'output_duration_sec': round(len(proc)/16000.0, 3),
    }
    return proc, info

async def predict(request: Request):
    form = await request.form()
    upload = form.get('audio')
    if upload is None:
        return json_error('No audio file provided')
    audio_bytes = await upload.read()
    filename = getattr(upload, 'filename', 'upload.wav') or 'upload.wav'
    adaptive = str(form.get('adaptive','false')).lower() == 'true'
    threshold = float(form.get('threshold', 0.55))
    margin = float(form.get('margin', 0.10))
    t0 = time.time()
    try:
        wave, sr, err = read_audio(audio_bytes)
        if err:
            return json_error(f'Could not read audio: {err}')
        b = get_bundle()
        proc, prep = _preprocess_info(wave, sr, adaptive)
        pred = predict_selected(proc, sr=16000, bundle=b, conf_threshold=threshold, conf_margin=margin)
        q = audio_quality(wave, sr)
        # also compute post-quality
        q_post = audio_quality(proc, 16000)
        # waveform downsample for display
        disp_wave = wave.astype('float32')
        if sr != 16000:
            import librosa
            disp_wave = librosa.resample(disp_wave, orig_sr=sr, target_sr=16000)
            sr_disp = 16000
        else:
            sr_disp = sr
        # downsample to max 6000 points
        max_pts = 6000
        if len(disp_wave) > max_pts:
            idx = np.linspace(0, len(disp_wave)-1, max_pts).astype(int)
            wave_small = disp_wave[idx].tolist()
        else:
            wave_small = disp_wave.tolist()
        # processed waveform
        proc_disp = proc.astype('float32')
        if len(proc_disp) > max_pts:
            idx = np.linspace(0, len(proc_disp)-1, max_pts).astype(int)
            proc_small = proc_disp[idx].tolist()
        else:
            proc_small = proc_disp.tolist()
        elapsed = time.time() - t0
        rec = {
            'id': str(uuid.uuid4()),
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'file': os.path.basename(filename),
            'type': 'single',
            'prediction': pred.get('prediction'),
            'confidence': pred.get('confidence'),
            'ambiguous': pred.get('ambiguous'),
            'duration_sec': q.get('duration_sec'),
            'top2': pred.get('top2',[]),
        }
        hist = load_history(); hist.insert(0, rec); hist = hist[:500]; save_history(hist)
        return JSONResponse({
            'ok': True,
            'filename': os.path.basename(filename),
            'prediction': pred.get('prediction'),
            'confidence': pred.get('confidence'),
            'ambiguous': pred.get('ambiguous'),
            'reason': pred.get('reason'),
            'top2': pred.get('top2',[]),
            'probs': pred.get('probs',{}),
            'inference_sec': round(elapsed,3),
            'quality': q,
            'quality_processed': q_post,
            'preprocess': prep,
            'waveform': wave_small,
            'waveform_sr': sr_disp,
            'waveform_processed': proc_small,
            'duration_sec': q.get('duration_sec'),
            'sample_rate': sr,
            'n_samples': len(wave),
            'model': {'path': str(active_selected_path()), 'checkpoint': (load_json_safe(active_selected_path()) or {}).get('components',[{}])[0].get('checkpoint'), 'langs': b.get('langs')},
            'params': {'adaptive': adaptive, 'threshold': threshold, 'margin': margin},
        })
    except Exception as e:
        traceback.print_exc()
        return json_error(str(e), 500)

async def multilingual(request: Request):
    form = await request.form()
    upload = form.get('audio')
    if upload is None:
        return json_error('No audio file provided')
    audio_bytes = await upload.read()
    filename = getattr(upload, 'filename', 'upload.wav') or 'upload.wav'
    adaptive = str(form.get('adaptive','false')).lower() == 'true'
    threshold = float(form.get('threshold', 0.55))
    margin = float(form.get('margin', 0.10))
    window_sec = float(form.get('window_sec', 3.0))
    hop_sec = float(form.get('hop_sec', 1.0))
    mode = str(form.get('mode','fixed_window'))
    t0=time.time()
    try:
        wave, sr, err = read_audio(audio_bytes)
        if err:
            return json_error(f'Could not read audio: {err}')
        b = get_bundle()
        out = run_multilingual(wave, sr, b, adaptive=adaptive, threshold=threshold, margin=margin, window_sec=window_sec, hop_sec=hop_sec, mode=mode)
        q = audio_quality(wave, sr)
        proc = process_for_inference(wave, sr, adaptive=adaptive)
        # waveform
        disp = wave.astype('float32')
        if sr != 16000:
            import librosa
            disp = librosa.resample(disp, orig_sr=sr, target_sr=16000)
            sr_disp=16000
        else:
            sr_disp=sr
        max_pts=6000
        if len(disp)>max_pts:
            idx=np.linspace(0,len(disp)-1,max_pts).astype(int); wave_small=disp[idx].tolist()
        else:
            wave_small=disp.tolist()
        # compute duration distribution for chart
        summary = out.get('summary',{})
        dist = summary.get('distribution_sec',{})
        # duration-weighted mean confidence of non-silence speech segments (actual)
        speech_segs = [seg for seg in out.get('segments',[]) if seg.get('prediction') not in ('Silence/Noise','Insufficient Speech')]
        conf_segs = [seg for seg in speech_segs if (seg.get('confidence_mean') is not None or seg.get('confidence') is not None)]
        if conf_segs:
            total_d = sum(float(seg.get('duration', max(0.0, float(seg.get('end',0))-float(seg.get('start',0))))) for seg in conf_segs)
            if total_d > 0:
                mean_conf = sum(float(seg.get('confidence_mean', seg.get('confidence',0.0))) * float(seg.get('duration', max(0.0, float(seg.get('end',0))-float(seg.get('start',0))))) for seg in conf_segs) / total_d
            else:
                mean_conf = float(np.mean([float(seg.get('confidence_mean', seg.get('confidence',0.0))) for seg in conf_segs]))
        else:
            mean_conf = None
        rec = {
            'id': str(uuid.uuid4()),
            'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'file': os.path.basename(filename),
            'type': 'multilingual',
            'prediction': ', '.join(summary.get('detected_languages',[])) or summary.get('status','Unknown'),
            'confidence': mean_conf,
            'confidence_note': 'duration-weighted mean of speech-segment confidence (silence excluded)' if mean_conf is not None else None,
            'ambiguous': not summary.get('is_multilingual', False),
            'duration_sec': q.get('duration_sec'),
            'mode': out.get('mode'),
            'detected_languages': summary.get('detected_languages',[]),
            'segments': out.get('segments',[]),
        }
        hist = load_history(); hist.insert(0, rec); hist = hist[:500]; save_history(hist)
        return JSONResponse({
            'ok': True,
            'filename': os.path.basename(filename),
            'summary': summary,
            'segments': out.get('segments',[]),
            'windows': out.get('windows',[]),
            'whole_utterance': out.get('whole_utterance'),
            'params': out.get('params'),
            'mode': out.get('mode'),
            'inference_sec': round(out.get('inference_sec', time.time()-t0),3),
            'quality': q,
            'waveform': wave_small,
            'waveform_sr': sr_disp,
            'duration_sec': q.get('duration_sec'),
            'sample_rate': sr,
            'model': {'path': str(active_selected_path()), 'checkpoint': (load_json_safe(active_selected_path()) or {}).get('components',[{}])[0].get('checkpoint'), 'langs': b.get('langs')},
        })
    except Exception as e:
        traceback.print_exc()
        return json_error(str(e), 500)

async def history_get(request):
    return JSONResponse({'ok':True,'items': load_history()})

async def history_clear(request):
    save_history([])
    return JSONResponse({'ok':True})

async def history_delete(request):
    item_id = request.path_params['id']
    items = [x for x in load_history() if x.get('id') != item_id]
    save_history(items)
    return JSONResponse({'ok':True})

async def history_export(request):
    items = load_history()
    fmt = request.query_params.get('format','json')
    if fmt == 'csv':
        buf = io.StringIO()
        if items:
            keys = ['time','file','type','prediction','confidence','ambiguous','duration_sec','mode','detected_languages']
            w = csv.DictWriter(buf, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            for it in items:
                row=dict(it); row['detected_languages']=';'.join(row.get('detected_languages') or [])
                w.writerow(row)
        return Response(buf.getvalue(), media_type='text/csv', headers={'Content-Disposition':'attachment; filename="voiceid_history.csv"'})
    return Response(json.dumps(items, ensure_ascii=False, indent=2), media_type='application/json', headers={'Content-Disposition':'attachment; filename="voiceid_history.json"'})

async def audio_intel(request: Request):
    form = await request.form()
    upload = form.get('audio')
    if upload is None:
        return json_error('No audio file provided')
    audio_bytes = await upload.read()
    adaptive = str(form.get('adaptive','true')).lower() == 'true'
    try:
        wave, sr, err = read_audio(audio_bytes)
        if err: return json_error(err)
        q_before = audio_quality(wave, sr)
        proc, prep = _preprocess_info(wave, sr, adaptive)
        q_after = audio_quality(proc, 16000)
        # mel spectrogram
        import librosa
        import numpy as np
        w16 = librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=16000) if sr!=16000 else wave.astype(np.float32)
        S = librosa.feature.melspectrogram(y=w16, sr=16000, n_fft=400, hop_length=160, n_mels=80)
        Sdb = librosa.power_to_db(S, ref=np.max)
        # downsample spectrogram for transport
        # keep 80 mels but subsample time
        t_bins = Sdb.shape[1]
        max_t = 300
        if t_bins > max_t:
            tidx = np.linspace(0, t_bins-1, max_t).astype(int)
            Ssmall = Sdb[:, tidx]
        else:
            Ssmall = Sdb
        # vad mask over time (energy based simple)
        rms = librosa.feature.rms(y=w16, frame_length=400, hop_length=160)[0]
        thresh = max(0.005, float(np.median(rms))*1.5)
        vad = (rms > thresh).astype(float).tolist()
        # downsample waveforms
        max_pts=5000
        def ds(x, n=max_pts):
            if len(x)>n:
                idx=np.linspace(0,len(x)-1,n).astype(int); return x[idx].astype(float).tolist()
            return x.astype(float).tolist()
        return JSONResponse({
            'ok':True,
            'duration_sec': q_before.get('duration_sec'),
            'sr': sr,
            'quality_before': q_before,
            'quality_after': q_after,
            'preprocess': prep,
            'waveform_original': ds(w16),
            'waveform_processed': ds(proc.astype(np.float32)),
            'waveform_sr': 16000,
            'spectrogram': {'data': np.round(Ssmall,2).tolist(), 'mels': Ssmall.shape[0], 'frames': Ssmall.shape[1]},
            'vad_mask': vad[::max(1,len(vad)//300)],
            'rms_frames': np.round(rms[::max(1,len(rms)//300)],5).tolist(),
        })
    except Exception as e:
        traceback.print_exc()
        return json_error(str(e), 500)

async def index(request):
    return FileResponse(str(ROOT / 'web' / 'static' / 'index.html'))

routes = [
    Route('/', index),
    Route('/api/health', health),
    Route('/api/model-info', model_info),
    Route('/api/metrics', metrics),
    Route('/api/demos', demos),
    Route('/api/demo-audio/{name:path}', demo_audio),
    Route('/api/predict', predict, methods=['POST']),
    Route('/api/multilingual', multilingual, methods=['POST']),
    Route('/api/audio-intel', audio_intel, methods=['POST']),
    Route('/api/history', history_get),
    Route('/api/history/clear', history_clear, methods=['POST']),
    Route('/api/history/export', history_export),
    Route('/api/history/{id}', history_delete, methods=['DELETE']),
    Mount('/static', StaticFiles(directory=str(ROOT / 'web' / 'static')), name='static'),
    Mount('/demo', StaticFiles(directory=str(ROOT / 'app' / 'demo')), name='demo'),
]

app = Starlette(debug=False, routes=routes)

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8505, log_level='info')
