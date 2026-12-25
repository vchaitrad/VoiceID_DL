"""Segment-level multilingual language identification.

Detects speech/silence, classifies overlapping windows, smooths predictions,
merges consecutive same-language runs, and returns timestamped segments.
Designed to preserve language switches and avoid forcing multiple languages
into a single-language prediction.
"""
from __future__ import annotations
import os, sys, math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
for _p in [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_ecapa_ckpt import waveform_to_logmel
from confidence import predict_with_confidence


def _rms_db(wave: np.ndarray, frame_len: int = 400, hop: int = 160) -> np.ndarray:
    if len(wave) < frame_len:
        pad = np.zeros(frame_len, dtype=np.float32)
        pad[:len(wave)] = wave
        wave = pad
    n = 1 + max(0, (len(wave) - frame_len) // hop)
    rms = np.zeros(n, dtype=np.float32)
    for i in range(n):
        s = i * hop
        seg = wave[s:s + frame_len]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    db = 20 * np.log10(np.maximum(rms, 1e-8))
    return db


def detect_speech_regions(wave: np.ndarray, sr: int = 16000, frame_len: int = 400, hop: int = 160,
                          min_speech_sec: float = 0.25, min_silence_sec: float = 0.25):
    """Return list of (start_sec, end_sec) speech regions using adaptive energy VAD."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.size == 0:
        return []
    db = _rms_db(wave, frame_len=frame_len, hop=hop)
    # adaptive threshold: between noise floor and speech level
    p20 = float(np.percentile(db, 20))
    p90 = float(np.percentile(db, 90))
    thr = max(p20 + 8.0, p90 - 25.0, -55.0)
    speech = db > thr
    # smooth
    kernel = max(1, int(0.15 * sr / hop))
    if kernel > 1:
        pad = kernel // 2
        padded = np.pad(speech.astype(np.float32), (pad, pad), mode='edge')
        smooth = np.convolve(padded, np.ones(kernel) / kernel, mode='valid') > 0.5
        speech = smooth[:len(speech)]
    # convert to regions
    regions = []
    start = None
    for i, v in enumerate(speech):
        t = i * hop / sr
        if v and start is None:
            start = t
        elif not v and start is not None:
            regions.append([start, t])
            start = None
    if start is not None:
        regions.append([start, len(speech) * hop / sr])
    # merge small gaps, drop tiny regions
    merged = []
    for s, e in regions:
        if not merged:
            merged.append([s, e])
            continue
        if s - merged[-1][1] < min_silence_sec:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    merged = [(s, e) for s, e in merged if (e - s) >= min_speech_sec]
    return merged


def _window_has_speech(start_s: float, end_s: float, speech_regions, min_overlap: float = 0.25):
    if not speech_regions:
        return False
    for s, e in speech_regions:
        ov = max(0.0, min(end_s, e) - max(start_s, s))
        if ov >= min_overlap or ov >= 0.5 * (end_s - start_s):
            return True
    return False


def classify_windows(wave: np.ndarray, sr: int, bundle, window_sec: float = 3.0, hop_sec: float = 1.0,
                     conf_threshold: float = 0.55, conf_margin: float = 0.10):
    """Classify overlapping windows. Returns list of window dicts."""
    import torch
    wave = np.asarray(wave, dtype=np.float32)
    total = len(wave) / sr
    if total <= 0:
        return []
    # cap window/hop
    window_sec = float(max(1.0, min(window_sec, 4.0)))
    hop_sec = float(max(0.25, min(hop_sec, window_sec)))
    win = int(window_sec * sr)
    hop = int(hop_sec * sr)
    speech_regions = detect_speech_regions(wave, sr=sr)
    # if VAD fails (very quiet but valid), treat whole file as speech
    if not speech_regions and total >= 0.5:
        rms = float(np.sqrt(np.mean(wave * wave) + 1e-12))
        if rms > 1e-4:
            speech_regions = [(0.0, total)]
    starts = list(range(0, max(1, len(wave) - win + 1), hop))
    if not starts:
        starts = [0]
    if starts[-1] + win < len(wave):
        starts.append(max(0, len(wave) - win))
    # unique
    starts = sorted(set(starts))

    results = []
    for s in starts:
        e = min(len(wave), s + win)
        seg = wave[s:e]
        start_s = s / sr
        end_s = e / sr
        dur = end_s - start_s
        if dur < 0.5:
            continue
        has_speech = _window_has_speech(start_s, end_s, speech_regions, min_overlap=0.2)
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if (not has_speech) or rms < 1e-4:
            results.append({
                'start': round(start_s, 3), 'end': round(end_s, 3), 'duration': round(dur, 3),
                'prediction': 'Silence/Noise', 'confidence': 1.0, 'ambiguous': False,
                'reason': 'no_speech', 'top2': [], 'mean_probs': {}, 'speech': False,
            })
            continue
        x = waveform_to_logmel(seg, sr)[:, :3000]
        if x.shape[1] < 20:
            results.append({
                'start': round(start_s, 3), 'end': round(end_s, 3), 'duration': round(dur, 3),
                'prediction': 'Insufficient Speech', 'confidence': 0.0, 'ambiguous': True,
                'reason': 'too_short', 'top2': [], 'mean_probs': {}, 'speech': True,
            })
            continue
        # predict
        xt = torch.from_numpy(x[None]).to(bundle['device'])
        mask = torch.ones(1, x.shape[1], dtype=torch.bool, device=bundle['device'])
        logits = np.zeros(bundle['num_classes'], dtype=np.float32)
        for wgt, m in bundle['models']:
            with torch.amp.autocast('cuda', enabled=(bundle['device'] == 'cuda')):
                out, _ = m(xt, mask)
            logits += float(wgt) * out.float().detach().cpu().numpy()[0]
        logits = logits + bundle['bias']
        z = logits - logits.max()
        probs = np.exp(z) / np.exp(z).sum()
        langs = bundle['langs']
        res = predict_with_confidence(probs, langs, threshold=conf_threshold, margin=conf_margin)
        pred = res['prediction']
        conf = float(res['confidence'])
        # reject low-confidence/ambiguous as Unknown/Ambiguous but keep top2
        if res['ambiguous'] or conf < conf_threshold:
            label = 'Ambiguous/Unknown'
            reason = res['reason']
        else:
            label = pred
            reason = 'confident'
        order = np.argsort(probs)[::-1]
        results.append({
            'start': round(start_s, 3), 'end': round(end_s, 3), 'duration': round(dur, 3),
            'prediction': label,
            'raw_prediction': pred,
            'confidence': conf,
            'ambiguous': bool(res['ambiguous'] or conf < conf_threshold),
            'reason': reason,
            'pair_hint': res.get('pair_hint'),
            'top2': [{'label': langs[int(i)], 'prob': float(probs[int(i)])} for i in order[:2]],
            'mean_probs': {langs[i]: float(probs[i]) for i in range(len(langs))},
            'speech': True,
        })
    return results


def smooth_windows(windows, min_run: int = 2):
    """Majority smoothing over predicted labels (excluding silence markers)."""
    if not windows:
        return windows
    labels = [w['prediction'] for w in windows]
    smoothed = labels[:]
    for i in range(len(labels)):
        neigh = labels[max(0, i - 2): min(len(labels), i + 3)]
        speech_neigh = [x for x in neigh if x not in ('Silence/Noise', 'Insufficient Speech')]
        if not speech_neigh:
            continue
        counts = {}
        for x in speech_neigh:
            counts[x] = counts.get(x, 0) + 1
        best = max(counts.items(), key=lambda kv: (kv[1], -speech_neigh.index(kv[0])))[0]
        if labels[i] not in ('Silence/Noise', 'Insufficient Speech'):
            smoothed[i] = best
    # suppress short runs
    i = 0
    while i < len(smoothed):
        j = i
        while j < len(smoothed) and smoothed[j] == smoothed[i]:
            j += 1
        run_len = j - i
        lab = smoothed[i]
        if lab not in ('Silence/Noise', 'Insufficient Speech') and run_len < min_run:
            replacement = None
            for k in range(i-1, -1, -1):
                if smoothed[k] not in ('Silence/Noise', 'Insufficient Speech'):
                    replacement = smoothed[k]; break
            if replacement is None:
                for k in range(j, len(smoothed)):
                    if smoothed[k] not in ('Silence/Noise', 'Insufficient Speech'):
                        replacement = smoothed[k]; break
            if replacement is not None:
                for k in range(i, j):
                    smoothed[k] = replacement
        i = j
    out = []
    for w, lab in zip(windows, smoothed):
        ww = dict(w)
        if ww['prediction'] not in ('Silence/Noise', 'Insufficient Speech') and lab != ww['prediction']:
            ww['smoothed_from'] = ww['prediction']
            ww['prediction'] = lab
            ww['ambiguous'] = lab in ('Ambiguous/Unknown',)
        out.append(ww)
    return out


def merge_segments(windows):
    """Merge consecutive windows with same prediction into segments."""
    if not windows:
        return []
    merged = []
    cur = dict(windows[0])
    cur['start'] = float(cur['start'])
    cur['end'] = float(cur['end'])
    cur['n_windows'] = 1
    cur['confidences'] = [float(cur.get('confidence', 0.0))]
    for w in windows[1:]:
        same = w['prediction'] == cur['prediction']
        if same:
            cur['end'] = float(w['end'])
            cur['n_windows'] += 1
            cur['confidences'].append(float(w.get('confidence', 0.0)))
            # keep top2 of max confidence
            if float(w.get('confidence', 0.0)) > float(cur.get('confidence', 0.0)):
                for k in ('top2', 'mean_probs', 'pair_hint', 'raw_prediction', 'reason'):
                    if k in w:
                        cur[k] = w[k]
                cur['confidence'] = float(w.get('confidence', 0.0))
        else:
            cur['confidence_mean'] = float(np.mean(cur['confidences'])) if cur['confidences'] else 0.0
            cur['duration'] = round(cur['end'] - cur['start'], 3)
            del cur['confidences']
            merged.append(cur)
            cur = dict(w)
            cur['start'] = float(cur['start'])
            cur['end'] = float(cur['end'])
            cur['n_windows'] = 1
            cur['confidences'] = [float(cur.get('confidence', 0.0))]
    cur['confidence_mean'] = float(np.mean(cur['confidences'])) if cur['confidences'] else 0.0
    cur['duration'] = round(cur['end'] - cur['start'], 3)
    del cur['confidences']
    merged.append(cur)
    return merged


def summarize_multilingual(segments, langs):
    speech_segments = [s for s in segments if s.get('prediction') not in ('Silence/Noise', 'Insufficient Speech')]
    detected = []
    for s in speech_segments:
        p = s['prediction']
        if p not in ('Ambiguous/Unknown',) and p not in detected:
            detected.append(p)
    total_speech = sum(s['duration'] for s in speech_segments)
    dist = {}
    for lang in langs:
        d = sum(s['duration'] for s in speech_segments if s.get('prediction') == lang)
        if d > 0:
            dist[lang] = round(d, 3)
    other = sum(s['duration'] for s in speech_segments if s.get('prediction') not in langs)
    if other > 0:
        dist['Ambiguous/Unknown'] = round(other, 3)
    # only languages with >=2.0s support count as detected (no forced multi-label on single-language audio)
    strong_langs = [l for l in detected if l in langs and dist.get(l, 0.0) >= 2.0]
    is_multilingual = len(strong_langs) >= 2
    return {
        'is_multilingual': is_multilingual,
        'detected_languages': strong_langs,
        'language_count': len(strong_langs),
        'total_speech_sec': round(total_speech, 3),
        'distribution_sec': dist,
        'switch_count': max(0, len([s for s in speech_segments if s.get('prediction') in langs]) - 1) if is_multilingual else 0,
    }


def detect_multilingual(wave, sr, bundle, window_sec=4.0, hop_sec=1.0, conf_threshold=0.60, conf_margin=0.10):
    """Main entry point. Returns dict with windows, merged non-overlapping segments, summary."""
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    dur = len(wave) / max(1, sr)
    if dur < 0.5:
        return {
            'windows': [], 'segments': [],
            'summary': {'is_multilingual': False, 'detected_languages': [], 'language_count': 0,
                        'total_speech_sec': 0.0, 'distribution_sec': {}, 'switch_count': 0,
                        'status': 'Insufficient Speech'},
            'whole_utterance': {'prediction': 'Insufficient Speech', 'confidence': 0.0, 'ambiguous': True,
                                'reason': 'too_short', 'top2': [], 'mean_probs': {}},
            'params': {'window_sec': window_sec, 'hop_sec': hop_sec, 'conf_threshold': conf_threshold, 'conf_margin': conf_margin},
        }
    rms = float(np.sqrt(np.mean(wave * wave) + 1e-12))
    speech_regions = detect_speech_regions(wave, sr=sr)
    speech_sec = sum(e - s for s, e in speech_regions)
    if speech_sec < 0.4 or rms < 1e-4:
        return {
            'windows': [], 'segments': [{'start': 0.0, 'end': round(dur,3), 'duration': round(dur,3),
                                         'prediction': 'Silence/Noise', 'confidence': 1.0, 'ambiguous': False,
                                         'reason': 'no_speech', 'n_windows': 0}],
            'summary': {'is_multilingual': False, 'detected_languages': [], 'language_count': 0,
                        'total_speech_sec': round(speech_sec,3), 'distribution_sec': {}, 'switch_count': 0,
                        'status': 'Silence/Noise'},
            'whole_utterance': {'prediction': 'Silence/Noise', 'confidence': 1.0, 'ambiguous': False,
                                'reason': 'no_speech', 'top2': [], 'mean_probs': {}},
            'params': {'window_sec': window_sec, 'hop_sec': hop_sec, 'conf_threshold': conf_threshold, 'conf_margin': conf_margin},
        }
    windows = classify_windows(wave, sr, bundle, window_sec=window_sec, hop_sec=hop_sec,
                               conf_threshold=conf_threshold, conf_margin=conf_margin)
    # build non-overlapping timeline from overlapping windows
    bin_sec = min(1.0, max(0.5, hop_sec))
    n_bins = max(1, int(np.ceil(dur / bin_sec)))
    timeline = []
    for bi in range(n_bins):
        bs = bi * bin_sec
        be = min(dur, (bi + 1) * bin_sec)
        mid = (bs + be) / 2
        votes = {}
        top2_best = None
        for w in windows:
            if w['start'] <= mid < w['end'] or (be > w['start'] and bs < w['end']):
                lab = w.get('prediction', 'Ambiguous/Unknown')
                conf = float(w.get('confidence', 0.0))
                votes.setdefault(lab, []).append((conf, w))
        if not votes:
            timeline.append({'start': round(bs,3), 'end': round(be,3), 'duration': round(be-bs,3), 'prediction': 'Silence/Noise', 'confidence': 1.0, 'n_windows': 0})
            continue
        speech_votes = {k:v for k,v in votes.items() if k not in ('Silence/Noise',)}
        use = speech_votes if speech_votes else votes
        best_lab = None; best_score = -1.0; best_w = None
        for lab, items in use.items():
            confs = [c for c,_ in items]
            score = float(np.mean(confs)) * math.sqrt(len(confs))
            if score > best_score:
                best_score = score; best_lab = lab
                best_w = max(items, key=lambda x:x[0])[1]
        confs = [c for c,_ in use.get(best_lab, [(0.0,None)])]
        seg = {'start': round(bs,3), 'end': round(be,3), 'duration': round(be-bs,3),
               'prediction': best_lab, 'confidence': round(float(np.mean(confs)),4),
               'confidence_mean': round(float(np.mean(confs)),4), 'n_windows': len(confs)}
        if best_w:
            seg['top2'] = best_w.get('top2')
            seg['raw_prediction'] = best_w.get('raw_prediction')
            seg['mean_probs'] = best_w.get('mean_probs')
        seg['ambiguous'] = best_lab == 'Ambiguous/Unknown'
        timeline.append(seg)
    # merge contiguous
    segments = merge_segments(timeline)
    summary = summarize_multilingual(segments, bundle.get('langs', []))
    whole = None
    from voiceid_scratch_inference import predict_waveform
    whole = predict_waveform(wave, sr=sr, bundle=bundle, conf_threshold=conf_threshold, conf_margin=conf_margin)
    if not summary['is_multilingual']:
        pred = whole.get('prediction') if whole else None
        strong_langs = [l for l, d in summary.get('distribution_sec', {}).items() if l in bundle.get('langs', []) and d >= 2.0]
        if len(strong_langs) == 1:
            pred = strong_langs[0]
            summary['status'] = 'Single language'
            summary['detected_languages'] = [pred]
            summary['language_count'] = 1
        elif whole and (not whole.get('ambiguous')) and pred in bundle.get('langs', []):
            summary['status'] = 'Single language'
            summary['detected_languages'] = [pred]
            summary['language_count'] = 1
        else:
            summary['status'] = 'Ambiguous'
            summary['detected_languages'] = []
            summary['language_count'] = 0
        summary['switch_count'] = 0
    else:
        strong_langs = [l for l, d in summary.get('distribution_sec', {}).items() if l in bundle.get('langs', []) and d >= 2.0]
        if len(strong_langs) >= 2:
            # If whole-utterance is very confident single-language, downgrade (conservative false-multilingual control)
            if whole and (not whole.get('ambiguous')) and whole.get('confidence', 0) >= 0.90:
                summary['is_multilingual'] = False
                pred = whole.get('prediction')
                summary['status'] = 'Single language'
                summary['detected_languages'] = [pred] if pred in bundle.get('langs', []) else strong_langs[:1]
                summary['language_count'] = 1 if summary['detected_languages'] else 0
                summary['switch_count'] = 0
            else:
                summary['status'] = 'Multilingual'
                summary['detected_languages'] = strong_langs
                summary['language_count'] = len(strong_langs)
        elif len(strong_langs) == 1:
            # Prefer window evidence when it yields a supported language; avoids whole-utterance overriding window distribution.
            pred = strong_langs[0]
            summary['is_multilingual'] = False
            summary['status'] = 'Single language'
            summary['detected_languages'] = [pred]
            summary['language_count'] = 1
            summary['switch_count'] = 0
        else:
            # No supported language from windows; fall back to confident whole-utterance, else ambiguous.
            summary['is_multilingual'] = False
            pred = whole.get('prediction') if whole else None
            if whole and (not whole.get('ambiguous')) and pred in bundle.get('langs', []):
                summary['status'] = 'Single language'
                summary['detected_languages'] = [pred]
                summary['language_count'] = 1
            else:
                summary['status'] = 'Ambiguous'
                summary['detected_languages'] = []
                summary['language_count'] = 0
            summary['switch_count'] = 0
    summary['speech_ratio'] = round(speech_sec / max(dur, 1e-6), 3)
    summary['total_duration_sec'] = round(dur, 3)
    return {
        'windows': windows,
        'segments': segments,
        'summary': summary,
        'whole_utterance': whole,
        'params': {'window_sec': window_sec, 'hop_sec': hop_sec, 'conf_threshold': conf_threshold, 'conf_margin': conf_margin},
    }


def detect_multilingual_vad(wave, sr, bundle, conf_threshold=0.55, conf_margin=0.10, min_region_sec=0.4, min_support_sec=1.5):
    """Optional VAD-region segmentation mode (experimental).
    Splits on detected speech regions (silence/pauses), then runs whole-region v6 prediction per region.
    Best for pause-separated multilingual clips; not a replacement for continuous code-switch detection.
    """
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    dur = len(wave) / max(1, sr)
    from voiceid_scratch_inference import predict_waveform
    langs = bundle.get('langs', [])
    if dur < 0.5:
        whole = {'prediction': 'Insufficient Speech', 'confidence': 0.0, 'ambiguous': True, 'reason': 'too_short', 'top2': [], 'mean_probs': {}}
        return {'windows': [], 'segments': [], 'summary': {'is_multilingual': False, 'detected_languages': [], 'language_count': 0, 'total_speech_sec': 0.0, 'distribution_sec': {}, 'switch_count': 0, 'status': 'Insufficient Speech', 'speech_ratio': 0.0, 'total_duration_sec': round(dur,3)}, 'whole_utterance': whole, 'params': {'mode':'vad','conf_threshold':conf_threshold,'conf_margin':conf_margin}}
    speech_regions = detect_speech_regions(wave, sr=sr)
    speech_sec = sum(e - s for s, e in speech_regions)
    if speech_sec < min_region_sec:
        whole = {'prediction': 'Silence/Noise', 'confidence': 1.0, 'ambiguous': False, 'reason': 'no_speech', 'top2': [], 'mean_probs': {}}
        segs = [{'start': 0.0, 'end': round(dur,3), 'duration': round(dur,3), 'prediction': 'Silence/Noise', 'confidence_mean': 1.0, 'ambiguous': False, 'reason': 'no_speech', 'n_windows': 0}]
        return {'windows': [], 'segments': segs, 'summary': {'is_multilingual': False, 'detected_languages': [], 'language_count': 0, 'total_speech_sec': round(speech_sec,3), 'distribution_sec': {}, 'switch_count': 0, 'status': 'Silence/Noise', 'speech_ratio': round(speech_sec/max(dur,1e-6),3), 'total_duration_sec': round(dur,3)}, 'whole_utterance': whole, 'params': {'mode':'vad','conf_threshold':conf_threshold,'conf_margin':conf_margin}}

    # Build timeline: silence/noise outside regions, per-region prediction inside.
    regions = [(float(s), float(e)) for s,e in speech_regions]
    timeline = []
    cursor = 0.0
    windows = []
    for (s,e) in regions:
        if s > cursor:
            timeline.append({'start': round(cursor,3), 'end': round(s,3), 'duration': round(s-cursor,3), 'prediction': 'Silence/Noise', 'confidence': 1.0, 'confidence_mean': 1.0, 'ambiguous': False, 'reason': 'no_speech', 'n_windows': 0})
        seg_wave = wave[int(s*sr):int(e*sr)]
        seg_dur = len(seg_wave) / max(1,sr)
        if seg_dur < min_region_sec:
            r = {'prediction':'Insufficient Speech','confidence':0.0,'ambiguous':True,'reason':'too_short','top2':[],'mean_probs':{}}
        else:
            r = predict_waveform(seg_wave, sr=sr, bundle=bundle, conf_threshold=conf_threshold, conf_margin=conf_margin)
        windows.append({'start':round(s,3),'end':round(e,3),'duration':round(seg_dur,3),'prediction':r.get('prediction'),'confidence':r.get('confidence',0.0),'ambiguous':r.get('ambiguous',True),'reason':r.get('reason',''),'top2':r.get('top2',[]),'mean_probs':r.get('mean_probs',{}),'raw_prediction':r.get('prediction')})
        timeline.append({'start': round(s,3), 'end': round(e,3), 'duration': round(seg_dur,3), 'prediction': r.get('prediction','Ambiguous/Unknown'), 'confidence': float(r.get('confidence',0.0)), 'confidence_mean': float(r.get('confidence',0.0)), 'ambiguous': bool(r.get('ambiguous',True)), 'reason': r.get('reason',''), 'n_windows': 1, 'top2': r.get('top2',[])})
        cursor = e
    if cursor < dur:
        timeline.append({'start': round(cursor,3), 'end': round(dur,3), 'duration': round(dur-cursor,3), 'prediction': 'Silence/Noise', 'confidence': 1.0, 'confidence_mean': 1.0, 'ambiguous': False, 'reason': 'no_speech', 'n_windows': 0})

    segments = merge_segments(timeline)
    summary = summarize_multilingual(segments, langs)
    whole = predict_waveform(wave, sr=sr, bundle=bundle, conf_threshold=conf_threshold, conf_margin=conf_margin)

    # post-process consistent with fixed-window mode
    if not summary['is_multilingual']:
        pred = whole.get('prediction') if whole else None
        strong_langs = [l for l, d in summary.get('distribution_sec', {}).items() if l in langs and d >= min_support_sec]
        if len(strong_langs) == 1:
            pred = strong_langs[0]
            summary['status'] = 'Single language'; summary['detected_languages'] = [pred]; summary['language_count'] = 1
        elif whole and (not whole.get('ambiguous')) and pred in langs:
            summary['status'] = 'Single language'; summary['detected_languages'] = [pred]; summary['language_count'] = 1
        else:
            summary['status'] = 'Ambiguous'; summary['detected_languages'] = []; summary['language_count'] = 0
        summary['switch_count'] = 0
    else:
        strong_langs = [l for l, d in summary.get('distribution_sec', {}).items() if l in langs and d >= min_support_sec]
        if len(strong_langs) >= 2:
            if whole and (not whole.get('ambiguous')) and whole.get('confidence', 0) >= 0.90:
                pred = whole.get('prediction')
                summary['is_multilingual'] = False; summary['status'] = 'Single language'
                summary['detected_languages'] = [pred] if pred in langs else strong_langs[:1]
                summary['language_count'] = 1 if summary['detected_languages'] else 0; summary['switch_count'] = 0
            else:
                summary['status'] = 'Multilingual'; summary['detected_languages'] = strong_langs; summary['language_count'] = len(strong_langs)
        elif len(strong_langs) == 1:
            pred = strong_langs[0]
            summary['is_multilingual'] = False; summary['status'] = 'Single language'; summary['detected_languages']=[pred]; summary['language_count']=1; summary['switch_count']=0
        else:
            pred = whole.get('prediction') if whole else None
            if whole and (not whole.get('ambiguous')) and pred in langs:
                summary['is_multilingual']=False; summary['status']='Single language'; summary['detected_languages']=[pred]; summary['language_count']=1
            else:
                summary['is_multilingual']=False; summary['status']='Ambiguous'; summary['detected_languages']=[]; summary['language_count']=0
            summary['switch_count']=0

    summary['speech_ratio'] = round(speech_sec / max(dur, 1e-6), 3)
    summary['total_duration_sec'] = round(dur, 3)
    return {
        'windows': windows,
        'segments': segments,
        'summary': summary,
        'whole_utterance': whole,
        'params': {'mode': 'vad', 'conf_threshold': conf_threshold, 'conf_margin': conf_margin, 'min_region_sec': min_region_sec, 'min_support_sec': min_support_sec},
    }
