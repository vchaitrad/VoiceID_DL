"""Analyze the prepared VoiceID dataset.

Reads data/manifests/fleurs_manifest.csv and the raw WAV files, validates
each recording, and writes dataset_inventory.csv, dataset_statistics.json,
dataset_analysis.md, split_manifest.csv, rejected_samples.csv, plus PNG
graphs in results/graphs/.
"""
import csv
import hashlib
import json
import os
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
MANIFEST = os.path.join(ROOT, 'data', 'manifests', 'fleurs_manifest.csv')
OUT_DIR = ROOT
GRAPH_DIR = os.path.join(ROOT, 'results', 'graphs')

LANGS = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']
SPLITS = ['train', 'validation', 'test']

INVENTORY_FIELDS = ['recording_id', 'language', 'split', 'source', 'wav_path',
                    'valid', 'sample_rate', 'channels', 'subtype', 'frames',
                    'duration_sec', 'rms', 'silence_ratio', 'clipping_ratio',
                    'reason']


def load_manifest():
    rows = []
    with open(MANIFEST, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def analyze_recording(path):
    info = sf.info(path)
    if info.frames <= 0:
        raise ValueError('no frames')
    data, sr = sf.read(path, always_2d=True)
    if data.size == 0:
        raise ValueError('empty audio')
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    dur = len(mono) / float(sr)
    if dur <= 0:
        raise ValueError('non-positive duration')
    absx = np.abs(mono)
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
    maxabs = float(absx.max()) if absx.size else 0.0
    if maxabs > 0:
        clip = float(np.mean(absx >= 0.99 * maxabs))
    else:
        clip = 0.0
    if mono.size:
        silence = float(np.mean(absx < 1e-6))
    else:
        silence = 0.0
    return {
        'sample_rate': int(sr),
        'channels': int(data.shape[1]),
        'subtype': str(info.subtype),
        'frames': int(info.frames),
        'duration_sec': dur,
        'rms': rms,
        'silence_ratio': silence,
        'clipping_ratio': clip,
    }


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(GRAPH_DIR, exist_ok=True)
    manifest = load_manifest()

    inventory = []
    rejected = []
    seen_hashes = {}
    dup_count = 0

    durations_by_lang = {l: [] for l in LANGS}
    sample_rates = {}
    total_duration = 0.0
    all_durations = []

    for row in manifest:
        path = row['wav_path']
        rec_id = row['recording_id']
        entry = {f: None for f in INVENTORY_FIELDS}
        entry['recording_id'] = rec_id
        entry['language'] = row['language']
        entry['split'] = row['split']
        entry['source'] = row['source']
        entry['wav_path'] = path
        entry['valid'] = False
        try:
            m = analyze_recording(path)
            entry.update(m)
            entry['valid'] = True
            h = md5_file(path)
            if h in seen_hashes:
                dup_count += 1
            else:
                seen_hashes[h] = rec_id
            all_durations.append(m['duration_sec'])
            total_duration += m['duration_sec']
            durations_by_lang[row['language']].append(m['duration_sec'])
            sample_rates[m['sample_rate']] = sample_rates.get(m['sample_rate'], 0) + 1
            inventory.append(entry)
        except Exception as e:
            entry['valid'] = False
            entry['reason'] = str(e)
            rejected.append(entry)

    with open(os.path.join(OUT_DIR, 'dataset_inventory.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=INVENTORY_FIELDS)
        w.writeheader()
        for e in inventory:
            w.writerow(e)

    with open(os.path.join(OUT_DIR, 'rejected_samples.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=INVENTORY_FIELDS)
        w.writeheader()
        for e in rejected:
            w.writerow(e)

    with open(os.path.join(OUT_DIR, 'split_manifest.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['recording_id', 'language', 'split', 'source'])
        for e in inventory:
            w.writerow([e['recording_id'], e['language'], e['split'], e['source']])

    n_total = len(manifest)
    n_valid = len(inventory)
    n_rejected = len(rejected)

    per_lang_counts = {l: sum(1 for e in inventory if e['language'] == l) for l in LANGS}
    per_split_counts = {s: sum(1 for e in inventory if e['split'] == s) for s in SPLITS}
    per_lang_split = {(l, s): sum(1 for e in inventory if e['language'] == l and e['split'] == s)
                       for l in LANGS for s in SPLITS}

    total_hours = total_duration / 3600.0
    stats = {
        'total_original_recordings': n_total,
        'total_valid_recordings': n_valid,
        'rejected_or_corrupted_recordings': n_rejected,
        'samples_per_language': per_lang_counts,
        'samples_per_dataset_source': {'google/fleurs': n_valid},
        'training_samples_per_language': {l: per_lang_split[(l, 'train')] for l in LANGS},
        'validation_samples_per_language': {l: per_lang_split[(l, 'validation')] for l in LANGS},
        'test_samples_per_language': {l: per_lang_split[(l, 'test')] for l in LANGS},
        'unique_speakers': None,
        'total_audio_duration_hours': round(total_hours, 3),
        'audio_duration_per_language': {l: round(sum(durations_by_lang[l]) / 3600.0, 3) for l in LANGS},
        'duration_min_sec': round(min(all_durations), 3) if all_durations else None,
        'duration_max_sec': round(max(all_durations), 3) if all_durations else None,
        'duration_mean_sec': round(statistics.mean(all_durations), 3) if all_durations else None,
        'duration_median_sec': round(statistics.median(all_durations), 3) if all_durations else None,
        'sampling_rate_distribution': sample_rates,
        'duplicate_recordings_identified': dup_count,
        'audio_quality': {
            'mean_rms': round(float(np.mean([e['rms'] for e in inventory])) , 5) if inventory else None,
            'mean_silence_ratio': round(float(np.mean([e['silence_ratio'] for e in inventory])) , 5) if inventory else None,
            'mean_clipping_ratio': round(float(np.mean([e['clipping_ratio'] for e in inventory])) , 5) if inventory else None,
        },
        'class_imbalance': {
            'note': 'FLEURS provides one class per language; counts are reported per language',
            'counts': per_lang_counts,
        },
        'dataset_sources': {'google/fleurs': n_valid},
    }
    with open(os.path.join(OUT_DIR, 'dataset_statistics.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    md = []
    md.append('# VoiceID Dataset Analysis')
    md.append('')
    md.append('Source: google/fleurs (configs: kn_in, hi_in, ta_in, te_in, mr_in)')
    md.append('')
    md.append('## Summary')
    md.append('- Total original recordings: %d' % n_total)
    md.append('- Total valid recordings: %d' % n_valid)
    md.append('- Rejected or corrupted recordings: %d' % n_rejected)
    md.append('- Total audio duration: %.3f hours' % total_hours)
    md.append('')
    md.append('## Samples per language')
    for l in LANGS:
        md.append('- %s: %d' % (l, per_lang_counts[l]))
    md.append('')
    md.append('## Split counts')
    for s in SPLITS:
        md.append('- %s: %d' % (s, per_split_counts[s]))
    md.append('')
    if all_durations:
        md.append('- Duration min/mean/max: %.2f/%.2f/%.2f sec' % (min(all_durations), statistics.mean(all_durations), max(all_durations)))
    if sample_rates:
        md.append('- Sample rates: %s' % sample_rates)
    if dup_count:
        md.append('- Duplicate recordings identified: %d' % dup_count)
    md.append('')
    with open(os.path.join(OUT_DIR, 'dataset_analysis.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))

    make_graphs(inventory, stats)

    print('total', n_total, 'valid', n_valid, 'rejected', n_rejected)
    print('durations', stats['duration_min_sec'], stats['duration_max_sec'],
          stats['duration_mean_sec'], stats['duration_median_sec'])
    print('dup', dup_count)


def save_fig(fig, name):
    fig.savefig(os.path.join(GRAPH_DIR, name), dpi=150, bbox_inches='tight')
    plt.close(fig)


def make_graphs(inventory, stats):
    langs = LANGS
    counts = [sum(1 for e in inventory if e['language'] == l) for l in langs]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(langs, counts, color='steelblue')
    ax.set_title('Language-wise sample distribution')
    ax.set_ylabel('Number of recordings')
    save_fig(fig, 'graph_language_distribution.png')

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(langs))
    w = 0.25
    for i, s in enumerate(SPLITS):
        vals = [sum(1 for e in inventory if e['language'] == l and e['split'] == s) for l in langs]
        ax.bar(x + i * w, vals, w, label=s)
    ax.set_xticks(x + w)
    ax.set_xticklabels(langs)
    ax.set_title('Train/Validation/Test distribution')
    ax.legend()
    save_fig(fig, 'graph_split_distribution.png')

    durs = [e['duration_sec'] for e in inventory if e['valid']]
    if durs:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.hist(durs, bins=30, color='gray', alpha=0.7)
        ax.set_xlabel('Duration (sec)')
        ax.set_ylabel('Count')
        ax.set_title('Audio duration distribution')
        save_fig(fig, 'graph_duration_distribution.png')

    srcs = list(stats['dataset_sources'].keys())
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(srcs, [stats['dataset_sources'][s] for s in srcs])
    ax.set_title('Dataset source distribution')
    save_fig(fig, 'graph_source_distribution.png')

    fig, ax = plt.subplots(figsize=(8, 4.5))
    hours = [stats['audio_duration_per_language'][l] for l in LANGS]
    ax.bar(LANGS, hours, color='mediumseagreen')
    ax.set_title('Audio hours per language')
    ax.set_ylabel('Hours')
    save_fig(fig, 'graph_hours_per_language.png')


if __name__ == '__main__':
    main()
