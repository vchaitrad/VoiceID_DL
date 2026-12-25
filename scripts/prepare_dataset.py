"""Prepare manifest from FLEURS parquet files (no WAV extraction to disk).

Builds a manifest with one row per actual audio recording (unique by
language+split+audio_path_basename). Preserves official splits.
"""
import csv
import glob
import os

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
MANIFEST = os.path.join(ROOT, 'data', 'manifests', 'fleurs_manifest.csv')

LANGS = {
    'kn': 'kn_in',
    'hi': 'hi_in',
    'ta': 'ta_in',
    'te': 'te_in',
    'mr': 'mr_in',
}
LANG_TO_CODE = {v: k for k, v in LANGS.items()}


def find_parquet_files():
    pattern = os.path.join(os.path.expanduser('~'), '.cache', 'huggingface',
                           '**', 'parquet-data', '*', '*.parquet')
    files = glob.glob(pattern, recursive=True)
    return sorted(set(files))


def split_from_name(name):
    low = name.lower()
    if 'validation' in low:
        return 'validation'
    if 'test' in low:
        return 'test'
    if 'train' in low:
        return 'train'
    return None


def main():
    import pyarrow.parquet as pq

    files = find_parquet_files()
    by_lang = {}
    for f in files:
        parts = f.replace('\\', '/').split('/')
        lang = parts[-2] if len(parts) >= 2 else None
        if lang not in LANG_TO_CODE:
            continue
        by_lang.setdefault(lang, []).append(f)

    records = []
    seen = set()
    for lang in sorted(by_lang):
        for f in by_lang[lang]:
            pf = pq.ParquetFile(f)
            split = split_from_name(os.path.basename(f))
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                for row in tbl.to_pylist():
                    audio = row.get('audio')
                    if not isinstance(audio, dict) or not audio.get('bytes'):
                        continue
                    path_in = audio.get('path') or row.get('path') or ''
                    basename = os.path.basename(path_in) if path_in else str(row.get('id')) + '.wav'
                    key = (lang, split, basename)
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append({
                        'recording_id': basename.replace('.wav', ''),
                        'utterance_id': str(row.get('id')),
                        'language': row.get('language'),
                        'lang_code': LANG_TO_CODE[lang],
                        'split': split,
                        'source': 'google/fleurs',
                        'path_in_parquet': path_in,
                        'num_samples': row.get('num_samples'),
                        'transcription': row.get('transcription'),
                        'gender': row.get('gender'),
                        'parquet_path': f,
                    })

    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    fields = ['recording_id', 'utterance_id', 'language', 'lang_code', 'split',
              'source', 'path_in_parquet', 'num_samples', 'transcription',
              'gender', 'parquet_path']
    with open(MANIFEST, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(r)
    print('total recordings:', len(records))
    from collections import Counter
    c = Counter((r['language'], r['split']) for r in records)
    for k in sorted(c):
        print(k, c[k])


if __name__ == '__main__':
    main()
