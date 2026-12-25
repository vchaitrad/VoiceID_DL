"""Build the six-language packed feature cache (data/features/ecapa_six).

Sources (all read-only, existing artifacts preserved):
- data/features/ecapa_combined : FLEURS 5 languages (train/val/test) + Kathbath extra_train.
  The official FLEURS test rows are DROPPED (kept unused for the new runs).
- data/features/en_us : FLEURS English (train/val only, test dropped here).

Output: data/features/ecapa_six with label order
['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi', 'English'] (English = 5).
"""
import os, json
import numpy as np

ROOT = r"C:\Users\PowerX\Documents/Default Project/VoiceID_From_Scratch"
SRC = os.path.join(ROOT, 'data', 'features', 'ecapa_combined')
EN = os.path.join(ROOT, 'data', 'features', 'en_us')
OUT = os.path.join(ROOT, 'data', 'features', 'ecapa_six')


def load_cache(d):
    man = json.load(open(os.path.join(d, 'manifest_cache.json')))
    total = man['total_frames']
    flat = np.memmap(os.path.join(d, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(total, 80))
    offsets = np.load(os.path.join(d, 'offsets.npy'))
    lengths = np.load(os.path.join(d, 'lengths.npy'))
    labels = np.load(os.path.join(d, 'labels.npy'))
    splits = np.load(os.path.join(d, 'splits.npy'))
    langs = np.load(os.path.join(d, 'langs.npy'), allow_pickle=True)
    rec_ids = np.load(os.path.join(d, 'rec_ids.npy'), allow_pickle=True)
    durations = np.load(os.path.join(d, 'durations.npy'))
    return flat, offsets, lengths, labels, splits, langs, rec_ids, durations


def main():
    flat_s, off_s, len_s, lab_s, spl_s, lang_s, rec_s, dur_s = load_cache(SRC)
    flat_e, off_e, len_e, lab_e, spl_e, lang_e, rec_e, dur_e = load_cache(EN)
    keep = np.where(spl_s != 'test')[0]
    n5 = len(keep)
    n_en = len(off_e)
    total_frames = int(sum(len_s[i] for i in keep)) + int(sum(len_e))
    print('5-lang kept', n5, 'en kept', n_en, 'total frames', total_frames, flush=True)
    # sanity: labels for 5-lang part must be in 0..4; en labels all 5
    assert lab_e.min() == 5 and lab_e.max() == 5
    os.makedirs(OUT, exist_ok=True)
    dest = np.memmap(os.path.join(OUT, 'logmel_flat.dat'), dtype=np.float16, mode='w+',
                      shape=(total_frames, 80))
    offsets = np.zeros(n5 + n_en, dtype=np.int64)
    lengths = np.zeros(n5 + n_en, dtype=np.int32)
    labels = np.zeros(n5 + n_en, dtype=np.int64)
    splits_list = []
    langs_list = []
    rec_list = []
    durs_list = []
    pos = 0
    # copy 5-lang part
    for j, i in enumerate(keep):
        t = int(len_s[i]); o = int(off_s[i])
        dest[pos:pos + t] = flat_s[o:o + t]
        offsets[j] = pos; lengths[j] = t
        labels[j] = int(lab_s[i])
        splits_list.append(str(spl_s[i]))
        langs_list.append(str(lang_s[i]))
        rec_list.append(str(rec_s[i]))
        durs_list.append(float(dur_s[i]))
        pos += t
    # copy English part
    for j in range(n_en):
        t = int(len_e[j]); o = int(off_e[j])
        dest[pos:pos + t] = flat_e[o:o + t]
        offsets[n5 + j] = pos; lengths[n5 + j] = t
        labels[n5 + j] = int(lab_e[j])
        splits_list.append(str(spl_e[j]))
        langs_list.append(str(lang_e[j]))
        rec_list.append(str(rec_e[j]))
        durs_list.append(float(dur_e[j]))
        pos += t
    dest.flush(); del dest
    np.save(os.path.join(OUT, 'offsets.npy'), offsets)
    np.save(os.path.join(OUT, 'lengths.npy'), lengths)
    np.save(os.path.join(OUT, 'labels.npy'), labels)
    np.save(os.path.join(OUT, 'splits.npy'), np.array(splits_list))
    np.save(os.path.join(OUT, 'langs.npy'), np.array(langs_list))
    np.save(os.path.join(OUT, 'rec_ids.npy'), np.array(rec_list))
    np.save(os.path.join(OUT, 'durations.npy'), np.array(durs_list, dtype=np.float32))
    man = {'n': n5 + n_en, 'total_frames': total_frames,
           'langs': ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi', 'English'],
           'label_order': ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi', 'English'],
           'sr': 16000, 'n_fft': 400, 'hop_length': 160, 'win_length': 400, 'n_mels': 80,
           'normalization': 'per-utterance active-frame CMVN, std floor 0.5',
           'note': 'FLEURS 5 languages (train/val) + Kathbath extra_train + FLEURS English (train/val); official FLEURS test excluded'}
    json.dump(man, open(os.path.join(OUT, 'manifest_cache.json'), 'w'), indent=2)
    print('DONE n=', n5 + n_en, 'total_frames=', total_frames, flush=True)


if __name__ == '__main__':
    main()
