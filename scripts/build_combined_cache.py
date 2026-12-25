"""Build combined packed feature cache: FLEURS official splits + Kathbath extra_train only.
Kathbath fresh_eval remains separate (never used for training or selection).
"""
import os, json, shutil
import numpy as np

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
F = os.path.join(ROOT, 'data', 'features', 'ecapa_varlen')
K = os.path.join(ROOT, 'data', 'features', 'kathbath_varlen')
OUT = os.path.join(ROOT, 'data', 'features', 'ecapa_combined')

def main():
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, 'manifest_cache.json')
    if os.path.exists(done):
        print('already built', done, flush=True); return
    fc = json.load(open(os.path.join(F, 'manifest_cache.json')))
    kc = json.load(open(os.path.join(K, 'manifest_cache.json')))
    ksplits = np.load(os.path.join(K, 'splits.npy'))
    ex = np.where(ksplits == 'extra_train')[0]
    koff = np.load(os.path.join(K, 'offsets.npy'))
    kleng = np.load(os.path.join(K, 'lengths.npy'))
    kflat = np.memmap(os.path.join(K, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(kc['total_frames'], 80))
    fflat = np.memmap(os.path.join(F, 'logmel_flat.dat'), dtype=np.float16, mode='r', shape=(fc['total_frames'], 80))
    foff = np.load(os.path.join(F, 'offsets.npy'))
    fleng = np.load(os.path.join(F, 'lengths.npy'))
    total_frames = fc['total_frames'] + int(kleng[ex].sum())
    outflat = np.memmap(os.path.join(OUT, 'logmel_flat.dat'), dtype=np.float16, mode='w+', shape=(total_frames, 80))
    # copy FLEURS flat in chunks
    chunk = 2_000_000
    for s in range(0, fc['total_frames'], chunk):
        e = min(s + chunk, fc['total_frames'])
        outflat[s:e] = fflat[s:e]
    outoff = [foff]; outleng = [fleng]; pos = fc['total_frames']
    ko = []
    for idx in ex:
        ko.append(pos); t = int(kleng[idx])
        outflat[pos:pos + t] = kflat[koff[idx]:koff[idx] + t]
        pos += t
    outflat.flush(); del outflat, fflat, kflat
    outoff.append(np.array(ko, dtype=np.int64)); outleng.append(kleng[ex])
    np.save(os.path.join(OUT, 'offsets.npy'), np.concatenate(outoff))
    np.save(os.path.join(OUT, 'lengths.npy'), np.concatenate(outleng))
    for key in ['labels', 'langs', 'rec_ids']:
        np.save(os.path.join(OUT, key + '.npy'), np.concatenate([np.load(os.path.join(F, key + '.npy')), np.load(os.path.join(K, key + '.npy'))[ex]]))
    np.save(os.path.join(OUT, 'splits.npy'), np.concatenate([np.load(os.path.join(F, 'splits.npy')), ksplits[ex]]))
    np.save(os.path.join(OUT, 'durations.npy'), np.concatenate([np.load(os.path.join(F, 'durations.npy')), np.load(os.path.join(K, 'durations.npy'))[ex]]))
    cfg = {'n': len(outleng[0]) + len(outleng[1]), 'total_frames': total_frames,
           'fleurs_n': fc['n'], 'kathbath_extra_n': int(len(ex)),
           'kathbath_extra_hours': round(float(np.load(os.path.join(K, 'durations.npy'))[ex].sum())/3600, 3),
           'note': 'FLEURS official train/val/test + Kathbath extra_train only; Kathbath fresh_eval held out separately.'}
    json.dump(cfg, open(done, 'w', encoding='utf-8'), indent=2)
    print('DONE', cfg, 'free_GB', round(shutil.disk_usage(ROOT).free/1e9, 2), flush=True)

if __name__ == '__main__':
    main()
