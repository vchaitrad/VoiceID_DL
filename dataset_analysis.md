# VoiceID Dataset Analysis (corrected)

Source: google/fleurs (configs: kn_in, hi_in, ta_in, te_in, mr_in)
Official train/validation/test splits preserved.

## Summary
- Total manifest records (distinct audio recordings): 17413
- Valid recordings (decoded): 17413
- Rejected/corrupted: 0
- Total audio duration: 61.159 hours
- Sample rate: {'16000': 17413}

## Samples per language
- Kannada: 3489
- Hindi: 2777
- Tamil: 3335
- Telugu: 3085
- Marathi: 4727

## Split counts (per language)
- Kannada: train 2283, val 368, test 838
- Hindi: train 2120, val 239, test 418
- Tamil: train 2367, val 377, test 591
- Telugu: train 2302, val 311, test 472
- Marathi: train 3269, val 443, test 1015

## Duration
- min/mean/median/max (sec): 0.82/12.644/12.0/69.72

## Quality (sampled 500 files)
- mean RMS: 0.0428
- mean silence ratio (|x|<1e-4): 0.06085
- mean clipping ratio: 1e-05

## Deduplication note
- Initial extraction deduped by utterance ID only, which incorrectly collapsed distinct recordings (same utterance recorded by different speakers/files). This was detected and fixed.
- Corrected unique key: (language, split, audio basename). Result: 17,413 distinct audio recordings (all parquet rows with valid audio bytes).
