"""Run the baseline model experiments (E1-E5).

Usage: python scripts/train_model.py --max-epochs 15 [--smoke]
"""
import argparse
import json
import os
import sys

ROOT = r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, ROOT)

from training import train_experiment  # noqa: E402

FEATURE_NPZ = os.path.join(ROOT, 'data', 'features', 'fleurs_features.npz')

EXPERIMENTS = {
    'mlp': {
        'model': 'mlp',
        'cfg': {'input_dim': 80, 'feature_key': 'mfcc'},
    },
    'basic_cnn': {
        'model': 'basic_cnn',
        'cfg': {'n_mels': 128, 'n_time': 29, 'filters': [32, 64, 128],
                'feature_key': 'logmel'},
    },
    'deep_cnn': {
        'model': 'deep_cnn',
        'cfg': {'n_mels': 128, 'n_time': 29,
                'filters': [32, 64, 128, 256, 256],
                'feature_key': 'logmel'},
    },
    'cnn_bilstm': {
        'model': 'cnn_bilstm',
        'cfg': {'n_mels': 128, 'n_time': 29, 'filters': [32, 64],
                'lstm_hidden': 128, 'lstm_layers': 1,
                'feature_key': 'logmel'},
    },
    'cnn_bilstm_attention': {
        'model': 'cnn_bilstm_attention',
        'cfg': {'n_mels': 128, 'n_time': 29, 'filters': [32, 64],
                'lstm_hidden': 128, 'lstm_layers': 1,
                'feature_key': 'logmel'},
    },
}


def load_config():
    with open(os.path.join(ROOT, 'configs', 'config.json')) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-epochs', type=int, default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    cfg = load_config()
    max_epochs = args.max_epochs or cfg['max_epochs']
    patience = cfg['patience']
    smoke = args.smoke

    for name, spec in EXPERIMENTS.items():
        full_cfg = dict(cfg)
        full_cfg.update(spec['cfg'])
        out_dir = os.path.join(ROOT, 'experiments', name)
        print('=== training', name, '===')
        res = train_experiment(name, spec['model'], full_cfg, FEATURE_NPZ,
                                out_dir, max_epochs=max_epochs,
                                patience=patience, smoke=smoke, resume=args.resume)
        # save history
        import json as _json
        with open(os.path.join(out_dir, 'history.json'), 'w') as _f:
            _json.dump(res, _f, indent=2, default=str)
        print(name, 'best val macro F1:', res['best_metric'])


if __name__ == '__main__':
    main()
