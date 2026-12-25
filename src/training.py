"""Training loop with checkpointing, resume, early stopping, LR
scheduling and gradient clipping. All models are initialized with
random weights (no pretrained encoders).
"""
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

LANGUAGES = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']


def build_model(name, cfg):
    """Instantiate a model from its module."""
    import importlib
    if name == 'mlp':
        mod = importlib.import_module('models.mlp')
        return mod.MLPModel(input_dim=cfg['input_dim'],
                            hidden1=cfg.get('hidden1', 256),
                            hidden2=cfg.get('hidden2', 128),
                            num_classes=cfg['num_classes'],
                            dropout=cfg.get('dropout', 0.3))
    if name == 'basic_cnn':
        mod = importlib.import_module('models.basic_cnn')
        return mod.BasicCNN(n_mels=cfg['n_mels'], n_time=cfg['n_time'],
                            filters=tuple(cfg['filters']),
                            num_classes=cfg['num_classes'],
                            dropout=cfg.get('dropout', 0.3))
    if name == 'deep_cnn':
        mod = importlib.import_module('models.deep_cnn')
        return mod.DeepCNN(n_mels=cfg['n_mels'], n_time=cfg['n_time'],
                           filters=tuple(cfg['filters']),
                           num_classes=cfg['num_classes'],
                           dropout=cfg.get('dropout', 0.3))
    if name == 'cnn_bilstm':
        mod = importlib.import_module('models.cnn_bilstm')
        return mod.CNNBiLSTM(n_mels=cfg['n_mels'], n_time=cfg['n_time'],
                              filters=tuple(cfg['filters']),
                              lstm_hidden=cfg.get('lstm_hidden', 128),
                              lstm_layers=cfg.get('lstm_layers', 1),
                              num_classes=cfg['num_classes'],
                              dropout=cfg.get('dropout', 0.3))
    if name == 'cnn_bilstm_attention':
        mod = importlib.import_module('models.cnn_bilstm_attention')
        return mod.CNNBiLSTAttention(n_mels=cfg['n_mels'], n_time=cfg['n_time'],
                                      filters=tuple(cfg['filters']),
                                      lstm_hidden=cfg.get('lstm_hidden', 128),
                                      lstm_layers=cfg.get('lstm_layers', 1),
                                      num_classes=cfg['num_classes'],
                                      dropout=cfg.get('dropout', 0.3))
    raise ValueError('unknown model ' + name)


def accuracy(y_true, y_pred):
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def macro_f1(y_true, y_pred, num_classes=5):
    f1s = []
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


class MemmapDataset(torch.utils.data.Dataset):
    def __init__(self, feats, labels, indices, augment=False):
        self.feats = feats
        self.labels = labels
        self.indices = indices
        self.augment = augment
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        idx = self.indices[i]
        x = np.asarray(self.feats[idx]).copy().astype(np.float32)
        if self.augment:
            import random
            if random.random() < 0.5:
                x = x * random.uniform(0.8, 1.2)
            if random.random() < 0.3:
                x = x + np.random.normal(0, 0.01, size=x.shape).astype(np.float32)
            if x.ndim == 2:
                if random.random() < 0.3:
                    t = x.shape[1]; w = random.randint(5, min(30, max(6, t//10))); s0 = random.randint(0, max(0,t-w)); x[:, s0:s0+w] = 0
                if random.random() < 0.3:
                    f = x.shape[0]; w = random.randint(4, min(16, max(5, f//8))); s0 = random.randint(0, max(0,f-w)); x[s0:s0+w, :] = 0
        y = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return torch.from_numpy(x), y


def _load_feature_array(z, npz_path, key):
    if key in z.files:
        arr = z[key]
        # if it's a path string (memmap format)
        if arr.ndim == 0:
            path = str(arr)
            if not os.path.isabs(path):
                path = os.path.join(os.path.dirname(npz_path), path)
            return np.load(path, mmap_mode='r')
        return arr
    # try separate npy
    path = os.path.join(os.path.dirname(npz_path), key + '.npy')
    if os.path.exists(path):
        return np.load(path, mmap_mode='r')
    raise KeyError(key)


def load_data(npz_path, feature_key='logmel'):
    z = np.load(npz_path, allow_pickle=True)
    labels = np.array([LANGUAGES.index(l) for l in z['langs']])
    feats = _load_feature_array(z, npz_path, feature_key)
    splits = np.array(z['splits'])
    train_idx = np.where(splits == 'train')[0]
    val_idx = np.where(splits == 'validation')[0]
    test_idx = np.where(splits == 'test')[0]
    return (feats, labels, train_idx, val_idx, test_idx)


def _make_optimizer(model, cfg):
    opt_name = cfg.get('optimizer', 'adam')
    if opt_name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=cfg.get('lr', cfg.get('learning_rate', 0.001)))
    if opt_name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=cfg.get('lr', cfg.get('learning_rate', 0.001)),
                                  weight_decay=cfg.get('weight_decay', 0.0))
    if opt_name == 'sgd':
        return torch.optim.SGD(model.parameters(), lr=cfg.get('lr', cfg.get('learning_rate', 0.001)),
                                momentum=0.9)
    raise ValueError('unknown optimizer ' + opt_name)


def _make_scheduler(optimizer, cfg, max_epochs):
    if cfg.get('scheduler', 'reduce_lr') == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs)
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2)


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_experiment(exp_name, model_name, cfg, feature_npz,
                     out_dir, max_epochs=50, patience=7, resume=False,
                     smoke=False):
    """Train one model.

    cfg keys: lr, batch_size, optimizer, scheduler, dropout, weight_decay,
    clip_grad, n_mels, n_time, input_dim, num_classes, feature_key.
    """
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)

    feats, labels, train_idx, val_idx, test_idx = load_data(
        feature_npz, feature_key=cfg['feature_key'])
    if smoke:
        train_idx = train_idx[:max(64, min(len(train_idx), 128))]
        val_idx = val_idx[:max(16, min(len(val_idx), 32))]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(model_name, cfg)
    model.to(device)
    optimizer = _make_optimizer(model, cfg)
    scheduler = _make_scheduler(optimizer, cfg, max_epochs)
    use_amp = bool(cfg.get('use_amp', True)) and device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None

    train_ds = MemmapDataset(feats, labels, train_idx, augment=bool(cfg.get('augment', False)))
    val_ds = MemmapDataset(feats, labels, val_idx, augment=False)
    sampler = None
    shuffle = True
    class_weights = None
    if cfg.get('balanced_sampling'):
        from collections import Counter
        train_labels = [int(labels[i]) for i in train_idx]
        counts = Counter(train_labels)
        weights = [1.0/counts[y] for y in train_labels]
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False
    if cfg.get('class_weighted_loss'):
        from collections import Counter
        train_labels = [int(labels[i]) for i in train_idx]
        counts = Counter(train_labels)
        total = sum(counts.values())
        class_weights = torch.tensor([total/(len(counts)*counts.get(i,1)) for i in range(cfg.get('num_classes',5))], dtype=torch.float32).to(device)
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=shuffle, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=max(1, cfg['batch_size'] // 2), shuffle=False)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

    log_path = os.path.join(out_dir, 'train_log.txt')
    best_metric = -1.0
    best_state = None
    no_improve = 0
    start_epoch = 0
    if resume:
        latest_path = os.path.join(ckpt_dir, 'latest_checkpoint.pt')
        if os.path.exists(latest_path):
            state = torch.load(latest_path, map_location='cpu')
            model.load_state_dict(state['model_state_dict'])
            start_epoch = int(state.get('epoch', 0))
            optimizer.load_state_dict(state['optimizer_state_dict'])
            print('resumed from epoch', start_epoch)

    history = []
    epoch = start_epoch
    import time as _time
    while epoch < max_epochs:
        t0=_time.time()
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast('cuda', enabled=True):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('clip_grad', 1.0))
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                loss = nn.CrossEntropyLoss()(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('clip_grad', 1.0))
                optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)
        epoch += 1
        epoch_time = _time.time()-t0
        gpu_mem_mb = (torch.cuda.max_memory_allocated()/1024/1024) if torch.cuda.is_available() else None

        # validation
        model.eval()
        val_loss_sum = 0.0
        preds = []
        trues = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = nn.CrossEntropyLoss()(logits, yb)
                val_loss_sum += loss.item() * len(yb)
                preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
                trues.extend(yb.cpu().numpy().tolist())
        val_loss = val_loss_sum / max(len(trues), 1)
        val_acc = accuracy(trues, preds)
        val_f1 = macro_f1(trues, preds)

        # macro precision/recall
        from sklearn.metrics import precision_score, recall_score
        val_prec = float(precision_score(trues, preds, average='macro', zero_division=0))
        val_rec = float(recall_score(trues, preds, average='macro', zero_division=0))
        lr_now = optimizer.param_groups[0]['lr']
        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'val_loss': val_loss, 'val_acc': val_acc,
                        'val_macro_f1': val_f1, 'val_macro_precision': val_prec,
                        'val_macro_recall': val_rec, 'lr': lr_now,
                        'epoch_time_sec': epoch_time, 'gpu_mem_mb': gpu_mem_mb})
        with open(log_path, 'a') as f:
            f.write('epoch %d train_loss %.4f val_loss %.4f val_acc %.4f val_macro_f1 %.4f val_macro_precision %.4f val_macro_recall %.4f lr %.6g time_s %.1f gpu_mb %s\n'
                    % (epoch, train_loss, val_loss, val_acc, val_f1, val_prec, val_rec, lr_now, epoch_time, str(gpu_mem_mb)))

        if cfg.get('scheduler', 'reduce_lr') == 'cosine':
            scheduler.step()
        else:
            try:
                scheduler.step(val_loss)
            except TypeError:
                scheduler.step()

        if val_f1 > best_metric:
            best_metric = val_f1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            torch.save({'epoch': epoch, 'model_state_dict': best_state,
                         'best_metric': best_metric},
                        os.path.join(ckpt_dir, 'best_checkpoint.pt'))
            no_improve = 0
        else:
            no_improve += 1
        torch.save({'epoch': epoch,
                     'model_state_dict': {k: v.detach().cpu().clone()
                                           for k, v in model.state_dict().items()},
                     'optimizer_state_dict': optimizer.state_dict()},
                    os.path.join(ckpt_dir, 'latest_checkpoint.pt'))
        if no_improve >= patience:
            print('early stopping at epoch', epoch)
            break

    return {'model_name': model_name, 'best_metric': best_metric,
            'history': history, 'checkpoint_dir': ckpt_dir,
            'log_path': log_path}
