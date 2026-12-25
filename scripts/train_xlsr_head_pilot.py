"""Fast focused pilot: frozen XLS-R layer-12 cached features + 5-class MLP head.
No pretrained weights modified; does not overwrite any previous experiment.
Selects checkpoint by validation macro-F1. Reports per-epoch metrics.
"""
import os, json, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, balanced_accuracy_score, confusion_matrix

ROOT = r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
OLD = r"C:\Users\PowerX\Desktop\Indian_Spoken_Language_ID"
FD = os.path.join(OLD, "data", "xlsr_features")
OUT = os.path.join(ROOT, "results", "improved", "xlsr_head_pilot")
os.makedirs(OUT, exist_ok=True)
LANGS = ['Kannada', 'Hindi', 'Tamil', 'Telugu', 'Marathi']

Xtr = np.load(os.path.join(FD, "xlsr_train_layer12_pooled.npy"), mmap_mode="r")
Xva = np.load(os.path.join(FD, "xlsr_validation_layer12_pooled.npy"), mmap_mode="r")
Xte = np.load(os.path.join(FD, "xlsr_test_layer12_pooled.npy"), mmap_mode="r")
ytr = np.load(os.path.join(FD, "xlsr_train_labels.npy"))
yva = np.load(os.path.join(FD, "xlsr_validation_labels.npy"))
yte = np.load(os.path.join(FD, "xlsr_test_labels.npy"))

mean = Xtr.astype(np.float64).mean(axis=0).astype(np.float32)
std = Xtr.astype(np.float64).std(axis=0).astype(np.float32)
std[std < 1e-6] = 1e-6
np.savez(os.path.join(OUT, "feature_stats.npz"), mean=mean, std=std)

def norm(X):
    return ((np.asarray(X, dtype=np.float32) - mean) / std).astype(np.float32)

class Head(nn.Module):
    def __init__(self, d=1024, hid=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid, 5))
    def forward(self, x):
        return self.net(x)

device = "cuda" if torch.cuda.is_available() else "cpu"
counts = np.bincount(ytr, minlength=5)
weights = torch.tensor([len(ytr)/(5*max(1,int(c))) for c in counts], dtype=torch.float32, device=device)

@torch.no_grad()
def evaluate(model, X, y):
    model.eval()
    logits = []
    for i in range(0, len(X), 256):
        xb = torch.from_numpy(norm(X[i:i+256])).to(device)
        logits.append(model(xb).float().cpu().numpy())
    logits = np.concatenate(logits)
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    pred = probs.argmax(1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(5)), average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_precision": float(p),
            "macro_recall": float(r), "macro_f1": float(f1),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "per_language_recall": {LANGS[i]: float(np.mean((y == i) & (pred == i)) / max(1, np.sum(y == i))) for i in range(5)},
            "confusion_matrix": confusion_matrix(y, pred, labels=list(range(5))).tolist(),
            "probs": probs}

def run_phase(tag, inds_tr, max_epochs=25, patience=5, lr=1e-3):
    torch.manual_seed(42); np.random.seed(42)
    model = Head().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=weights)
    Xtr_sub = np.asarray(Xtr[inds_tr])
    ytr_sub = ytr[inds_tr]
    history = []; best_f1 = -1; best_state = None; no_imp = 0
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(len(inds_tr))
        tot = 0.0; nb = 0
        for i in range(0, len(perm), 128):
            bi = perm[i:i+128]
            xb = torch.from_numpy(norm(Xtr_sub[bi])).to(device)
            yb = torch.tensor(ytr_sub[bi], dtype=torch.long, device=device)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        val = evaluate(model, Xva, yva)
        history.append({"epoch": ep, "train_loss": tot/max(nb,1), **{k:v for k,v in val.items() if k != 'probs'}})
        print(tag, "ep", ep, "loss", round(tot/max(nb,1),4), "val_acc", round(val['accuracy'],4), "val_f1", round(val['macro_f1'],4), "sec", round(time.time()-t0,1), flush=True)
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; no_imp = 0
            torch.save({"state_dict": best_state, "epoch": ep, "best_macro_f1": best_f1,
                        "labels": LANGS, "feature": "XLS-R-300m frozen layer12 pooled 1024",
                        "feature_stats": "feature_stats.npz"}, os.path.join(OUT, f"best_{tag}.pt"))
        else:
            no_imp += 1
        if no_imp >= patience:
            print(tag, "early stop", ep, flush=True); break
    model.load_state_dict(best_state)
    val = evaluate(model, Xva, yva)
    test = evaluate(model, Xte, yte)
    return {"tag": tag, "history": history, "best_val_macro_f1": best_f1,
            "val": {k:v for k,v in val.items() if k != 'probs'},
            "test": {k:v for k,v in test.items() if k != 'probs'},
            "train_samples": len(inds_tr), "seconds": round(time.time()-t0,1)}

# stratified pilot: 400 samples per class = 2000
pilot_idx = np.concatenate([np.where(ytr == c)[0][:400] for c in range(5)])
pilot = run_phase("pilot_2000", pilot_idx, max_epochs=12, patience=4, lr=1e-3)
# full training if pilot shows learning above chance
if pilot["best_val_macro_f1"] > 0.25:
    full = run_phase("full_12341", np.arange(len(ytr)), max_epochs=25, patience=5, lr=1e-3)
else:
    full = {"skipped": "pilot did not learn meaningfully"}
out = {"model": "Frozen facebook/wav2vec2-xls-r-300m layer-12 pooled features + 5-class MLP head (trained on FLEURS train)",
       "note": "Pretrained speech representation; NOT from scratch. Existing cached features reused.",
       "train_counts": counts.tolist(), "pilot": pilot, "full": full}
json.dump(out, open(os.path.join(OUT, "results.json"), "w", encoding="utf-8"), indent=2)
print("DONE", json.dumps({"pilot_best_val_f1": pilot["best_val_macro_f1"],
                          "full_best_val_f1": full.get("best_val_macro_f1"),
                          "full_test_acc": full.get("test", {}).get("accuracy")}, ensure_ascii=False), flush=True)
