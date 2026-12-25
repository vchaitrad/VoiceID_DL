"""Generate training curves from history.json files."""
import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=r'C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch'
EXPS=['mlp','basic_cnn','deep_cnn','cnn_bilstm','cnn_bilstm_attention']
out=os.path.join(ROOT,'results','graphs')
os.makedirs(out,exist_ok=True)

for name in EXPS:
    hp=os.path.join(ROOT,'experiments',name,'history.json')
    if not os.path.exists(hp): continue
    h=json.load(open(hp))['history']
    epochs=[x['epoch'] for x in h]
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(epochs,[x['train_loss'] for x in h],label='train_loss')
    ax.plot(epochs,[x['val_loss'] for x in h],label='val_loss')
    ax.set_title(f'{name} loss'); ax.set_xlabel('epoch'); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out,f'{name}_loss.png'),dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(epochs,[x['val_acc'] for x in h],label='val_acc')
    ax.plot(epochs,[x['val_macro_f1'] for x in h],label='val_macro_f1')
    ax.set_title(f'{name} val metrics'); ax.set_xlabel('epoch'); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out,f'{name}_val_metrics.png'),dpi=150); plt.close(fig)
print('plots done')
