"""Optuna tuning for top 2 architectures (uses validation macro-F1 only)."""
import os, json, copy
import optuna
ROOT=r"C:\Users\PowerX\Documents\Default Project\VoiceID_From_Scratch"
import sys
sys.path.insert(0, os.path.join(ROOT,'src'))
from training import train_experiment

FEATURE_NPZ=os.path.join(ROOT,'data','features','fleurs_features.npz')
base=json.load(open(os.path.join(ROOT,'configs','config.json')))

def objective_deepcnn(trial):
    cfg=base.copy()
    cfg.update({'n_mels':128,'n_time':497,'feature_key':'logmel'})
    cfg['lr']=trial.suggest_float('lr',1e-4,2e-3,log=True)
    cfg['dropout']=trial.suggest_float('dropout',0.2,0.5)
    cfg['weight_decay']=trial.suggest_float('weight_decay',1e-5,1e-2,log=True)
    cfg['batch_size']=trial.suggest_categorical('batch_size',[16,32])
    n_blocks=trial.suggest_int('n_blocks',3,5)
    base_filters=trial.suggest_categorical('base_filters',[32,48])
    cfg['filters']=[base_filters*(2**i) for i in range(n_blocks)]
    out=os.path.join(ROOT,'experiments','optuna','deep_cnn',f'trial_{trial.number}')
    res=train_experiment(f'deep_cnn_opt_{trial.number}','deep_cnn',cfg,FEATURE_NPZ,out,max_epochs=15,patience=4,resume=False,smoke=False)
    return float(res['best_metric'])

def objective_cnn_bilstm_attn(trial):
    cfg=base.copy()
    cfg.update({'n_mels':128,'n_time':497,'feature_key':'logmel','filters':[32,64]})
    cfg['lr']=trial.suggest_float('lr',1e-4,2e-3,log=True)
    cfg['dropout']=trial.suggest_float('dropout',0.2,0.5)
    cfg['weight_decay']=trial.suggest_float('weight_decay',1e-5,1e-2,log=True)
    cfg['batch_size']=trial.suggest_categorical('batch_size',[16,32])
    cfg['lstm_hidden']=trial.suggest_categorical('lstm_hidden',[64,128,192])
    cfg['lstm_layers']=trial.suggest_int('lstm_layers',1,2)
    out=os.path.join(ROOT,'experiments','optuna','cnn_bilstm_attention',f'trial_{trial.number}')
    res=train_experiment(f'cnn_bilstm_attn_opt_{trial.number}','cnn_bilstm_attention',cfg,FEATURE_NPZ,out,max_epochs=15,patience=4,resume=False,smoke=False)
    return float(res['best_metric'])

if __name__=='__main__':
    os.makedirs(os.path.join(ROOT,'results','metrics'),exist_ok=True)
    study1=optuna.create_study(direction='maximize', study_name='deep_cnn_tuning')
    study1.optimize(objective_deepcnn, n_trials=8)
    study2=optuna.create_study(direction='maximize', study_name='cnn_bilstm_attention_tuning')
    study2.optimize(objective_cnn_bilstm_attn, n_trials=8)
    out={'deep_cnn_best':study1.best_params,'deep_cnn_best_value':study1.best_value,
         'cnn_bilstm_attention_best':study2.best_params,'cnn_bilstm_attention_best_value':study2.best_value}
    with open(os.path.join(ROOT,'results','metrics','optuna_results.json'),'w') as f: json.dump(out,f,indent=2)
    print(out)
