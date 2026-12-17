"""Create controlled data with PyTorch telemetry closer to Deep4ge's callback.

The logger follows documented callback semantics where feasible (including its
0.9 per-epoch LR adjustment and tensor-wise gradient summaries), but remains an
independent PyTorch implementation and is NOT certified equivalent to Keras.
All mutations describe configuration changes, not verified real incidents.
Only train/development input datasets are permitted; no holdout is opened.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.modeldoctor.telemetry.fault_data import CURVES,DYNAMIC_FEATURES,OUTPUT_COLUMNS,input_hash,log_to_input
from research.experiments.generate_expanded_uci_runs import load_data

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/telemetry_aligned_50_v1'
PARTS={'train':('banknote','ionosphere'),'validation':('seeds',)}
MUTATIONS={
    'baseline':('no_injected_fault',None,None),
    'hidden_sigmoid':('activation_fault','hidden_activation','sigmoid'),
    'hidden_tanh':('activation_fault','hidden_activation','tanh'),
    'hidden_linear':('activation_fault','hidden_activation','identity'),
    'high_learning_rate':('hyperparameter_fault','learning_rate',.3),
    'layer_bottleneck':('layer_fault','width',2),
    'loss_l1':('loss_fault','loss','l1_logits'),
    'skip_optimizer':('optimization_fault','optimizer_step',False),
    'zero_initialization':('weight_fault','initialization','zeros'),
    'excessive_dropout':('regularization_fault','dropout',.9),
}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def config(dataset,kind,mutation):
    base={'dataset':dataset,'kind':kind,'architecture':'FNN' if kind=='dense' else 'RNN',
          'width':24,'hidden_activation':'relu','learning_rate':.01,'loss':'cross_entropy',
          'optimizer_step':True,'initialization':'default','dropout':.1}
    label,key,value=MUTATIONS[mutation];current=dict(base)
    if key is not None:current[key]=value
    return base,current,label


class SmallNet(nn.Module):
    def __init__(self,inputs,classes,conf):
        super().__init__();width=conf['width'];self.kind=conf['kind'];self.activation=conf['hidden_activation']
        if self.kind=='recurrent':self.recurrent=nn.GRU(1,width,batch_first=True);hidden=width
        elif self.kind=='dense':hidden=inputs
        else:raise ValueError('Unknown architecture')
        self.hidden=nn.Linear(hidden,width);self.dropout=nn.Dropout(conf['dropout']);self.head=nn.Linear(width,classes)
        if conf['initialization']=='zeros':
            with torch.no_grad():
                for p in self.parameters():p.zero_()
        self.observed=[]

    def forward(self,x):
        if self.kind=='recurrent':x,_=self.recurrent(x.unsqueeze(-1));x=x[:,-1,:]
        x=self.hidden(x)
        if self.activation=='relu':x=torch.relu(x)
        elif self.activation=='sigmoid':x=torch.sigmoid(x)
        elif self.activation=='tanh':x=torch.tanh(x)
        elif self.activation!='identity':raise ValueError('Unknown activation')
        hidden=x.detach();out=self.head(self.dropout(x));self.observed=[(self.activation,hidden),('linear',out.detach())]
        return out


def objective(out,y,conf):
    return F.l1_loss(out,F.one_hot(y,out.shape[1]).to(out.dtype)) if conf['loss']=='l1_logits' else F.cross_entropy(out,y)


def probe_gradients(model,tx,ty,conf,seed):
    order=torch.randperm(len(tx),generator=torch.Generator().manual_seed(seed));parts=[]
    for batch in range(3):
        idx=order[(batch*64)%len(tx):min((batch*64)%len(tx)+64,len(tx))]
        out=model(tx[idx]);loss=objective(out,ty[idx],conf)
        grads=torch.autograd.grad(loss,tuple(model.parameters()),allow_unused=False)
        parts.append([g.detach() for g in grads])
    return [torch.stack([p[i] for p in parts]).mean(0) for i in range(len(parts[0]))]


def measured(model,optimizer,tx,ty,conf,metrics,previous,batch_grads):
    weights=torch.cat([p.detach().flatten() for p in model.parameters()]);first=batch_grads[0]
    average=[torch.stack([batch[i] for batch in batch_grads]).mean(0) for i in range(len(first))]
    norms=torch.stack([g.norm() for g in average]);first_flat=torch.cat([g.flatten() for g in first])
    last=batch_grads[-1];mean_grad=float(np.mean([g.mean().item() for g in last]));std_grad=float(np.mean([g.std(unbiased=False).item() for g in last]))
    with torch.no_grad():
        model.eval();model(tx[:64]);activations=model.observed
        means=[v.mean().item() for _,v in activations];stds=[v.std(unbiased=False).item() for _,v in activations]
        relu=[v.flatten() for kind,v in activations if kind=='relu']
        saturation=[v.flatten() for kind,v in activations if kind in ('sigmoid','tanh')]
    mean_weight=weights.mean().item();std_weight=weights.std(unbiased=False).item()
    # The source callback mutates optimizer LR and then logs the adjusted value.
    for group in optimizer.param_groups:group['lr']*=.9
    values={'large_weight_count':int((weights.abs()>10).sum()),
        'acc_gap_too_big':int(abs(metrics['train_acc']-metrics['val_acc'])>.1),
        'loss_oscillation':int(previous is not None and abs(previous['train_loss']-metrics['train_loss'])>.01),
        'dying_relu':int(bool(relu) and (torch.cat(relu)<=0).float().mean().item()>.7),
        'gradient_vanish':int(first_flat.abs().mean().item()<1e-4),
        'gradient_explode':int(first_flat.abs().max().item()>70),
        'decrease_acc_count':int(not (previous['train_acc']>metrics['train_acc'])) if previous is not None else 1,
        'increase_loss_count':int(not (previous['train_loss']<metrics['train_loss'])) if previous is not None else 1,
        'cons_mean_weight_count':int(previous['mean_weight']==mean_weight) if previous is not None else 1,
        'cons_std_weight_count':int(previous['std_weight']==std_weight) if previous is not None else 1,
        'nan_weight_count':int(torch.isnan(weights).sum()),'nan_gradients_count':int(torch.isnan(first_flat).sum()),
        'saturated_activation':int(bool(saturation) and (torch.cat(saturation).abs()>=5).float().mean().item()>.5),
        'mean_gradient':norms.mean().item(),'gradient_std':norms.std(unbiased=False).item(),
        'gradient_max':norms.max().item(),'gradient_min':norms.min().item(),'gradient_median':norms.median().item(),
        'adjusted_lr':optimizer.param_groups[0]['lr'],
        'mean_activation':float(np.mean(means)),'std_activation':float(np.mean(stds)),
        'mean_grad':mean_grad,'std_grad':std_grad}
    if set(values)!=set(DYNAMIC_FEATURES) or not all(math.isfinite(float(v)) for v in values.values()):
        raise ValueError('Invalid measured signal')
    return values,{**metrics,'mean_weight':mean_weight,'std_weight':std_weight}


def collect(dataset,kind,seed,mutation,epochs):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    tx,ty,vx,vy,data=load_data(dataset,seed)
    tx,ty=tx[:256],ty[:256]
    if len(set(ty.tolist()))<2:raise ValueError('Training sample lost a class')
    base,conf,label=config(dataset,kind,mutation);model=SmallNet(tx.shape[1],len(data['class_names']),conf)
    optimizer=torch.optim.Adam(model.parameters(),lr=conf['learning_rate']);previous=None;history=[]
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(tx),generator=torch.Generator().manual_seed(seed*1000+epoch))
        batch_grads=[];sum_loss=0.;correct=0;count=0
        for batch,start in enumerate(range(0,len(tx),64)):
            idx=order[start:start+64];optimizer.zero_grad(set_to_none=True);prediction=model(tx[idx]);loss=objective(prediction,ty[idx],conf)
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            sum_loss+=loss.item()*len(idx);correct+=int((prediction.argmax(1)==ty[idx]).sum());count+=len(idx)
            loss.backward()
            if conf['optimizer_step']:optimizer.step()
            batch_grads.append(probe_gradients(model,tx,ty,conf,seed*100000+epoch*100+batch))
        model.eval()
        with torch.no_grad():
            val_pred=model(vx);metrics={'train_loss':sum_loss/count,'train_acc':correct/count,
                'val_loss':objective(val_pred,vy,conf).item(),'val_acc':(val_pred.argmax(1)==vy).float().mean().item()}
        signals,previous=measured(model,optimizer,tx,ty,conf,metrics,previous,batch_grads)
        history.append({'epoch':epoch,**metrics,**signals})
    return history,{'dataset':dataset,'program':f'{dataset}_{kind}','seed':seed,'injection':mutation,
                    'diagnosis':label,'baseline_config':base,'run_config':conf,
                    'changed_config_keys':[k for k in base if base[k]!=conf[k]],
                    'data_provenance':data,'actual_train_size':len(tx),'last_metrics':metrics}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--part',choices=PARTS,required=True)
    parser.add_argument('--epochs',type=int,default=50);args=parser.parse_args()
    if not 2<=args.epochs<=50:parser.error('Use 2–50 epochs')
    directory=OUT/args.part
    if directory.exists():raise FileExistsError(directory)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    (directory/'raw').mkdir(parents=True);start=time.perf_counter();rows=[];records=[]
    for dataset in PARTS[args.part]:
      for kind in ('dense','recurrent'):
       for seed in (17,53):
        for mutation in MUTATIONS:
            history,record=collect(dataset,kind,seed,mutation,args.epochs)
            name=f'{dataset}__{kind}__{seed}__{mutation}';path=directory/'raw'/f'{name}.csv'
            with path.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=('epoch',*CURVES,*DYNAMIC_FEATURES));w.writeheader();w.writerows(history)
            observed=log_to_input(history,record['run_config']['architecture'])
            row={'example_id':f'aligned_50_v1_{name}','source':'telemetry_aligned_50_v1',
                'source_group':f'aligned_50_{args.part}_generated_family_v1','source_file':f'raw/{name}.csv',
                'source_sha256':sha(path),'split':args.part,**observed,'diagnosis':record['diagnosis']}
            row['input_sha256']=input_hash(row)
            record.update(example_id=row['example_id'],input_sha256=row['input_sha256'],source_sha256=row['source_sha256'],source_file=row['source_file'])
            rows.append(row);records.append(record)
            if len(rows)%10==0:print(f'{args.part}: {len(rows)} runs; {name}',flush=True)
    csv_path=directory/f'modeldoctor_{args.part}.csv'
    with csv_path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=OUTPUT_COLUMNS);w.writeheader();w.writerows(rows)
    baseline=[r['last_metrics']['val_acc'] for r in records if r['injection']=='baseline']
    info={'part':args.part,'datasets':list(PARTS[args.part]),'examples':len(rows),'epochs':args.epochs,
          'category_counts':dict(Counter(r['diagnosis'] for r in rows)),
          'baseline_min_validation_accuracy':min(baseline),'records':records,'csv_sha256':sha(csv_path),
          'source_sha256':sha(Path(__file__)),'data_loader_sha256':sha(ROOT/'research/experiments/generate_expanded_uci_runs.py'),
          'seconds':time.perf_counter()-start,'heldout_test_opened':False,
          'telemetry_note':'PyTorch approximation of documented Deep4ge TensorFlow callback, including .9 epoch LR decay and tensor-wise gradients; not proven equivalent.',
          'label_note':'Controlled single-configuration mutations, not confirmed real-world bugs or necessarily harmful changes.',
          'group_note':'All generated training examples are one correlated family despite multiple datasets/programs.'}
    (directory/'manifest.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:info[k] for k in ('part','examples','category_counts','baseline_min_validation_accuracy','seconds')},indent=2),flush=True)


if __name__=='__main__':main()
