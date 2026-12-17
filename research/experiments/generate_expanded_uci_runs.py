"""Collect controlled measured traces on new UCI inputs, with a reserved dataset.

Only project-owned model programs execute. Training and development dataset
families are declared in advance. The reserved Sonar archive is never read by
this generator and must not be used before a model and evaluation are frozen.
These are mutation labels, not observed real-world incidents or proven causes.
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

from src.modeldoctor.telemetry.fault_data import CURVES,DYNAMIC_FEATURES,OUTPUT_COLUMNS,input_hash,log_to_input
from research.experiments.generate_uci_fault_benchmark import INJECTIONS,UCIModel,configs,objective,telemetry

ROOT=Path(__file__).resolve().parents[2]
INPUT=ROOT/'data/uci_expanded_inputs_v1'
OUTPUT=ROOT/'data/uci_expanded_faults_v1'
PARTS={'train':('banknote','ionosphere','spambase'),'validation':('seeds',)}
FILES={'banknote':'banknote.csv','ionosphere':'ionosphere.csv','spambase':'spambase.csv','seeds':'seeds.txt'}
CITATIONS={
 'banknote':'Lohweg (2012), Banknote Authentication, https://doi.org/10.24432/C55P57, CC BY 4.0',
 'ionosphere':'Sigillito et al. (1989), Ionosphere, https://doi.org/10.24432/C5W01B, CC BY 4.0',
 'spambase':'Hopkins et al. (1999), Spambase, https://doi.org/10.24432/C53G6X, CC BY 4.0',
 'seeds':'Charytanowicz et al. (2010), Seeds, https://doi.org/10.24432/C5H30K, CC BY 4.0',
}


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(dataset,seed):
    """Stratified split and training-only scaling, with explicit missing checks."""
    if dataset not in FILES: raise ValueError('Reserved or unsupported dataset')
    path=INPUT/FILES[dataset]
    with path.open(encoding='utf-8',newline='') as f:
        if dataset=='seeds':
            raw=[line.split() for line in f if line.strip()]
        else:
            raw=[row for row in csv.reader(f) if row]
    if not raw or len({len(r) for r in raw}) != 1: raise ValueError('Invalid dataset shape')
    x=np.asarray([[float(v.strip()) for v in row[:-1]] for row in raw],dtype=np.float32)
    raw_labels=[row[-1].strip() for row in raw]
    names=sorted(set(raw_labels)); y=np.asarray([names.index(v) for v in raw_labels],dtype=np.int64)
    if not np.isfinite(x).all() or len(names)<2: raise ValueError('Invalid input values or classes')
    rng=np.random.default_rng(seed); train=[]; validation=[]
    for cls in range(len(names)):
        indices=np.flatnonzero(y==cls);rng.shuffle(indices)
        if len(indices)<4: raise ValueError('Too few examples in a class')
        n=max(1,int(round(.3*len(indices)))); validation.extend(indices[:n]);train.extend(indices[n:])
    rng.shuffle(train);rng.shuffle(validation)
    train=np.asarray(train[:512]);validation=np.asarray(validation[:256])
    if set(train)&set(validation) or set(y[train])!=set(range(len(names))) or set(y[validation])!=set(range(len(names))):
        raise ValueError('Class or partition integrity failure')
    mean=x[train].mean(axis=0);std=x[train].std(axis=0);std=np.where(std>1e-6,std,1)
    tx=(x[train]-mean)/std;vx=(x[validation]-mean)/std
    return (torch.from_numpy(tx),torch.from_numpy(y[train]),torch.from_numpy(vx),torch.from_numpy(y[validation]),
            {'raw_sha256':sha(path),'total_rows':len(raw),'features':x.shape[1],'class_names':names,
             'train_size':len(train),'validation_size':len(validation),
             'train_indices_sha256':hashlib.sha256(train.tobytes()).hexdigest(),
             'validation_indices_sha256':hashlib.sha256(validation.tobytes()).hexdigest()})


def collect(dataset,kind,seed,mutation,epochs):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    tx,ty,vx,vy,data=load_data(dataset,seed)
    base,config,label=configs(dataset,kind,mutation)
    model=UCIModel(tx.shape[1],len(data['class_names']),config)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    history=[];previous=None
    for epoch in range(epochs):
        model.train(); order=torch.randperm(len(tx),generator=torch.Generator().manual_seed(seed*1000+epoch))
        for start in range(0,len(tx),64):
            indices=order[start:start+64];optimizer.zero_grad(set_to_none=True)
            loss=objective(model(tx[indices]),ty[indices],config)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss; never invent a substitute')
            loss.backward()
            if config['optimizer_step']: optimizer.step()
        model.eval()
        with torch.no_grad():
            t=model(tx);v=model(vx)
            metrics={'train_loss':objective(t,ty,config).item(),'val_loss':objective(v,vy,config).item(),
                     'train_acc':(t.argmax(1)==ty).float().mean().item(),'val_acc':(v.argmax(1)==vy).float().mean().item()}
        signals,previous=telemetry(model,optimizer,tx,ty,config,metrics,previous)
        if not all(math.isfinite(float(value)) for value in metrics.values()): raise ValueError('Nonfinite observed metric')
        history.append({'epoch':epoch,**metrics,**signals})
    return history,{'dataset':dataset,'program':f'{dataset}_{kind}','kind':kind,'seed':seed,
                    'injection':mutation,'diagnosis':label,'baseline_config':base,'run_config':config,
                    'changed_config_keys':[key for key in base if base[key]!=config[key]],
                    'data_provenance':data,'last_metrics':metrics}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part',choices=PARTS,required=True)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--output-root',type=Path,default=OUTPUT)
    args=parser.parse_args()
    if not 2<=args.epochs<=50: parser.error('Use 2–50 epochs')
    directory=args.output_root/args.part
    if directory.exists(): raise FileExistsError(directory)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    (directory/'raw').mkdir(parents=True); started=time.perf_counter(); rows=[];records=[]
    for dataset in PARTS[args.part]:
      for kind in ('dense','recurrent'):
       for seed in (17,53):
        for mutation in INJECTIONS:
            history,record=collect(dataset,kind,seed,mutation,args.epochs)
            name=f'{dataset}__{kind}__{seed}__{mutation}'
            raw=directory/'raw'/f'{name}.csv'
            with raw.open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=('epoch',*CURVES,*DYNAMIC_FEATURES));w.writeheader();w.writerows(history)
            observed=log_to_input(history,record['run_config']['architecture'])
            row={'example_id':f'uci_expanded_v1_{name}','source':'uci_expanded_faults_v1',
                 'source_group':f'uci_expanded_{args.part}_generated_family_v1','source_file':f'raw/{name}.csv',
                 'source_sha256':sha(raw),'split':args.part,**observed,'diagnosis':record['diagnosis']}
            row['input_sha256']=input_hash(row)
            record.update(example_id=row['example_id'],input_sha256=row['input_sha256'],source_sha256=row['source_sha256'],source_file=row['source_file'])
            rows.append(row);records.append(record)
            if len(rows)%9==0: print(f'{args.part}: {len(rows)} runs; latest {name}',flush=True)
    csv_path=directory/f'modeldoctor_{args.part}.csv'
    with csv_path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=OUTPUT_COLUMNS);w.writeheader();w.writerows(rows)
    base=[r['last_metrics']['val_acc'] for r in records if r['injection']=='baseline']
    manifest={'dataset':'uci_expanded_faults_v1','part':args.part,'dataset_families':list(PARTS[args.part]),
              'partitions':{'train':list(PARTS['train']),'validation':list(PARTS['validation']),
                            'reserved_unopened':'sonar_reserved.zip'},
              'citations':{k:CITATIONS[k] for k in PARTS[args.part]},
              'generator_sha256':sha(Path(__file__)),'shared_program_code_sha256':sha(ROOT/'research/experiments/generate_uci_fault_benchmark.py'),
              'csv_sha256':sha(csv_path),'examples':len(rows),'records':records,
              'category_counts':dict(Counter(r['diagnosis'] for r in rows)),
              'epochs':args.epochs,'seed_values':[17,53],'baseline_min_val_accuracy':min(base),
              'baseline_mean_val_accuracy':sum(base)/len(base),'seconds':time.perf_counter()-started,
              'telemetry_note':'Measured using the shared project generator and probe; not verified equivalent to Deep4ge TensorFlow definitions.',
              'label_note':'Configured single mutations, not independently verified real-world faults or proof of degraded performance.',
              'grouping_note':'All generated runs in a split share one source family because they use the same generator; program identities are for references, not features.',
              'reserved_test_opened':False}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:manifest[k] for k in ('part','examples','category_counts','baseline_min_val_accuracy','seconds')},indent=2),flush=True)


if __name__=='__main__': main()
