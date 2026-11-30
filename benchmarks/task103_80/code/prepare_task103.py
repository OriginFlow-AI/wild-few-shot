"""Create one isolated Task103 run; fit assets strictly on its Train subset."""
import argparse, gzip, hashlib, json, shutil
from pathlib import Path
import numpy as np
from task103_data import Batcher

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def zipped(p,x):
    with gzip.open(p,'wt') as f:json.dump(x,f,separators=(',',':'))
def stat(p):
    s=Path(p).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]

def initialize(snapshot,split,people,arm,seed,destination,grid='native89',initialization='two_stage',pretrained=None,pretrained_sha256=None,assets=None):
    snapshot=Path(snapshot).resolve();split=Path(split).resolve();destination=Path(destination).resolve()
    if destination.exists():raise FileExistsError('Use a new run directory')
    if destination.is_relative_to(HERE):raise ValueError('Run must stay outside source package')
    membership=json.loads(split.read_text());dataset_path=snapshot/'prepared/paired/dataset.json'
    if sha(dataset_path)!=membership['dataset_sha256']:raise ValueError('Split was frozen on a different dataset')
    active={'train':set(membership['subsets'][str(people)]),'val':set(membership['val']),'test':set(membership['test'])}
    if [len(active[k]) for k in ('train','val','test')]!=[people,8,8]:raise ValueError('Person count mismatch')
    if any(active[a]&active[b] for a,b in (('train','val'),('train','test'),('val','test'))):raise ValueError('Person leakage')
    if arm not in ('raw','calibrated') or grid not in ('native89','dense3572'):raise ValueError('Unknown label arm/grid')
    if initialization not in ('two_stage','scratch','pretrained_phase1'):raise ValueError('Unknown initialization')
    source=json.loads(dataset_path.read_text());source_entries=source['entries']
    windows=np.load(dataset_path.parent/'windows.npy',mmap_mode='r')
    by_entry={}
    # Source cache emits each entry's starts contiguously. Avoid scanning all
    # windows once per entry or fitting statistics from excluded participants.
    borders=np.r_[0,np.flatnonzero(np.diff(windows[:,0]))+1,len(windows)]
    for a,b in zip(borders[:-1],borders[1:]):by_entry[int(windows[a,0])]=np.asarray(windows[a:b,1],np.int32)
    rows={k:[] for k in active};starts={k:[] for k in active};indices={k:[] for k in active}
    assignment={p:k for k,v in active.items() for p in v}
    for i,e in enumerate(source_entries):
        role=assignment.get(e['subject'])
        if role is None:continue
        row=dict(e,recording_id=e['id'],id=e['id']+'_'+e['side'],split=role,source_uri='task103://'+e['id'],
                 component='task103',hands=[dict(side=e['side'])],stat_bindings={k:stat(e[k]) for k in ('emg','emg_valid','labels')})
        values=by_entry[i];indices[role].append([(int(v),int(v)+4000) for v in values]);starts[role].append(values);rows[role].append(row)
    shutil.copytree(HERE,destination,ignore=shutil.ignore_patterns('assets','data','tests','__pycache__','*.pyc'))
    (destination/'data').mkdir()
    for name in ('runs','qualification','calibration','snapshots'):(destination/name).mkdir()
    config=dict(snapshot=str(snapshot),snapshot_dataset_sha256=sha(dataset_path),source_windows_sha256=sha(dataset_path.parent/'windows.npy'),split_sha256=sha(split),
                train_people=people,arm=arm,seed=seed,target_grid=grid,label_transform='identity; explicit materialized Task103 labels; old ex45 LUT disabled',
                sampling='source stage/person/hand balancing over frozen eligible cache starts; not the historical every-integer-start population',
                calibration_policy='cbecbfcffee3fde82d00d34f31dd11a9fca9aff7; paired common validity',Test_waveform_reads=0)
    config.update(design='two_stage' if initialization=='two_stage' else 'four_curve',initialization=initialization,
                  pretrained_mode='backbone',pretrained_checkpoint=str(Path(pretrained).resolve()) if pretrained else None,
                  pretrained_sha256=pretrained_sha256 if initialization=='pretrained_phase1' else None)
    write(destination/'data/TASK103.json',config)
    zipped(destination/'data/FULL_SPLIT.json.gz',dict(revision=2,splits=rows))
    zipped(destination/'data/INDEX.json.gz',indices)
    for role in rows:np.savez(destination/'data'/('starts_'+role+'.npz'),**{str(i):v for i,v in enumerate(starts[role])})
    # Explicit not-applicable legacy bindings preserve the existing receipt
    # format. Task103 native clocks and file identities are carried by each row.
    write(destination/'data/CLOCK_BINDINGS.json',dict(rows={},mode='Task103 explicit native clock; see FULL_SPLIT'))
    zipped(destination/'data/TASK43_LOCAL_INVENTORY.json.gz',dict(rows=[],not_applicable=True))
    zipped(destination/'data/LABEL_BINDINGS.json.gz',dict(rows={e['id']:dict(source_uri=e['source_uri'],input_unit='N',label_domain='task103_'+arm+'_N',transform='identity') for rs in rows.values() for e in rs}))
    write(destination/'LABEL_POLICY.json',dict(schema='task103-explicit-label-domain-v1',**config))
    protocol=json.loads((destination/'PROTOCOL.json').read_text())
    protocol.update(schema='task103-ring-rq-'+grid+'-v1',seed=seed,label=config['label_transform'],target_samples=89 if grid=='native89' else 3572,
                    target_grid=grid,task103=config,sampling=config['sampling'])
    write(destination/'PROTOCOL.json',protocol)
    if assets is not None:copy_shared_assets(assets,destination)
    write(destination/'INITIALIZED.json',dict(status='CREATED_NOT_TRAINING',config=config,counts={k:dict(people=len(active[k]),hands=len(rows[k]),windows=sum(map(len,starts[k]))) for k in rows}))
    return config

def copy_shared_assets(source,destination):
    """Matched norm/RQ shared across initialization arms, with Train membership binding."""
    import torch
    source=Path(source);destination=Path(destination)
    a=json.loads((source/'data/TASK103.json').read_text());b=json.loads((destination/'data/TASK103.json').read_text())
    for k in ('snapshot_dataset_sha256','split_sha256','train_people','arm','target_grid'):
        if a[k]!=b[k]:raise ValueError('Shared assets use a different Train data domain: '+k)
    for filename in ('NORM_DONE.json','RQ_DONE.json'):
        receipt=json.loads((source/'data'/filename).read_text())
        if not receipt.get('Train_only') or receipt.get('Test_read') is not False:raise ValueError('Unqualified shared assets')
    norm=source/'data/norm.npz';rq=source/'data/RQ_FROZEN.pt'
    payload=torch.load(rq,map_location='cpu',weights_only=False)
    if payload.get('normalization_sha256')!=sha(norm):raise ValueError('Shared RQ/norm binding mismatch')
    for name in ('norm.npz','RQ_FROZEN.pt','NORM_DONE.json','RQ_DONE.json','FIT_PANEL.json'):
        target=destination/'data'/name
        if target.exists():raise FileExistsError('Refuse replacing existing fitted assets')
        shutil.copyfile(source/'data'/name,target)
    write(destination/'data/SHARED_ASSETS.json',dict(source=str(source.resolve()),norm_sha256=sha(norm),RQ_sha256=sha(rq),policy='identical assets for pretrained/scratch arms of this label domain and data size'))

def fit_norm(root):
    root=Path(root);done=root/'data/NORM_DONE.json'
    if (root/'TRAINING_STARTED.json').exists() or (root/'data/norm.npz').exists():raise FileExistsError('Do not refit existing/active assets')
    config=json.loads((root/'data/TASK103.json').read_text())
    norm=dict(emg_mean=np.zeros(16,np.float32),emg_std=np.ones(16,np.float32))
    batcher=Batcher(root,'train',norm);rng=np.random.default_rng(20261120)
    groups={}
    for i,row in enumerate(batcher.rows):groups.setdefault(row['stage'],[]).append(i)
    plan=[]
    for stage,ids in sorted(groups.items()):
        for i in rng.choice(ids,size=min(96,len(ids)),replace=False):
            values=batcher.index.starts[int(i)];start=int(values[int(rng.integers(len(values)))])
            plan.append((int(i),start,len(plan)))
    es=np.zeros(16);eq=np.zeros(16);en=0;columns=[[] for _ in range(5)]
    try:
        for a in range(0,len(plan),16):
            b=batcher.prepare(plan[a:a+16]);e=b['emg'].transpose(0,2,1).astype(np.float64)
            es+=e.sum((0,1));eq+=np.square(e).sum((0,1));en+=e.shape[0]*e.shape[1]
            for f in range(5):columns[f].append(b['raw'][:,f][b['valid'][:,f]].astype(np.float64))
    finally:batcher.close()
    columns=[np.concatenate(v) for v in columns]
    if any(len(v)<20 for v in columns):raise ValueError('Train subset/panel has insufficient valid points for at least one finger')
    em=es/en;est=np.sqrt(np.maximum(eq/en-em**2,0));fm=np.asarray([v.mean() for v in columns]);fst=np.asarray([v.std() for v in columns])
    if min(est.min(),fst.min())<=1e-6:raise ValueError('Degenerate Train-only normalization')
    np.savez(root/'data/norm.npz',emg_mean=em.astype(np.float32),emg_std=est.astype(np.float32),force_mean=fm.astype(np.float32),force_std=fst.astype(np.float32))
    np.savez_compressed(root/'data/force_fit_points.npz',**{str(f):((v-fm[f])/fst[f]).astype(np.float32) for f,v in enumerate(columns)})
    panel=[dict(index=i,id=batcher.rows[i]['id'],start=s) for i,s,_ in plan]
    write(root/'data/FIT_PANEL.json',dict(Train_only=True,windows=panel,target_grid=config['target_grid'],invalid_force_points_used=0,Test_read=False))
    write(done,dict(Train_only=True,Test_read=False,force_points_per_finger=list(map(len,columns)),panel_windows=len(panel),norm_sha256=sha(root/'data/norm.npz'),fit_points_sha256=sha(root/'data/force_fit_points.npz')))

def independent_tables(columns,seed=42,maximum=200000):
    """Five RQ tokenizers are independent; combine valid marginals, never impute."""
    rng=np.random.default_rng(seed);train=[];dev=[]
    for values in columns:
        values=np.asarray(values,np.float32)
        if len(values)<20 or not np.isfinite(values).all():raise ValueError('Insufficient finite Train RQ points')
        order=rng.permutation(len(values));cut=int(.9*len(order));train.append(values[order[:cut]]);dev.append(values[order[cut:]])
    nt=min(maximum,max(map(len,train)));nd=min(maximum,max(map(len,dev)))
    return (np.column_stack([rng.choice(v,nt,replace=len(v)<nt) for v in train]),
            np.column_stack([rng.choice(v,nd,replace=len(v)<nd) for v in dev]))

def fit_rq(root,device='cuda:0'):
    import torch
    from source.rq_model import ForceTokenizer
    root=Path(root);path=root/'data/RQ_FROZEN.pt'
    if path.exists() or (root/'TRAINING_STARTED.json').exists():raise FileExistsError('Do not refit existing/active RQ')
    norm=root/'data/norm.npz'
    with np.load(root/'data/force_fit_points.npz') as z:train,dev=independent_tables([z[str(f)] for f in range(5)])
    torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    x=torch.from_numpy(train).to(device);v=torch.from_numpy(dev).to(device);model=ForceTokenizer().to(device)
    model.initialize(x);opt=torch.optim.Adam(model.parameters(),lr=.001);g=torch.Generator(device=device).manual_seed(42)
    best=float('inf');best_state=None;history=[];stale=0
    for epoch in range(1,31):
        model.train()
        for _ in range(128):
            ids=torch.randint(len(x),(2048,),device=device,generator=g);batch=x[ids]
            opt.zero_grad(set_to_none=True);p,commit,_=model(batch,update=True);loss=(p-batch).square().mean()+.25*commit
            if not torch.isfinite(loss):raise ValueError('Nonfinite RQ loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        model.eval();error=count=0
        with torch.no_grad():
            for b in v.split(4096):p,_,_=model(b);error+=float((p-b).square().sum());count+=b.numel()
        rmse=(error/count)**.5
        if rmse<best-1e-6:best=rmse;best_epoch=epoch;best_state={k:a.detach().cpu().clone() for k,a in model.state_dict().items()};stale=0
        else:stale+=1
        history.append(dict(epoch=epoch,internal_Train_holdout_normalized_RMSE=rmse))
        write(root/'RQ_PROGRESS.json',dict(epoch=epoch,rmse=rmse,best=best))
        if epoch>=5 and stale>=5:break
    if best_state is None or best>.05:raise ValueError('Train-only RQ quality gate failed: '+str(best))
    torch.save(dict(model=best_state,normalization_sha256=sha(norm),Train_only=True,history=history,best_epoch=best_epoch),path)
    write(root/'data/RQ_DONE.json',dict(status='PASS',Train_only=True,Test_read=False,best_normalized_RMSE=best,normalization_sha256=sha(norm),sha256=sha(path),invalid_force_points_used=0))

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('init');q.add_argument('--snapshot',type=Path,required=True);q.add_argument('--split',type=Path,required=True);q.add_argument('--people',type=int,choices=[10,20,40,80,160],required=True);q.add_argument('--arm',choices=['raw','calibrated'],required=True);q.add_argument('--seed',type=int,default=42);q.add_argument('--grid',choices=['native89','dense3572'],default='native89');q.add_argument('--run',type=Path,required=True)
    q.add_argument('--initialization',choices=['two_stage','scratch','pretrained_phase1'],default='scratch');q.add_argument('--pretrained',type=Path);q.add_argument('--pretrained-sha256');q.add_argument('--assets',type=Path)
    for name in ('norm','rq'):
        q=sub.add_parser(name);q.add_argument('--run',type=Path,required=True)
        if name=='rq':q.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    if a.command=='init':initialize(a.snapshot,a.split,a.people,a.arm,a.seed,a.run,a.grid,a.initialization,a.pretrained,a.pretrained_sha256,a.assets)
    elif a.command=='norm':fit_norm(a.run)
    else:fit_rq(a.run,a.device)
if __name__=='__main__':main()
