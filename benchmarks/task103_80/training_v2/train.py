"""Eight-rank, finite two-stage Kendall supervision with complete restoration."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,contextlib,fcntl,gzip,hashlib,json,math,random,signal,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
sys.path.insert(0,str(Path(__file__).resolve().parent))
from io_local import ROOT,SOURCE,read,write,sha
EXECUTION_ROOT=Path(__file__).resolve().parent
QUAL_ROOT=ROOT/'qualification'
EXECUTION=read(EXECUTION_ROOT/'EXECUTION.json')
DEV_DIRECTORY=None
from fast_batches import Batcher
from model import build
from source.stable_interpolation import OrderedLinearBackward
from source.ordinal import differences
from losses import total,a_loss
from dev_metrics import Accumulator,window_stats
from ordered_reducer import Reducer
RANK=int(os.environ.get('RANK','0'));WORLD=int(os.environ.get('WORLD_SIZE','1'));LOCAL=int(os.environ.get('LOCAL_RANK','0'))
STOP=False
def stop(*_):
    global STOP;STOP=True
def setup():
    import resource
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<min(8192,hard):resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard),hard))
    torch.set_num_threads(4);torch.cuda.set_device(LOCAL)
    execution=read(ROOT/'EXECUTION.json')
    if execution.get('cuda_memory_fraction') is not None:torch.cuda.set_per_process_memory_fraction(execution['cuda_memory_fraction'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    if WORLD>1:dist.init_process_group('nccl',timeout=timedelta(hours=4))
    seed=read(ROOT/'PROTOCOL.json').get('seed',42)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed(seed)
def barrier():
    if WORLD>1:dist.barrier()
def broadcast(v):
    if WORLD>1:
        data=[v];dist.broadcast_object_list(data,src=0);return data[0]
    return v
def gather(v):
    if WORLD==1:return [v]
    data=[None]*WORLD;dist.all_gather_object(data,v);return data
def raw(m):return m.module if isinstance(m,DDP) else m
def rng():return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
def restore_rng(v):random.setstate(v['python']);np.random.set_state(v['numpy']);torch.set_rng_state(v['cpu']);torch.cuda.set_rng_state(v['cuda'])
def atomic_torch(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(value,tmp)
    with open(tmp,'rb') as f:os.fsync(f.fileno())
    tmp.replace(p)
def digest_state(value):
    h=hashlib.sha256()
    def add(v):
        if torch.is_tensor(v):h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.detach().contiguous().cpu().numpy().tobytes())
        elif isinstance(v,np.ndarray):h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());add(v[k])
        elif isinstance(v,(list,tuple)):
            for a in v:add(a)
        else:h.update(repr(v).encode())
    add(value);return h.hexdigest()
def optimizer(m):
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=3e-4,weight_decay=1e-4,betas=(.9,.999),eps=1e-8)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=2,cooldown=1,min_lr=1e-5)
    return opt,sch
def initial(phase,smoke=False):
    m=build(seed=read(ROOT/'PROTOCOL.json').get('seed',42)).cuda();parent=None
    if (ROOT/'data/TASK103.json').is_file():
        config=read(ROOT/'data/TASK103.json')
        if config.get('design')=='four_curve':
            if phase!=2:raise ValueError('Four-curve experiment runs common downstream phase2 only')
            from task103_initialization import apply_initialization
            parent=apply_initialization(m,config)
            return m,parent
    if phase==2:
        p=QUAL_ROOT/'phase1_parent.pt' if smoke else ROOT/'runs/phase1/best.pt'
        data=torch.load(p,map_location='cpu',weights_only=False);m.load_state_dict(data['model'],strict=True);parent=sha(p)
    return m,parent
def batch_tensors(b):return torch.from_numpy(b['emg']).cuda(non_blocking=True),torch.from_numpy(b['raw'] if 'valid' in b else b['raw'][...,428:]).cuda(non_blocking=True)
def forward_loss(m,b,norm,cal,phase,epoch,logical):
    seed=(read(ROOT/'PROTOCOL.json').get('seed',42)*1000003+epoch*2000033+logical*97409)%(2**63-1);torch.manual_seed(seed);torch.cuda.manual_seed(seed)
    x,y=batch_tensors(b);physical=EXECUTION.get('physical_micro',len(x));replay=None
    if physical<len(x):
        from logical_replay import PredictionReplay
        replay=PredictionReplay(m,x,physical,None if y.shape[-1]==89 else OrderedLinearBackward.apply);pred=replay.pred
    else:
        native=m(x);pred=native if y.shape[-1]==89 else OrderedLinearBackward.apply(native)
    valid=torch.from_numpy(b['valid']).cuda(non_blocking=True) if 'valid' in b else None
    result=total(pred,y,norm,cal['temperature_N'],seed+phase*10000019,phase,cal['coefficient'],valid=valid)
    if replay is not None:result[0]._prediction_replay=replay
    assert all(torch.isfinite(z).all() for z in result[:3]);return result
def calibrate(phase,smoke=False):
    path=(QUAL_ROOT/'calibration' if smoke else ROOT/'calibration')/f'phase{phase}.json'
    cached=broadcast(read(path) if RANK==0 and path.exists() else None)
    if cached is not None:return cached
    value=None
    if RANK==0:
        norm=dict(np.load(ROOT/'data/norm.npz'));batcher=Batcher('train',norm);m,parent=initial(phase,smoke)
        if not EXECUTION.get('physical_micro'):
            from calibration_memory import install
            install(m)
        m.train()
        panel=[0,348*256,696*256,1044*256];batches=[batcher.train(0,k,256) for k in panel]
        direct_downstream=(ROOT/'data/TASK103.json').is_file() and read(ROOT/'data/TASK103.json').get('design')=='four_curve'
        if phase==1 or direct_downstream:
            columns=[[] for _ in range(5)]
            for i,b in zip(panel,batches):
                if 'valid' in b:
                    from task103_losses import differences as masked_differences
                    delta,_,_,valid_pairs=masked_differences(torch.from_numpy(b['raw']),torch.from_numpy(b['valid']),42+i)
                else:
                    delta,_,_=differences(torch.from_numpy(b['raw'][...,428:]),42+i);valid_pairs=torch.ones_like(delta,dtype=torch.bool)
                for f in range(5):
                    v=delta[:,f].abs().numpy();use=valid_pairs[:,f].numpy()&(v>0);columns[f].append(v[use])
            temp=[float(np.median(np.concatenate(v))) for v in columns];assert all(x>0 and np.isfinite(x) for x in temp)
        else:temp=read(path.parent/'phase1.json')['temperature_N']
        parameters=[p for p in m.parameters() if p.requires_grad];records=[]
        for logical,b in zip(panel,batches):
            objective,a,rank,parts,cov=forward_loss(m,b,norm,dict(temperature_N=temp,coefficient=1),phase,1,logical)
            replay=getattr(objective,'_prediction_replay',None)
            norms={}
            for key,loss in [('A_loss',a),('ordinal',rank),('Corr_term',.5*(1-parts['corr'])),('MAPE_term',.1*parts['mape_ratio']),('MAE_term',.15*parts['mae'])]:
                write(path.parent/f'phase{phase}_PROGRESS.json',dict(phase=phase,qualification=smoke,logical=logical,gradient_component=key,time=time.time(),peak_cuda_bytes=torch.cuda.max_memory_allocated(),checkpoint_strategy='nested calibration only; regular training inner only'))
                if replay is not None:norms[key]=replay.gradient_norm(loss)
                else:
                    gs=torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True)
                    norms[key]=float(torch.sqrt(sum((g.detach().double().square().sum() for g in gs if g is not None),torch.tensor(0.,device='cuda',dtype=torch.float64))))
                    del gs
            assert norms['A_loss']>0 and norms['ordinal']>0 and all(np.isfinite(v) for v in norms.values())
            records.append(dict(logical=logical,gradient_norms=norms,coverage=cov,A_loss=float(a.detach()),ordinal=float(rank.detach())))
            del objective,a,rank,parts,cov,replay
        main,aux=('ordinal','A_loss') if phase==1 else ('A_loss','ordinal')
        ratio=float(np.median([v['gradient_norms'][aux]/v['gradient_norms'][main] for v in records]));coef=.075/ratio
        measured=float(np.median([coef*v['gradient_norms'][aux]/v['gradient_norms'][main] for v in records]));assert abs(measured-.075)<1e-10
        value=dict(status='PASS',phase=phase,temperature_N=temp,coefficient=coef,measured_panel_median=measured,panel_indices=panel,records=records,parent_sha256=parent,definition='median weighted auxiliary/main full-trainable-parameter L2 gradient norm ratio before clipping; fixed coefficient per phase',Train_only=True,Test_read=False)
        write(path,value);atomic_torch(path.with_suffix('.pt'),dict(model=m.state_dict(),parent_sha256=parent));batcher.close();del m,batches
        torch.cuda.empty_cache()
    return broadcast(value)
def save(path,m,opt,sch,state,binding):
    states=gather(rng())
    if RANK==0:
        p=Path(path)
        if p.name=='last.pt' and p.exists():os.replace(p,p.with_name('previous.pt'))
        payload=dict(model=raw(m).state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),state=state,rng_by_rank=states,binding=binding)
        atomic_torch(p,payload);write(p.with_suffix('.json'),dict(sha256=sha(p),epoch=state['epoch'],step=state['step'],global_step=state['global_step'],all_optimizer_steps=sorted({int(v['step']) for v in opt.state.values() if 'step' in v})))

def restore(path,m,opt,sch,binding):
    receipt=read(Path(path).with_suffix('.json'));assert sha(path)==receipt['sha256']
    p=torch.load(path,map_location='cpu',weights_only=False)
    assert p['binding']==binding,'Independent calibrated run cannot resume raw-label state'
    raw(m).load_state_dict(p['model'],strict=True);opt.load_state_dict(p['optimizer']);sch.load_state_dict(p['scheduler']);restore_rng(p['rng_by_rank'][RANK]);state=p['state']
    assert digest_state(raw(m).state_dict())==digest_state(p['model'])
    assert digest_state(opt.state_dict())==digest_state(p['optimizer']) and digest_state(sch.state_dict())==digest_state(p['scheduler'])
    assert digest_state(rng())==digest_state(p['rng_by_rank'][RANK])
    return state
def dev(m,norm,phase,epoch,limit=None):
    from val_pipeline import evaluate_batches
    before=rng();model=raw(m);model.eval();batcher=Batcher('val',norm)
    specs=[(i,start,k) for k,(i,start) in enumerate(batcher.index.fixed_windows()) if k%WORLD==RANK]
    batcher.close()
    if limit is not None:specs=specs[:limit*64]
    start_time=time.time()
    def progress(count):
        if count%640==0 or count==len(specs):
            write(DEV_DIRECTORY/'execution'/f'VAL_rank{RANK}.json',dict(epoch=epoch,windows=count,total=len(specs),elapsed=time.time()-start_time,time=time.time()))
    acc,_,_=evaluate_batches(model,norm,specs,progress=progress)
    parts=gather(acc.payload());out=None
    if RANK==0:
        merged=Accumulator()
        for part in parts:merged.merge(part)
        regular=set(BatcherStageCache.train_stages());selection=merged.summarize(regular);full=merged.summarize()
        macro=selection['macro'];admissible=macro['tau'] is not None and macro['tau_windows']==macro['tau_eligible_windows'] and macro['people']>0
        out=dict(phase=phase,epoch=epoch,selection=selection,all_Val=full,selection_stage_exclusions=sorted(set(s for p,s in merged.cells)-regular),tau_admissible=admissible,GT_constant_cells=merged.constant,prediction_constant_cells=merged.bad,complete=limit is None,Test_read=False,seconds=time.time()-start_time)
    model.train();restore_rng(before);return broadcast(out)
class BatcherStageCache:
    @staticmethod
    def train_stages():
        from io_local import closed_rows
        return sorted({r['stage'] for r in closed_rows()['train']})
def run(args):
    from standard_training import run as standard_run
    standard_run(sys.modules[__name__], args)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['calibrate','calibrate_qualification','qualify','formal']);p.add_argument('--phase',type=int,choices=[1,2],required=True);p.add_argument('--name',default='reference');p.add_argument('--steps',type=int,default=2);p.add_argument('--resume',action='store_true');args=p.parse_args();setup();signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        if args.mode in ('calibrate','calibrate_qualification'):calibrate(args.phase,args.mode=='calibrate_qualification')
        else:
            if args.mode=='formal':
                from controller import admission_status
                assert read(ROOT/'ADMISSION.json')['status']==admission_status()
            run(args)
    except Exception:
        write(ROOT/f'FAILED_rank{RANK}.json',dict(traceback=traceback.format_exc(),time=time.time(),args=vars(args)));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
