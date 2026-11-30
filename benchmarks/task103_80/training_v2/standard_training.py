"""Complete shuffled epochs, evaluation every 50 updates and at epoch boundaries."""
import gzip
import math
import time

import numpy as np
import torch

from standard_sampling import evaluation_due


def run(t, args):
    phase = args.phase
    smoke = args.mode != 'formal'
    directory = t.QUAL_ROOT/args.name if smoke else t.ROOT/f'runs/phase{phase}'
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'dev').mkdir(exist_ok=True)
    t.DEV_DIRECTORY = directory
    lock = (directory/'run.lock').open('a') if t.RANK == 0 else None
    if lock:
        t.fcntl.flock(lock,t.fcntl.LOCK_EX|t.fcntl.LOCK_NB)
    t.barrier()
    calibration = t.calibrate(phase, smoke)
    norm = dict(np.load(t.ROOT/'data/norm.npz'))
    batcher = t.Batcher('train',norm)
    protocol = t.read(t.ROOT/'PROTOCOL.json')
    micro = protocol['micro_per_rank']
    global_batch = micro*t.WORLD
    assert t.WORLD == 8 and global_batch == protocol['global_batch']
    updates = math.ceil(batcher.window_count/global_batch)
    model, parent = t.initial(phase,smoke)
    for value in model.state_dict().values():
        t.dist.broadcast(value,src=0)
    opt,scheduler = t.optimizer(model)
    files = dict(protocol='PROTOCOL.json',split='data/FULL_SPLIT.json.gz',
                 index='data/INDEX.json.gz',clocks='data/CLOCK_BINDINGS.json',
                 model_code='model.py',training_code='train.py',
                 execution_config='EXECUTION.json',label_policy='LABEL_POLICY.json',
                 label_bindings='data/LABEL_BINDINGS.json.gz',norm='data/norm.npz',
                 RQ='data/RQ_FROZEN.pt',task103='data/TASK103.json',starts='data/starts_train.npz')
    binding = {key+'_sha256':t.sha(t.ROOT/path) for key,path in files.items()}
    binding.update(phase=phase,micro=micro,world=t.WORLD,global_batch=global_batch,
                   calibration=calibration,parent_sha256=parent,smoke=smoke,
                   standard_training_sha256=t.sha(t.ROOT/'standard_training.py'),
                   standard_sampling_sha256=t.sha(t.ROOT/'standard_sampling.py'))
    state = dict(epoch=1,step=0,global_step=0,history=[],best_epoch_so_far=None,
                 best_step_so_far=None,best_value_so_far=None,best_metrics_so_far=None,
                 no_improve=0,epoch_improved=False,last_evaluated_step=-1,
                 loss_sums=[0.,0.,0.],consumed_windows=0,updates_per_epoch=updates)
    if args.resume:
        state = t.restore(directory/'last.pt',model,opt,scheduler,binding)
    if t.RANK == 0:
        t.write(directory/'OWNER.json',dict(pid=t.os.getpid(),ranks=t.WORLD,root=str(t.ROOT),
                                          time=time.time()))
    config = protocol[f'phase{phase}']
    started = time.monotonic()
    count = 0
    target = state['global_step']+args.steps if smoke else None

    def checkpoint(name):
        t.save(directory/name,model,opt,scheduler,state,binding)

    def finish(epoch):
        best = torch.load(directory/'best.pt',map_location='cpu',weights_only=False)
        t.raw(model).load_state_dict(best['model'],strict=True)
        if t.RANK == 0:
            t.write(directory/'RUN_DONE.json',dict(status='PASS_COMPLETE_VAL_BEST_RELOADED',
                    best_epoch=state['best_epoch_so_far'],best_global_step=state['best_step_so_far'],
                    best_value=state['best_value_so_far'],best_metrics=state['best_metrics_so_far'],
                    best_sha256=t.sha(directory/'best.pt'),total_updates=state['global_step'],
                    epochs=epoch,validation_events=len(state['history']),
                    consumed_windows=state['consumed_windows'],Test_read=False))
        batcher.close()

    def evaluate():
        metrics = t.dev(model,norm,phase,state['epoch'],limit=1 if smoke else None)
        macro = metrics['selection']['macro']
        value = macro['L_A']
        improved = value is not None and (state['best_value_so_far'] is None or value < state['best_value_so_far'])
        if improved:
            state.update(best_epoch_so_far=state['epoch'],best_step_so_far=state['global_step'],
                         best_value_so_far=value,
                         best_metrics_so_far={k:macro[k] for k in ('L_A','MAE','MAPE_percent','Corr','R2','tau')},
                         epoch_improved=True)
        state['last_evaluated_step'] = state['global_step']
        snapshot = f"dev/step{state['global_step']:08d}.json.gz"
        record = dict(epoch=state['epoch'],step=state['step'],global_step=state['global_step'],
                      end_of_epoch=state['step']==updates,metrics={k:macro[k] for k in ('L_A','MAE','MAPE_percent','Corr','R2','tau')},
                      dev_snapshot=snapshot,best_epoch_so_far=state['best_epoch_so_far'],
                      best_global_step_so_far=state['best_step_so_far'],
                      selection_metric='L_A',direction='min',complete=not smoke)
        state['history'].append(record)
        if t.RANK == 0:
            with gzip.open(directory/snapshot,'wt') as f:
                t.json.dump(metrics,f,separators=(',',':'),allow_nan=False)
            t.write(directory/'HISTORY.json',state['history'])
            dest = t.ROOT/'snapshots/phase2'/f"step{state['global_step']:08d}.pt"
            t.atomic_torch(dest,dict(model=t.raw(model).state_dict(),binding=binding,
                                    history_record=record,epoch=state['epoch'],
                                    global_step=state['global_step'],phase=phase,weights_only=True))
            t.write(dest.with_suffix('.json'),dict(sha256=t.sha(dest),epoch=state['epoch'],
                                                  global_step=state['global_step'],Test_read=False))
        t.barrier()
        if improved:
            checkpoint('best.pt')
        checkpoint('last.pt')
        return value

    def pause():
        checkpoint('last.pt')
        if smoke:
            smoke_metrics=t.dev(model,norm,phase,state['epoch'],limit=1)
            if t.RANK==0:
                t.write(directory/'DEV_SMOKE.json',smoke_metrics)
        fingerprints=t.gather(dict(rank=t.RANK,model=t.digest_state(t.raw(model).state_dict()),
                              optimizer=t.digest_state(opt.state_dict()),scheduler=t.digest_state(scheduler.state_dict()),
                              state=t.digest_state(state),rng=t.digest_state(t.rng())))
        if t.RANK==0:
            t.write(directory/'EXIT_STATE.json',dict(status='PASS_BOUNDED_STOP' if smoke else 'SAFE_STOP',
                                                    fingerprints=fingerprints,global_step=state['global_step']))
        batcher.close()

    # A terminal epoch checkpoint may survive a failure before RUN_DONE is written.
    completed_epochs = state['epoch']-1
    terminal = completed_epochs >= config['max_epochs'] or (
        completed_epochs >= config['min_epochs'] and state['no_improve'] >= config['patience']
    )
    if not smoke and args.resume and state['step']==0 and terminal:
        finish(completed_epochs)
        return

    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    while state['epoch'] <= config['max_epochs']:
        epoch = state['epoch']
        while True:
            if evaluation_due(state['global_step'],state['step'],updates,state['last_evaluated_step']):
                evaluate()
            if state['step'] == updates:
                break
            first = (state['step']*t.WORLD+t.RANK)*micro
            batch = batcher.train(epoch,first,micro)
            real = batch['real_windows']
            actual = min(global_batch,batcher.window_count-state['step']*global_batch)
            logical = state['step']*t.WORLD+t.RANK
            if smoke:
                trace=dict(logical=logical,ids=batch['ids'],starts=batch['starts'],
                           emg_sha256=t.hashlib.sha256(batch['emg'].tobytes()).hexdigest(),
                           raw_sha256=t.hashlib.sha256(batch['raw'].tobytes()).hexdigest(),
                           valid_sha256=t.hashlib.sha256(batch['valid'].tobytes()).hexdigest(),
                           real_windows=real)
                with (directory/f'INPUT_rank{t.RANK}.jsonl').open('a') as f:
                    f.write(t.json.dumps(trace,separators=(',',':'))+'\n')
            opt.zero_grad(set_to_none=True)
            events[0].record()
            loss,a,ordinal,_,_=t.forward_loss(model,batch,norm,calibration,phase,epoch,logical)
            events[1].record()
            weighted = loss*(real/actual)
            replay=getattr(loss,'_prediction_replay',None)
            if replay is None:
                weighted.backward()
            else:
                replay.backward(weighted)
            events[2].record()
            reducer=t.Reducer(model,t.WORLD,t.RANK,directory/f'GRAD_rank{t.RANK}.jsonl' if smoke else None)
            reducer.add(logical)
            reducer.finish()
            events[3].record()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            opt.step()
            events[4].record()
            torch.cuda.synchronize()
            values=torch.tensor([float(loss.detach()),float(a.detach()),float(ordinal.detach())],device='cuda',dtype=torch.float64)*(real/actual)
            t.dist.all_reduce(values)
            state['step']+=1
            state['global_step']+=1
            state['consumed_windows']+=actual
            state['loss_sums']=[x+y for x,y in zip(state['loss_sums'],values.cpu().tolist())]
            count+=1
            if t.RANK==0:
                t.write(directory/'PROGRESS.json',dict(epoch=epoch,step=state['step'],updates_per_epoch=updates,
                         global_step=state['global_step'],consumed_windows=state['consumed_windows'],
                         current_batch_windows=actual,window_count=batcher.window_count,
                         objective=float(values[0]),best_epoch_so_far=state['best_epoch_so_far'],
                         best_global_step_so_far=state['best_step_so_far'],
                         average_seconds_per_update=(time.monotonic()-started)/count,time=time.time()))
            stopping=torch.tensor(int(t.STOP or (target is not None and state['global_step']>=target)),device='cuda')
            t.dist.all_reduce(stopping,op=t.dist.ReduceOp.MAX)
            if stopping:
                pause()
                return
            if state['global_step']%16==0:
                checkpoint('last.pt')
        assert state['last_evaluated_step']==state['global_step']
        # One scheduler and patience update per fully traversed epoch.
        epoch_events=[r for r in state['history'] if r['epoch']==epoch]
        scheduler.step(min(r['metrics']['L_A'] for r in epoch_events))
        state['no_improve']=0 if state['epoch_improved'] else state['no_improve']+1
        done=epoch==config['max_epochs'] or (epoch>=config['min_epochs'] and state['no_improve']>=config['patience'])
        if t.RANK==0:
            t.write(directory/f'epoch{epoch:03d}_SUMMARY.json',dict(epoch=epoch,global_step=state['global_step'],
                    windows_seen=batcher.window_count,validation_steps=[r['global_step'] for r in epoch_events],
                    no_improve=state['no_improve'],epoch_improved=state['epoch_improved']))
        state.update(epoch=epoch+1,step=0,epoch_improved=False,loss_sums=[0.,0.,0.])
        checkpoint('last.pt')
        if done:
            finish(epoch)
            return
