"""Evaluate fixed Val only, using the original batches, masks and aggregation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import argparse
import json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=HERE/'baseline/model.pt')
    p.add_argument('--norm',type=Path,default=HERE/'baseline/norm.npz')
    p.add_argument('--rq',type=Path,default=HERE/'baseline/RQ_FROZEN.pt')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    from verify import verify
    verify(server_data=True)
    import numpy as np
    import torch
    from infer import RingRQInference
    import io_local
    io_local.ROOT=HERE
    from fast_batches import Batcher
    from val_pipeline import evaluate_batches
    from dev_metrics import Accumulator
    device=torch.device(a.device)
    if device.type!='cuda':p.error('Original fixed64 validation pipeline requires CUDA')
    torch.cuda.set_device(device);torch.set_num_threads(4)
    runtime=RingRQInference(a.checkpoint,a.norm,a.rq,str(device))
    batcher=Batcher('val',runtime.norm)
    specs=[(i,s,k) for k,(i,s) in enumerate(batcher.index.fixed_windows())]
    batcher.close()
    assert len(specs)==40538
    merged=Accumulator()
    # Preserve original eight-rank sample grouping and payload merge order,
    # executing the eight fixed shards serially on the selected single GPU.
    for rank in range(8):
        acc,_,_=evaluate_batches(runtime.model,runtime.norm,[s for s in specs if s[2]%8==rank])
        merged.merge(acc.payload())
        print(f'Val shard {rank+1}/8 complete',flush=True)
    result=merged.summarize()
    assert result['macro']['people']==8 and result['macro']['valid_finger_points']==17262009
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(dict(complete=True,Test_read=False,mode='reset2s_native89',all_Val=result),f,indent=2)
    print(json.dumps(result['macro']))

if __name__=='__main__':main()
