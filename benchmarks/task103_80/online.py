"""Continuous W100 inference for already filtered 2 kHz, 16-channel EMG."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code'))
from infer import RingRQInference
from streaming.stream import ChunkStream

class OnlineRingRQ:
    """One hand per instance; push any chunk size, emit native 50 Hz force.

    Call reset at recording/session/technical-gap boundaries. The causal EMG
    preprocessing stage is external; never feed unfiltered ADC values here.
    W100 is a deployment mode, distinct from this benchmark's reset2s scores.
    """
    def __init__(self,checkpoint=HERE/'baseline/model.pt',norm=HERE/'baseline/norm.npz',
                 rq=HERE/'baseline/RQ_FROZEN.pt',device='cuda:0',capacity=200000):
        self.device=torch.device(device)
        if self.device.type!='cuda':raise ValueError('Continuous W100 requires CUDA; infer.py supports reset2s CPU')
        if capacity<12:raise ValueError('capacity must be at least 12 tokens')
        torch.cuda.set_device(self.device)
        self.runtime=RingRQInference(checkpoint,norm,rq,str(self.device))
        self.model=self.runtime.model.requires_grad_(False).eval()
        self.capacity=capacity
        self.reset()

    def reset(self):
        with torch.cuda.device(self.device):
            self.stream=ChunkStream(self.model,capacity=self.capacity,window=100)
        self.pending=np.empty((0,16),np.float32)
        self.emitted=0

    @torch.inference_mode()
    def push(self,emg):
        a=np.asarray(emg)
        if a.dtype!=np.float32 or a.ndim!=2 or a.shape[1]!=16 or not np.isfinite(a).all():
            raise ValueError('Expected finite float32 [T,16], filtered unnormalized microvolts')
        self.pending=np.concatenate((self.pending,a))
        out=[]
        with torch.cuda.device(self.device):
            # First patch consumes 30 samples, then each patch consumes 40.
            # Processing one token at a time makes packetization irrelevant.
            while len(self.pending)>=(30 if self.stream.i==0 else 40):
                if self.stream.i>=self.capacity:raise RuntimeError('Stream token capacity exhausted; start a new segment')
                count=30 if self.stream.i==0 else 40
                block=self.pending[:count]
                self.pending=self.pending[count:]
                x=(block-self.runtime.norm['emg_mean'])/self.runtime.norm['emg_std']
                x=torch.from_numpy(np.ascontiguousarray(x.T[None])).to(self.device)
                y=self.stream.push(x)
                if len(y):out.append(y)
            normalized=torch.cat(out) if out else torch.empty((0,5),device=self.device)
            scale=torch.as_tensor(self.runtime.norm['force_std'],device=self.device)
            mean=torch.as_tensor(self.runtime.norm['force_mean'],device=self.device)
            force=(normalized*scale+mean).cpu().numpy()
        indices=470+40*np.arange(self.emitted,self.emitted+len(force),dtype=np.int64)
        self.emitted+=len(force)
        return dict(force_N=force,input_sample_indices=indices)

def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--emg',required=True,help='float32 [T,16] .npy, one continuous filtered segment')
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--chunk-samples',type=int,default=40)
    a=p.parse_args()
    if a.chunk_samples<1:p.error('--chunk-samples must be positive')
    target=Path(a.output)
    if target.exists():raise FileExistsError(target)
    raw=np.load(a.emg,mmap_mode='r',allow_pickle=False)
    engine=OnlineRingRQ(device=a.device)
    parts=[engine.push(raw[i:i+a.chunk_samples]) for i in range(0,len(raw),a.chunk_samples)]
    if not parts:raise ValueError('Empty input')
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as f:
        np.savez(f,**{k:np.concatenate([v[k] for v in parts]) for k in parts[0]})

if __name__=='__main__':main()
