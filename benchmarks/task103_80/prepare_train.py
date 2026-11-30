"""Create a fresh scratch run; never launch or overwrite the reference run."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import argparse
import json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code'))
from prepare_task103 import initialize,write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--snapshot',type=Path,default=Path('/pub_data/zjl/task103_full/snapshots/20261123T073810Z'))
    a=p.parse_args()
    from verify import verify
    verify(server_data=True,snapshot=a.snapshot)
    reference=Path('/pub_data/zjl/task103_ring_rq_scaling/runs/scratch_calibrated/n080/seed42')
    if a.run.resolve()==reference:raise ValueError('Use a new output path')
    initialize(a.snapshot,HERE/'data/people_split.json',80,'calibrated',42,a.run,
               initialization='scratch',assets=HERE)
    protocol=json.loads((a.run/'PROTOCOL.json').read_text())
    protocol['updates_per_epoch']=100
    protocol['phase2'].update(min_epochs=10,max_epochs=100,patience=10,
                              initialization='scratch Encoder/Decoder/head; fixed Train-only RQ; no phase1 checkpoint')
    write(a.run/'PROTOCOL.json',protocol)
    write(a.run/'BENCHMARK.json',dict(name='task103-80-scratch-calibrated-seed42-v1',
          source_manifest_sha256=sha(HERE/'MANIFEST.json'),initialization='scratch',Test_read=False))
    print(f'Prepared {a.run.resolve()}. Start explicitly with: python -u {a.run.resolve()}/controller.py all')

if __name__=='__main__':main()
