"""Prepare editable-model standard-epoch runs; default scratch plus historical calibration.

Preparation does not fit GPU assets or launch training. Published v1 verification
is separate: data stays frozen while model source edits are recorded per run.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'code'))
from prepare_task103 import initialize,write,sha

OLD_SNAPSHOT=Path('/pub_data/zjl/task103_full/snapshots/20261123T073810Z')
NEW_CACHE=Path('/pub_data/zjl/task103_standard_epoch_q8_low1_20261130')
PHASE1=Path('/pub_data/zjl/task103_ring_rq_scaling/pretrained/phase1_ep6/best.pt')
PHASE1_SHA='0ca19153c97a10e0a16338697e60e92c4801405dc933caf9e5ed59e5a9284310'
OVERLAY=('train.py','fast_batches.py','standard_sampling.py','standard_training.py')

def read(p):return json.loads(p.read_text())

def inputs(calibration,cache):
    manifest=read(HERE/'MANIFEST.json')
    # These are data identities, not model-code locks. The new run's admission
    # will bind its actual edited model source before any formal training.
    for name in ('data/people_split.json','data/SPLIT80.json'):
        assert sha(HERE/name)==manifest['files'][name]['sha256'],name
    frozen=read(HERE/'data/people_split.json')
    provenance={}
    if calibration=='historical':
        snapshot=OLD_SNAPSHOT
        split=HERE/'data/people_split.json'
        assert sha(snapshot/'prepared/paired/dataset.json')==manifest['snapshot_dataset_sha256']
    else:
        ready=read(cache/'LABELS_READY.json')
        audit=read(cache/'checks/LABEL_AUDIT.json')
        plan=read(cache/'PLAN.json')
        assert ready['status']=='PASS' and audit['status']=='PASS'
        assert ready['Train_only'] and ready['Test_read'] is False
        assert ready['recipe']==plan['recipe']['variant']=='quantile8_low1_preserve'
        assert plan['recipe']['low_force']=='fit_low_force_patch(threshold_N=1.0)'
        assert ready['Val_labels_unchanged'] and ready['Test_labels_unchanged'] and ready['mask_unchanged']
        assert audit['windows_identical'] and audit['people_identical'] and audit['Test_waveform_reads']==0
        snapshot=cache/'snapshot';split=cache/'people_split.json'
        assert sha(snapshot/'prepared/paired/dataset.json')==ready['dataset_sha256']
        provenance=dict(cache=str(cache.resolve()),recipe=ready['recipe'],
                        source_commit=plan['source_commit'],label_audit_sha256=sha(cache/'checks/LABEL_AUDIT.json'))
    membership=read(split)
    for key in ('train','val','test','subsets'):
        assert membership[key]==frozen[key],('Person split changed',key)
    assert sha(snapshot/'prepared/paired/windows.npy')==manifest['source_windows_sha256']
    assert sha(snapshot/'prepared/paired/dataset.json')==membership['dataset_sha256']
    return snapshot,split,provenance

def prepare(run,calibration='historical',cache=NEW_CACHE,initialization='scratch',pretrained=None,pretrained_sha256=None):
    run=Path(run).resolve()
    if run.exists():raise FileExistsError('Use a new run directory')
    if initialization not in ('scratch','pretrained_phase1'):raise ValueError('Unknown initialization')
    if initialization=='scratch':
        if pretrained is not None or pretrained_sha256 is not None:
            raise ValueError('Pretrained arguments require --initialization pretrained_phase1')
    else:
        if pretrained is not None and pretrained_sha256 is None:
            raise ValueError('A custom checkpoint requires its --pretrained-sha256')
        pretrained=Path(pretrained or PHASE1).resolve()
        pretrained_sha256=pretrained_sha256 or PHASE1_SHA
        assert sha(pretrained)==pretrained_sha256,'Phase1 checkpoint SHA256 mismatch'
    snapshot,split,provenance=inputs(calibration,cache)
    initialize(snapshot,split,80,'calibrated',42,run,initialization=initialization,
               pretrained=pretrained,pretrained_sha256=pretrained_sha256)
    for filename in OVERLAY:shutil.copyfile(HERE/'training_v2'/filename,run/filename)
    cfg=read(run/'data/TASK103.json')
    cfg.update(sampling='global shuffled complete epochs; every eligible Train window once; masked tail padding',
               calibration_policy='quantile8_low1_preserve; same historical Train sources; fixed original Val'
                                  if calibration=='q8-low1' else 'historical frozen LUT; fixed original Val')
    write(run/'data/TASK103.json',cfg)
    write(run/'LABEL_POLICY.json',dict(read(run/'LABEL_POLICY.json'),**cfg))
    protocol=read(run/'PROTOCOL.json');protocol.pop('updates_per_epoch',None)
    protocol.update(task103=cfg,sampling=cfg['sampling'],
                    validation_interval_steps=50,
                    validation_schedule='global_step multiples of50 plus each epoch end, deduplicated',
                    scheduler_cadence='once per complete epoch, minimum Val L_A within epoch',
                    epoch_budget='ceil(N/2048) updates; retain final short batch')
    protocol['phase2'].update(min_epochs=10,max_epochs=100,patience=10,
          initialization='scratch Encoder/Decoder/head; fit Train-only norm/RQ; no phase1 checkpoint'
          if initialization=='scratch' else 'phase1 Encoder/Decoder backbone; new output head; fit Train-only norm/RQ; reset optimizer/scheduler')
    write(run/'PROTOCOL.json',protocol)
    execution=read(run/'EXECUTION.json')
    execution.update(physical_micro=128,cuda_memory_fraction=.18)
    write(run/'EXECUTION.json',execution)
    initialized=read(run/'INITIALIZED.json');initialized['config']=cfg
    assert initialized['counts']['train']['windows']==386995
    write(run/'INITIALIZED.json',initialized)
    write(run/'BENCHMARK.json',dict(name=f'task103-80-{initialization}-{calibration}-standard-epoch-seed42-v2',
          initialization=initialization,pretrained_sha256=pretrained_sha256,
          calibration=calibration,calibration_provisional=False,
          calibration_decision='historical default after completed seed42 phase1-initialized Val comparison; q8-low1 optional',
          calibration_provenance=provenance,train_people=80,seed=42,
          steps_per_epoch=189,source_manifest_sha256=sha(HERE/'MANIFEST.json'),
          model_source_edits_allowed_before_admission=True,
          backbone_shape_compatibility_required=initialization=='pretrained_phase1',
          copied_source_sha256={p.relative_to(run).as_posix():sha(p) for p in run.rglob('*.py')},
          asset_policy='fit norm and RQ explicitly on this run Train before controller all',
          status='PREPARED_NOT_TRAINING',Test_read=False))
    return run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--calibration',choices=('q8-low1','historical'),default='historical')
    p.add_argument('--calibration-root',type=Path,default=NEW_CACHE)
    p.add_argument('--initialization',choices=('scratch','pretrained_phase1'),default='scratch')
    p.add_argument('--pretrained',type=Path)
    p.add_argument('--pretrained-sha256')
    a=p.parse_args();run=prepare(a.run,a.calibration,a.calibration_root,a.initialization,a.pretrained,a.pretrained_sha256)
    print(f'Prepared {run}. Initialization={a.initialization}; calibration={a.calibration}; no training launched.')
    print('Next, explicitly fit Train norm and RQ, then run controller.py all; see README section 8.')

if __name__=='__main__':main()
