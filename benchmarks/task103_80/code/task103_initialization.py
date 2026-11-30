"""Audited phase1 transfer. New Task103 head/RQ retain their matched semantics."""
from pathlib import Path
import hashlib
import torch

OUTPUT_PREFIXES=('output_head.','rq_readout.')
def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def transfer_backbone(model,checkpoint,expected_sha256):
    path=Path(checkpoint)
    if not expected_sha256 or file_sha(path)!=expected_sha256:
        raise ValueError('Pretrained phase1 checksum missing or mismatched')
    payload=torch.load(path,map_location='cpu',weights_only=False)
    phase=payload.get('phase',payload.get('binding',{}).get('phase')) if isinstance(payload,dict) else None
    if phase is not None and phase!=1:raise ValueError('Expected phase1, never published phase2 best')
    source=payload.get('model',payload.get('state_dict',payload))
    if source and all(k.startswith('module.') for k in source):source={k[7:]:v for k,v in source.items()}
    target=model.state_dict();keys=[k for k in target if not k.startswith(OUTPUT_PREFIXES)]
    if not keys:raise ValueError('No transferable backbone tensors')
    for k in keys:
        if k not in source or source[k].shape!=target[k].shape or source[k].dtype!=target[k].dtype:
            raise ValueError('Backbone checkpoint mismatch: '+k)
        if source[k].is_floating_point() and not torch.isfinite(source[k]).all():raise ValueError('Nonfinite pretrained tensor: '+k)
    unexpected=[k for k in source if k not in target and not k.startswith(OUTPUT_PREFIXES)]
    if unexpected:raise ValueError('Unexpected backbone tensors: '+str(unexpected[:5]))
    for k in keys:target[k]=source[k]
    model.load_state_dict(target,strict=True)
    return dict(checkpoint=str(path.resolve()),sha256=expected_sha256,embedded_phase=phase,
                loaded_tensors=len(keys),loading='Encoder+Decoder/backbone only; new output_head and Task103 RQ unchanged')

def apply_initialization(model,config):
    mode=config.get('initialization','two_stage')
    if mode=='scratch':return None
    if mode!='pretrained_phase1':raise ValueError('Unknown downstream initialization: '+mode)
    if config.get('pretrained_mode','backbone')!='backbone':
        raise ValueError('Full-head transfer requires a separate matched norm/RQ protocol')
    checkpoint=config.get('pretrained_checkpoint');expected=config.get('pretrained_sha256')
    if not checkpoint or not expected:raise ValueError('Original phase1 checkpoint and checksum not supplied yet')
    transfer_backbone(model,checkpoint,expected)
    return expected
