"""Masked source A/ordinal objectives. Invalid targets never enter arithmetic."""
import math
import torch
from torch.nn import functional as F

def a_loss(pred, raw, norm, valid):
    from losses import a_loss as reference
    if valid.dtype != torch.bool or valid.shape != raw.shape or pred.shape != raw.shape:
        raise ValueError('Shape-matched boolean force mask required')
    if bool(valid.all()): return reference(pred, raw, norm)
    if not bool(torch.isfinite(raw[valid]).all()) or not bool(torch.isfinite(pred[valid]).all()):
        raise ValueError('Nonfinite value at a valid target')
    mean = torch.as_tensor(norm['force_mean'], device=pred.device).view(1, 5, 1)
    scale = torch.as_tensor(norm['force_std'], device=pred.device).view(1, 5, 1)
    if not bool((scale > 0).all()): raise ValueError('Invalid force normalization')
    pp = torch.where(valid, pred, 0); yy = torch.where(valid, raw, mean)
    physical = pp*scale+mean; y = (yy-mean)/scale
    count = valid.sum((0, 2)); safe = count.clamp_min(1)
    pc = (pp-(pp*valid).sum((0, 2))[None, :, None]/safe[None, :, None])*valid
    yc = (y-(y*valid).sum((0, 2))[None, :, None]/safe[None, :, None])*valid
    vp = pc.square().sum((0, 2)); vy = yc.square().sum((0, 2))
    corr = (pc*yc).sum((0, 2))/(vp*vy).clamp_min(1e-8).sqrt()
    weights = (yy.abs()*valid).sum((0, 2))/safe
    wc = weights*((vp > 1e-8) & (vy > 1e-8) & (count > 0))
    cw = (wc*corr).sum()/wc.sum().clamp_min(1e-8)
    eps = torch.minimum(torch.where(valid, yy.abs(), 0).amax()*.05, raw.new_tensor(.5)).clamp_min(1e-6)
    active = valid & (yy.abs() > eps); n = active.sum((0, 2)); wm = weights*(n > 0)
    error = torch.where(valid, (physical-yy).abs(), 0)
    per_mape = (error/yy.abs().clamp_min(eps)*active).sum((0, 2))/n.clamp_min(1)
    mape = (wm*per_mape).sum()/wm.sum().clamp_min(1e-8)
    mae = error.sum()/valid.sum().clamp_min(1)
    value = .5*(1-cw)+.1*mape+.15*mae
    if not bool(valid.any()): value = pp.sum()*0
    return value, dict(corr=cw, mape_ratio=mape, mae=mae), physical

def valid_pairs(valid, seed, pairs=2048):
    """Uniform distinct valid-time pairs per window/finger, with replacement."""
    from source.ordinal import indices
    if bool(valid.all()):
        a, b = indices(valid.shape, seed)
        return a.to(valid.device), b.to(valid.device), torch.ones_like(a, device=valid.device, dtype=torch.bool)
    m = valid.detach().cpu(); count = m.sum(-1, keepdim=True)
    order = torch.argsort((~m).to(torch.int64), dim=-1, stable=True)
    g = torch.Generator(device='cpu').manual_seed(seed)
    a = (torch.rand((*m.shape[:-1], pairs), generator=g)*count.clamp_min(1)).long()
    b = (torch.rand((*m.shape[:-1], pairs), generator=g)*(count-1).clamp_min(1)).long()
    b += b >= a; b.clamp_(max=m.shape[-1]-1)
    ok = (count >= 2).expand_as(a)
    return torch.gather(order, -1, a).to(valid.device), torch.gather(order, -1, b).to(valid.device), ok.to(valid.device)

def differences(raw, valid, seed):
    a, b, ok = valid_pairs(valid, seed)
    y = torch.where(valid, raw, 0)
    return torch.gather(y, 2, a)-torch.gather(y, 2, b), a, b, ok

def ordinal(pred, raw, temperature, seed, valid):
    from source.ordinal import ordinal as reference
    if bool(valid.all()): return reference(pred, raw, temperature, seed)
    dy, a, b, ok = differences(raw, valid, seed)
    p = torch.where(valid, pred, 0)
    dp = torch.gather(p, 2, a)-torch.gather(p, 2, b)
    use = ok & (dy != 0)
    t = torch.as_tensor(temperature, device=pred.device).view(1, 5, 1)
    if not bool(torch.isfinite(t).all() & (t > 0).all()): raise ValueError('Invalid ordinal temperatures')
    terms = F.softplus(-dy.sign()*dp/t)/math.log(2)
    return (terms*use).sum()/use.sum().clamp_min(1), dict(valid_pairs=int(use.sum()), total_pairs=use.numel())
