"""Isolated source-calibration search. All target evaluation uses fixed Val."""
import os
import sys
import time
from pathlib import Path
from collections import defaultdict, Counter

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, '/pub_data/zjl/task103_ring_rq_scaling/explorer')
import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import nnls
from scipy.optimize import isotonic_regression
from data import (Inventory, OUTPUT, STAGES, read, write, npz, pair_native, bsq_at,
                  bsq_routes, target_clock, interpolate, normalize_time, numbers)
from analyze import moments
from cmcu_calibration.quality import press_events
from cmcu_calibration.calibration import fit_lookup, predict_lookup
from smooth_calibration import (HistoricalFits, source_points, smooth_fit, check_sources,
                                BANDS, EDGES, summarize, fixed_at)

HERE = Path(__file__).resolve().parent
CONFIGS = {
    'original': ('original',),
    'uniform6': ('legacy',),
    'affine': ('spline', 'uniform', 1, 1),
    'pchip_blocks': ('pchip', 'points'),
    'pchip_press': ('pchip', 'press'),
    'linear_blocks': ('linear', 'points'),
    'isotonic_press': ('isotonic', 'press'),
}
for layout in ('uniform', 'quantile', 'force'):
    for spans in (4, 8, 16):
        for degree in (1, 3):
            CONFIGS[f'{layout}{spans}_d{degree}'] = ('spline', layout, spans, degree)
for spans in (6, 12):
    CONFIGS[f'force{spans}_d2'] = ('spline', 'force', spans, 2)
NAMES = list(CONFIGS)


def source_data(pair, events, zero, finger):
    ref = pair['bsq_force_N']-zero
    ad = pair['cmcu_ad'][:,finger]
    sync = pair['nearest_delta_ns'][:,finger//5] <= 20_000_000
    quiet = sync & (pair['sync_ts_ns'] < pair['sync_ts_ns'][0]+1_000_000_000) & (abs(ref)<=.05)
    xs, ys, groups = [ad[quiet]], [np.zeros(quiet.sum())], [np.zeros(quiet.sum(),int)]
    for event in events:
        if event['eligible'] and event['target_index']==finger:
            ids = np.arange(event['start_idx'],event['end_idx'])
            ids = ids[sync[ids] & (ref[ids]>=0) & (ref[ids]<=25) & np.isfinite(ad[ids])]
            xs.append(ad[ids]); ys.append(ref[ids])
            groups.append(np.full(len(ids),event['event'],int))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)


def aggregate(x,y,g,balance=False):
    support, inverse, counts = np.unique(x,return_inverse=True,return_counts=True)
    medians = np.array([np.median(y[inverse==j]) for j in range(len(support))])
    weights = counts.astype(float)
    if balance:
        _,gi,gcounts = np.unique(g,return_inverse=True,return_counts=True)
        weights = np.bincount(inverse,weights=1/gcounts[gi])
    return support, medians, weights


def fit(data,name):
    x,y,g = data
    spec = CONFIGS[name]
    original = fit_lookup(x,y)
    sx, sy = np.array(original['ad']), np.array(original['force_N'])
    lo = sx[np.searchsorted(sy,0.,side='right')-1] if sy[0]==0 else sx[0]
    hi, anchor = sx[-1], sy[0]
    if spec[0]=='original' or hi==lo:
        return lambda q: predict_lookup(q, original)
    if spec[0]=='legacy':
        return smooth_fit(x,y,original,0.)
    if spec[0] in ('pchip','linear','isotonic'):
        a,b,w = aggregate(x,y,g,spec[1]=='press')
        b = isotonic_regression(b,weights=w).x
        lo = a[np.searchsorted(b,0.,side='right')-1] if b[0]==0 else a[0]
        anchor = b[0]
        if spec[0]=='isotonic':
            return lambda q: np.interp(q,a,b,left=np.nan,right=np.nan)
        starts = np.r_[0,np.flatnonzero(np.diff(b)>0)+1]
        ends = np.r_[starts[1:],len(b)]
        centers = np.array([np.average(a[l:r],weights=w[l:r]) for l,r in zip(starts,ends)])
        levels = b[starts]
        # Pin the full original zero segment and original domain endpoints.
        keep = levels>0 if levels[0]==0 else np.ones(len(levels),bool)
        cx,cy = centers[keep],levels[keep]
        cx,cy = np.r_[lo,cx,hi],np.r_[anchor,cy,b[-1]]
        cx,unique = np.unique(cx,return_index=True);cy=cy[unique]
        base = PchipInterpolator(cx,cy,extrapolate=False) if spec[0]=='pchip' else lambda q:np.interp(q,cx,cy)
        def curve(q):
            value = base(np.maximum(q,lo))
            return np.where((q>=sx[0])&(q<=hi),value,np.nan)
        return curve
    _,layout,spans,degree = spec
    a,b,w = aggregate(x,y,g)
    use = a>=lo
    u = (a[use]-lo)/(hi-lo)
    if layout=='uniform':
        interior=np.linspace(0,1,spans+1)[1:-1]
    elif layout=='quantile':
        interior=np.quantile(u,np.arange(1,spans)/spans)
    else:
        unique,first = np.unique(sy,return_index=True)
        last=np.r_[first[1:]-1,len(sy)-1]
        centers=(sx[first]+sx[last])/2
        levels=np.linspace(anchor,sy[-1],spans+1)[1:-1]
        interior=(np.interp(levels,unique,centers)-lo)/(hi-lo)
    interior=np.unique(interior[(interior>1e-7)&(interior<1-1e-7)])
    knots=np.r_[np.zeros(degree+1),interior,np.ones(degree+1)]
    count=len(knots)-degree-1
    increments=np.tril(np.ones((count,count-1)),k=-1)
    basis=BSpline(knots,np.eye(count),degree,extrapolate=False)
    # A small slope floor prevents nonzero-force plateaus with little amplitude bias.
    widths=knots[degree+1:degree+count]-knots[1:count]
    floor=.002*(sy[-1]-anchor)*widths/degree
    if degree>1 and lo>sx[0]:
        increments=increments[:,1:];floor=floor[1:]
    design=basis(u)@increments
    weight=np.sqrt(w[use]/w.sum())
    residual=(b[use]-anchor-design@floor)*weight
    coefficients,_=nnls(design*weight[:,None],residual,maxiter=5000)
    spline=BSpline(knots,anchor+increments@(coefficients+floor),degree,extrapolate=False)
    def curve(q):
        value=spline(np.maximum((q-lo)/(hi-lo),0.))
        return np.where((q>=sx[0])&(q<=hi),value,np.nan)
    return curve


def main():
    start=time.perf_counter()
    check_sources()
    inv=Inventory()
    baseline=read(OUTPUT/'smooth_calibration.json')
    assets=HistoricalFits(inv,set(inv.split['val']))
    pairs={p['id']:p for p in baseline['recording_pairs']}
    needs=defaultdict(set)
    for row in inv.val:
        if row['recording_id'] in pairs:
            sid=pairs[row['recording_id']]['source']
            needs[sid].update(range(0 if row['side']=='left' else 5,5 if row['side']=='left' else 10))
    fitted={};cv_rows=[];choice={};fit_seconds=Counter();fit_counts=Counter()
    for n,(sid,fingers) in enumerate(sorted(needs.items()),1):
        target=next(p['id'] for p in pairs.values() if p['source']==sid)
        folder=assets.links[target][0]
        source=assets.original[sid]
        pair=pair_native(npz(assets.native[sid]))
        zero=read(folder/'quality'/f'{sid}.json')['quality']['zero_N']
        events=press_events(pair,zero)
        for finger in sorted(fingers):
            if str(finger) not in source['channels']:
                continue
            data=source_data(pair,events,zero,finger)
            original=fit_lookup(data[0],data[1])
            assert original==source['channels'][str(finger)]
            press_ids=np.unique(data[2][data[2]>0])
            losses=defaultdict(list)
            # Hold out complete presses; all variants share the remaining source AD domain.
            if len(press_ids)>=2:
                for press in press_ids:
                    train=data[2]!=press
                    part=tuple(a[train] for a in data)
                    test=(data[2]==press)&(data[0]>=part[0].min())&(data[0]<=part[0].max())
                    if test.sum()<8:continue
                    for name in NAMES:
                        began=time.perf_counter()
                        curve=fit(part,name)
                        fit_seconds[name]+=time.perf_counter()-began;fit_counts[name]+=1
                        prediction=curve(data[0][test])
                        assert np.isfinite(prediction).all()
                        losses[name].append(float(np.mean(abs(prediction-data[1][test]))))
            selected=min(NAMES,key=lambda k:np.mean(losses[k])) if losses else 'original'
            choice[sid,str(finger)]=selected
            cv_rows.append(dict(source=sid,finger=finger,presses=len(press_ids),folds=len(losses.get('original',[])),
                                selected=selected,MAE={k:float(np.mean(v)) for k,v in losses.items() if v}))
            curves={}
            probe=np.linspace(data[0].min(),data[0].max(),2001)
            for name in NAMES:
                began=time.perf_counter()
                curves[name]=fit(data,name)
                fit_seconds[name]+=time.perf_counter()-began;fit_counts[name]+=1
                values=curves[name](probe)
                assert np.isfinite(values).all() and np.min(np.diff(values))>=-1e-7, (sid,finger,name,float(np.nanmin(np.diff(values))))
            curves['source_cv']=curves[selected]
            fitted[sid,finger]=(curves,data)
        print('fitted source',n,'/',len(needs),round(time.perf_counter()-start,1),'s',flush=True)
    print('Fitting complete',round(time.perf_counter()-start,2),flush=True)
    names=[*NAMES,'source_cv']
    metrics=defaultdict(lambda:np.zeros(8))
    flat=defaultdict(lambda:np.zeros(2))
    examples={c['id']:dict(c,series=[c['series'][0]],scores={}) for c in baseline['cases']}
    cache={}
    for row_id,row in enumerate(inv.val):
        rid=row['recording_id']; side=row['side']; stage=row['stage'];person=row['subject']
        if rid not in pairs:continue
        sid=pairs[rid]['source']
        if cache.get('id')!=rid:
            arrays=npz(row['native']);label=npz(row['labels'])
            cache=dict(id=rid,arrays=arrays,label=label,route=bsq_routes(arrays,stage))
        arrays,label,route=cache['arrays'],cache['label'],cache['route']
        if route is None:continue
        assert sid==str(label['source_id']) and sid!=rid and row['split']=='val'
        clock=target_clock(row,inv.windows[row_id])
        native_clock=arrays[side+'_t'];valid=label[side+'_valid'];ad=arrays[side+'_ad']
        old,mask=interpolate(native_clock,label[side+'_calibrated_N'],valid,clock)
        ref,eligible,rest=bsq_at(route,clock,side)
        mask &= eligible
        if stage==STAGES[1]:mask&=(mask.sum(axis=1)==2)[:,None]
        if not mask.any():continue
        native_ref,native_mask,native_rest=bsq_at(route,native_clock,side)
        native_mask &= valid & ~native_rest & fixed_at(native_clock,row,inv.windows[row_id])[:,None]
        if stage==STAGES[1]:native_mask&=(native_mask.sum(axis=1)==2)[:,None]
        binned=np.where(rest,0,1+np.searchsorted(EDGES,ref,side='right')[:,None])
        origin=min(h['start_ns'] for h in inv.records[rid]['hands'].values())
        for finger in range(5):
            used=mask[:,finger]
            if not used.any():continue
            key=(sid,finger+5*(side=='right'))
            curves,_=fitted[key]
            for name,curve in curves.items():
                native=np.where(valid[:,finger],curve(ad[:,finger]),np.nan)
                pred,pred_mask=interpolate(native_clock,native[:,None],valid[:,finger,None],clock)
                pred=pred[:,0]
                assert pred_mask[used,0].all()
                if name=='original':
                    np.testing.assert_allclose(pred[used],old[used,finger],rtol=0,atol=3e-6)
                active=used & ~rest[:,finger]
                steps=(native_mask[1:,finger]&native_mask[:-1,finger]&
                       (np.diff(native_clock)<=20_000_000)&(np.diff(ad[:,finger])!=0))
                flat[name]+=[int(steps.sum()),int((abs(np.diff(native)[steps])<=1e-6).sum())]
                for group in ('all',stage,person):
                    for band in ('all','active',*range(len(BANDS))):
                        choose=used if band=='all' else active if band=='active' else used&(binned[:,finger]==band)
                        if choose.any():metrics[name,group,str(band)]+=moments(pred[choose],ref[choose])
                if rid in examples and examples[rid]['side']==side and examples[rid]['finger']==finger:
                    e=examples[rid]
                    show=(native_clock>=e['lo']-250_000_000)&(native_clock<=e['hi']+250_000_000)
                    e['series'].append(dict(key=name,t=numbers(normalize_time(native_clock[show],origin),5),
                                             y=numbers(native[show])))
                    interval=active&(clock>=e['lo'])&(clock<=e['hi'])
                    e['scores'][name]=summarize(moments(pred[interval],ref[interval]))
    summary={name:{group:{band:dict(points=int(v[0]),**summarize(v))
                         for (method,g,band),v in metrics.items() if method==name and g==group}
                   for group in ['all',*STAGES,*sorted(inv.split['val'])]} for name in names}
    for name in names:
        person_stats=[summary[name][person]['active'] for person in sorted(inv.split['val'])]
        summary[name]['macro_active_MAE']=float(np.mean([p['MAE'] for p in person_stats]))
    best=min(names,key=lambda n:summary[n]['macro_active_MAE'])
    print('BEST_VAL',best,summary[best]['macro_active_MAE'],flush=True)
    mappings=[]
    for case in baseline['cases']:
        key=(case['source'],case['finger']+5*(case['side']=='right'))
        curves,data=fitted[key]
        q=np.linspace(data[0].min(),data[0].max(),1200)
        mappings.append(dict(source=key[0],finger=key[1],ad=numbers(data[0],1),bsq=numbers(data[1]),
                             query=numbers(q,2),curves={n:numbers(curves[n](q)) for n in names},
                             target=case['id'],selected=choice[key[0],str(key[1])]))
    result=dict(reference_sha256=inv.release['reference_sha256'],configs=CONFIGS,summary=summary,
                people=sorted(inv.split['val']),cv=cv_rows,selection_counts=dict(Counter(choice.values())),
                fit_seconds=dict(fit_seconds),fit_counts=dict(fit_counts),elapsed_seconds=time.perf_counter()-start,
                plateau={n:dict(pairs=int(v[0]),flat=int(v[1]),rate=float(v[1]/v[0])) for n,v in flat.items()},
                best_val=best,cases=list(examples.values()),mappings=mappings)
    write(HERE/'results.json',result)
    print('complete',round(result['elapsed_seconds'],2),'s',len(cv_rows),'source-finger fits',flush=True)


if __name__=='__main__':
    main()
