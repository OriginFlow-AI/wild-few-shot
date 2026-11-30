"""Read-only extrapolation diagnostics on source press holdouts and fixed Val.

Production prediction remains in-domain only. This script deliberately exposes
unconstrained extrapolation failures and writes only its explicit output folder.
"""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import time

import calibration_search as search
import numpy as np
from scipy.interpolate import BSpline

FAMILIES = {'force4': ('force', 4), 'quantile8': ('quantile', 8)}
STRATEGIES = ('clamp', 'tangent', 'secant10', 'cubic')
EDGES = np.array([.01, .02, .05, .10, .20])
BINS = ('0-1%', '1-2%', '2-5%', '5-10%', '10-20%', '>20%')
ARCHIVE = Path('/pub_data/zjl/task103_ring_rq_scaling/explorer/releases/'
               'calibration_search_side_20261130/results.json')


def portable_module():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('cmcu_calibration._extrapolation_baseline',
                                                 root/'cmcu_calibration/monotone.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0)
    assert np.isfinite(values).all()
    return dict(count=len(values), min=float(values.min()), median=float(np.median(values)),
                p90=float(np.quantile(values, .9)), p95=float(np.quantile(values, .95)),
                max=float(values.max()))


def extrapolator(model, portable):
    if model['kind'] == 'lookup':
        lo, hi = model['original']['ad'][0], model['original']['ad'][-1]
        endpoint = float(portable.predict_monotone_spline(hi, model))
        slope = secant = 0.
        raw = lambda q: np.full(np.shape(q), endpoint)
        derivative = lambda q: np.zeros(np.shape(q))
    else:
        lo, hi = model['observed_ad_range']
        left, right = model['spline_ad_range']
        spline = BSpline(model['knots'], model['coefficients'], model['degree'], extrapolate=True)
        raw = lambda q: spline((np.asarray(q)-left)/(right-left))
        derivative = lambda q: spline((np.asarray(q)-left)/(right-left), nu=1)/(right-left)
        endpoint = float(raw(hi))
        slope = max(0., float(derivative(hi)))
        secant = max(0., (endpoint-float(portable.predict_monotone_spline(hi-.1*(hi-lo), model)))/(.1*(hi-lo)))

    def predict(q, method):
        q = np.asarray(q, dtype=float)
        value = portable.predict_monotone_spline(np.clip(q, lo, hi), model)
        if method == 'clamp':
            upper = endpoint
        elif method == 'tangent':
            upper = endpoint+slope*(q-hi)
        elif method == 'secant10':
            upper = endpoint+secant*(q-hi)
        elif method == 'cubic':
            upper = raw(q)
        else:
            raise ValueError(method)
        return np.where(q>hi, upper, value)

    return dict(lo=lo, hi=hi, span=hi-lo, endpoint=endpoint, slope=slope,
                secant=secant, predict=predict, derivative=derivative)


class Scores:
    def __init__(self):
        self.errors = defaultdict(list)
        self.predictions = defaultdict(list)
        self.group_mae = defaultdict(list)

    def add(self, family, method, distance, prediction, reference, group=True):
        if not len(reference):
            return
        assert np.isfinite(prediction).all() and np.isfinite(reference).all()
        errors = np.abs(prediction-reference)
        bands = np.searchsorted(EDGES, distance, side='left')
        for band in ('all', *BINS):
            mask = np.ones(len(errors), bool) if band == 'all' else bands == BINS.index(band)
            if mask.any():
                key = (family, method, band)
                self.errors[key].append(errors[mask])
                self.predictions[key].append(prediction[mask])
                if group:
                    self.group_mae[key].append(float(errors[mask].mean()))

    def summary(self):
        result = {}
        for (family, method, band), values in self.errors.items():
            error = np.concatenate(values)
            pred = np.concatenate(self.predictions[family, method, band])
            groups = self.group_mae[family, method, band]
            result.setdefault(family, {}).setdefault(method, {})[band] = dict(
                points=len(error), MAE_N=float(error.mean()), AE_P95_N=float(np.quantile(error, .95)),
                max_AE_N=float(error.max()), negative_predictions=int((pred<0).sum()),
                above100N_predictions=int((pred>100).sum()),
                contributing_groups=len(groups), group_macro_MAE_N=float(np.mean(groups)) if groups else None)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    out = parser.parse_args().output_dir
    began = time.perf_counter()
    portable = portable_module()
    search.check_sources()
    inv = search.Inventory()
    archive = search.read(ARCHIVE)
    assert inv.release['reference_sha256'] == archive['reference_sha256']
    sources = search.HistoricalFits(inv, set(inv.split['val']))
    pairs = {p['id']:p for p in search.read(search.OUTPUT/'smooth_calibration.json')['recording_pairs']}
    targets = {p['source']:p['id'] for p in pairs.values()}
    needed = defaultdict(list)
    for row in archive['cv']:
        needed[row['source']].append(row['finger'])
    models = {}
    source_rows = []
    cv = Scores()
    counts = Counter()
    holdout_variation = defaultdict(list)
    cv_ids = set()
    cv_people = set()
    for sid, fingers in sorted(needed.items()):
        folder = sources.links[targets[sid]][0]
        pair = search.pair_native(search.npz(sources.native[sid]))
        zero = search.read(folder/'quality'/f'{sid}.json')['quality']['zero_N']
        events = search.press_events(pair, zero)
        for finger in fingers:
            data = search.source_data(pair, events, zero, finger)
            original = search.fit_lookup(data[0], data[1])
            assert original == sources.original[sid]['channels'][str(finger)]
            full_hi, full_span = data[0].max(), np.ptp(data[0])
            row = dict(source=sid, finger=finger, full_AD_range=[float(data[0].min()), float(full_hi)], families={})
            for family, (layout, spans) in FAMILIES.items():
                model = portable.fit_monotone_spline(data[0], data[1], layout=layout, spans=spans, original=original)
                extra = extrapolator(model, portable)
                models[sid, finger, family] = extra
                fractions = np.array([0, .01, .02, .05, .1, .2, .5])
                q = extra['hi']+fractions*extra['span']
                row['families'][family] = dict(
                    endpoint_N=extra['endpoint'], endpoint_N_per_1pct_AD=extra['slope']*extra['span']*.01,
                    last_span_fraction=(model['ad_breaks'][-1]-model['ad_breaks'][-2])/extra['span'] if model['kind']=='monotone_bspline' else 1.,
                    endpoint_N_per_AD_count=extra['slope'], secant10_N_per_1pct_AD=extra['secant']*extra['span']*.01,
                    fractions=fractions.tolist(), cubic_slope_N_per_1pct_AD=(extra['derivative'](q)*extra['span']*.01).tolist(),
                    predictions={method:extra['predict'](q, method).tolist() for method in STRATEGIES},
                    perturbation_0p1pct_AD_at_5pct_excess_N={method:float(abs(extra['predict'](full_hi+.051*full_span, method)-
                                                                          extra['predict'](full_hi+.049*full_span, method))/2)
                                                            for method in STRATEGIES})
            source_rows.append(row)
            presses = np.unique(data[2][data[2]>0])
            if len(presses)<2:
                counts['source_fingers_without_two_presses'] += 1
                continue
            fold_predictions = defaultdict(list)
            for press in presses:
                train = data[2] != press
                part = tuple(a[train] for a in data)
                original_part = search.fit_lookup(part[0], part[1])
                if original_part is None:
                    counts['invalid_training_fold'] += 1
                    continue
                counts['source_press_folds'] += 1
                test = (data[2] == press) & (data[0]>part[0].max())
                if test.any():
                    counts['source_folds_with_upper_excess'] += 1
                    cv_ids.add(sid)
                    cv_people.add(sources.original[sid]['subject'])
                distance = (data[0][test]-part[0].max())/np.ptp(part[0])
                for family, (layout, spans) in FAMILIES.items():
                    model = portable.fit_monotone_spline(part[0], part[1], layout=layout, spans=spans, original=original_part)
                    extra = extrapolator(model, portable)
                    for method in STRATEGIES:
                        prediction = extra['predict'](data[0][test], method)
                        cv.add(family, method, distance, prediction, data[1][test])
                        fold_predictions[family, method].append(float(extra['predict'](full_hi+.05*full_span, method)))
            for (family, method), values in fold_predictions.items():
                if len(values)>=2:
                    holdout_variation[family, method].append(float(np.ptp(values)))
        print('source complete', len(source_rows), 'maps', round(time.perf_counter()-began, 1), flush=True)

    sensitivity = {}
    for family in FAMILIES:
        rows = [r['families'][family] for r in source_rows]
        sensitivity[family] = dict(
            endpoint_force_N=distribution([v['endpoint_N'] for v in rows]),
            last_span_fraction_of_observed_AD_range=distribution([v['last_span_fraction'] for v in rows]),
            endpoint_N_per_1pct_AD=distribution([v['endpoint_N_per_1pct_AD'] for v in rows]),
            endpoint_N_per_AD_count=distribution([v['endpoint_N_per_AD_count'] for v in rows]),
            secant10_N_per_1pct_AD=distribution([v['secant10_N_per_1pct_AD'] for v in rows]),
            perturbation_0p1pct_AD_at_5pct_excess_N={method:distribution([v['perturbation_0p1pct_AD_at_5pct_excess_N'][method] for v in rows]) for method in STRATEGIES},
            leave_one_press_prediction_spread_at_full_range_plus5pct_N={method:distribution(holdout_variation[family, method]) for method in STRATEGIES},
            cubic_probe={str(frac):dict(negative_slope_sources=sum(v['cubic_slope_N_per_1pct_AD'][j]<-1e-9 for v in rows),
                                        negative_force_sources=sum(v['predictions']['cubic'][j]<0 for v in rows))
                         for j, frac in enumerate(rows[0]['fractions'])})

    val = Scores()
    coverage = Counter()
    lower_reference, lower_active_reference, upper_reference, upper_distance = [], [], [], []
    force_band_errors = defaultdict(list)
    upper_ids, upper_people = set(), set()
    detailed_coverage = defaultdict(Counter)
    cache = {}
    for row_id, row in enumerate(inv.val):
        rid, side, person, stage = (row[k] for k in ('recording_id','side','subject','stage'))
        if rid not in pairs:
            continue
        sid = pairs[rid]['source']
        if cache.get('id') != rid:
            arrays, labels = search.npz(row['native']), search.npz(row['labels'])
            cache = dict(id=rid, arrays=arrays, labels=labels, route=search.bsq_routes(arrays, stage))
        arrays, labels, route = (cache[k] for k in ('arrays','labels','route'))
        if route is None:
            continue
        clock = search.target_clock(row, inv.windows[row_id])
        t, ad = arrays[side+'_t'], arrays[side+'_ad']
        valid = labels[side+'_valid']
        assert sid == str(labels['source_id']) and row['split']=='val' and sid!=rid
        _, old_mask = search.interpolate(t, labels[side+'_calibrated_N'], valid, clock)
        ref, eligible, rest = search.bsq_at(route, clock, side)
        old_mask &= eligible
        if stage == search.STAGES[1]:
            old_mask &= (old_mask.sum(axis=1)==2)[:,None]
        coverage['current_valid_points'] += int(old_mask.sum())
        available = np.isfinite(ad)
        for finger in range(5):
            index = finger+5*(side=='right')
            if (sid,index,'force4') not in models:
                available[:,finger] = False
            else:
                expected = search.predict_lookup(ad[:,finger], sources.original[sid]['channels'][str(index)])
                assert np.array_equal(np.isfinite(expected), valid[:,finger]), 'Non-domain rejection requires separate treatment'
        _, mask = search.interpolate(t, ad, available, clock)
        mask &= eligible
        if stage == search.STAGES[1]:
            mask &= (mask.sum(axis=1)==2)[:,None]
        coverage['routed_points_with_source_and_AD'] += int(mask.sum())
        h = np.searchsorted(t, clock).clip(0,len(t)-1)
        l = np.where(t[h]==clock,h,np.maximum(0,h-1))
        for finger in range(5):
            index = finger+5*(side=='right')
            key = (sid,index,'force4')
            if key not in models or not mask[:,finger].any():
                continue
            extra = models[key]
            high = np.maximum(ad[l,finger],ad[h,finger])
            low = np.minimum(ad[l,finger],ad[h,finger])
            upper = (high>extra['hi']) & mask[:,finger]
            lower = (low<extra['lo']) & mask[:,finger]
            mixed = upper & lower
            active = mask[:,finger] & ~rest[:,finger]
            for label, choice in [('upper',upper),('lower',lower),('mixed',mixed),
                                  ('upper_active',upper&active),('lower_active',lower&active)]:
                coverage[label] += int(choice.sum())
                detailed_coverage[rid][label] += int(choice.sum())
            lower_reference.extend(ref[lower&~mixed].tolist())
            lower_active_reference.extend(ref[lower&active&~mixed].tolist())
            upper_reference.extend(ref[upper&~mixed].tolist())
            upper_distance.extend(((high[upper&~mixed]-extra['hi'])/extra['span']).tolist())
            use = upper & active & ~mixed
            if use.any():
                upper_ids.add(rid)
                upper_people.add(person)
            distance = (high[use]-extra['hi'])/extra['span']
            for family in FAMILIES:
                family_model = models[sid,index,family]
                for method in STRATEGIES:
                    native = family_model['predict'](ad[:,finger],method)
                    pred, pred_mask = search.interpolate(t,native[:,None],available[:,finger,None],clock)
                    assert pred_mask[use,0].all()
                    val.add(family,method,distance,pred[use,0],ref[use])
                    for band, chosen in [('BSQ<=25',use&(ref<=25)),('BSQ>25',use&(ref>25))]:
                        if chosen.any():
                            force_band_errors[family,method,band].append(np.abs(pred[chosen,0]-ref[chosen]))
    assert coverage['current_valid_points']==194321, coverage
    counts.update(source_maps=len(source_rows), cv_sources_with_upper_excess=len(cv_ids),
                  cv_people_with_upper_excess=len(cv_people), val_recordings_with_upper_excess=len(upper_ids),
                  val_people_with_upper_excess=len(upper_people))
    coverage['in_domain_companion_points_lost_by_pair_mask'] = (coverage['routed_points_with_source_and_AD']-
        coverage['current_valid_points']-coverage['upper']-coverage['lower']+coverage['mixed'])
    by_force = {}
    for (family,method,band), chunks in force_band_errors.items():
        error = np.concatenate(chunks)
        by_force.setdefault(family,{}).setdefault(method,{})[band] = dict(
            points=len(error),MAE_N=float(error.mean()),AE_P95_N=float(np.quantile(error,.95)))
    summary = dict(reference_sha256=archive['reference_sha256'], counts=dict(counts), coverage=dict(coverage),
                   sensitivity=sensitivity, source_press_holdout_upper=cv.summary(), fixed_val_upper_active=val.summary(),
                   fixed_val_upper_reference_force_bands=by_force,
                   lower_outside_BSQ_N=distribution(lower_reference), upper_outside_BSQ_N=distribution(upper_reference),
                   lower_outside_active_BSQ_N=distribution(lower_active_reference),
                   upper_excess_fraction_of_AD_span=distribution(upper_distance), elapsed_seconds=time.perf_counter()-began)
    detail = dict(source_maps=source_rows, val_recordings={r:dict(v) for r,v in detailed_coverage.items()})
    search.write(out/'extrapolation_summary.json',summary)
    search.write(out/'extrapolation_detail.json',detail)
    print(json.dumps(dict(counts=summary['counts'],coverage=summary['coverage'],elapsed_seconds=summary['elapsed_seconds']),indent=2))


if __name__=='__main__':
    main()
