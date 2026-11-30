"""Test a separate <1 N region on frozen Val, retaining all target masks."""
import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import calibration_search as search
import low_force_models
import numpy as np

METHODS = ('original', 'force4_d3', 'quantile8_d3', *low_force_models.CONFIGS)
ARCHIVE = Path('/pub_data/zjl/task103_ring_rq_scaling/explorer/releases/'
               'calibration_search_side_20261130/results.json')
BANDS = ('all', 'rest', 'active', 'below1', 'atleast1', '1to2', '2to5', '5to10', 'atleast10')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    out = parser.parse_args().output_dir
    archive = search.read(ARCHIVE)
    search.check_sources()
    inv = search.Inventory()
    assert inv.release['reference_sha256'] == archive['reference_sha256']
    sources = search.HistoricalFits(inv, set(inv.split['val']))
    baseline = search.read(search.OUTPUT/'smooth_calibration.json')
    pairs = {p['id']: p for p in baseline['recording_pairs']}
    targets = {p['source']: p['id'] for p in baseline['recording_pairs']}
    model_meta = {}

    @lru_cache(maxsize=None)
    def source(sid):
        folder = sources.links[targets[sid]][0]
        pair = search.pair_native(search.npz(sources.native[sid]))
        zero = search.read(folder/'quality'/f'{sid}.json')['quality']['zero_N']
        return pair, search.press_events(pair, zero), zero

    @lru_cache(maxsize=None)
    def curves(sid, finger):
        pair, events, zero = source(sid)
        data = search.source_data(pair, events, zero, finger)
        assert search.fit_lookup(data[0], data[1]) == sources.original[sid]['channels'][str(finger)]
        result = {name: search.fit(data, name) for name in METHODS[:3]}
        for name in METHODS[3:]:
            result[name], meta = low_force_models.fit(data, name)
            model_meta[sid, finger, name] = meta
        return result

    metrics = defaultdict(lambda: np.zeros(8))
    errors = defaultdict(list)
    cache = {}
    metadata = {}
    cases = {c['id']: dict(c, series=[c['series'][0]]) for c in baseline['cases']}
    for row_id, row in enumerate(inv.val):
        rid, side, stage, person = (row[k] for k in ('recording_id', 'side', 'stage', 'subject'))
        if rid not in pairs:
            continue
        sid = pairs[rid]['source']
        if cache.get('id') != rid:
            arrays, label = search.npz(row['native']), search.npz(row['labels'])
            cache = dict(id=rid, arrays=arrays, label=label, route=search.bsq_routes(arrays, stage))
        arrays, label, route = (cache[k] for k in ('arrays', 'label', 'route'))
        if route is None:
            continue
        assert sid == str(label['source_id']) and sid != rid and row['split'] == 'val'
        clock = search.target_clock(row, inv.windows[row_id])
        native_clock, valid, ad = arrays[side+'_t'], label[side+'_valid'], arrays[side+'_ad']
        old, mask = search.interpolate(native_clock, label[side+'_calibrated_N'], valid, clock)
        ref, eligible, rest = search.bsq_at(route, clock, side)
        mask &= eligible
        if stage == search.STAGES[1]:
            mask &= (mask.sum(axis=1) == 2)[:, None]
        for finger in range(5):
            used = mask[:, finger]
            if not used.any():
                continue
            active = used & ~rest[:, finger]
            selectors = dict(all=used, rest=used & rest[:, finger], active=active,
                             below1=active & (ref<1), atleast1=active & (ref>=1),
                             **{'1to2':active & (ref>=1) & (ref<2),
                                '2to5':active & (ref>=2) & (ref<5),
                                '5to10':active & (ref>=5) & (ref<10),
                                'atleast10':active & (ref>=10)})
            metadata[rid] = dict(person=person, stage=stage)
            for name, curve in curves(sid, finger+5*(side=='right')).items():
                native = np.where(valid[:, finger], curve(ad[:, finger]), np.nan)
                pred, pred_mask = search.interpolate(native_clock, native[:, None], valid[:, finger, None], clock)
                pred = pred[:, 0]
                assert pred_mask[used, 0].all() and np.isfinite(pred[used]).all()
                if name == 'original':
                    np.testing.assert_allclose(pred[used], old[used, finger], atol=3e-6, rtol=0)
                for band, choose in selectors.items():
                    if choose.any():
                        values = search.moments(pred[choose], ref[choose])
                        for group in ('all', person, rid):
                            metrics[name, group, band] += values
                errors[name].append(np.abs(pred[active]-ref[active]))
                if rid in cases and cases[rid]['side'] == side and cases[rid]['finger'] == finger:
                    c = cases[rid]
                    origin = min(h['start_ns'] for h in inv.records[rid]['hands'].values())
                    show = (native_clock >= c['lo']-250_000_000) & (native_clock <= c['hi']+250_000_000)
                    c['series'].append(dict(key=name, t=search.numbers(search.normalize_time(native_clock[show], origin), 5),
                                            y=search.numbers(native[show])))
    people = sorted(inv.split['val'])
    recordings = sorted(metadata)
    people_names = {p: f'P{i+1}' for i, p in enumerate(people)}
    recording_names = {r: f'R{i+1:02d}' for i, r in enumerate(recordings)}
    summary = dict(reference_sha256=archive['reference_sha256'], threshold_N=1.,
                   people=len(people), recordings=len(recordings), methods={})

    def stat(name, group, band):
        values = metrics[name, group, band]
        return dict(points=int(values[0]), **search.summarize(values))

    for name in METHODS:
        if name in METHODS[:3]:
            for band in ('all', 'active'):
                actual, expected = stat(name, 'all', band), archive['summary'][name]['all'][band]
                assert actual['points'] == expected['points']
                np.testing.assert_allclose(actual['MAE'], expected['MAE'], atol=1e-10, rtol=0)
            for person in people:
                np.testing.assert_allclose(stat(name, person, 'active')['MAE'],
                                            archive['summary'][name][person]['active']['MAE'], atol=1e-10, rtol=0)
        by_person = {people_names[p]: {b: stat(name, p, b) for b in BANDS} for p in people}
        by_recording = {recording_names[r]: {b: stat(name, r, b) for b in BANDS} for r in recordings}
        pooled_errors = np.concatenate(errors[name])
        record_mae = [r['active']['MAE'] for r in by_recording.values()]
        values = [v for (sid, finger, method), v in model_meta.items() if method == name]
        cuts = [v['fitted_force_at_cut_N'] for v in values if 'fitted_force_at_cut_N' in v]
        summary['methods'][name] = dict(
            bands={b: stat(name, 'all', b) for b in BANDS}, by_person=by_person, by_recording=by_recording,
            macro_active_MAE=float(np.mean([v['active']['MAE'] for v in by_person.values()])),
            worst_person_MAE=max(v['active']['MAE'] for v in by_person.values()),
            worst_recording_MAE=max(record_mae),
            worst_10pct_recordings_MAE=float(np.sort(record_mae)[-int(np.ceil(len(record_mae)*.1)):].mean()),
            active_AE_P95=float(np.quantile(pooled_errors, .95)),
            fallback_counts=dict(Counter(v.get('fallback', 'applied') for v in values)),
            cut_force_range_N=[min(cuts), max(cuts)] if cuts else None)
    detail = dict(metadata=metadata, model_meta=[dict(source=s, finger=f, method=m, **v)
                  for (s, f, m), v in model_meta.items()], cases=list(cases.values()))
    search.write(out/'low_force_detail.json', detail)
    search.write(out/'low_force_summary.json', summary)
    print(json.dumps({n:{k:v for k,v in r.items() if k not in ('by_person','by_recording')}
                      for n,r in summary['methods'].items()}, indent=2))


if __name__ == '__main__':
    main()
