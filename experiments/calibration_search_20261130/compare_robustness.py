"""Compare candidate tails on the same frozen Val points; run on .1.

Detailed recording identities stay in --output-dir on the private server.
The summary and aggregate figure use anonymous person/recording labels.
"""
import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import calibration_search as search
import numpy as np


METHODS = ('original', 'force4_d3', 'quantile8_d3')
ARCHIVE = Path('/pub_data/zjl/task103_ring_rq_scaling/explorer/releases/'
               'calibration_search_side_20261130/results.json')


def tail_mean(values, fraction):
    values = np.sort(np.asarray(values))
    count = max(1, int(np.ceil(len(values) * fraction)))
    return float(values[-count:].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    out = parser.parse_args().output_dir
    archive = search.read(ARCHIVE)
    search.check_sources()
    inv = search.Inventory()
    assert inv.release['reference_sha256'] == archive['reference_sha256']
    sources = search.HistoricalFits(inv, set(inv.split['val']))
    baseline = search.read(search.OUTPUT / 'smooth_calibration.json')
    pairs = {p['id']: p for p in baseline['recording_pairs']}
    targets = {p['source']: p['id'] for p in baseline['recording_pairs']}

    @lru_cache(maxsize=None)
    def source(sid):
        folder = sources.links[targets[sid]][0]
        pair = search.pair_native(search.npz(sources.native[sid]))
        zero = search.read(folder / 'quality' / f'{sid}.json')['quality']['zero_N']
        return pair, search.press_events(pair, zero), zero

    @lru_cache(maxsize=None)
    def curves(sid, finger):
        pair, events, zero = source(sid)
        data = search.source_data(pair, events, zero, finger)
        assert search.fit_lookup(data[0], data[1]) == sources.original[sid]['channels'][str(finger)]
        return {name: search.fit(data, name) for name in METHODS}

    errors = defaultdict(list)
    totals = defaultdict(lambda: np.zeros(8))
    metadata = {}
    cache = {}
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
        native_clock, valid, ad = arrays[side + '_t'], label[side + '_valid'], arrays[side + '_ad']
        old, mask = search.interpolate(native_clock, label[side + '_calibrated_N'], valid, clock)
        ref, eligible, rest = search.bsq_at(route, clock, side)
        mask &= eligible
        if stage == search.STAGES[1]:
            mask &= (mask.sum(axis=1) == 2)[:, None]
        for finger in range(5):
            used = mask[:, finger]
            if not used.any():
                continue
            active = used & ~rest[:, finger]
            metadata[rid] = dict(person=person, stage=stage)
            for name, curve in curves(sid, finger + 5 * (side == 'right')).items():
                native = np.where(valid[:, finger], curve(ad[:, finger]), np.nan)
                pred, pred_mask = search.interpolate(native_clock, native[:, None], valid[:, finger, None], clock)
                pred = pred[:, 0]
                assert pred_mask[used, 0].all() and np.isfinite(pred[used]).all()
                if name == 'original':
                    np.testing.assert_allclose(pred[used], old[used, finger], rtol=0, atol=3e-6)
                totals[name] += search.moments(pred[used], ref[used])
                if active.any():
                    errors[name, rid].append(np.abs(pred[active] - ref[active]))

    recording_ids = sorted(rid for name, rid in errors if name == 'original')
    people = sorted(inv.split['val'])
    person_names = {p: f'P{i+1}' for i, p in enumerate(people)}
    recording_names = {r: f'R{i+1:02d}' for i, r in enumerate(recording_ids)}
    summary = dict(reference_sha256=archive['reference_sha256'], scope='fixed Val active points',
                   active_recordings=len(recording_ids), people=len(people), methods={})
    detail = dict(metadata=metadata, recordings={})
    for name in METHODS:
        record_errors = {r: np.concatenate(errors[name, r]) for r in recording_ids}
        pooled = np.concatenate(list(record_errors.values()))
        person_mae = {p: float(np.concatenate([v for r, v in record_errors.items()
                                              if metadata[r]['person'] == p]).mean()) for p in people}
        record_mae = {r: float(v.mean()) for r, v in record_errors.items()}
        # Reproduce published aggregates before reporting new tail statistics.
        expected = archive['summary'][name]
        assert int(totals[name][0]) == expected['all']['all']['points']
        np.testing.assert_allclose(search.summarize(totals[name])['MAE'], expected['all']['all']['MAE'], atol=1e-10, rtol=0)
        assert len(pooled) == expected['all']['active']['points']
        np.testing.assert_allclose(pooled.mean(), expected['all']['active']['MAE'], atol=1e-10, rtol=0)
        for p in people:
            np.testing.assert_allclose(person_mae[p], expected[p]['active']['MAE'], atol=1e-10, rtol=0)
        worst_person, worst_record = max(person_mae, key=person_mae.get), max(record_mae, key=record_mae.get)
        person_deltas = {p: person_mae[p] - archive['summary']['original'][p]['active']['MAE'] for p in people}
        summary['methods'][name] = dict(
            active_points=len(pooled), pooled_active_MAE_N=float(pooled.mean()),
            macro_person_active_MAE_N=float(np.mean(list(person_mae.values()))),
            worst_person_active_MAE_N=person_mae[worst_person], worst_person=person_names[worst_person],
            worst_recording_active_MAE_N=record_mae[worst_record], worst_recording=recording_names[worst_record],
            worst_recording_stage=metadata[worst_record]['stage'],
            worst_recording_points=len(record_errors[worst_record]),
            worst_10pct_recordings_mean_MAE_N=tail_mean(list(record_mae.values()), .1),
            active_point_AE_P95_N=float(np.quantile(pooled, .95)),
            active_point_AE_P99_N=float(np.quantile(pooled, .99)),
            worst_5pct_points_mean_AE_N=tail_mean(pooled, .05),
            active_point_max_AE_N=float(pooled.max()),
            max_person_MAE_increase_vs_original_N=max(person_deltas.values()),
            people_improved_vs_original=sum(v < -1e-6 for v in person_deltas.values()),
            person_MAE_N={person_names[p]: v for p, v in person_mae.items()},
            recording_MAE_N={recording_names[r]: v for r, v in record_mae.items()},
        )
        detail['recordings'][name] = {r: dict(active_points=len(record_errors[r]), MAE_N=record_mae[r])
                                      for r in recording_ids}
    original_mae = detail['recordings']['original']
    for name in METHODS:
        rows = detail['recordings'][name]
        deltas = {r: rows[r]['MAE_N'] - original_mae[r]['MAE_N'] for r in recording_ids}
        worst = max(deltas, key=deltas.get)
        summary['methods'][name].update(
            max_recording_MAE_increase_vs_original_N=deltas[worst],
            most_degraded_recording=recording_names[worst],
            recordings_improved_vs_original=sum(v < -1e-6 for v in deltas.values()))
    summary['min_recording_active_points'] = min(r['active_points'] for r in original_mae.values())
    search.write(out / 'robustness_detail.json', detail)
    search.write(out / 'robustness_summary.json', summary)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'original': '#536d91', 'force4_d3': '#087b61', 'quantile8_d3': '#b26e16'}
    labels = {'original': 'Original LUT', 'force4_d3': 'Force knots / 4 cubic spans',
              'quantile8_d3': 'AD quantiles / 8 cubic spans'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name in METHODS:
        row = summary['methods'][name]
        axes[0].plot(list(row['person_MAE_N']), list(row['person_MAE_N'].values()),
                     marker='o', markersize=4, color=colors[name], label=labels[name])
        values = np.sort(list(row['recording_MAE_N'].values()))
        axes[1].plot(np.arange(1, len(values)+1) / len(values) * 100, values,
                     color=colors[name], label=labels[name])
    axes[0].set(title='Each person (8 people)', xlabel='Anonymous person', ylabel='Active-press MAE (N)')
    axes[1].set(title=f'Recording error distribution ({len(recording_ids)} recordings)',
                xlabel='Cumulative recordings (%)', ylabel='Active-press MAE (N)')
    for axis in axes:
        axis.grid(alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Fixed Val: force-based vs AD-quantile calibration', fontsize=16, fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncols=3, frameon=False)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(out / 'candidate_comparison.png', dpi=160)
    print(json.dumps({n: {k: v for k, v in r.items() if k not in ['person_MAE_N', 'recording_MAE_N']}
                             for n, r in summary['methods'].items()}, indent=2))


if __name__ == '__main__':
    main()
