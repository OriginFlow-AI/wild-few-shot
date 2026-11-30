"""On .1, compare the portable API to all 327 frozen source-finger fits."""
import importlib.util
import json
from pathlib import Path

import calibration_search as search
import low_force_models
import numpy as np


def main():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "cmcu_calibration._candidate_spline", root / "cmcu_calibration/monotone.py")
    portable = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(portable)
    search.check_sources()
    inv = search.Inventory()
    assets = search.HistoricalFits(inv, set(inv.split['val']))
    baseline = search.read(search.OUTPUT / 'smooth_calibration.json')
    targets = {p['source']: p['id'] for p in baseline['recording_pairs']}
    archived = search.read(search.Path(
        '/pub_data/zjl/task103_ring_rq_scaling/explorer/releases/'
        'calibration_search_side_20261130/results.json'))
    count = 0
    max_error = 0.
    for row in archived['cv']:
        sid, finger = row['source'], row['finger']
        folder = assets.links[targets[sid]][0]
        pair = search.pair_native(search.npz(assets.native[sid]))
        zero = search.read(folder / 'quality' / f'{sid}.json')['quality']['zero_N']
        data = search.source_data(pair, search.press_events(pair, zero), zero, finger)
        original = search.fit_lookup(data[0], data[1])
        assert original == assets.original[sid]['channels'][str(finger)]
        query = np.linspace(data[0].min(), data[0].max(), 2001)
        for name, layout, spans in [('force4_d3', 'force', 4), ('quantile8_d3', 'quantile', 8)]:
            model = portable.fit_monotone_spline(
                data[0], data[1], layout=layout, spans=spans, original=original)
            actual = portable.predict_monotone_spline(query, model)
            expected = search.fit(data, name)(query)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
            patch = portable.fit_low_force_patch(data[0], data[1], model)
            patched = portable.predict_monotone_spline(query, patch)
            candidate = 'force4_low1_preserve' if layout == 'force' else 'quantile8_low1_preserve'
            expected_patch, _ = low_force_models.fit(data, candidate)
            np.testing.assert_allclose(patched, expected_patch(query), rtol=0, atol=1e-10)
            max_error = max(max_error, float(np.max(np.abs(patched-expected_patch(query)))))
        count += 1
    assert count == 327, count
    print(json.dumps(dict(source_finger_fits=count, candidates=4,
                          max_absolute_error_N=max_error)))


if __name__ == '__main__':
    main()
