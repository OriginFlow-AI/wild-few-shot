"""Shape, domain and serialization checks for the experimental spline API."""
import json
import unittest

import numpy as np

from cmcu_calibration.calibration import fit_lookup
from cmcu_calibration.monotone import fit_monotone_spline, predict_monotone_spline


class MonotoneSplineTests(unittest.TestCase):
    def test_force_nodes_follow_inverse_force_not_equal_ad(self):
        x = np.linspace(0, 100, 101)
        model = fit_monotone_spline(x, x * x / 1000)
        # Inverse of F=AD²/1000 at 2.5, 5 and 7.5 N.
        expected = np.sqrt(np.array([0., 2.5, 5., 7.5, 10.]) * 1000)
        np.testing.assert_allclose(model['ad_breaks'], expected, atol=.01)

    def test_zero_join_monotonicity_domain_and_roundtrip(self):
        x = np.arange(10., 211.)
        y = np.maximum(x - 40, 0) ** 1.4 / 100
        y[x > 40] += .2 * np.sin(x[x > 40] / 3)
        y = np.maximum(y, 0)
        for layout in ('force', 'uniform', 'quantile'):
            for degree in (1, 2, 3):
                with self.subTest(layout=layout, degree=degree):
                    model = fit_monotone_spline(x, y, layout=layout, degree=degree)
                    query = np.linspace(10, 210, 2001)
                    result = predict_monotone_spline(query, model)
                    self.assertTrue(np.isfinite(result).all())
                    self.assertGreaterEqual(np.diff(result).min(), -1e-10)
                    np.testing.assert_array_equal(predict_monotone_spline([10., 20., 40.], model), 0.)
                    self.assertTrue(np.isnan(predict_monotone_spline([0., 211., np.nan], model)).all())
                    reloaded = json.loads(json.dumps(model, allow_nan=False))
                    np.testing.assert_array_equal(result, predict_monotone_spline(query, reloaded))

    def test_preserves_unanchored_historical_baseline(self):
        x = np.linspace(10., 100., 40)
        y = 2 + x / 100
        model = fit_monotone_spline(x, y)
        self.assertAlmostEqual(float(predict_monotone_spline(10., model)), 2.1)
        self.assertTrue(np.isnan(predict_monotone_spline(0., model)))
        explicit = fit_monotone_spline(x, y, original=fit_lookup(x, y, zero_anchor=False))
        self.assertEqual(model, explicit)

    def test_all_zero_source(self):
        x = np.arange(20.)
        model = fit_monotone_spline(x, np.zeros_like(x))
        np.testing.assert_array_equal(predict_monotone_spline(x, model), 0.)
        self.assertTrue(np.isnan(predict_monotone_spline(-1., model)))

    def test_single_span_and_nonfinite_samples(self):
        x = np.arange(20.)
        y = x / 2
        model = fit_monotone_spline(np.r_[x, np.nan], np.r_[y, 0.], spans=1, degree=1)
        np.testing.assert_allclose(predict_monotone_spline(x, model), y, atol=1e-12)

    def test_rejects_insufficient_and_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_monotone_spline([1, 2], [0, 1])
        for options in ({'layout': 'unknown'}, {'spans': 0}, {'degree': 4}, {'slope_fraction': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fit_monotone_spline(np.arange(20.), np.arange(20.), **options)


if __name__ == '__main__':
    unittest.main()
