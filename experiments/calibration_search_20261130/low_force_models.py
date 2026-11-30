"""Experimental one-span low-force regions; historical-source fits only."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq, nnls

from cmcu_calibration.calibration import fit_lookup
from calibration_search import fit as baseline_fit


CONFIGS = {
    'force4_low1_joint': ('force', 4, 'joint'),
    'quantile8_low1_joint': ('quantile', 8, 'joint'),
    'force4_low1_split': ('force', 4, 'split'),
    'quantile8_low1_split': ('quantile', 8, 'split'),
    'force5_low1_split': ('force', 5, 'split'),
    'quantile9_low1_split': ('quantile', 9, 'split'),
    'force4_low1_preserve': ('force', 4, 'preserve'),
    'quantile8_low1_preserve': ('quantile', 8, 'preserve'),
}


def fit(data, name, threshold=1.):
    """Return (callable, metadata); no target BSQ or Val tuning in this fit.

    Joint: a cubic spline with one low span and jointly fitted coefficients.
    Split: low one-span cubic ends at exactly threshold N, high monotone cubic
    starts there and uses only AD >= cut. The join is C0, not necessarily C1.
    Preserve: locate threshold on the fitted baseline, refit only the lower
    region, and leave the entire higher-AD baseline curve exactly unchanged.
    """
    layout, total_spans, mode = CONFIGS[name]
    x, y, _ = data
    original = fit_lookup(x, y)
    sx, sy = np.array(original['ad']), np.array(original['force_N'])
    left = sx[np.searchsorted(sy, 0., side='right')-1] if sy[0] == 0 else sx[0]
    right, anchor = sx[-1], sy[0]
    meta = dict(layout=layout, total_spans=total_spans, mode=mode, threshold_N=threshold)

    def fallback(reason):
        meta['fallback'] = reason
        return baseline_fit(data, 'force4_d3' if layout == 'force' else 'quantile8_d3'), meta

    if mode == 'preserve':
        high_curve = baseline_fit(data, 'force4_d3' if layout == 'force' else 'quantile8_d3')
        if not float(high_curve(left)) < threshold < float(high_curve(right)):
            return fallback('fitted_baseline_does_not_bracket_threshold')
        cut = brentq(lambda value: float(high_curve(value))-threshold, left, right, xtol=1e-10)
        if cut-left <= 1e-7*(right-left) or right-cut <= 1e-7*(right-left):
            return fallback('threshold_at_domain_edge')
        support, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        medians = np.array([np.median(y[inverse==j]) for j in range(len(support))])
        low = (support>=left) & (support<=cut)
        knots = np.r_[np.zeros(4), np.ones(4)]
        low_basis = BSpline(knots, np.eye(4), 3, extrapolate=False)
        design = low_basis((support[low]-left)/(cut-left))
        fixed = anchor*(design[:, 0]+design[:, 1])+threshold*design[:, 3]
        denominator = np.sum(counts[low]*design[:, 2]**2)
        c2 = (np.sum(counts[low]*design[:, 2]*(medians[low]-fixed))/denominator
              if denominator>0 else (anchor+threshold)/2)
        c2 = float(np.clip(c2, anchor, threshold))
        low_curve = BSpline(knots, [anchor, anchor, c2, threshold], 3, extrapolate=False)

        def predict(q):
            q = np.asarray(q)
            lo = low_curve(np.clip((q-left)/(cut-left), 0, 1))
            value = np.where(q<cut, lo, high_curve(q))
            return np.where((q>=sx[0])&(q<=right), value, np.nan)

        qhigh = np.linspace(cut, right, 1001)
        np.testing.assert_array_equal(predict(qhigh), high_curve(qhigh))
        probe = predict(np.r_[np.linspace(sx[0], cut, 1001), qhigh])
        assert np.isfinite(probe).all() and np.diff(probe).min()>=-1e-9
        assert abs(float(predict(cut))-threshold)<1e-9
        meta.update(cut_ad=float(cut), cut_from='fitted_baseline', high_curve_preserved=True,
                    low_supports=int(low.sum()), fitted_force_at_cut_N=float(predict(cut)),
                    low_end_slope_N_per_AD=3*(threshold-c2)/(cut-left))
        return predict, meta

    if not anchor < threshold < sy[-1] or left >= right:
        return fallback('source_does_not_bracket_threshold')
    levels, first = np.unique(sy, return_index=True)
    last = np.r_[first[1:]-1, len(sy)-1]
    centers = (sx[first]+sx[last])/2
    cut = float(np.interp(threshold, levels, centers))
    if not left + 1e-7*(right-left) < cut < right - 1e-7*(right-left):
        return fallback('threshold_at_domain_edge')
    support, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    medians = np.array([np.median(y[inverse == j]) for j in range(len(support))])
    high = support >= cut
    if high.sum() < 2:
        return fallback('insufficient_high_support')
    high_spans = total_spans-1
    if layout == 'force':
        force_nodes = np.linspace(threshold, sy[-1], high_spans+1)[1:-1]
        high_nodes = np.interp(force_nodes, levels, centers)
    else:
        high_nodes = np.quantile(support[high], np.arange(1, high_spans)/high_spans)
    high_nodes = np.unique(high_nodes[(high_nodes>cut+1e-7*(right-cut)) &
                                      (high_nodes<right-1e-7*(right-cut))])
    meta.update(cut_ad=cut, ad_breaks=np.r_[left, cut, high_nodes, right].tolist(),
                low_supports=int(((support>=left)&(support<cut)).sum()), high_supports=int(high.sum()))
    if mode == 'joint':
        start, end, base = left, right, anchor
        inside = (np.r_[cut, high_nodes]-start)/(end-start)
        used = support >= left
    else:
        start, end, base = cut, right, threshold
        inside = (high_nodes-start)/(end-start)
        used = high
    knots = np.r_[np.zeros(4), inside, np.ones(4)]
    count = len(knots)-4
    increments = np.tril(np.ones((count, count-1)), k=-1)
    widths = knots[4:3+count]-knots[1:count]
    floor = .002*(sy[-1]-base)*widths/3
    if mode == 'joint' and left > sx[0]:
        increments, floor = increments[:, 1:], floor[1:]
    basis = BSpline(knots, np.eye(count), 3, extrapolate=False)
    design = basis((support[used]-start)/(end-start)) @ increments
    weight = np.sqrt(counts[used]/counts.sum())
    extra, _ = nnls(design*weight[:, None],
                    (medians[used]-base-design@floor)*weight, maxiter=5000)
    curve = BSpline(knots, base+increments@(extra+floor), 3, extrapolate=False)
    if mode == 'split':
        low = (support >= left) & (support <= cut)
        low_knots = np.r_[np.zeros(4), np.ones(4)]
        low_basis = BSpline(low_knots, np.eye(4), 3, extrapolate=False)
        low_design = low_basis((support[low]-left)/(cut-left))
        fixed = anchor*(low_design[:, 0]+low_design[:, 1])+threshold*low_design[:, 3]
        denominator = np.sum(counts[low]*low_design[:, 2]**2)
        c2 = (np.sum(counts[low]*low_design[:, 2]*(medians[low]-fixed))/denominator
              if denominator > 0 else (anchor+threshold)/2)
        c2 = float(np.clip(c2, anchor, threshold))
        low_curve = BSpline(low_knots, [anchor, anchor, c2, threshold], 3, extrapolate=False)
        meta.update(low_end_slope_N_per_AD=3*(threshold-c2)/(cut-left),
                    high_start_slope_N_per_AD=float(curve(0, nu=1)/(right-cut)))

        def predict(q):
            q = np.asarray(q)
            lo = low_curve(np.clip((q-left)/(cut-left), 0, 1))
            hi = curve(np.clip((q-cut)/(right-cut), 0, 1))
            return np.where((q>=sx[0])&(q<=right), np.where(q<cut, lo, hi), np.nan)
    else:
        def predict(q):
            q = np.asarray(q)
            value = curve(np.maximum((q-left)/(right-left), 0))
            return np.where((q>=sx[0])&(q<=right), value, np.nan)
    meta['fitted_force_at_cut_N'] = float(predict(cut))
    probe = predict(np.r_[np.linspace(sx[0], cut, 1001), np.linspace(cut, right, 1001)])
    assert np.isfinite(probe).all() and np.diff(probe).min() >= -1e-9
    if mode == 'split':
        assert abs(meta['fitted_force_at_cut_N']-threshold) < 1e-12
    return predict, meta
