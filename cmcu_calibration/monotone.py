"""Serializable monotone splines from the frozen Task103 calibration search.

This opt-in API does not change the existing LUT pipeline. Its default preserves
the historical source's observed zero interval (no synthetic AD=0 anchor).
"""

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls

from .calibration import fit_lookup, predict_lookup


def fit_monotone_spline(ad, reference, *, layout="force", spans=4, degree=3,
                        slope_fraction=0.002, original=None):
    """Fit one source/finger; return JSON-serializable coefficients and nodes.

    ``force`` inverts equally spaced source-PAVA force levels. ``quantile``
    uses quantiles of unique positive-domain AD supports, not time samples.
    ``uniform`` uses equally spaced AD nodes. All coefficients are jointly
    fitted to duplicate-AD BSQ medians with sample-count weights and monotone
    constraints. No curvature penalty or target-recording BSQ is used.

    ``original`` may supply the historical fit_lookup result for exact replay.
    Otherwise fit_lookup(..., zero_anchor=False) reproduces the frozen baseline.
    Prediction is undefined outside the source AD domain.
    """
    if layout not in {"force", "quantile", "uniform"}:
        raise ValueError("layout must be force, quantile or uniform")
    if not isinstance(spans, int) or spans < 1:
        raise ValueError("spans must be a positive integer")
    if not isinstance(degree, int) or not 1 <= degree <= 3:
        raise ValueError("this validated implementation supports degrees 1 to 3")
    if not np.isfinite(slope_fraction) or slope_fraction < 0:
        raise ValueError("slope_fraction must be finite and nonnegative")
    x, y = np.asarray(ad, dtype=float), np.asarray(reference, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("AD and BSQ must be equal-length one-dimensional arrays")
    valid = np.isfinite(x) & np.isfinite(y) & (y >= 0)
    x, y = x[valid], y[valid]
    if len(x) < 8 or len(np.unique(x)) < 2:
        raise ValueError("need at least eight valid samples and two unique ADs")
    if original is None:
        original = fit_lookup(x, y, zero_anchor=False)
    sx, sy = np.asarray(original["ad"]), np.asarray(original["force_N"])
    predict_lookup(sx, original)  # Validate the supplied monotone lookup.
    if "observed_ad_range" in original or sx[0] != x.min() or sx[-1] != x.max():
        raise ValueError("original must cover exactly the observed AD domain")
    left = sx[np.searchsorted(sy, 0., side="right") - 1] if sy[0] == 0 else sx[0]
    right, anchor = sx[-1], sy[0]
    if right == left:
        return {"kind": "lookup", "original": original}

    support, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    medians = np.array([np.median(y[inverse == j]) for j in range(len(support))])
    use = support >= left
    u = (support[use] - left) / (right - left)
    levels = np.array([])
    if layout == "uniform":
        interior = np.linspace(0, 1, spans + 1)[1:-1]
    elif layout == "quantile":
        interior = np.quantile(u, np.arange(1, spans) / spans)
    else:
        unique, first = np.unique(sy, return_index=True)
        last = np.r_[first[1:] - 1, len(sy) - 1]
        centers = (sx[first] + sx[last]) / 2
        levels = np.linspace(anchor, sy[-1], spans + 1)[1:-1]
        interior = (np.interp(levels, unique, centers) - left) / (right - left)
    interior = np.unique(interior[(interior > 1e-7) & (interior < 1 - 1e-7)])
    knots = np.r_[np.zeros(degree + 1), interior, np.ones(degree + 1)]
    count = len(knots) - degree - 1
    increments = np.tril(np.ones((count, count - 1)), k=-1)
    widths = knots[degree + 1:degree + count] - knots[1:count]
    floor = slope_fraction * (sy[-1] - anchor) * widths / degree
    if degree > 1 and left > sx[0]:
        # Equal first coefficients give a horizontal join to observed zero.
        increments, floor = increments[:, 1:], floor[1:]
    basis = BSpline(knots, np.eye(count), degree, extrapolate=False)
    design = basis(u) @ increments
    weight = np.sqrt(counts[use] / counts.sum())
    residual = (medians[use] - anchor - design @ floor) * weight
    extra, _ = nnls(design * weight[:, None], residual, maxiter=5000)
    coefficients = anchor + increments @ (extra + floor)
    return dict(
        kind="monotone_bspline", version=1, layout=layout,
        requested_spans=spans, actual_spans=len(interior) + 1, degree=degree,
        slope_fraction=float(slope_fraction), curvature_penalty=0.,
        observed_ad_range=[float(sx[0]), float(right)],
        spline_ad_range=[float(left), float(right)],
        source_force_range_N=[float(anchor), float(sy[-1])],
        target_node_force_N=levels.tolist(),
        ad_breaks=(left + np.r_[0., interior, 1.] * (right - left)).tolist(),
        knots=knots.tolist(), coefficients=coefficients.tolist(),
    )


def predict_monotone_spline(ad, model):
    """Evaluate a fitted model in N; return NaN outside observed source AD."""
    if model["kind"] == "lookup":
        return predict_lookup(ad, model["original"])
    if model["kind"] != "monotone_bspline" or model["version"] != 1:
        raise ValueError("unsupported monotone spline model")
    q = np.asarray(ad, dtype=float)
    lower, upper = model["observed_ad_range"]
    left, right = model["spline_ad_range"]
    curve = BSpline(model["knots"], model["coefficients"], model["degree"],
                    extrapolate=False)
    value = curve(np.maximum((q - left) / (right - left), 0.))
    return np.where((q >= lower) & (q <= upper), value, np.nan)
