import math
import random

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from scipy import stats

from bondengine.elasticity import (
    ELASTIC, INELASTIC, UNIT, ConstantElasticityDemand, LinearDemand, arc_elasticity,
    classify, fit_log_log, point_elasticity_numeric,
)


# ------------------------------------------------------------------ models
@pytest.mark.parametrize("e", [-3.0, -1.0, -0.4, 0.0, 0.5])
def test_constant_elasticity_is_constant_and_matches_numeric(e):
    d = ConstantElasticityDemand(250.0, e)
    for p in (0.1, 1.0, 37.0, 1e4):
        assert d.point_elasticity(p) == e
        assert point_elasticity_numeric(d.quantity, p) == pytest.approx(e, abs=1e-9)


@pytest.mark.parametrize("a,b", [(100.0, 2.0), (7.5, 0.3), (1e6, 1e3)])
def test_linear_closed_form_and_numeric(a, b):
    d = LinearDemand(a, b)
    for frac in (0.05, 0.3, 0.5, 0.8, 0.97):
        p = frac * d.choke_price
        closed = -b * p / (a - b * p)
        assert d.point_elasticity(p) == pytest.approx(closed, rel=1e-14)
        assert point_elasticity_numeric(d.quantity, p) == pytest.approx(closed, rel=1e-7)
    assert d.point_elasticity(d.revenue_maximizing_price) == pytest.approx(-1.0, rel=1e-14)


def test_linear_revenue_peaks_at_unit_elasticity():
    d = LinearDemand(100.0, 2.0)
    p_star = d.revenue_maximizing_price
    assert p_star == 25.0
    assert d.revenue(p_star) > max(d.revenue(p_star * 0.99), d.revenue(p_star * 1.01))
    assert d.marginal_revenue(p_star) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("model,p", [(ConstantElasticityDemand(80.0, -1.7), 3.3),
                                      (ConstantElasticityDemand(80.0, -0.6), 3.3),
                                      (LinearDemand(100.0, 2.0), 10.0),
                                      (LinearDemand(100.0, 2.0), 40.0)])
def test_revenue_identities(model, p):
    """dR/dp = Q (1 + E) and MR = dR/dQ = p (1 + 1/E), both by finite differences along the curve."""
    h = 1e-6 * p
    dr = (model.revenue(p + h) - model.revenue(p - h)) / (2 * h)
    dq = (model.quantity(p + h) - model.quantity(p - h)) / (2 * h)
    e = model.point_elasticity(p)
    assert dr == pytest.approx(model.quantity(p) * (1 + e), rel=1e-7)
    assert dr / dq == pytest.approx(model.marginal_revenue(p), rel=1e-6)
    assert model.marginal_revenue(p) == pytest.approx(p * (1 + 1 / e), rel=1e-12)


def test_revenue_direction_matches_classification():
    elastic, inelastic = ConstantElasticityDemand(100, -2.0), ConstantElasticityDemand(100, -0.5)
    assert elastic.revenue(11) < elastic.revenue(10)
    assert inelastic.revenue(11) > inelastic.revenue(10)


def test_model_validation():
    with pytest.raises(ValueError):
        ConstantElasticityDemand(0.0, -1.0)
    with pytest.raises(ValueError):
        ConstantElasticityDemand(1.0, float("nan"))
    with pytest.raises(ValueError):
        LinearDemand(10.0, -1.0)
    with pytest.raises(ValueError):
        LinearDemand(10.0, 1.0).quantity(10.0)          # choke price
    with pytest.raises(ValueError):
        ConstantElasticityDemand(1.0, 0.0).marginal_revenue(2.0)
    with pytest.raises(ValueError):
        point_elasticity_numeric(lambda p: 1.0, 1.0, h=0.0)


# ------------------------------------------------------------------ arc / classify
def test_arc_elasticity_symmetric_and_closed_form():
    assert arc_elasticity(10, 100, 12, 90) == pytest.approx(arc_elasticity(12, 90, 10, 100), rel=1e-15)
    # midpoint formula by hand: (-10/190) / (2/22)
    assert arc_elasticity(10, 100, 12, 90) == pytest.approx((-10 / 190) / (2 / 22), rel=1e-14)


def test_arc_converges_to_point_for_small_changes():
    d = ConstantElasticityDemand(500.0, -2.0)
    p = 4.0
    e = arc_elasticity(p, d.quantity(p), p * 1.0001, d.quantity(p * 1.0001))
    assert e == pytest.approx(-2.0, rel=1e-7)


def test_arc_validation():
    with pytest.raises(ValueError):
        arc_elasticity(5, 10, 5, 12)
    with pytest.raises(ValueError):
        arc_elasticity(5, 0, 6, 12)


def test_classify():
    assert classify(-2.5) == ELASTIC and classify(-0.2) == INELASTIC and classify(0.0) == INELASTIC
    assert classify(-1.0) == UNIT and classify(-1.0 + 1e-12) == UNIT
    assert classify(-1.01) == ELASTIC
    with pytest.raises(ValueError):
        classify(float("inf"))


# ------------------------------------------------------------------ log-log estimation
PRICES = [2.0, 2.5, 3.1, 4.0, 5.2, 6.5, 8.0, 9.9]


def test_noiseless_data_recovers_parameters_exactly():
    d = ConstantElasticityDemand(420.0, -1.35)
    f = fit_log_log(PRICES, [d.quantity(p) for p in PRICES])
    assert f.elasticity == pytest.approx(-1.35, abs=1e-12)
    assert f.scale == pytest.approx(420.0, rel=1e-11)
    assert f.r2 == pytest.approx(1.0, abs=1e-12)
    assert f.stderr < 1e-12
    lo, hi = f.confidence_interval()
    assert lo <= -1.35 <= hi and hi - lo < 1e-11
    assert f.predict(5.0) == pytest.approx(d.quantity(5.0), rel=1e-11)
    assert f.t_stat < -1e6 or f.t_stat == -math.inf


def _noisy(rng, e=-1.6, a=300.0, sigma=0.08, n=40):
    ps = [math.exp(rng.uniform(math.log(1), math.log(20))) for _ in range(n)]
    qs = [a * p ** e * math.exp(rng.gauss(0, sigma)) for p in ps]
    return ps, qs


def test_matches_scipy_and_numpy():
    ps, qs = _noisy(random.Random(7))
    f = fit_log_log(ps, qs)
    lx, ly = np.log(ps), np.log(qs)
    r = stats.linregress(lx, ly)
    assert f.elasticity == pytest.approx(r.slope, rel=1e-12)
    assert f.intercept == pytest.approx(r.intercept, rel=1e-11)
    assert f.stderr == pytest.approx(r.stderr, rel=1e-11)
    assert f.r2 == pytest.approx(r.rvalue ** 2, rel=1e-11)
    assert f.t_stat == pytest.approx(r.slope / r.stderr, rel=1e-11)
    assert np.polyfit(lx, ly, 1)[0] == pytest.approx(f.elasticity, rel=1e-11)
    lo, hi = f.confidence_interval(0.95)
    tcrit = stats.t.ppf(0.975, len(ps) - 2)
    assert (lo, hi) == pytest.approx((r.slope - tcrit * r.stderr, r.slope + tcrit * r.stderr), rel=1e-12)
    assert f.dof == len(ps) - 2


def test_noisy_estimate_is_close_and_interval_covers_truth():
    f = fit_log_log(*_noisy(random.Random(11), sigma=0.05, n=200))
    assert abs(f.elasticity + 1.6) < 4 * f.stderr
    assert f.confidence_interval(0.99)[0] < -1.6 < f.confidence_interval(0.99)[1]
    assert classify(f.elasticity) == ELASTIC


def test_confidence_interval_coverage_monte_carlo():
    """95% intervals should cover the true elasticity ~95% of the time (validates stderr)."""
    rng, hits, trials = random.Random(2024), 0, 600
    for _ in range(trials):
        f = fit_log_log(*_noisy(rng, e=-0.8, sigma=0.15, n=25))
        lo, hi = f.confidence_interval(0.95)
        hits += lo <= -0.8 <= hi
    assert 0.92 <= hits / trials <= 0.98


def test_estimator_is_unbiased_monte_carlo():
    rng = random.Random(5)
    est = [fit_log_log(*_noisy(rng, e=-2.2, sigma=0.2, n=30)).elasticity for _ in range(400)]
    assert sum(est) / len(est) == pytest.approx(-2.2, abs=0.03)


def test_unit_changes_move_only_the_intercept():
    ps, qs = _noisy(random.Random(3))
    base = fit_log_log(ps, qs)
    c = 83.0   # e.g. quote prices in cents / another currency
    rp = fit_log_log([p * c for p in ps], qs)
    rq = fit_log_log(ps, [q * c for q in qs])
    for f in (rp, rq):
        assert f.elasticity == pytest.approx(base.elasticity, rel=1e-12)
        assert f.stderr == pytest.approx(base.stderr, rel=1e-10)
        assert f.r2 == pytest.approx(base.r2, rel=1e-12)
    assert rq.intercept == pytest.approx(base.intercept + math.log(c), abs=1e-12)
    assert rp.intercept == pytest.approx(base.intercept - base.elasticity * math.log(c), abs=1e-11)


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 10_000), e=st.floats(-4.0, 1.0), sigma=st.floats(0.0, 0.3))
def test_order_invariance_and_slope_sign(seed, e, sigma):
    rng = random.Random(seed)
    ps, qs = _noisy(rng, e=e, sigma=sigma, n=15)
    f = fit_log_log(ps, qs)
    idx = list(range(len(ps)))
    rng.shuffle(idx)
    g = fit_log_log([ps[i] for i in idx], [qs[i] for i in idx])
    assert g.elasticity == pytest.approx(f.elasticity, rel=1e-10, abs=1e-12)
    assert 0.0 <= f.r2 <= 1.0 + 1e-12
    if sigma == 0.0:
        assert f.elasticity == pytest.approx(e, abs=1e-9)


def test_extreme_scales_are_stable():
    d = ConstantElasticityDemand(1e-9, -1.1)
    ps = [1e6 * (1 + i / 7) for i in range(10)]
    f = fit_log_log(ps, [d.quantity(p) for p in ps])
    assert f.elasticity == pytest.approx(-1.1, abs=1e-10)


def test_constant_quantity_gives_zero_elasticity_and_nan_r2():
    f = fit_log_log(PRICES, [50.0] * len(PRICES))
    assert f.elasticity == pytest.approx(0.0, abs=1e-15)
    assert math.isnan(f.r2)


def test_fit_validation():
    with pytest.raises(ValueError):
        fit_log_log([1, 2], [3, 4])                       # too few
    with pytest.raises(ValueError):
        fit_log_log([1, 2, 3], [3, 4])                    # length mismatch
    with pytest.raises(ValueError):
        fit_log_log([1, 2, 3], [3, 0, 1])                 # non-positive quantity
    with pytest.raises(ValueError):
        fit_log_log([1, -2, 3], [3, 2, 1])                # non-positive price
    with pytest.raises(ValueError):
        fit_log_log([1, 2, float("nan")], [3, 2, 1])
    with pytest.raises(ValueError):
        fit_log_log([5.0, 5.0, 5.0], [3, 2, 1])           # no price variation
    with pytest.raises(ValueError):
        fit_log_log(PRICES, [1, 2, 3, 4, 5, 6, 7, 8]).confidence_interval(1.0)
