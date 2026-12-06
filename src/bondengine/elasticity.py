"""Price elasticity of demand: model, point elasticity, log-log estimation. (Step 7)

Definitions
-----------
Point elasticity of demand Q(p) at price p::

    E(p) = (dQ/dp) * (p / Q) = d ln Q / d ln p

For a normal good E < 0. |E| > 1 is *elastic* (raising the price lowers revenue),
|E| < 1 is *inelastic* (raising the price raises revenue), |E| = 1 is unit-elastic.
Revenue R = p Q satisfies dR/dp = Q (1 + E) and marginal revenue MR = dR/dQ = p (1 + 1/E).

Models
------
* ``ConstantElasticityDemand``  Q = A p^E        E is the same at every price.
* ``LinearDemand``              Q = a - b p      E(p) = -b p / (a - b p); unit-elastic
                                                 at p = a / (2b), which maximises revenue.

Estimation
----------
Taking logs of the constant-elasticity model gives ln Q = ln A + E ln p, so the OLS
slope of ln Q on ln p *is* the elasticity estimate. ``fit_log_log`` returns it with its
standard error, t statistic, R^2 and a Student-t confidence interval. Logs are centred
before the sums so the fit is stable for prices and quantities of any scale.

Assumptions (state these in SUBMISSION.md): observations are on one demand curve (no
supply shifts or omitted demand shifters), so the slope is causal; the log-log form is
a constant-elasticity approximation to the true curve; errors are homoskedastic and
independent for the standard error and interval to hold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

ELASTIC, INELASTIC, UNIT = "elastic", "inelastic", "unit"


def _positive(name: str, x: float) -> float:
    if not (math.isfinite(x) and x > 0.0):
        raise ValueError(f"{name} must be positive and finite; got {x}")
    return x


# --------------------------------------------------------------------------- models
@dataclass(frozen=True)
class ConstantElasticityDemand:
    """Q = scale * p ** elasticity  (elasticity is negative for a downward-sloping curve)."""
    scale: float
    elasticity: float

    def __post_init__(self):
        _positive("scale", self.scale)
        if not math.isfinite(self.elasticity):
            raise ValueError("elasticity must be finite")

    def quantity(self, p: float) -> float:
        return self.scale * _positive("price", p) ** self.elasticity

    def point_elasticity(self, p: float) -> float:
        _positive("price", p)
        return self.elasticity

    def revenue(self, p: float) -> float:
        return p * self.quantity(p)

    def marginal_revenue(self, p: float) -> float:
        """MR = dR/dQ = p (1 + 1/E); undefined when E == 0 (perfectly inelastic)."""
        if self.elasticity == 0.0:
            raise ValueError("marginal revenue undefined for zero elasticity")
        _positive("price", p)
        return p * (1.0 + 1.0 / self.elasticity)


@dataclass(frozen=True)
class LinearDemand:
    """Q = intercept - slope * p on 0 < p < intercept/slope (the choke price)."""
    intercept: float
    slope: float

    def __post_init__(self):
        _positive("intercept", self.intercept)
        _positive("slope", self.slope)

    @property
    def choke_price(self) -> float:
        return self.intercept / self.slope

    @property
    def revenue_maximizing_price(self) -> float:
        """Where E = -1: p* = a / (2b)."""
        return self.intercept / (2.0 * self.slope)

    def quantity(self, p: float) -> float:
        _positive("price", p)
        if p >= self.choke_price:
            raise ValueError(f"price {p} is at or above the choke price {self.choke_price}")
        return self.intercept - self.slope * p

    def point_elasticity(self, p: float) -> float:
        return -self.slope * p / self.quantity(p)

    def revenue(self, p: float) -> float:
        return p * self.quantity(p)

    def marginal_revenue(self, p: float) -> float:
        """MR = dR/dQ = (a - 2Q)/b = 2p - a/b, evaluated at the quantity demanded at p."""
        self.quantity(p)   # validates the price
        return 2.0 * p - self.choke_price


# --------------------------------------------------------------------------- point / arc / class
def point_elasticity_numeric(demand: Callable[[float], float], p: float, h: float = 1e-5) -> float:
    """d ln Q / d ln p by a central difference in log-price (exact for constant elasticity).

    Error is O(h^2); the default h = 1e-5 gives ~1e-9 relative on smooth curves.
    """
    _positive("price", p)
    if not 0.0 < h < 1.0:
        raise ValueError("h must be in (0, 1)")
    up, dn = demand(p * math.exp(h)), demand(p * math.exp(-h))
    _positive("demand at bumped price", up)
    _positive("demand at bumped price", dn)
    return (math.log(up) - math.log(dn)) / (2.0 * h)


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Midpoint (arc) elasticity: %change in Q over %change in p, both on midpoint bases.

    Symmetric in the two observations, unlike the simple percentage-change ratio.
    """
    for name, v in (("p1", p1), ("q1", q1), ("p2", p2), ("q2", q2)):
        _positive(name, v)
    if p1 == p2:
        raise ValueError("prices must differ")
    return ((q2 - q1) / (q1 + q2)) / ((p2 - p1) / (p1 + p2))


def classify(e: float, tol: float = 1e-9) -> str:
    """'elastic' (|E| > 1), 'inelastic' (|E| < 1) or 'unit' (within ``tol`` of 1)."""
    if not math.isfinite(e):
        raise ValueError("elasticity must be finite")
    a = abs(e)
    if abs(a - 1.0) <= tol:
        return UNIT
    return ELASTIC if a > 1.0 else INELASTIC


# --------------------------------------------------------------------------- estimation
@dataclass(frozen=True)
class LogLogFit:
    elasticity: float     # OLS slope of ln Q on ln p
    intercept: float      # ln A
    stderr: float         # standard error of the elasticity
    r2: float
    n: int

    @property
    def scale(self) -> float:
        return math.exp(self.intercept)

    @property
    def dof(self) -> int:
        return self.n - 2

    @property
    def t_stat(self) -> float:
        if self.stderr == 0.0:
            return math.inf if self.elasticity != 0.0 else math.nan
        return self.elasticity / self.stderr

    def confidence_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Two-sided Student-t interval for the elasticity."""
        if not 0.0 < level < 1.0:
            raise ValueError("level must be in (0, 1)")
        from scipy.stats import t as student_t
        half = student_t.ppf(0.5 + level / 2.0, self.dof) * self.stderr
        return self.elasticity - half, self.elasticity + half

    def demand(self) -> ConstantElasticityDemand:
        return ConstantElasticityDemand(self.scale, self.elasticity)

    def predict(self, p: float) -> float:
        return self.demand().quantity(p)


def fit_log_log(prices: Sequence[float], quantities: Sequence[float]) -> LogLogFit:
    """OLS of ln(quantity) on ln(price). Needs >= 3 observations and some price variation."""
    if len(prices) != len(quantities):
        raise ValueError("prices and quantities must have the same length")
    n = len(prices)
    if n < 3:
        raise ValueError("need at least 3 observations to estimate an elasticity with an error")
    x = [math.log(_positive("price", p)) for p in prices]
    y = [math.log(_positive("quantity", q)) for q in quantities]
    xbar, ybar = math.fsum(x) / n, math.fsum(y) / n
    dx, dy = [v - xbar for v in x], [v - ybar for v in y]
    sxx = math.fsum(v * v for v in dx)
    if sxx == 0.0 or sxx <= 1e-28 * n * max(1.0, xbar * xbar):
        raise ValueError("prices have no variation: elasticity is not identified")
    sxy = math.fsum(a * b for a, b in zip(dx, dy))
    syy = math.fsum(v * v for v in dy)
    slope = sxy / sxx
    sse = math.fsum((b - slope * a) ** 2 for a, b in zip(dx, dy))
    r2 = 1.0 - sse / syy if syy > 0.0 else math.nan
    se = math.sqrt(sse / (n - 2) / sxx)
    return LogLogFit(elasticity=slope, intercept=ybar - slope * xbar, stderr=se, r2=r2, n=n)
