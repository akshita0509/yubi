"""Vectorized NumPy batch pricing engine. (Step 8)

Design
------
Pricing one bond is cheap (a few exponentials); the cost at scale is Python overhead.
So the batch path splits the work in two:

1. **Pack** (per bond, Python): schedule -> ``cashflow_times`` -> two flat arrays over
   *all* cash flows of *all* bonds, ``amounts`` and ``k = m * t`` (m = compounding,
   t = years to the cash flow), plus per-bond ``offsets``/``lengths``. A flat (CSR-style)
   layout, not a padded rectangle: one 30-year monthly bond (360 flows) next to
   thousands of 2-year bonds would otherwise make every row 360 wide and waste ~10x work.
2. **Kernels** (all bonds at once, NumPy): per-bond sums are segment sums
   (``np.add.reduceat``). With z = ln(1 + y/m) as in the scalar code::

       PV = amounts * exp(-k z)     dirty = sum PV
       S1 = sum k PV                S2 = sum k^2 PV

   and the same formulas as ``risk`` and ``yield_solver``: D_mod = S1 / (P (m+y)),
   C = (S2+S1) / (P (m+y)^2), Newton in z from the Jensen starting point.

Semantics
---------
* ``price_batch`` / ``risk_batch`` mirror the scalar API and raise ``ValueError`` on an
  invalid yield anywhere in the batch (a bad input is a caller bug).
* ``solve_yield_batch`` is *per element*: one bad price (no yield exists) must not sink
  a million good ones, so it returns ``status`` codes and NaN for failures; pass
  ``strict=True`` to raise instead.
* Newton runs on the shrinking set of unconverged rows. Any row that fails to converge,
  goes non-finite, or misses the residual check is re-solved by the scalar solver
  (Newton, then Brent), so the batch path inherits its robustness guarantees.
* Packed arrays are read-only and the kernels are pure, so one ``PackedBonds`` can be
  shared by threads (NumPy releases the GIL in the heavy loops).

Limits: memory is O(total cash flows) per intermediate (about 4 * 8 bytes per flow).
For very large books, process in slices with ``PackedBonds.slice``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .models import Bond
from .pricing import VALID_COMPOUNDING, accrued_interest, cashflow_times
from .schedule import CashFlow
from .yield_solver import YieldSolverError, solve_yield_from_times

_EPS = float(np.finfo(float).eps)
BP = 1e-4

NEWTON_OK, FALLBACK_OK, FAILED = 0, 1, 2


# --------------------------------------------------------------------------- packing
@dataclass(frozen=True)
class PackedBonds:
    amounts: np.ndarray    # (T,) cash flow amounts, all bonds concatenated
    k: np.ndarray          # (T,) m * t_years
    m: np.ndarray          # (n,) compounding frequency (float)
    accrued: np.ndarray    # (n,) accrued interest at settlement
    lengths: np.ndarray    # (n,) cash flows per bond (>= 1)
    offsets: np.ndarray    # (n,) start of each bond's flows in the flat arrays
    row: np.ndarray        # (T,) owning bond index of each flow

    def __len__(self) -> int:
        return int(self.lengths.shape[0])

    def times(self, i: int) -> list[tuple[float, float]]:
        """[(amount, t_years)] of bond i, exactly as packed (used by the scalar fallback)."""
        lo = int(self.offsets[i])
        hi = lo + int(self.lengths[i])
        m = float(self.m[i])
        return [(float(a), float(kk) / m) for a, kk in zip(self.amounts[lo:hi], self.k[lo:hi])]

    def take(self, idx) -> "PackedBonds":
        """Sub-book of the bonds at ``idx`` (any order, repeats allowed); copies, like ``slice``."""
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        if idx.size and (idx.min() < 0 or idx.max() >= len(self)):
            raise IndexError("bond index out of range")
        lens = self.lengths[idx]
        starts = np.cumsum(lens) - lens
        flat = np.repeat(self.offsets[idx] - starts, lens) + np.arange(int(lens.sum()), dtype=np.int64)
        return _make(self.amounts[flat], self.k[flat], self.m[idx], self.accrued[idx], lens)

    def slice(self, start: int, stop: int) -> "PackedBonds":
        n = len(self)
        start, stop = max(0, start), min(n, stop)
        if stop <= start:
            return _make(np.zeros(0), np.zeros(0), self.m[:0], self.accrued[:0], self.lengths[:0])
        lo = int(self.offsets[start])
        hi = int(self.offsets[stop - 1] + self.lengths[stop - 1])
        return _make(self.amounts[lo:hi], self.k[lo:hi], self.m[start:stop],
                     self.accrued[start:stop], self.lengths[start:stop])


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _make(amounts, k, m, accrued, lengths) -> PackedBonds:
    lengths = np.asarray(lengths, dtype=np.int64)
    offsets = np.cumsum(lengths) - lengths
    row = np.repeat(np.arange(lengths.shape[0], dtype=np.int64), lengths)
    return PackedBonds(_ro(amounts), _ro(k), _ro(m), _ro(accrued), _ro(lengths), _ro(offsets), _ro(row))


def _as_compounding(compounding, n: int) -> np.ndarray:
    m = np.full(n, compounding, dtype=float) if np.isscalar(compounding) else np.asarray(compounding, float)
    if m.shape != (n,):
        raise ValueError(f"compounding must be a scalar or have length {n}")
    bad = [v for v in set(m.tolist()) if v not in VALID_COMPOUNDING]
    if bad:
        raise ValueError(f"compounding must be one of {VALID_COMPOUNDING}; got {bad[0]}")
    return m


def pack_times(times_list: Sequence[Sequence[tuple[float, float]]], compounding,
               accrued: Sequence[float] | None = None) -> PackedBonds:
    """Pack ``[(amount, t_years)]`` lists (one per bond) into flat arrays."""
    n = len(times_list)
    m = _as_compounding(compounding, n)
    lengths = np.array([len(t) for t in times_list], dtype=np.int64)
    if n and lengths.min() == 0:
        raise ValueError("every bond needs at least one cash flow")
    if n:
        flat = np.concatenate([np.asarray(t, dtype=float).reshape(-1, 2) for t in times_list])
    else:
        flat = np.zeros((0, 2))
    amounts = flat[:, 0].copy()
    k = np.repeat(m, lengths) * flat[:, 1]
    acc = np.zeros(n) if accrued is None else np.asarray(accrued, dtype=float)
    if acc.shape != (n,):
        raise ValueError(f"accrued must have length {n}")
    if not (np.all(np.isfinite(amounts)) and np.all(np.isfinite(k)) and np.all(np.isfinite(acc))):
        raise ValueError("cash flows and accrued interest must be finite")
    return _make(amounts, k, m, acc, lengths)


def pack_bonds(bonds: Sequence[Bond], settlements: "date | Sequence[date]",
               compounding=None, schedules: "Sequence[list[CashFlow]] | None" = None) -> PackedBonds:
    """Build schedules for ``bonds`` and pack them. ``compounding`` defaults to each coupon frequency.

    ``schedules`` (optional) are the bonds' already-generated cash-flow lists, in the same order. Schedule
    generation is ~97% of the per-bond cost, and a bond's schedule does not depend on the settlement date
    or the yield, so a book that is re-marked repeatedly should generate its schedules once and pass them
    here: the result is bit-identical, the packing is ~20x faster.
    """
    n = len(bonds)
    sett = [settlements] * n if isinstance(settlements, date) else list(settlements)
    if len(sett) != n:
        raise ValueError("need one settlement date per bond")
    if schedules is not None and len(schedules) != n:
        raise ValueError("need one schedule per bond")
    times, acc = [], []
    for i, (b, s) in enumerate(zip(bonds, sett)):
        flows = b.cash_flows() if schedules is None else schedules[i]
        times.append(cashflow_times(flows, s, b.day_count))
        acc.append(accrued_interest(flows, s, b.day_count))
    comp = [b.frequency for b in bonds] if compounding is None else compounding
    return pack_times(times, comp, acc)


# --------------------------------------------------------------------------- kernels
def _seg(x: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Per-bond sums of a flat array (every bond has >= 1 flow, so no empty segments)."""
    if offsets.shape[0] == 0:
        return np.zeros(0)
    return np.add.reduceat(x, offsets)


def _vec(name: str, x, n: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f"{name} must be a scalar or have shape ({n},); got {a.shape}")
    return a


def _z(p: PackedBonds, y) -> tuple[np.ndarray, np.ndarray]:
    y = _vec("yield", y, len(p))
    if not np.all(np.isfinite(y)):
        raise ValueError("yield must be finite")
    base = 1.0 + y / p.m
    if np.any(base <= 0.0):
        i = int(np.argmax(base <= 0.0))
        raise ValueError(f"yield {y[i]} too negative for compounding {int(p.m[i])} (bond {i})")
    return y, np.log(base)


def _pv(p: PackedBonds, z: np.ndarray) -> np.ndarray:
    return p.amounts * np.exp(-p.k * z[p.row])


@dataclass(frozen=True)
class PriceBatch:
    dirty: np.ndarray
    accrued: np.ndarray
    clean: np.ndarray


def price_batch(p: PackedBonds, y) -> PriceBatch:
    """Dirty, accrued and clean price for every bond at yield ``y`` (scalar or per-bond array)."""
    _, z = _z(p, y)
    dirty = _seg(_pv(p, z), p.offsets)
    return PriceBatch(dirty=dirty, accrued=p.accrued, clean=dirty - p.accrued)


@dataclass(frozen=True)
class RiskBatch:
    dirty: np.ndarray
    macaulay: np.ndarray
    modified: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray


def risk_batch(p: PackedBonds, y) -> RiskBatch:
    """Macaulay/modified duration, convexity and DV01 for every bond (same formulas as ``risk``)."""
    y, z = _z(p, y)
    pv = _pv(p, z)
    dirty = _seg(pv, p.offsets)
    if not (np.all(np.isfinite(dirty)) and np.all(dirty > 0.0)):
        raise ValueError("price is not positive and finite for at least one bond")
    kpv = p.k * pv
    s1, s2 = _seg(kpv, p.offsets), _seg(p.k * kpv, p.offsets)
    m = p.m
    d_mod = s1 / (dirty * (m + y))
    return RiskBatch(dirty=dirty, macaulay=s1 / (m * dirty), modified=d_mod,
                     convexity=(s2 + s1) / (dirty * (m + y) ** 2), dv01=d_mod * dirty * BP)


@dataclass(frozen=True)
class YieldBatch:
    ytm: np.ndarray          # NaN where status == FAILED
    iterations: np.ndarray   # Newton iterations used (0 for rows solved by the fallback)
    status: np.ndarray       # NEWTON_OK | FALLBACK_OK | FAILED


def solve_yield_batch(p: PackedBonds, clean, *, tol: float = 1e-13, max_iter: int = 50,
                      strict: bool = False) -> YieldBatch:
    """Yield to maturity for every bond from its clean price (vectorized Newton in z, scalar fallback)."""
    n = len(p)
    clean = _vec("clean price", clean, n)
    dirty = clean + p.accrued
    total = _seg(p.amounts, p.offsets)
    ak = _seg(p.amounts * p.k, p.offsets)                               # sum a*k = m * total * tbar
    due_now = _seg(np.where(p.k == 0.0, p.amounts, 0.0), p.offsets)
    with np.errstate(all="ignore"):
        valid = np.isfinite(dirty) & (dirty > 0.0) & (dirty > due_now) & (total > 0.0) & (ak > 0.0)
        z = np.where(valid, np.log(total / dirty) / (ak / total), 0.0)  # Jensen start, left of the root
    status = np.full(n, FAILED, dtype=np.int8)
    iters = np.zeros(n, dtype=np.int64)
    act = valid.copy()
    for it in range(1, max_iter + 1):
        rows = np.flatnonzero(act)
        if rows.size == 0:
            break
        sel = act[p.row]                                   # flows of the still-active bonds
        a, k = p.amounts[sel], p.k[sel]
        lens = p.lengths[rows]
        off = np.cumsum(lens) - lens
        zz = z[rows]
        with np.errstate(all="ignore"):
            terms = a * np.exp(-k * np.repeat(zz, lens))
            g = np.add.reduceat(terms, off) - dirty[rows]
            dg = -np.add.reduceat(k * terms, off)
            step = g / dg
            znew = zz - step
        good = np.isfinite(g) & np.isfinite(dg) & (dg != 0.0) & np.isfinite(znew)
        z[rows[good]] = znew[good]
        done = good & (np.abs(step) <= tol + 4 * _EPS * np.abs(znew))
        status[rows[done]] = NEWTON_OK
        iters[rows[done]] = it
        act[rows[done | ~good]] = False                    # non-finite rows drop out -> fallback
    with np.errstate(all="ignore"):
        y = p.m * np.expm1(z)
        res = _seg(_pv(p, z), p.offsets) - dirty           # residual check, as in the scalar solver
        bad_res = ~np.isfinite(res) | (np.abs(res) > 1e-8 * np.maximum(1.0, dirty))
    redo = valid & ((status != NEWTON_OK) | bad_res)
    y = np.where(valid, y, np.nan)
    for i in np.flatnonzero(redo):
        try:
            r = solve_yield_from_times(p.times(i), float(dirty[i]), int(p.m[i]), tol=tol)
            y[i], status[i], iters[i] = r.ytm, FALLBACK_OK, 0
        except (YieldSolverError, ValueError):
            y[i], status[i] = np.nan, FAILED
    y[status == FAILED] = np.nan
    if strict and np.any(status == FAILED):
        raise YieldSolverError(f"no yield for {int(np.sum(status == FAILED))} of {n} bonds "
                               f"(first: index {int(np.argmax(status == FAILED))})")
    return YieldBatch(ytm=y, iterations=iters, status=status)
