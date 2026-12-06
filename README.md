# Yubi Challenge - Problem 1: High-Precision Bond Pricing Engine

Deterministic bond pricing: cash-flow schedules, dirty/clean/accrued price, yield to maturity,
duration/convexity/DV01 and price elasticity of demand, with a vectorized batch path.

## Run (one command)
    make run

Builds the Docker image and prices the sample term sheets in `data/` (well under 3 minutes).

### Sample output
    [FILL: paste the output of `make run`]

## Test
    make test           # full suite inside the container
    make test-hunt      # 2000 random examples per property (run before submitting)

## HTTP API (optional)
    make serve        # then open http://localhost:8000/docs

`POST /price` (one term sheet) and `POST /price/batch` (up to 10,000). A term sheet is the
sample-data shape plus either `yield` or `clean_price`. Batch failures are per item
(`ok=false`, `error`); malformed input is a 422.

## Benchmarks
    make bench          # 20,000 random term sheets, fixed seed; prints machine, bonds/s, p50/p99, solver iterations

`python benchmarks/bench.py --n 50000 --repeats 30 --json out.json` for other sizes. Quote the numbers
together with the machine line it prints.

## Reproducibility
    make check          # clean build from scratch (no cache), run sample data, full tests
    make local-check    # same without Docker: fresh venv, exact pins, run + tests

`requirements.txt` pins every package (direct and transitive) with `==`; the Dockerfile uses
`python:3.12.4-slim`. `tests/test_reproducibility.py` fails if a pin is loosened or the base
image floats, and inside the image checks that installed versions equal the pins.

## Term-sheet format
    {"id": "B1", "face": 100, "coupon": 0.06, "frequency": 2,
     "issue": "2024-01-15", "maturity": "2029-01-15",
     "day_count": "30/360US", "bdc": "ModifiedFollowing", "eom": false,
     "stub": "short", "settlement": "2026-12-05", "yield": 0.065}

| Field | Values |
|---|---|
| `frequency` | 1, 2, 4, 12 (coupons per year) |
| `day_count` | `30/360US`, `30/360BOND`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` (common aliases such as `ACT/365`, `30/360` also parse) |
| `bdc` | `Unadjusted`, `Following`, `ModifiedFollowing`, `Preceding` |
| `stub` | `short` (default) or `long` first-period stub |
| `eom` | `true` keeps all coupon dates on month-ends when maturity is a month-end |
| market input | `yield` (decimal, e.g. 0.065) **or** `clean_price` |

Holidays are passed in as data (a `Calendar`); the default calendar is weekends only. Nothing
is hardcoded.

## Conventions and assumptions
- **Schedule:** dates are generated backward from maturity, each computed directly from maturity
  (no month-by-month drift). Accrual periods use *unadjusted* dates; only the *payment* date is
  business-day adjusted, so coupon amounts do not change when a payment rolls over a holiday.
- **Price:** `dirty = sum CF_j * (1 + y/m)^(-m * t_j)`, `clean = dirty - accrued`, where `t_j` is
  the time to each cash flow on the bond's day-count basis. For regular periods this is exactly
  the street (ICMA) convention; stubs are discounted over their true length.
- **Settlement on a coupon date:** that coupon is treated as paid (accrued = 0, flow excluded).
  Settlement on or after maturity, or before issue, is an error.
- **Yield solver:** solved in `z = ln(1 + y/m)`, where price is strictly decreasing and convex.
  Newton-Raphson starts from a Jensen-bound point that always lies left of the root, so it
  converges monotonically; a bracketed Brent solver is the fallback.
- **Risk:** durations and convexity are measured on the dirty price. DV01 is the price change per
  1 bp per 100 face. Macaulay duration of a zero-coupon bond equals its time to maturity.
- **Numerics:** a float path for throughput and a 50-digit `Decimal` reference path; tests assert
  that they agree. Results are deterministic and bit-identical across runs.
- **Elasticity of demand:** [FILL: one or two sentences stating your demand model and definition].

## Known limitations
- Only first-period stubs are supported (not last-period stubs).
- Long-stub ACT/ACT ICMA accrued interest is day-proportional (approximate).
- The delay of a holiday-adjusted payment date is not discounted.
- Under 30/360, the day before a 31st counts as zero time (for example 30 Mar to 31 Mar), so a
  final cash flow at `t = 0` makes the price insensitive to yield. This is the convention, and
  it is covered by a test.

## Architecture
    term sheet (JSON)
        -> models.py (validate)
        -> schedule.py (+ calendars.py, daycount.py)  -> cash flows
        -> pricing.py / yield_solver.py / risk.py     -> price, YTM, duration, convexity, DV01
        -> elasticity.py                              -> demand sensitivity
        -> batch.py                                   -> vectorized path for throughput
        -> cli.py / api.py                            -> interfaces

## Layout
    src/bondengine/   core library
    tests/            unit, edge-case, invariant, reproducibility tests
    benchmarks/       throughput and latency
    data/             sample term sheets
    SUBMISSION.md     technical write-up
