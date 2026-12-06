# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** [Akshita Shrivastava]
**Institution & Roll Identifier:** [Vellore Institute Of technology,Chennai | 23BRS1134]
**GitHub Repository Link:** [https://github.com/akshita0509/yubi]
**Target Commit Hash:** [23a3bd73ff490a5a0da28f9411616613d9d52c71]

## 1. Problem Definition
A deterministic, high-throughput engine turning a term sheet plus a yield or clean price into: cash flows, accrued/clean/dirty price, YTM, risk (duration, convexity, DV01) and price elasticity of demand. Hard parts: term-sheet conventions (seven day-counts, business-day rolls, end-of-month, stubs), exact reproducibility, batch throughput.

## 2. Solution Approach with Use Case
A desk submits a term sheet, settlement date, and a yield or clean price.
1. JSON arrives via CLI file or `POST /price`, `/price/batch`.
2. Schedule generated backward from maturity.
3. Engine prices (yield → price) or solves (price → yield).
4. Returns accrued, clean, dirty, YTM, risk, elasticity.
5. Batches use a vectorized NumPy path; failures are reported per item.

Decisions:
- Accrual on unadjusted dates, payment on adjusted dates, so coupons do not change when a payment rolls over a holiday.
- Float path for speed; 50-digit Decimal path as a test oracle.
- Holidays are input data, never hardcoded.
- Elasticity: [FILL one sentence: demand model and definition].

## 3. User Interface Design
CLI table (`make run`) and FastAPI service (`make serve`, Swagger at `/docs`). No GUI: consumers are other systems.

## 4. System Architecture & Technical Approach
With compounding m and cash-flow times t_j on the day-count basis:
- **Price:** P = Σ CF_j (1+y/m)^(−m·t_j); clean = P − accrued. Regular periods reduce to the street convention; stubs are discounted over their true length.
- **YTM:** substitute z = ln(1+y/m). P(z) is strictly decreasing and convex, so the root is unique. Newton starts at z₀ = ln(ΣCF/P)/(m·t̄), which by Jensen's inequality lies left of the root, so iterates rise monotonically without overshoot. A bracketed Brent solver (own implementation) is the fallback.
- **Risk:** D_mod = D_mac/(1+y/m); convexity = Σ PV·t(t+1/m)/(P(1+y/m)²); DV01 = D_mod·P·1e-4 per 100 face.
- **Structures:** frozen dataclasses and pure functions (no shared mutable state); padded NumPy cash-flow matrix for batches [FILL: confirm].

## 5. Invariants, Concurrency & Edge Conditions
Each invariant has a test:
- Yield = coupon on a coupon date gives price 100 (1e-10).
- Price → yield → price error < 1e-10.
- Price strictly decreasing in yield (except the 30/360 t = 0 case).
- Zero-coupon Macaulay duration = time to maturity.
- Analytic duration, convexity, DV01 = finite-difference bumps.
- Float = Decimal reference; batch = scalar; reruns bit-identical.

Edge cases: leap days, end-of-month, weekend/holiday maturity, settlement around coupon dates, short/long stubs, 1-day to 100-year tenors, negative/extreme yields, invalid input, 30/360 February rules. [FILL: N tests; `make test-hunt` runs 2,000 examples per property.] The engine is stateless: results do not depend on ordering or threading.

## 6. Empirical Benchmarks & Performance Metrics
Environment: [FILL machine line from `make bench`], Python 3.12.4, NumPy 2.0.1. Data: [FILL N] random term sheets, seed [FILL], generated in `benchmarks/bench.py`. Baseline: scalar Python path.

| Metric | Scalar | Batch |
|---|---|---|
| Bonds/second | [FILL] | [FILL] |
| p50 / p99 latency | [FILL] | [FILL] |
| Speedup | 1× | [FILL]× |

Newton iterations: mean [FILL], max [FILL]; Brent fallbacks: [FILL].

## 7. Trade-Off Analysis & Scalability Limits
- Float vs Decimal: speed in production, exactness only as an oracle.
- Padded matrix: simple and fast, but O(N·K) memory for K = longest schedule; one 100-year monthly bond pads every row.
- Yields are poorly identified where price is nearly flat in yield.
- Limitations: first-period stubs only; long-stub ICMA accrued is day-proportional; holiday payment delay is not discounted.

At 10× the bottleneck is [FILL after profiling; likely pure-Python schedule generation and padded-matrix memory]. Remediation: cache schedules by (maturity, frequency, day-count, EOM, BDC); bucket bonds by cash-flow count; shard across processes; move the hot loop to Rust or Numba.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for code and test scaffolding; [FILL others]. Output was checked against closed forms and randomized tests.

Flawed AI output, diagnosed and fixed:
1. **Strict monotonicity.** A property test assumed price strictly falls with yield. Hypothesis found a counterexample: under 30/360, 30 Mar → 31 Mar is zero time, so a final cash flow at t = 0 makes price yield-independent. I reproduced it by hand (price 100.5 at 0%, 5%, 60%), judged the convention right and the test wrong, relaxed it, and documented the case in a test.
2. **Positive accrual.** A test asserted accrual fractions > 0, but 30 Jan → 31 Jan is 0 days in 30/360. It failed in only 3 of 25 repeated runs. Fix: ≥ 0 plus an explicit test.
3. **30/360 drift bound.** A tolerance ignored 30/360's ~1.4% undercount (failing case: 449 vs 455 days). Fix: proportional bound.
