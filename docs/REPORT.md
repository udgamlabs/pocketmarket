# PocketMarket technical report

Udgam Labs, December 2026. Numbers are from our runs on 3 Dec 2026 [MEASURED]; the raw metric files are in
`reports/`. Not investment advice. A research tool for exploring risk.

## 1. What the model does

PocketMarket simulates daily log returns for 10 assets over 63 or 252 trading days, many paths at once, starting from
a real market state and optionally pushed by a shock. The question it answers is "how wide and how heavy-tailed is the
range of outcomes?", not "where will prices go?".

| Asset id | Series |
|---|---|
| `US_EQ` | Thrift Savings Plan C Fund (S&P 500) |
| `US_SMALL` | TSP S Fund (US small and mid caps) |
| `INTL_EQ` | TSP I Fund (international stocks) |
| `US_AGG_BOND` | TSP F Fund (US aggregate bonds) |
| `UST_10Y_TR`, `UST_2Y_TR` | Constant-maturity Treasury total returns built from Fed H.15 yields |
| `BRENT_OIL` | EIA Brent spot |
| `USD_BROAD` | Fed H.10 broad dollar index |
| `EUR_USD`, `JPY_USD` | Fed H.10 exchange rates |

Macro and stress inputs (16): the OFR Financial Stress Index and six of its parts, fed funds, 3-month, 2-year and
10-year Treasury yields, the 10y–2y and 10y–3m spreads, 10-year breakeven inflation, a commercial-paper liquidity
spread, and the ECB's CISS. The state vector (121 numbers) combines recent returns, realized volatility and
correlation summaries, and these macro levels, normalized on the training years.

## 2. Model

- **Regime encoder.** Linear, LayerNorm, SiLU, then a residual MLP (width 512), from the state.
- **Shock encoder.** A separate network from the 6-number shock vector, independent of the state, so a shock pushes in
  the same direction from any starting day. It is gated: with the shock off, the model is the unshocked regime model.
- **Risk engine.** Per-asset GJR-GARCH(1,1) volatility with signed asymmetry, warm-started from classical fits;
  DCC(1,1) correlation dynamics around a target blended from 15-day and 42-day causal exponential averages (always
  positive definite); a sinh-arcsinh Student-t copula normalized to mean 0 and variance 1, so skew and tail weight
  change without changing the variance; a rational Huber saturation of the GARCH input, corrected so it does not
  shrink variance.
- **Export.** Two FP16 ONNX graphs, opset 17: `init` (2.79 MB) and `step21` (1.63 MB, 21 days per call), with a
  vectorized column Cholesky instead of scalar loops so it runs fast on WebGPU. FP16 vs PyTorch over a 63-day rollout:
  max absolute difference 0.00408, mean 0.00039.

1,442,477 parameters.

## 3. Training

Causal sequence negative log-likelihood on 180-day chunks of history, AdamW, batch 32, on a CPU. During training the
shock vector is set to descriptors of what really happened over the next 60 days (rate, credit, volatility, equity
and inflation moves), switched on for half of the chunks. An extra stage that matched whole future paths was tried and
dropped: it let the model see the coming crash through the shock input and shrank its volatility from 15% to 6.1%.

| Run | Training data | Used for |
|---|---|---|
| `chronological_v64_d512_s101` | to 31 Dec 2019 (validation 2020–2021) | Held-out test on 2022–2026 |
| `loco_2008_v63_s1only` | all years except Sep 2008 – Jun 2009 | Held-out test on the 2008 crisis (earlier width, 384) |
| `production_full_v64_live_d512` | to 31 Aug 2026 | The released model |

For one-year paths, an unshocked run keeps the starting volatility for the first quarter and then lets it decay toward
its long-run level (half-life 63 days). Without this, a volatile start date was carried for a whole year and one-year
drawdown errors were much larger (667 against 268 bps).

## 4. Held-out results

Baselines fitted on the same training years: static Gaussian, rolling 252-day Gaussian, block bootstrap (10-day
blocks), and AR(1)-GJR-GARCH(1,1)-DCC(1,1) with a t-copula. VaR checks use the Kupiec test at the 5% level. SW2 is a
sliced Wasserstein distance between simulated and real return distributions.

### 2022–2026 (233 start dates, 60-day windows, 500 paths each)

| Measure | Static Gaussian | Rolling Gaussian | Block bootstrap | GJR-GARCH-DCC | PocketMarket |
|---|---:|---:|---:|---:|---:|
| 5-day 5% VaR breaches (target 5%) | 5.2% | 5.6% | 7.3% | 9.0% (fail) | 6.0% |
| 21-day 5% VaR breaches | 6.4% | 14.9% (fail) | 10.6% | 17.0% (fail) | 4.3% |
| Mean kurtosis error | 3.16 | 2.62 | 13.67 | 3.44 | 1.05 |
| Daily SW2 (bps) | 25.92 | 16.48 | 23.27 | 29.19 | 8.56 |
| 60-day 60/40 95th-pct drawdown error (bps) | 284.7 | 56.9 | 117.5 | 276.3 | 31.7 |
| Stock–bond correlation (real +0.188) | −0.276 | +0.156 | −0.171 | −0.003 | +0.135 |
| 60-day end-of-period SW2 (bps) | 226.9 | 196.0 | 248.6 | 231.4 | 232.8 |
| Energy score (lower is better) | 0.1928 | 0.1931 | 0.1928 | 0.1948 | 0.1926 |

### 2008 crisis left out (39 start dates)

| Measure | Static Gaussian | Rolling Gaussian | Block bootstrap | GJR-GARCH-DCC | PocketMarket |
|---|---:|---:|---:|---:|---:|
| 5-day 5% VaR breaches | 35.9% (fail) | 7.7% | 35.9% (fail) | 10.3% | 5.1% |
| 21-day 5% VaR breaches | 50.0% (fail) | 25.0% | 50.0% (fail) | 25.0% | 25.0% |
| 60-day 60/40 95th-pct drawdown error (bps) | 2007.7 | 295.7 | 2062.9 | 745.3 | 155.3 |
| Stock–bond correlation (real −0.226) | −0.315 | −0.299 | −0.196 | −0.273 | −0.246 |
| Daily SW2 (bps) | 126.65 | 56.86 | 127.48 | 89.05 | 34.59 |
| 21-day 1% expected-shortfall error (bps) | 1376.4 | 57.9 | 1426.1 | 1690.5 | 1305.3 |

## 5. Where it falls short

- The extreme 1% tail is too pessimistic: 21-day 1% expected-shortfall error 355 bps on 2022–2026 (static Gaussian 80)
  and 1,305 bps in 2008 (rolling Gaussian 58).
- 21-day 5% VaR in 2008: breached 25% of the time (p = 0.058), borderline, like the rolling Gaussian and GARCH.
- Simple baselines win the 60-day end-of-period distribution and the 21-day 5% expected-shortfall error on 2022–2026.
- One-year paths rely on the hand-set decay above.
- 10 US-centric proxies, daily data only.
- Shock scenarios are learned from 2003–2026; anything unlike that history is extrapolation.

## 6. Speed

Chrome WebGPU on a Mac mini (Apple silicon), 1,000 paths × 10 assets: 216–255 ms for 63 days, 675 ms for 252 days.
The first run also compiles shaders and loads the model (about 5 seconds). Python ONNX Runtime on the same Mac's CPU:
1,000 × 252 days in under 2 seconds including loading.
