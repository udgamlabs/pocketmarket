![PocketMarket · Udgam Labs](./assets/banner.png)

**UDGAM LABS** · Risk model · 1,000 portfolio paths in your browser in a quarter of a second

# PocketMarket

PocketMarket is a small model that simulates 1,000 possible futures for a multi-asset portfolio and shows how bad the
bad cases can get, with or without a shock such as an inflation surge or a credit freeze. A 1.44M-parameter neural
network reads the market's state and steers a classic risk engine (GJR-GARCH volatility, DCC correlations, skewed fat
tails). The exported model is two ONNX files, 4.42 MB together, that run on your own graphics chip in Chrome through
WebGPU. This repository has the Python example, the data builder, the model, training, evaluation and export code, and
the earlier versions that led to it.

**Not investment advice. A research tool for exploring risk.** It does not predict prices or returns.

[Model card](https://huggingface.co/udgamlabs/PocketMarket) · [Try it](https://huggingface.co/spaces/udgamlabs/PocketMarket) · [udgamlabs.com](https://udgamlabs.com/models/pocketmarket)

## Get started

### Simulate a portfolio (Python, downloads the model from Hugging Face)

```bash
git clone https://github.com/udgamlabs/pocketmarket && cd pocketmarket
pip install onnxruntime numpy huggingface_hub
python examples/simulate.py --scenario inflation
```

```text
1000 paths, 63 trading days from 2026-11-30, shock: inflation
  median return         -4.89%
  5% value at risk      -19.04%
  5% expected shortfall -24.53%  (average of the worst 50 paths)
  95th pct max drawdown 22.54%
```

Options: `--portfolio US_EQ=60 US_AGG_BOND=40` (any of the 10 asset ids), `--scenario none|inflation|freeze|vol|crash`,
`--state` (one of the 8 saved days, for example `2008-10-15`), `--days 63|252`.

### Rebuild the data, retrain or fine-tune

```bash
pip install -r requirements.txt
python scripts/build_dataset.py                     # downloads the public sources into data/raw, builds data/processed
python scripts/hf_to_ckpt.py --out checkpoints/released/best.pt      # the released weights as a training checkpoint

# Fine-tune from the released weights (for example after adding newer months of data)
wget https://huggingface.co/udgamlabs/PocketMarket/resolve/main/pocketmarket.safetensors
python scripts/train_v6.py --split production_full --d-reg 512 --s1-steps 300 --s2-steps 0 \
       --lr 1e-4 --tag my_run --init-from pocketmarket.safetensors

# Or reproduce the held-out test: train to 2019, test on 2022-2026
python scripts/train_v6.py --split chronological --d-reg 512 --s1-steps 500 --s2-steps 0 --seed 101 --tag v64_d512_s101
python scripts/run_baselines.py && python scripts/compare_gate1.py

# Export to ONNX and build the market-state snapshots for the browser
python scripts/build_playground_assets.py --ckpt checkpoints/production_full_my_run/best.pt --out-dir web
```

The data builder downloads about 15 MB. The sources revise recent days, so a rebuild can differ slightly from the
panel the released model was trained on (rebuilt on 11 Dec 2026: 25 day-values out of 5,865 days differed, in late
Nov 2026, a few 2003 dollar-index days and the 2006 index splice). Training runs on a CPU. To change the saved days or add today's
state, edit `ANCHOR_PRESETS` in `scripts/build_playground_assets.py` after rebuilding the data.

## How it works

| Piece | File |
|---|---|
| Data: TSP funds, Fed H.15/H.10, OFR stress index, EIA Brent, ECB CISS and yields | `scripts/build_dataset.py` |
| Causal state features (nothing from the future) | `src/features.py` |
| Train, validation and test splits (chronological, 2008 left out, full history) | `src/splits.py` |
| The model: regime and shock encoders, GJR-GARCH, DCC, sinh-arcsinh t-copula | `src/model_v6.py` |
| Training | `scripts/train_v6.py` |
| Baselines (Gaussian, bootstrap, GJR-GARCH-DCC) and metrics | `src/baselines.py`, `src/eval_metrics.py`, `scripts/run_baselines.py` |
| Shock responses and one-year check | `scripts/shock_audit.py`, `scripts/eval_horizon252.py` |
| ONNX export (two graphs, FP16) and market-state snapshots | `src/export_v6_onnx.py`, `scripts/build_playground_assets.py` |
| Earlier versions V2 to V5, and what went wrong with each | `experiments/` |

The full write-up is [docs/REPORT.md](docs/REPORT.md).

## Results

Held-out tests use the same architecture trained without the test years (the released model has seen them). On
2022–2026, the inflation and rate-hike years, trained only to 2019:

| Measure | PocketMarket | Rolling Gaussian | GJR-GARCH-DCC t-copula |
|---|---:|---:|---:|
| 21-day 5% VaR breaches (target 5%) | 4.3% (pass) | 14.9% (fail) | 17.0% (fail) |
| Fat tails: mean kurtosis error | 1.05 | 2.62 | 3.44 |
| Daily return distribution error, SW2 (bps) | 8.56 | 16.48 | 29.19 |
| Stock–bond correlation (real +0.188) | +0.135 | +0.156 | −0.003 |

With the 2008 crisis left out of training, the 5-day 5% VaR was breached 5.1% of the time, and the 60-day drawdown
error for a 60/40 portfolio was 155 bps (rolling Gaussian 296, GJR-GARCH-DCC 745). Raw files: `reports/`.

## Where it falls short

- The extreme 1% tail is too pessimistic (21-day 1% expected-shortfall error 355 bps on 2022–2026, against 80 for a
  static Gaussian).
- 21-day 5% VaR in 2008 was borderline (25% breaches, p = 0.058), like the baselines.
- Simple baselines win some measures, such as the 60-day end-of-period distribution.
- One-year paths rely on a hand-set decay of volatility after the first quarter.
- 10 US-centric asset proxies, daily data; no single stocks, options or crypto.
- Shocks are learned from 2003–2026 history; a scenario unlike it is a guess.

## Licence

Apache-2.0 (see `LICENSE`). Data notices are in `NOTICE`: TSP, Federal Reserve, OFR and EIA data are US government
works in the public domain; ECB data is reused with attribution. No data is stored in this repository.

---

**About Udgam Labs.** Udgam Labs is an independent AI research lab. We work from first principles: before we build, we understand why things work, whether we are training a model, fine-tuning one or applying AI to a new problem. Udgam (उद्गम) is Sanskrit for origin. [udgamlabs.com](https://udgamlabs.com)
