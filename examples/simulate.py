"""PocketMarket: simulate 1,000 paths for a portfolio from a saved market state, with or without a shock.

    pip install onnxruntime numpy huggingface_hub
    python simulate.py                                   # 60/40, latest state (30 Nov 2026), 63 days, no shock
    python simulate.py --scenario inflation --days 63    # inflation + rate-hike shock
    python simulate.py --state 2008-10-15 --portfolio US_EQ=100

Not investment advice. A research tool for exploring risk. It does not predict prices.
"""
import argparse, json, os
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)  # hide constant-folding warnings

REPO = "udgamlabs/PocketMarket"

# Shock vector = [active, rate, credit/liquidity, volatility, equity crash, inflation], in standard deviations.
SCENARIOS = {
    "none":      [0.0, 0.0, 0.0, 0.0, 0.0],
    "inflation": [2.5, 0.5, 1.0, 1.0, 2.5],   # inflation surge + rate hikes (2022-style)
    "freeze":    [-2.0, 3.0, 3.0, 2.5, -1.5], # credit and liquidity freeze (2008-style)
    "vol":       [0.0, 1.5, 3.0, 1.5, 0.0],   # volatility spike
    "crash":     [-1.0, 2.0, 2.5, 3.0, -0.5], # equity crash
}


def getter(local_dir):
    if local_dir:
        return lambda f: os.path.join(local_dir, f)
    from huggingface_hub import hf_hub_download
    return lambda f: hf_hub_download(REPO, f)


def normals(rng, shape):
    return rng.standard_normal(shape, dtype=np.float32)


def simulate(get, state="2026-11-30", days=63, scenario="none", portfolio=None, paths=1000, seed=0):
    cfg = json.load(open(get("config.json")))
    data = json.load(open(get(cfg["states_file"])))
    init = ort.InferenceSession(get(cfg["init_file"]))
    step = ort.InferenceSession(get(cfg["step_file"]))
    assets, BH, B = data["assets"], cfg["block_horizon"], paths
    D = len(assets)
    if days % BH:
        raise ValueError(f"days must be a multiple of {BH}")
    a = next(x for x in data["anchors"] if x["date"] == state)
    shock = [0.0 if scenario == "none" else 1.0] + SCENARIOS[scenario]
    rep = lambda v: np.repeat(np.asarray(v, np.float32)[None], B, axis=0)
    ir = dict(zip([o.name for o in init.get_outputs()], init.run(None, {
        "state": rep(a["state"]), "shock": rep(shock),
        "v_fast": rep(a["v_fast"]), "R_fast": rep(a["R_fast"]),
        "v_slow": rep(a["v_slow"]), "R_slow": rep(a["R_slow"]),
        "init_v": rep(a["init_v"]), "init_Q": rep(a["init_Q"]),
    })))
    cur = {"cur_v": ir["v0"], "cur_e": rep(a["init_e"]), "cur_y": rep(a["init_y"]), "cur_Q": ir["Q0"]}
    rng = np.random.default_rng(seed)
    omega_lr, mu = np.asarray(data["omega_lr"], np.float32), np.asarray(data["mu_train_norm"], np.float32)
    out = []
    for blk in range(days // BH):
        # After the first quarter of an unshocked run, variance drifts back toward its long-run level.
        lam = 0.5 ** (((blk - 2) * BH) / 63.0) if (scenario == "none" and blk >= 3) else 1.0
        r = step.run(None, {
            "drift": ir["drift"] + (1 - lam) * mu, "omega": lam * ir["omega"] + (1 - lam) * omega_lr,
            "R_reg": ir["R_reg"], "nu": ir["nu"], **cur,
            "z_gauss": normals(rng, (B, BH, D)), "z_chi": normals(rng, (B, BH, 1)),
        })
        out.append(r[0])
        cur = dict(zip(["cur_v", "cur_e", "cur_y", "cur_Q"], r[1:]))
    log_ret = np.concatenate(out, axis=1) * np.asarray(data["ret_scale"], np.float32)  # [paths, days, assets]

    w = np.zeros(D)
    for k, v in (portfolio or {"US_EQ": 60, "US_AGG_BOND": 40}).items():
        if k not in assets:
            raise ValueError(f"unknown asset {k!r}; valid assets are: {', '.join(assets)}")
        w[assets.index(k)] = max(0.0, v)
    s = w.sum()
    if s <= 1e-9:
        w[:] = 0.0
        w[0] = 1.0
    else:
        w /= s
    daily = (np.expm1(log_ret) * w).sum(-1)
    wealth = np.cumprod(np.maximum(0.01, 1 + daily), axis=1)
    final = np.sort(wealth[:, -1] - 1)
    k5 = max(1, int(0.05 * B))
    drawdown = 1 - wealth / np.maximum.accumulate(np.concatenate([np.ones((B, 1)), wealth], 1), axis=1)[:, 1:]
    return {
        "state": a["date"], "days": days, "scenario": scenario, "paths": B,
        "median_return": float(np.median(final)),
        "var_5pct": float(final[k5 - 1]),
        "expected_shortfall_5pct": float(final[:k5].mean()),
        "max_drawdown_95pct": float(np.quantile(drawdown.max(1), 0.95)),
        "log_returns": log_ret,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir", help="read the files from this folder instead of Hugging Face")
    p.add_argument("--state", default="2026-11-30", help="a date from states.json (see its 'anchors')")
    p.add_argument("--days", type=int, default=63, help="63 = one quarter, 252 = one year")
    p.add_argument("--scenario", default="none", choices=list(SCENARIOS))
    p.add_argument("--portfolio", nargs="*", default=["US_EQ=60", "US_AGG_BOND=40"], help="ASSET=weight pairs")
    p.add_argument("--paths", type=int, default=1000)
    args = p.parse_args()
    port = {k: float(v) for k, v in (x.split("=") for x in args.portfolio)}
    r = simulate(getter(args.local_dir), args.state, args.days, args.scenario, port, args.paths)
    print(f"{r['paths']} paths, {r['days']} trading days from {r['state']}, shock: {r['scenario']}")
    print(f"  median return         {r['median_return']:+.2%}")
    print(f"  5% value at risk      {r['var_5pct']:+.2%}")
    print(f"  5% expected shortfall {r['expected_shortfall_5pct']:+.2%}  (average of the worst 50 paths)")
    print(f"  95th pct max drawdown {r['max_drawdown_95pct']:.2%}")
