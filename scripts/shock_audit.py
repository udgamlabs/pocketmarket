"""Counterfactual shock-response audit for PocketMarket V6 (and V4/V5 compatibility)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_metrics import max_drawdown_from_log_returns
from src.features import compute_causal_state_series
from src.model_v6 import PocketMarketV6, compute_causal_ewma_anchors_ms
from src.splits import CORE_ASSETS, CORE_MACROS, make_chronological_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--anchor-date", type=str, default="2024-06-14")
    p.add_argument("--n-paths", type=int, default=1000)
    p.add_argument("--horizon", type=int, default=60)
    args = p.parse_args()

    device = torch.device("cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    margs = ckpt["args"]
    stats = ckpt["stats"]

    split = make_chronological_split(str(ROOT / "data" / "processed" / "panel_pd_core.parquet"), CORE_ASSETS, CORE_MACROS)
    raw_state = compute_causal_state_series(split.returns, split.macros, CORE_ASSETS, CORE_MACROS)
    cond_mean = np.asarray(stats["cond_mean"], dtype=np.float32)
    cond_std = np.asarray(stats["cond_std"], dtype=np.float32)
    ret_scale = np.asarray(stats["ret_scale"], dtype=np.float32)
    norm_rets = (split.returns / ret_scale[None, :]).astype(np.float32)
    norm_state = np.clip((raw_state - cond_mean[None, :]) / cond_std[None, :], -8.0, 8.0).astype(np.float32)

    vf_np, Rf_np, vs_np, Rs_np = compute_causal_ewma_anchors_ms(norm_rets, hl_fast=15.0, hl_slow=42.0)
    vf_t, Rf_t = torch.from_numpy(vf_np), torch.from_numpy(Rf_np)
    vs_t, Rs_t = torch.from_numpy(vs_np), torch.from_numpy(Rs_np)

    model = PocketMarketV6(
        n_assets=len(CORE_ASSETS),
        state_dim=norm_state.shape[1],
        shock_dim=6,
        d_reg=margs["d_reg"],
        init_gjr=ckpt.get("init_gjr"),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        zeros_all = torch.zeros((len(norm_state), 6), device=device, dtype=torch.float32)
        v_ser, e_ser, Q_ser = model.filter_causal_series(
            torch.from_numpy(norm_rets), torch.from_numpy(norm_state), zeros_all, vf_t, Rf_t, vs_t, Rs_t
        )

    idx = int(np.searchsorted(split.dates, pd.Timestamp(args.anchor_date)))
    tp = idx - 1
    st = torch.from_numpy(norm_state[tp]).unsqueeze(0).expand(args.n_paths, -1)
    vf_b = vf_t[tp].unsqueeze(0).expand(args.n_paths, -1)
    Rf_b = Rf_t[tp].unsqueeze(0).expand(args.n_paths, -1, -1)
    vs_b = vs_t[tp].unsqueeze(0).expand(args.n_paths, -1)
    Rs_b = Rs_t[tp].unsqueeze(0).expand(args.n_paths, -1, -1)
    iv = v_ser[tp].unsqueeze(0).expand(args.n_paths, -1)
    ie = e_ser[tp].unsqueeze(0).expand(args.n_paths, -1)
    iy = torch.from_numpy(norm_rets[tp]).unsqueeze(0).expand(args.n_paths, -1)
    iQ = Q_ser[tp].unsqueeze(0).expand(args.n_paths, -1, -1)

    scenarios = {
        "Baseline (Unshocked)":          [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "Inflation + Rate Hike (+2.5s)": [1.0, 2.5, 0.5, 1.0, 1.0, 2.5],
        "Deflationary Liquidity Freeze": [1.0, -2.0, 3.0, 3.0, 2.5, -1.5],
        "VIX / Volatility Spike (+3s)":  [1.0, 0.0, 1.5, 3.0, 1.5, 0.0],
        "Severe Equity Crash (+3s)":     [1.0, -1.0, 2.0, 2.5, 3.0, -0.5],
    }

    eq_i = CORE_ASSETS.index("US_EQ")
    bd_i = CORE_ASSETS.index("US_AGG_BOND")
    scale_np = ret_scale.reshape(1, 1, -1)

    print(f"Anchor date: {split.dates[tp].date()} | {args.n_paths} paths x {args.horizon}d\n")
    for name, svec in scenarios.items():
        gen = torch.Generator(device=device).manual_seed(42)
        sh = torch.tensor(svec, device=device, dtype=torch.float32).unsqueeze(0).expand(args.n_paths, -1)
        zg = torch.randn((args.n_paths, args.horizon, len(CORE_ASSETS)), device=device, generator=gen)
        zc = torch.randn((args.n_paths, args.horizon, 1), device=device, generator=gen)
        with torch.no_grad():
            r = model.rollout_paths(
                st, sh, vf_b, Rf_b, vs_b, Rs_b, iv, ie, iy, iQ,
                horizon=args.horizon, z_gauss=zg, z_chi=zc,
            ).numpy() * scale_np
        p60_40 = 0.60 * r[:, :, eq_i] + 0.40 * r[:, :, bd_i]
        cum_p60 = np.sum(p60_40, axis=1)
        cum_eq = np.sum(r[:, :, eq_i], axis=1)
        cum_bd = np.sum(r[:, :, bd_i], axis=1)
        mdd = max_drawdown_from_log_returns(p60_40)
        corr_eb = float(np.corrcoef(r[:, :, eq_i].ravel(), r[:, :, bd_i].ravel())[0, 1])
        var5 = float(np.quantile(cum_p60, 0.05))
        es5 = float(np.mean(cum_p60[cum_p60 <= var5]))
        print(
            f"{name:30s} | EQ={np.mean(cum_eq)*100:+6.2f}% BD={np.mean(cum_bd)*100:+5.2f}% | "
            f"60/40 VaR5={var5*100:+6.2f}% ES5={es5*100:+6.2f}% MDD95={np.quantile(mdd, 0.95)*100:5.2f}% | "
            f"annVol={np.std(r[:, :, eq_i])*np.sqrt(252)*100:4.1f}% corr(EQ,BD)={corr_eb:+.3f}"
        )


if __name__ == "__main__":
    main()
