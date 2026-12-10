"""Train PocketMarket RegimeFlowDiT (Flow Matching + Differentiable 4-Step Energy Score).

Zero leakage: normalizes and trains strictly on split.train_mask, selects checkpoints
on split.val_mask (2020-2021 COVID), and evaluates untouched split.test_mask (2022-2026).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_metrics import evaluate_simulator
from src.features import compute_causal_state_series, compute_forward_shocks, fit_feature_stats
from src.model import RegimeFlowDiT, sample_flow_euler_heun
from src.splits import CORE_ASSETS, CORE_MACROS, make_chronological_split, make_loco_2008_split


def build_valid_anchors(mask: np.ndarray, hist_len: int, horizon: int) -> np.ndarray:
    """Anchors t where [t-hist_len : t+horizon] lies strictly in valid contiguous data,
    and target [t : t+horizon] lies strictly inside mask."""
    n = len(mask)
    idx = []
    for t in range(hist_len, n - horizon + 1):
        if mask[t : t + horizon].all():
            idx.append(t)
    return np.asarray(idx, dtype=np.int64)


def draw_prior(shape, device, dtype, prior_nu: float) -> torch.Tensor:
    z = torch.randn(shape, device=device, dtype=dtype)
    if prior_nu > 2.0:
        chi2 = torch.distributions.Chi2(torch.tensor(prior_nu)).sample((shape[0], shape[1], 1)).to(device=device, dtype=dtype)
        scale = math.sqrt((prior_nu - 2.0) / prior_nu)
        return z * torch.sqrt(prior_nu / chi2) * scale
    return z


def multiscale_risk_features(x: torch.Tensor) -> torch.Tensor:
    """Differentiable summary phi(x) for strictly proper Energy Score on [B, H, D]."""
    b, h, d = x.shape
    # 1. Daily returns & absolute magnitude (volatility envelope)
    f_ret = x.reshape(b, -1) * 0.25
    f_abs = torch.abs(x).reshape(b, -1) * 0.35

    # 2. Cumulative 5d, 20d, and full-horizon 60d returns (VaR/CVaR/drawdown scale)
    cs = torch.cumsum(x, dim=1)
    c5 = (x.unfold(1, 5, 5).sum(dim=-1)).reshape(b, -1) * 0.6
    c20 = (x.unfold(1, 20, 20).sum(dim=-1)).reshape(b, -1) * 0.5
    c60 = cs[:, -1, :] * 0.5

    # 3. Realized rolling 5d vol & lag-1..5 leverage interaction (r_t * |r_{t+1}|)
    abs_x = torch.abs(x)
    vol5 = abs_x.unfold(1, 5, 1).mean(dim=-1).reshape(b, -1) * 0.5
    lev1 = (x[:, :-1, :] * abs_x[:, 1:, :]).mean(dim=1) * 3.0
    lev2 = (x[:, :-2, :] * abs_x[:, 2:, :]).mean(dim=1) * 3.0
    acf1 = (abs_x[:, :-1, :] * abs_x[:, 1:, :]).mean(dim=1) * 3.0
    acf5 = (abs_x[:, :-5, :] * abs_x[:, 5:, :]).mean(dim=1) * 3.0

    # 4. Within-window cross-asset Gram matrix (regime correlation breakdown)
    gram = torch.bmm(x.transpose(1, 2), x) / float(h)  # [B, D, D]
    f_gram = gram.reshape(b, -1) * 2.0

    # 5. Equally-weighted & 60/40 proxy worst 5-day / 20-day drawdown proxy
    ew = x.mean(dim=-1)  # [B, H]
    ew_min5 = -ew.unfold(1, 5, 1).sum(dim=-1).min(dim=1).values.unsqueeze(-1)
    ew_min20 = -ew.unfold(1, 20, 1).sum(dim=-1).min(dim=1).values.unsqueeze(-1)

    return torch.cat([f_ret, f_abs, c5, c20, c60, vol5, lev1, lev2, acf1, acf5, f_gram, ew_min5, ew_min20], dim=-1)


def energy_score_loss(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Strictly proper multivariate Energy Score over K samples per condition.
    samples: [B_c, K, H, D], target: [B_c, H, D].
    """
    bc, k, h, d = samples.shape
    phi_s = multiscale_risk_features(samples.reshape(bc * k, h, d)).reshape(bc, k, -1)
    phi_t = multiscale_risk_features(target).unsqueeze(1)  # [B_c, 1, F]

    diff_st = torch.sqrt(torch.sum((phi_s - phi_t) ** 2, dim=-1) + 1e-6)  # [B_c, K]
    term1 = diff_st.mean(dim=1)

    diff_ss = torch.sqrt(torch.sum((phi_s.unsqueeze(2) - phi_s.unsqueeze(1)) ** 2, dim=-1) + 1e-6)  # [B_c, K, K]
    mask = ~torch.eye(k, dtype=torch.bool, device=samples.device).unsqueeze(0)
    term2 = 0.5 * diff_ss.masked_select(mask).reshape(bc, k * (k - 1)).mean(dim=1)
    return (term1 - term2).mean()


def sample_for_eval(
    model: RegimeFlowDiT,
    cond_state: np.ndarray,
    ret_scale: np.ndarray,
    anchor_idx: np.ndarray,
    n_paths: int,
    n_steps: int,
    prior_nu: float,
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    model.eval()
    h, d = model.horizon, model.n_assets
    out = np.empty((len(anchor_idx), n_paths, h, d), dtype=np.float32)
    gen = torch.Generator(device=device).manual_seed(seed)
    scale_t = torch.from_numpy(ret_scale).to(device=device, dtype=torch.float32).view(1, 1, d)
    zeros_shock = torch.zeros((n_paths, 6), device=device, dtype=torch.float32)  # zero-leakage causal forecast!

    # Batch across chunked paths (e.g. 250 at a time or full 500)
    with torch.no_grad():
        for i, idx in enumerate(anchor_idx):
            st = torch.from_numpy(cond_state[idx - 1]).to(device=device, dtype=torch.float32)
            st_b = st.unsqueeze(0).expand(n_paths, -1)
            x = sample_flow_euler_heun(model, st_b, zeros_shock, n_steps=n_steps, prior_nu=prior_nu, method="midpoint", generator=gen)
            out[i] = (x * scale_t).cpu().numpy()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["chronological", "loco_2008"], default="chronological")
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--patch", type=int, default=1)
    parser.add_argument("--nfe", type=int, default=4)
    parser.add_argument("--prior-nu", type=float, default=6.0)
    parser.add_argument("--es-weight", type=float, default=0.35)
    parser.add_argument("--es-steps", type=int, default=2, help="Differentiable Euler steps for Energy Score loss")
    parser.add_argument("--es-warmup", type=int, default=600, help="FM-only warmup steps before enabling ES loss")
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", type=str, default="v1_fm_es")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device={device}, tag={args.tag}, split={args.split}", flush=True)

    parquet = str(ROOT / "data" / "processed" / "panel_pd_core.parquet")
    split = make_chronological_split(parquet, CORE_ASSETS, CORE_MACROS) if args.split == "chronological" else make_loco_2008_split(parquet, CORE_ASSETS, CORE_MACROS)

    horizon = 60
    hist_len = 60
    raw_state = compute_causal_state_series(split.returns, split.macros, split.asset_names, split.macro_names)
    train_anchors = build_valid_anchors(split.train_mask, hist_len, horizon)
    train_shocks_raw = compute_forward_shocks(split.returns, split.macros, split.asset_names, split.macro_names, train_anchors, horizon)
    stats = fit_feature_stats(split.returns, split.macros, raw_state, split.train_mask, train_shocks_raw)

    norm_rets = (split.returns / stats.ret_scale[None, :]).astype(np.float32)
    norm_state = np.clip((raw_state - stats.cond_mean[None, :]) / stats.cond_std[None, :], -8.0, 8.0).astype(np.float32)
    norm_train_shocks = np.clip((train_shocks_raw - stats.shock_mean[None, :]) / stats.shock_std[None, :], -6.0, 6.0).astype(np.float32)

    # Pre-slice train windows into tensors for blazing-fast GPU/MPS sampling
    tr_x1 = torch.from_numpy(np.stack([norm_rets[t : t + horizon] for t in train_anchors], axis=0))
    tr_st = torch.from_numpy(norm_state[train_anchors - 1])
    tr_sh = torch.from_numpy(norm_train_shocks)
    n_train = len(train_anchors)

    # Eval anchors (stride 5)
    from src.splits import extract_anchor_windows
    val_idx, _, val_mac, val_fut = extract_anchor_windows(split, split.val_mask, hist_len=60, horizon=horizon, stride=5)
    test_idx, _, test_mac, test_fut = extract_anchor_windows(split, split.test_mask, hist_len=60, horizon=horizon, stride=5)

    model = RegimeFlowDiT(
        horizon=horizon,
        n_assets=len(CORE_ASSETS),
        state_dim=norm_state.shape[1],
        shock_dim=6,
        patch=args.patch,
        d_model=args.d_model,
        depth=args.depth,
        n_heads=args.n_heads,
        dropout=0.05,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M (~{n_params*2/(1024*1024):.1f} MB FP16)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    ckpt_dir = ROOT / "checkpoints" / args.tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_score = 1e9
    best_ckpt = ckpt_dir / "best.pt"

    t_start = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        perm = torch.randint(0, n_train, (args.batch_size,))
        x1 = tr_x1[perm].to(device)
        st = tr_st[perm].to(device)
        sh_raw = tr_sh[perm].to(device)

        # Classifier-Free Guidance shock dropout (50% pure causal forecast, 50% shock-conditioned)
        active = (torch.rand((args.batch_size, 1), device=device) > 0.50).float()
        sh_vec = torch.cat([active, sh_raw * active], dim=-1)

        # 1. Standard Rectified Flow Matching Loss
        x0 = draw_prior(x1.shape, device, x1.dtype, args.prior_nu)
        # Bias tau slightly toward center (logit-normal) for crisp ODE vector field
        tau = torch.sigmoid(torch.randn((args.batch_size, 1), device=device) * 0.9)
        xt = (1.0 - tau.unsqueeze(-1)) * x0 + tau.unsqueeze(-1) * x1
        v_pred = model(xt, tau, st, sh_vec)
        loss_fm = F.mse_loss(v_pred, x1 - x0)

        # 2. Fast differentiable Euler Energy Score Loss after FM warmup
        loss_es = torch.tensor(0.0, device=device)
        if args.es_weight > 0.0 and step > args.es_warmup:
            bc = min(16, args.batch_size)
            k_es = 4
            st_sub = st[:bc].unsqueeze(1).expand(bc, k_es, -1).reshape(bc * k_es, -1)
            sh_sub = sh_vec[:bc].unsqueeze(1).expand(bc, k_es, -1).reshape(bc * k_es, -1)
            x_cur = draw_prior((bc * k_es, horizon, len(CORE_ASSETS)), device, x1.dtype, args.prior_nu)
            dt = 1.0 / args.es_steps
            for s in range(args.es_steps):
                t0 = torch.full((bc * k_es, 1), s * dt, device=device)
                x_cur = x_cur + dt * model(x_cur, t0, st_sub, sh_sub)
            loss_es = energy_score_loss(x_cur.reshape(bc, k_es, horizon, -1), x1[:bc])

        loss = loss_fm + args.es_weight * loss_es
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0:
            print(f"step {step:4d}/{args.steps} ({time.time()-t_start:5.1f}s) | fm={loss_fm.item():.4f} es={loss_es.item():.4f}", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            # Evaluate on Validation split (2020-2021 COVID)
            sim_val = sample_for_eval(model, norm_state, stats.ret_scale, val_idx, n_paths=160, n_steps=args.nfe, prior_nu=args.prior_nu, device=device, seed=777)
            vm = evaluate_simulator(sim_val, val_fut, CORE_ASSETS, stride_days=5)
            # Composite validation objective: balance daily/60d SW2, VaR/ES calibration, drawdowns, stylized facts, corr
            val_obj = (
                vm["daily_sw2_bps"] * 0.15
                + vm["term60d_sw2_bps"] * 0.015
                + vm["P60_40_5d_a5_es_err_bps"] * 0.02
                + vm["P60_40_21d_a5_es_err_bps"] * 0.015
                + vm["P60_40_60d_mdd95_err_bps"] * 0.015
                + vm["mean_acf_abs_rmse"] * 30.0
                + vm["mean_leverage_rmse"] * 30.0
                + vm["mean_kurtosis_err"] * 0.25
                + vm["eq_bond_corr_err"] * 6.0
            )
            elapsed = time.time() - t_start
            print(
                f"step {step:4d}/{args.steps} ({elapsed:5.1f}s) | fm={loss_fm.item():.4f} es={loss_es.item():.4f} | "
                f"d_sw2={vm['daily_sw2_bps']:.1f} t60_sw2={vm['term60d_sw2_bps']:.1f} p60_a5_es={vm['P60_40_21d_a5_es_err_bps']:.1f} "
                f"mdd95={vm['P60_40_60d_mdd95_err_bps']:.1f} acf={vm['mean_acf_abs_rmse']:.4f} lev={vm['mean_leverage_rmse']:.4f} "
                f"kurt_err={vm['mean_kurtosis_err']:.2f} eq_bd=({vm['eq_bond_corr_real']:+.3f} vs {vm['eq_bond_corr_sim']:+.3f}) obj={val_obj:.3f}",
                flush=True,
            )
            if val_obj < best_val_score:
                best_val_score = val_obj
                torch.save({
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "stats": {k: getattr(stats, k).tolist() for k in stats.__dataclass_fields__},
                    "val_metrics": vm,
                }, best_ckpt)

    # Final Untouched Test Evaluation (K=500 paths matching baselines exactly!)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    sim_test = sample_for_eval(model, norm_state, stats.ret_scale, test_idx, n_paths=500, n_steps=args.nfe, prior_nu=args.prior_nu, device=device, seed=2026)

    mac_names = split.macro_names
    be_idx = mac_names.index("BREAKEVEN_10Y")
    fsi_idx = mac_names.index("OFR_FSI")
    regimes = {
        "high_breakeven": test_mac[:, -1, be_idx] >= 2.35,
        "low_breakeven": test_mac[:, -1, be_idx] < 2.20,
        "elevated_stress": test_mac[:, -1, fsi_idx] >= 1.0,
        "calm": test_mac[:, -1, fsi_idx] < 0.0,
    }
    test_metrics = evaluate_simulator(sim_test, test_fut, CORE_ASSETS, stride_days=5, regime_flags=regimes)
    out_file = ROOT / "reports" / f"pocketmarket_{args.split}_{args.tag}.json"
    out_file.write_text(json.dumps({"args": vars(args), "val": ckpt["val_metrics"], "test": test_metrics}, indent=2))
    print(f"\n=== FINAL TEST ({args.split} | {args.tag}) -> {out_file.name} ===", flush=True)
    for k in [
        "P60_40_5d_a5_exc_rate", "P60_40_5d_a5_kupiec_p", "P60_40_5d_a5_es_err_bps",
        "P60_40_21d_a5_exc_rate", "P60_40_21d_a5_kupiec_p", "P60_40_21d_a5_es_err_bps",
        "P60_40_21d_a1_exc_rate", "P60_40_21d_a1_es_err_bps",
        "P60_40_60d_mdd95_err_bps", "mean_kurtosis_err", "mean_acf_abs_rmse",
        "mean_leverage_rmse", "tail_dep_5pct_real", "tail_dep_5pct_sim",
        "eq_bond_corr_real", "eq_bond_corr_sim",
        "eq_bond_corr_high_breakeven_real", "eq_bond_corr_high_breakeven_sim",
        "eq_bond_corr_low_breakeven_real", "eq_bond_corr_low_breakeven_sim",
        "daily_sw2_bps", "term60d_sw2_bps", "energy_score",
    ]:
        if k in test_metrics:
            print(f"  {k:36s}: {test_metrics[k]:.4f}", flush=True)


if __name__ == "__main__":
    main()
