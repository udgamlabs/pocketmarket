"""Train PocketMarket V6 (Multi-Scale Causal Anchors + Active-Gated Shock Net + Stage-2 Multi-Horizon Calibration)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arch import arch_model
from src.eval_metrics import evaluate_simulator
from src.features import compute_causal_state_series, compute_forward_shocks, fit_feature_stats
from src.model_v6 import PocketMarketV6, compute_causal_ewma_anchors_ms
from src.splits import (
    CORE_ASSETS,
    CORE_MACROS,
    build_cont_chunks,
    build_valid_anchors,
    extract_anchor_windows,
    make_chronological_split,
    make_loco_2008_split,
    make_production_full_split,
)


def init_gjr_from_train(norm_rets_train: np.ndarray) -> dict:
    """Warm-start signed GJR-GARCH(1,1) marginal params cleanly from train_mask only."""
    d = norm_rets_train.shape[1]
    a_raw, g_par, b_raw, ar_raw = [], [], [], []
    for j in range(d):
        am = arch_model(norm_rets_train[:, j], mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="StudentsT", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        p = res.params
        alpha = float(np.clip(p["alpha[1]"], 0.005, 0.20))
        gamma = float(np.clip(p["gamma[1]"], -0.30, 0.30))
        beta = float(np.clip(p["beta[1]"], 0.70, 0.96))
        ar1 = float(np.clip(p.get("y[1]", 0.0), -0.18, 0.18))
        a_raw.append(math.log(math.expm1(max(1e-3, alpha / 0.25))))
        g_par.append(math.atanh(np.clip(gamma / 0.35, -0.95, 0.95)))
        b_p = np.clip(beta / 0.98, 0.05, 0.995)
        b_raw.append(math.log(b_p / (1.0 - b_p)))
        ar_raw.append(math.atanh(np.clip(ar1 / 0.20, -0.95, 0.95)))
    return {"alpha_raw": a_raw, "gamma_param": g_par, "beta_raw": b_raw, "ar1_raw": ar_raw}


def multi_horizon_traj_loss(sim_norm: torch.Tensor, real_norm: torch.Tensor, asset_names: list[str]) -> torch.Tensor:
    """Differentiable multi-horizon Energy Score + cumulative quantile/drawdown loss on [B, K, H, D] vs [B, H, D]."""
    b, k, h, d = sim_norm.shape
    eq_i = asset_names.index("US_EQ")
    bd_i = asset_names.index("US_AGG_BOND")

    # 1. Multi-horizon asset + 60/40 energy scores (5d, 21d, 60d)
    total = 0.0
    for hor, w in ((5, 0.25), (21, 0.35), (h, 0.40)):
        sc = sim_norm[:, :, :hor, :].sum(dim=2)   # [B, K, D]
        rc = real_norm[:, :hor, :].sum(dim=1)     # [B, D]
        term1 = torch.sqrt(torch.sum((sc - rc.unsqueeze(1)) ** 2, dim=-1) + 1e-6).mean()
        diff = sc.unsqueeze(2) - sc.unsqueeze(1)  # [B, K, K, D]
        eye_k = 1.0 - torch.eye(k, device=sim_norm.device, dtype=sim_norm.dtype).view(1, k, k)
        pair_dist = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-6) * eye_k
        term2 = 0.5 * torch.sum(pair_dist) / float(b * k * max(1, k - 1))
        total = total + w * (term1 - term2) / math.sqrt(hor)

    # 1b. Per-window cross-asset correlation structure match (supervises counterfactual correlation shifts)
    r_c = real_norm - torch.mean(real_norm, dim=1, keepdim=True)
    cov_r = torch.bmm(r_c.transpose(1, 2), r_c) / float(h)
    dr = 1.0 / torch.sqrt(torch.clamp(torch.diagonal(cov_r, dim1=1, dim2=2), min=1e-4))
    corr_r = cov_r * dr.unsqueeze(2) * dr.unsqueeze(1)

    s_c = sim_norm - torch.mean(sim_norm, dim=2, keepdim=True)
    s_flat = s_c.reshape(b * k, h, d)
    cov_s = torch.bmm(s_flat.transpose(1, 2), s_flat) / float(h)
    ds = 1.0 / torch.sqrt(torch.clamp(torch.diagonal(cov_s, dim1=1, dim2=2), min=1e-4))
    corr_s = (cov_s * ds.unsqueeze(2) * ds.unsqueeze(1)).view(b, k, d, d).mean(dim=1)
    total = total + 1.25 * torch.mean((corr_s - corr_r) ** 2)

    # 2. Pooled 60/40 & EW cumulative quantile (SW2-1D) + 60d max-drawdown distribution match
    w_p60 = torch.zeros(d, device=sim_norm.device, dtype=sim_norm.dtype)
    w_p60[eq_i] = 0.60
    w_p60[bd_i] = 0.40
    w_ew = torch.full((d,), 1.0 / d, device=sim_norm.device, dtype=sim_norm.dtype)

    for w_port in (w_p60, w_ew):
        sp = torch.tensordot(sim_norm, w_port, dims=([3], [0]))  # [B, K, H]
        rp = torch.tensordot(real_norm, w_port, dims=([2], [0])) # [B, H]
        for hor in (21, h):
            sc_p = sp[:, :, :hor].sum(dim=2).reshape(-1)
            rc_p = rp[:, :hor].sum(dim=1)
            qs_s = torch.sort(sc_p)[0]
            qs_r = torch.sort(rc_p)[0]
            # Interpolate K simulated quantiles to match B realized quantiles
            idx = torch.linspace(0, len(qs_s) - 1, len(qs_r), device=sim_norm.device)
            lo = idx.floor().long()
            hi = torch.clamp(lo + 1, max=len(qs_s) - 1)
            frac = idx - lo.float()
            q_sim = qs_s[lo] * (1.0 - frac) + qs_s[hi] * frac
            total = total + 0.15 * torch.mean((q_sim - qs_r) ** 2)

        # Differentiable soft max drawdown over 60d
        sc_cum = torch.cumsum(sp, dim=2)
        sc_peak = torch.cummax(torch.cat([torch.zeros_like(sc_cum[:, :, :1]), sc_cum], dim=2), dim=2).values[:, :, 1:]
        sim_mdd = torch.max(sc_peak - sc_cum, dim=2).values.reshape(-1)
        rc_cum = torch.cumsum(rp, dim=1)
        rc_peak = torch.cummax(torch.cat([torch.zeros_like(rc_cum[:, :1]), rc_cum], dim=1), dim=1).values[:, 1:]
        real_mdd = torch.max(rc_peak - rc_cum, dim=1).values
        ms_s = torch.sort(sim_mdd)[0]
        ms_r = torch.sort(real_mdd)[0]
        idx = torch.linspace(0, len(ms_s) - 1, len(ms_r), device=sim_norm.device)
        lo = idx.floor().long()
        hi = torch.clamp(lo + 1, max=len(ms_s) - 1)
        frac = idx - lo.float()
        m_sim = ms_s[lo] * (1.0 - frac) + ms_s[hi] * frac
        total = total + 0.15 * torch.mean((m_sim - ms_r) ** 2)

    return total


@torch.no_grad()
def evaluate_v6(
    model: PocketMarketV6,
    norm_rets_t: torch.Tensor,
    norm_state_t: torch.Tensor,
    vf_t: torch.Tensor,
    Rf_t: torch.Tensor,
    vs_t: torch.Tensor,
    Rs_t: torch.Tensor,
    ret_scale: np.ndarray,
    anchor_idx: np.ndarray,
    n_paths: int,
    horizon: int,
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    model.eval()
    d = len(ret_scale)
    zeros_all = torch.zeros((len(norm_state_t), 6), device=device, dtype=torch.float32)
    v_ser, e_ser, Q_ser = model.filter_causal_series(norm_rets_t, norm_state_t, zeros_all, vf_t, Rf_t, vs_t, Rs_t)

    out = np.empty((len(anchor_idx), n_paths, horizon, d), dtype=np.float32)
    gen = torch.Generator(device=device).manual_seed(seed)
    zeros_sh = torch.zeros((n_paths, 6), device=device, dtype=torch.float32)
    scale_np = ret_scale.reshape(1, 1, d)

    for i, t in enumerate(anchor_idx):
        tp = int(t) - 1
        st_b = norm_state_t[tp].unsqueeze(0).expand(n_paths, -1)
        vf_b = vf_t[tp].unsqueeze(0).expand(n_paths, -1)
        Rf_b = Rf_t[tp].unsqueeze(0).expand(n_paths, -1, -1)
        vs_b = vs_t[tp].unsqueeze(0).expand(n_paths, -1)
        Rs_b = Rs_t[tp].unsqueeze(0).expand(n_paths, -1, -1)
        iv = v_ser[tp].unsqueeze(0).expand(n_paths, -1)
        ie = e_ser[tp].unsqueeze(0).expand(n_paths, -1)
        iy = norm_rets_t[tp].unsqueeze(0).expand(n_paths, -1)
        iQ = Q_ser[tp].unsqueeze(0).expand(n_paths, -1, -1)
        zg = torch.randn((n_paths, horizon, d), device=device, dtype=torch.float32, generator=gen)
        zc = torch.randn((n_paths, horizon, 1), device=device, dtype=torch.float32, generator=gen)
        sim = model.rollout_paths(st_b, zeros_sh, vf_b, Rf_b, vs_b, Rs_b, iv, ie, iy, iQ, horizon=horizon, z_gauss=zg, z_chi=zc)
        out[i] = sim.cpu().numpy() * scale_np
    return out


def compute_val_obj(vm: dict) -> float:
    return (
        vm["daily_sw2_bps"] * 0.20
        + vm["term60d_sw2_bps"] * 0.020
        + vm["P60_40_5d_a5_es_err_bps"] * 0.020
        + vm["P60_40_21d_a5_es_err_bps"] * 0.015
        + vm["P60_40_21d_a1_es_err_bps"] * 0.008
        + vm["P60_40_60d_mdd95_err_bps"] * 0.015
        + vm["mean_acf_abs_rmse"] * 30.0
        + vm["mean_leverage_rmse"] * 30.0
        + vm["mean_kurtosis_err"] * 0.35
        + vm["eq_bond_corr_err"] * 8.0
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["chronological", "loco_2008", "production_full"], default="chronological")
    p.add_argument("--s1-steps", type=int, default=350)
    p.add_argument("--s2-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--d-reg", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--tag", type=str, default="v6_ms_sas")
    p.add_argument("--init-from", type=str, default=None,
                   help="fine-tune: start from released weights (pocketmarket.safetensors from Hugging Face)")
    p.add_argument("--lr", type=float, default=3e-4, help="stage-1 learning rate (try 1e-4 when fine-tuning)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    print(f"Using device={device}, tag={args.tag}, split={args.split}", flush=True)

    parquet = str(ROOT / "data" / "processed" / "panel_pd_core.parquet")
    if args.split == "chronological":
        split = make_chronological_split(parquet, CORE_ASSETS, CORE_MACROS)
    elif args.split == "loco_2008":
        split = make_loco_2008_split(parquet, CORE_ASSETS, CORE_MACROS)
    else:
        split = make_production_full_split(parquet, CORE_ASSETS, CORE_MACROS)

    horizon = 60
    hist_len = 60
    raw_state = compute_causal_state_series(split.returns, split.macros, split.asset_names, split.macro_names)
    train_anchors = build_valid_anchors(split.train_mask, hist_len, horizon)
    train_shocks_raw = compute_forward_shocks(split.returns, split.macros, split.asset_names, split.macro_names, train_anchors, horizon)
    stats = fit_feature_stats(split.returns, split.macros, raw_state, split.train_mask, train_shocks_raw)

    norm_rets = (split.returns / stats.ret_scale[None, :]).astype(np.float32)
    norm_state = np.clip((raw_state - stats.cond_mean[None, :]) / stats.cond_std[None, :], -8.0, 8.0).astype(np.float32)
    norm_train_shocks = np.clip((train_shocks_raw - stats.shock_mean[None, :]) / stats.shock_std[None, :], -6.0, 6.0).astype(np.float32)

    vf_np, Rf_np, vs_np, Rs_np = compute_causal_ewma_anchors_ms(norm_rets, hl_fast=15.0, hl_slow=42.0)
    norm_rets_t = torch.from_numpy(norm_rets).to(device)
    norm_state_t = torch.from_numpy(norm_state).to(device)
    vf_t, Rf_t = torch.from_numpy(vf_np).to(device), torch.from_numpy(Rf_np).to(device)
    vs_t, Rs_t = torch.from_numpy(vs_np).to(device), torch.from_numpy(Rs_np).to(device)

    full_shocks = np.zeros((len(split.dates), 5), dtype=np.float32)
    full_shocks[train_anchors - 1] = norm_train_shocks
    full_shocks_t = torch.from_numpy(full_shocks).to(device)

    chunk_len = 180
    chunk_starts = build_cont_chunks(split.train_mask, chunk_len=chunk_len)
    val_idx, _, val_mac, val_fut = extract_anchor_windows(split, split.val_mask, hist_len=60, horizon=horizon, stride=5)
    test_idx, _, test_mac, test_fut = extract_anchor_windows(split, split.test_mask, hist_len=60, horizon=horizon, stride=5)

    init_gjr = init_gjr_from_train(norm_rets[split.train_mask])
    model = PocketMarketV6(
        n_assets=len(CORE_ASSETS),
        state_dim=norm_state.shape[1],
        shock_dim=6,
        d_reg=args.d_reg,
        init_gjr=init_gjr,
        dropout=0.15,
    ).to(device)
    if args.init_from:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(args.init_from), strict=True)
        print(f"Loaded released weights from {args.init_from}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M (~{n_params*2/(1024*1024):.2f} MB FP16)", flush=True)

    ckpt_dir = ROOT / "checkpoints" / f"{args.split}_{args.tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"
    best_val_obj = 1e9

    def _run_eval(step_label: str, loss_val: float):
        nonlocal best_val_obj
        sim_val = evaluate_v6(model, norm_rets_t, norm_state_t, vf_t, Rf_t, vs_t, Rs_t, stats.ret_scale, val_idx, n_paths=200, horizon=horizon, device=device, seed=777)
        vm = evaluate_simulator(sim_val, val_fut, CORE_ASSETS, stride_days=5)
        obj = compute_val_obj(vm)
        print(
            f"EVAL {step_label:10s} ({time.time()-t0:5.1f}s) | loss={loss_val:.4f} | "
            f"d_sw2={vm['daily_sw2_bps']:.1f} t60_sw2={vm['term60d_sw2_bps']:.1f} "
            f"a5_es={vm['P60_40_21d_a5_es_err_bps']:.1f} a1_es={vm['P60_40_21d_a1_es_err_bps']:.1f} "
            f"mdd95={vm['P60_40_60d_mdd95_err_bps']:.1f} acf={vm['mean_acf_abs_rmse']:.4f} lev={vm['mean_leverage_rmse']:.4f} "
            f"kurt={vm['mean_kurtosis_err']:.2f} eq_bd=({vm['eq_bond_corr_real']:+.3f} vs {vm['eq_bond_corr_sim']:+.3f}) obj={obj:.3f}",
            flush=True,
        )
        if obj < best_val_obj:
            best_val_obj = obj
            torch.save({
                "model_state": model.state_dict(),
                "args": vars(args),
                "stats": {k: getattr(stats, k).tolist() for k in stats.__dataclass_fields__},
                "init_gjr": init_gjr,
                "val_metrics": vm,
            }, best_ckpt)

    # ===== STAGE 1: Causal Sequence NLL + Shock Net Learning =====
    opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, args.s1_steps), eta_min=5e-5)

    t0 = time.time()
    for step in range(1, args.s1_steps + 1):
        model.train()
        sel = chunk_starts[np.random.randint(0, len(chunk_starts), size=args.batch_size)]
        r_b = torch.stack([norm_rets_t[s : s + chunk_len] for s in sel], dim=0)
        st_b = torch.stack([norm_state_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        vf_b = torch.stack([vf_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        Rf_b = torch.stack([Rf_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        vs_b = torch.stack([vs_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        Rs_b = torch.stack([Rs_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        sh_raw_b = torch.stack([full_shocks_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        active = (torch.rand((args.batch_size, 1, 1), device=device) > 0.50).float()
        sh_b = torch.cat([active.expand(-1, chunk_len, 1), sh_raw_b * active], dim=-1)

        nll = model.sequence_nll(r_b, st_b, sh_b, vf_b, Rf_b, vs_b, Rs_b, warmup_steps=60)
        reg_pen = 0.03 * model.head_v_state.weight.pow(2).mean() + 0.10 * model.head_drift_state.weight.pow(2).mean()
        loss = nll + reg_pen
        opt1.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt1.step()
        sched1.step()

        if step % 100 == 0:
            print(f"S1 {step:4d}/{args.s1_steps} ({time.time()-t0:5.1f}s) | nll={nll.item():.4f}", flush=True)
        if step % 175 == 0 or step == args.s1_steps:
            _run_eval(f"S1-{step}", nll.item())

    # ===== STAGE 2: Dedicated Counterfactual Shock Trajectory Calibration (unshocked baseline locked!) =====
    if args.s2_steps > 0:
        ckpt_s1 = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_s1["model_state"])
        shock_params = []
        for pname, param in model.named_parameters():
            is_shock = ("shock" in pname) or ("R_mix" in pname)
            param.requires_grad_(is_shock)
            if is_shock:
                shock_params.append(param)
        print(f"Stage 2: calibrating {sum(p.numel() for p in shock_params)/1e6:.2f}M shock params (unshocked baseline locked)", flush=True)

        opt2 = torch.optim.AdamW(shock_params, lr=2.5e-4, weight_decay=1e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.s2_steps, eta_min=3e-5)
        zeros_all = torch.zeros((len(norm_state_t), 6), device=device, dtype=torch.float32)
        b_tr = 24
        k_tr = 10
        d_a = len(CORE_ASSETS)
        model.eval()
        with torch.no_grad():
            v_ser, e_ser, Q_ser = model.filter_causal_series(norm_rets_t, norm_state_t, zeros_all, vf_t, Rf_t, vs_t, Rs_t)

        for step in range(1, args.s2_steps + 1):
            model.train()
            a_sel = train_anchors[np.random.randint(0, len(train_anchors), size=b_tr)]
            tp_arr = a_sel - 1
            st_a = norm_state_t[tp_arr]
            vf_a, Rf_a = vf_t[tp_arr], Rf_t[tp_arr]
            vs_a, Rs_a = vs_t[tp_arr], Rs_t[tp_arr]
            iv_a, ie_a, iy_a, iQ_a = v_ser[tp_arr], e_ser[tp_arr], norm_rets_t[tp_arr], Q_ser[tp_arr]
            real_a = torch.stack([norm_rets_t[t : t + horizon] for t in a_sel], dim=0)

            sh_a_raw = full_shocks_t[tp_arr]
            act_a = torch.ones((b_tr, 1), device=device)
            sh_a = torch.cat([act_a, sh_a_raw], dim=-1)

            def _rep(x, k):
                return x.unsqueeze(1).expand(-1, k, *([-1] * (x.ndim - 1))).reshape(b_tr * k, *x.shape[1:])

            zg = torch.randn((b_tr * k_tr, horizon, d_a), device=device)
            zc = torch.randn((b_tr * k_tr, horizon, 1), device=device)
            sim_bk = model.rollout_paths(
                _rep(st_a, k_tr), _rep(sh_a, k_tr),
                _rep(vf_a, k_tr), _rep(Rf_a, k_tr), _rep(vs_a, k_tr), _rep(Rs_a, k_tr),
                _rep(iv_a, k_tr), _rep(ie_a, k_tr), _rep(iy_a, k_tr), _rep(iQ_a, k_tr),
                horizon=horizon, z_gauss=zg, z_chi=zc, onnx_safe=False,
            ).view(b_tr, k_tr, horizon, d_a)

            traj_l = multi_horizon_traj_loss(sim_bk, real_a, CORE_ASSETS)

            sel = chunk_starts[np.random.randint(0, len(chunk_starts), size=16)]
            r_c = torch.stack([norm_rets_t[s : s + chunk_len] for s in sel], dim=0)
            st_c = torch.stack([norm_state_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            vf_c = torch.stack([vf_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            Rf_c = torch.stack([Rf_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            vs_c = torch.stack([vs_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            Rs_c = torch.stack([Rs_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            sh_c_raw = torch.stack([full_shocks_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            sh_c = torch.cat([torch.ones((16, chunk_len, 1), device=device), sh_c_raw], dim=-1)
            nll_c = model.sequence_nll(r_c, st_c, sh_c, vf_c, Rf_c, vs_c, Rs_c, warmup_steps=60)

            loss = traj_l + 0.15 * nll_c
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(shock_params, 2.0)
            opt2.step()
            sched2.step()

            if step % 50 == 0:
                print(f"S2 {step:4d}/{args.s2_steps} ({time.time()-t0:5.1f}s) | traj={traj_l.item():.4f} nll={nll_c.item():.4f}", flush=True)

        for param in model.parameters():
            param.requires_grad_(True)
        ckpt_s1["model_state"] = model.state_dict()
        torch.save(ckpt_s1, best_ckpt)

    # Final Untouched Test Evaluation (K=500)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    sim_test = evaluate_v6(model, norm_rets_t, norm_state_t, vf_t, Rf_t, vs_t, Rs_t, stats.ret_scale, test_idx, n_paths=500, horizon=horizon, device=device, seed=2026)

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
        "eq_bond_corr_elevated_stress_real", "eq_bond_corr_elevated_stress_sim",
        "daily_sw2_bps", "term60d_sw2_bps", "energy_score",
    ]:
        if k in test_metrics:
            print(f"  {k:36s}: {test_metrics[k]:.4f}", flush=True)


if __name__ == "__main__":
    main()
