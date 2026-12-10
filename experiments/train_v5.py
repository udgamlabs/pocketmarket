"""Train PocketMarket V5 (Causal Structural Anchor + Signed GJR-DCC + Sinh-Arcsinh Skew-t Copula)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from arch import arch_model

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_pocketmarket import build_valid_anchors
from scripts.train_v4 import build_cont_chunks
from src.eval_metrics import evaluate_simulator
from src.features import compute_causal_state_series, compute_forward_shocks, fit_feature_stats
from src.model_v5 import PocketMarketV5, compute_causal_ewma_anchors
from src.splits import CORE_ASSETS, CORE_MACROS, extract_anchor_windows, make_chronological_split, make_loco_2008_split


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
        # Invert alpha = softplus(a_raw)*0.25, gamma = 0.35*tanh(g_par), beta = sigmoid(b_raw)*0.98
        a_target = max(1e-3, alpha / 0.25)
        a_raw.append(math.log(math.expm1(a_target)))
        g_par.append(math.atanh(np.clip(gamma / 0.35, -0.95, 0.95)))
        b_p = np.clip(beta / 0.98, 0.05, 0.995)
        b_raw.append(math.log(b_p / (1.0 - b_p)))
        ar_raw.append(math.atanh(np.clip(ar1 / 0.20, -0.95, 0.95)))
    return {"alpha_raw": a_raw, "gamma_param": g_par, "beta_raw": b_raw, "ar1_raw": ar_raw}


@torch.no_grad()
def evaluate_v5(
    model: PocketMarketV5,
    norm_rets_t: torch.Tensor,
    norm_state_t: torch.Tensor,
    av_t: torch.Tensor,
    aL_t: torch.Tensor,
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
    v_ser, e_ser, Q_ser = model.filter_causal_series(norm_rets_t, norm_state_t, zeros_all, av_t, aL_t)

    out = np.empty((len(anchor_idx), n_paths, horizon, d), dtype=np.float32)
    gen = torch.Generator(device=device).manual_seed(seed)
    zeros_sh = torch.zeros((n_paths, 6), device=device, dtype=torch.float32)
    scale_np = ret_scale.reshape(1, 1, d)

    for i, t in enumerate(anchor_idx):
        tp = int(t) - 1
        st_b = norm_state_t[tp].unsqueeze(0).expand(n_paths, -1)
        av_b = av_t[tp].unsqueeze(0).expand(n_paths, -1)
        aL_b = aL_t[tp].unsqueeze(0).expand(n_paths, -1, -1)
        iv = v_ser[tp].unsqueeze(0).expand(n_paths, -1)
        ie = e_ser[tp].unsqueeze(0).expand(n_paths, -1)
        iy = norm_rets_t[tp].unsqueeze(0).expand(n_paths, -1)
        iQ = Q_ser[tp].unsqueeze(0).expand(n_paths, -1, -1)
        zg = torch.randn((n_paths, horizon, d), device=device, dtype=torch.float32, generator=gen)
        zc = torch.randn((n_paths, horizon, 1), device=device, dtype=torch.float32, generator=gen)
        sim = model.rollout_paths(st_b, zeros_sh, av_b, aL_b, iv, ie, iy, iQ, horizon=horizon, z_gauss=zg, z_chi=zc)
        out[i] = sim.cpu().numpy() * scale_np
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["chronological", "loco_2008"], default="chronological")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--d-reg", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--tag", type=str, default="v5_sas_gjrdcc")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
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

    av_np, aL_np = compute_causal_ewma_anchors(norm_rets, halflife=63.0)
    norm_rets_t = torch.from_numpy(norm_rets).to(device)
    norm_state_t = torch.from_numpy(norm_state).to(device)
    av_t = torch.from_numpy(av_np).to(device)
    aL_t = torch.from_numpy(aL_np).to(device)

    full_shocks = np.zeros((len(split.dates), 5), dtype=np.float32)
    full_shocks[train_anchors - 1] = norm_train_shocks
    full_shocks_t = torch.from_numpy(full_shocks).to(device)

    chunk_len = 180
    chunk_starts = build_cont_chunks(split.train_mask, chunk_len=chunk_len)

    val_idx, _, val_mac, val_fut = extract_anchor_windows(split, split.val_mask, hist_len=60, horizon=horizon, stride=5)
    test_idx, _, test_mac, test_fut = extract_anchor_windows(split, split.test_mask, hist_len=60, horizon=horizon, stride=5)

    init_gjr = init_gjr_from_train(norm_rets[split.train_mask])
    model = PocketMarketV5(
        n_assets=len(CORE_ASSETS),
        state_dim=norm_state.shape[1],
        shock_dim=6,
        d_reg=args.d_reg,
        init_gjr=init_gjr,
        dropout=0.15,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M (~{n_params*2/(1024*1024):.2f} MB FP16)", flush=True)

    ckpt_dir = ROOT / "checkpoints" / args.tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"
    best_val_obj = 1e9

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=3e-5)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        sel = chunk_starts[np.random.randint(0, len(chunk_starts), size=args.batch_size)]
        r_b = torch.stack([norm_rets_t[s : s + chunk_len] for s in sel], dim=0)
        st_b = torch.stack([norm_state_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        av_b = torch.stack([av_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        aL_b = torch.stack([aL_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        sh_raw_b = torch.stack([full_shocks_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        active = (torch.rand((args.batch_size, 1, 1), device=device) > 0.50).float()
        sh_b = torch.cat([active.expand(-1, chunk_len, 1), sh_raw_b * active], dim=-1)

        nll = model.sequence_nll(r_b, st_b, sh_b, av_b, aL_b, warmup_steps=60)
        # Gentle L2 regularization on regime heads so structural anchors stay calibrated out of sample
        reg_pen = 0.01 * (
            model.head_chol_delta.weight.pow(2).mean()
            + model.head_v_log_mult.weight.pow(2).mean()
            + model.head_drift.weight.pow(2).mean()
        )
        loss = nll + reg_pen
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 50 == 0:
            print(f"step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | nll={nll.item():.4f}", flush=True)

        if step % 150 == 0 or step == args.steps:
            sim_val = evaluate_v5(model, norm_rets_t, norm_state_t, av_t, aL_t, stats.ret_scale, val_idx, n_paths=200, horizon=horizon, device=device, seed=777)
            vm = evaluate_simulator(sim_val, val_fut, CORE_ASSETS, stride_days=5)
            obj = (
                vm["daily_sw2_bps"] * 0.20
                + vm["term60d_sw2_bps"] * 0.015
                + vm["P60_40_5d_a5_es_err_bps"] * 0.02
                + vm["P60_40_21d_a5_es_err_bps"] * 0.015
                + vm["P60_40_60d_mdd95_err_bps"] * 0.015
                + vm["mean_acf_abs_rmse"] * 30.0
                + vm["mean_leverage_rmse"] * 30.0
                + vm["mean_kurtosis_err"] * 0.25
                + vm["eq_bond_corr_err"] * 6.0
            )
            print(
                f"EVAL {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | nll={nll.item():.4f} | "
                f"d_sw2={vm['daily_sw2_bps']:.1f} t60_sw2={vm['term60d_sw2_bps']:.1f} a5_es={vm['P60_40_21d_a5_es_err_bps']:.1f} "
                f"mdd95={vm['P60_40_60d_mdd95_err_bps']:.1f} acf={vm['mean_acf_abs_rmse']:.4f} lev={vm['mean_leverage_rmse']:.4f} "
                f"kurt_err={vm['mean_kurtosis_err']:.2f} eq_bd=({vm['eq_bond_corr_real']:+.3f} vs {vm['eq_bond_corr_sim']:+.3f}) obj={obj:.3f}",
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

    # Final Untouched Test Evaluation (K=500 paths)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    sim_test = evaluate_v5(model, norm_rets_t, norm_state_t, av_t, aL_t, stats.ret_scale, test_idx, n_paths=500, horizon=horizon, device=device, seed=2026)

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
