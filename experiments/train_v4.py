"""Train PocketMarket V4: NeuralRegimeGJRDCC (Stage 1 Exact Causal MLE + Stage 2 Energy Score Flow)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_pocketmarket import build_valid_anchors, energy_score_loss
from src.eval_metrics import evaluate_simulator
from src.features import compute_causal_state_series, compute_forward_shocks, fit_feature_stats
from src.model_regime_gjr_flow import NeuralRegimeGJRDCC
from src.splits import CORE_ASSETS, CORE_MACROS, extract_anchor_windows, make_chronological_split, make_loco_2008_split


@torch.no_grad()
def evaluate_v4(
    model: NeuralRegimeGJRDCC,
    norm_rets_t: torch.Tensor,
    norm_state_t: torch.Tensor,
    ret_scale: np.ndarray,
    anchor_idx: np.ndarray,
    n_paths: int,
    horizon: int,
    nfe_flow: int,
    use_res_flow: bool,
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    model.eval()
    d = len(ret_scale)
    zeros_all = torch.zeros((len(norm_state_t), 6), device=device, dtype=torch.float32)
    v_ser, e_ser, Q_ser = model.filter_causal_series(norm_rets_t, norm_state_t, zeros_all)

    out = np.empty((len(anchor_idx), n_paths, horizon, d), dtype=np.float32)
    gen = torch.Generator(device=device).manual_seed(seed)
    zeros_sh = torch.zeros((n_paths, 6), device=device, dtype=torch.float32)
    scale_np = ret_scale.reshape(1, 1, d)

    for i, t in enumerate(anchor_idx):
        tp = int(t) - 1
        st_b = norm_state_t[tp].unsqueeze(0).expand(n_paths, -1)
        iv = v_ser[tp].unsqueeze(0).expand(n_paths, -1)
        ie = e_ser[tp].unsqueeze(0).expand(n_paths, -1)
        iy = norm_rets_t[tp].unsqueeze(0).expand(n_paths, -1)
        iQ = Q_ser[tp].unsqueeze(0).expand(n_paths, -1, -1)
        zg = torch.randn((n_paths, horizon, d), device=device, dtype=torch.float32, generator=gen)
        zc = torch.randn((n_paths, horizon, 1), device=device, dtype=torch.float32, generator=gen)
        sim = model.rollout_paths(
            st_b, zeros_sh, iv, ie, iy, iQ,
            horizon=horizon, nfe_flow=nfe_flow, use_res_flow=use_res_flow, z_gauss=zg, z_chi=zc,
        )
        out[i] = sim.cpu().numpy() * scale_np
    return out


def build_cont_chunks(mask: np.ndarray, chunk_len: int = 180) -> np.ndarray:
    """Valid start indices s such that [s : s+chunk_len] lies strictly inside mask."""
    n = len(mask)
    starts = []
    for s in range(1, n - chunk_len + 1):
        if mask[s : s + chunk_len].all():
            starts.append(s)
    return np.asarray(starts, dtype=np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["chronological", "loco_2008"], default="chronological")
    p.add_argument("--stage1-steps", type=int, default=600)
    p.add_argument("--stage2-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--d-reg", type=int, default=384)
    p.add_argument("--nfe-flow", type=int, default=2)
    p.add_argument("--es-weight", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--tag", type=str, default="v4_reg_gjrdcc")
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

    norm_rets_t = torch.from_numpy(norm_rets).to(device)
    norm_state_t = torch.from_numpy(norm_state).to(device)

    corr_tr = np.corrcoef(norm_rets[split.train_mask], rowvar=False)
    base_chol = torch.from_numpy(np.linalg.cholesky(0.99 * corr_tr + 0.01 * np.eye(len(CORE_ASSETS)))).to(device=device, dtype=torch.float32)

    # Precompute shock vectors aligned to every valid train anchor, zero elsewhere
    full_shocks = np.zeros((len(split.dates), 5), dtype=np.float32)
    full_shocks[train_anchors - 1] = norm_train_shocks
    full_shocks_t = torch.from_numpy(full_shocks).to(device)

    # Contiguous 180-day chunks (60d warmup + 120d likelihood) for Stage 1
    chunk_len = 180
    chunk_starts = build_cont_chunks(split.train_mask, chunk_len=chunk_len)

    # Horizon windows for Stage 2 Energy Score
    tr_x1 = torch.from_numpy(np.stack([norm_rets[t : t + horizon] for t in train_anchors], axis=0))
    tr_st = torch.from_numpy(norm_state[train_anchors - 1])
    tr_sh = torch.from_numpy(norm_train_shocks)

    val_idx, _, val_mac, val_fut = extract_anchor_windows(split, split.val_mask, hist_len=60, horizon=horizon, stride=5)
    test_idx, _, test_mac, test_fut = extract_anchor_windows(split, split.test_mask, hist_len=60, horizon=horizon, stride=5)

    model = NeuralRegimeGJRDCC(
        n_assets=len(CORE_ASSETS),
        state_dim=norm_state.shape[1],
        shock_dim=6,
        d_reg=args.d_reg,
        base_chol=base_chol,
        dropout=0.15,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M (~{n_params*2/(1024*1024):.2f} MB FP16)", flush=True)

    ckpt_dir = ROOT / "checkpoints" / args.tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best.pt"
    best_val_obj = 1e9

    def eval_val(use_rf: bool):
        sim_val = evaluate_v4(
            model, norm_rets_t, norm_state_t, stats.ret_scale, val_idx,
            n_paths=200, horizon=horizon, nfe_flow=args.nfe_flow if use_rf else 0, use_res_flow=use_rf, device=device, seed=777,
        )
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
        return vm, obj

    # === STAGE 1: Contiguous Causal Sequence NLL ===
    opt1 = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-3)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_steps, eta_min=5e-5)
    t0 = time.time()
    print("\n--- Stage 1: Causal Regime-GJR-DCC Sequence MLE ---", flush=True)
    for step in range(1, args.stage1_steps + 1):
        model.train()
        sel = chunk_starts[np.random.randint(0, len(chunk_starts), size=args.batch_size)]
        r_b = torch.stack([norm_rets_t[s : s + chunk_len] for s in sel], dim=0)
        st_b = torch.stack([norm_state_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        sh_raw_b = torch.stack([full_shocks_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
        active = (torch.rand((args.batch_size, 1, 1), device=device) > 0.50).float()
        sh_b = torch.cat([active.expand(-1, chunk_len, 1), sh_raw_b * active], dim=-1)

        nll = model.sequence_nll(r_b, st_b, sh_b, warmup_steps=60)
        reg_pen = 0.005 * (model.head_chol.weight.pow(2).mean() + model.head_v_target.weight.pow(2).mean())
        loss = nll + reg_pen
        opt1.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt1.step()
        sched1.step()

        if step % 50 == 0:
            print(f"S1 {step:4d}/{args.stage1_steps} ({time.time()-t0:5.1f}s) | nll={nll.item():.4f}", flush=True)

        if step % 150 == 0 or step == args.stage1_steps:
            vm, obj = eval_val(use_rf=False)
            print(
                f"S1 {step:4d}/{args.stage1_steps} ({time.time()-t0:5.1f}s) | nll={nll.item():.4f} | "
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
                    "base_chol": base_chol.cpu(),
                    "val_metrics": vm,
                    "use_res_flow": False,
                }, best_ckpt)

    # === STAGE 2: Differentiable 60d Energy Score + Residual Tail Flow ===
    if args.stage2_steps > 0:
        print("\n--- Stage 2: Differentiable 60d Energy Score + Residual Tail Flow ---", flush=True)
        opt2 = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-3)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_steps, eta_min=2e-5)
        zeros_all = torch.zeros((len(norm_state_t), 6), device=device, dtype=torch.float32)

        for step in range(1, args.stage2_steps + 1):
            model.train()
            if (step - 1) % 25 == 0:
                with torch.no_grad():
                    v_ser, e_ser, Q_ser = model.filter_causal_series(norm_rets_t, norm_state_t, zeros_all)

            # Sample contiguous chunk for NLL anchor
            sel = chunk_starts[np.random.randint(0, len(chunk_starts), size=16)]
            r_b = torch.stack([norm_rets_t[s : s + chunk_len] for s in sel], dim=0)
            st_b = torch.stack([norm_state_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            sh_raw_b = torch.stack([full_shocks_t[s - 1 : s + chunk_len - 1] for s in sel], dim=0)
            active_c = (torch.rand((16, 1, 1), device=device) > 0.50).float()
            nll = model.sequence_nll(r_b, st_b, torch.cat([active_c.expand(-1, chunk_len, 1), sh_raw_b * active_c], dim=-1), warmup_steps=60)

            # Sample 16 anchor windows x 4 paths for Energy Score
            perm = np.random.randint(0, len(train_anchors), size=16)
            anc = train_anchors[perm]
            x1_sub = tr_x1[perm].to(device)
            st_sub = tr_st[perm].to(device)
            sh_raw_s = tr_sh[perm].to(device)
            act_s = (torch.rand((16, 1), device=device) > 0.50).float()
            sh_sub = torch.cat([act_s, sh_raw_s * act_s], dim=-1)

            k_es = 4
            st_k = st_sub.unsqueeze(1).expand(16, k_es, -1).reshape(64, -1)
            sh_k = sh_sub.unsqueeze(1).expand(16, k_es, -1).reshape(64, -1)
            iv = v_ser[anc - 1].unsqueeze(1).expand(16, k_es, -1).reshape(64, -1)
            ie = e_ser[anc - 1].unsqueeze(1).expand(16, k_es, -1).reshape(64, -1)
            iy = norm_rets_t[anc - 1].unsqueeze(1).expand(16, k_es, -1).reshape(64, -1)
            iQ = Q_ser[anc - 1].unsqueeze(1).expand(16, k_es, -1, -1).reshape(64, len(CORE_ASSETS), len(CORE_ASSETS))

            r_sim = model.rollout_paths(st_k, sh_k, iv, ie, iy, iQ, horizon=horizon, nfe_flow=args.nfe_flow, use_res_flow=True)
            es = energy_score_loss(r_sim.reshape(16, k_es, horizon, len(CORE_ASSETS)), x1_sub)

            loss = nll + args.es_weight * es
            opt2.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            sched2.step()

            if step % 100 == 0 or step == args.stage2_steps:
                vm, obj = eval_val(use_rf=True)
                print(
                    f"S2 {step:4d}/{args.stage2_steps} ({time.time()-t0:5.1f}s) | nll={nll.item():.4f} es={es.item():.3f} | "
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
                        "base_chol": base_chol.cpu(),
                        "val_metrics": vm,
                        "use_res_flow": True,
                    }, best_ckpt)

    # === FINAL UNTOUCHED TEST EVALUATION ===
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    use_rf = ckpt.get("use_res_flow", True)
    sim_test = evaluate_v4(
        model, norm_rets_t, norm_state_t, stats.ret_scale, test_idx,
        n_paths=500, horizon=horizon, nfe_flow=args.nfe_flow if use_rf else 0, use_res_flow=use_rf, device=device, seed=2026,
    )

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
    out_file.write_text(json.dumps({"args": vars(args), "use_res_flow": use_rf, "val": ckpt["val_metrics"], "test": test_metrics}, indent=2))
    print(f"\n=== FINAL TEST ({args.split} | {args.tag} | res_flow={use_rf}) -> {out_file.name} ===", flush=True)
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
