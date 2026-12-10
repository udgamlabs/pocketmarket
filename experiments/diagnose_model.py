"""Diagnose simulated vs realized distribution statistics for PocketMarket checkpoints."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_metrics import acf_abs_returns, leverage_corr, max_drawdown_from_log_returns
from src.features import compute_causal_state_series
from src.model import RegimeFlowDiT, sample_flow_euler_heun
from src.model_sv_flow import NeuralRegimeSVFlow
from src.model_v5 import PocketMarketV5, compute_causal_ewma_anchors
from src.splits import CORE_ASSETS, CORE_MACROS, extract_anchor_windows, make_chronological_split, make_loco_2008_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--split", choices=["chronological", "loco_2008"], default=None)
    p.add_argument("--split-part", choices=["val", "test"], default="test")
    args = p.parse_args()

    device = torch.device("cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    margs = ckpt["args"]
    stats = ckpt["stats"]
    split_name = args.split or margs.get("split", "chronological")
    parquet = str(ROOT / "data" / "processed" / "panel_pd_core.parquet")
    split = make_chronological_split(parquet, CORE_ASSETS, CORE_MACROS) if split_name == "chronological" else make_loco_2008_split(parquet, CORE_ASSETS, CORE_MACROS)

    raw_state = compute_causal_state_series(split.returns, split.macros, CORE_ASSETS, CORE_MACROS)
    norm_state = np.clip((raw_state - np.asarray(stats["cond_mean"])) / np.asarray(stats["cond_std"]), -8.0, 8.0).astype(np.float32)
    ret_scale = np.asarray(stats["ret_scale"], dtype=np.float32)
    norm_rets = (split.returns / ret_scale[None, :]).astype(np.float32)

    mask = split.val_mask if args.split_part == "val" else split.test_mask
    idx, _, _, fut = extract_anchor_windows(split, mask, 60, 60, stride=5)
    n_paths = 200
    sim = np.empty((len(idx), n_paths, 60, len(CORE_ASSETS)), dtype=np.float32)
    gen = torch.Generator(device=device).manual_seed(42)

    if "init_gjr" in ckpt:
        model = PocketMarketV5(
            n_assets=len(CORE_ASSETS), state_dim=norm_state.shape[1], shock_dim=6,
            d_reg=margs["d_reg"], init_gjr=ckpt["init_gjr"], dropout=0.0,
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        alpha, gamma, beta, persist, ar1, dcc_a, dcc_b, delta, skew = model.gjr_params()
        print(f"DCC a={dcc_a.item():.4f} b={dcc_b.item():.4f} nu_base={4.5+16*torch.sigmoid(model.nu_base_logit).item():.2f}")
        for j, nm in enumerate(CORE_ASSETS):
            print(
                f"  {nm:12s}: a={alpha[j]:.3f} g={gamma[j]:+.3f} b={beta[j]:.3f} "
                f"pers={persist[j]:.3f} ar1={ar1[j]:+.3f} delta={delta[j]:.3f} skew={skew[j]:+.3f}"
            )
        av_np, aL_np = compute_causal_ewma_anchors(norm_rets, halflife=63.0)
        av_t, aL_t = torch.from_numpy(av_np), torch.from_numpy(aL_np)
        ns_t, nr_t = torch.from_numpy(norm_state), torch.from_numpy(norm_rets)
        with torch.no_grad():
            zeros_all = torch.zeros((len(norm_state), 6), dtype=torch.float32)
            v_ser, e_ser, Q_ser = model.filter_causal_series(nr_t, ns_t, zeros_all, av_t, aL_t)
            zeros_sh = torch.zeros((n_paths, 6), dtype=torch.float32)
            eq_i, bd_i = CORE_ASSETS.index("US_EQ"), CORE_ASSETS.index("US_AGG_BOND")
            anchor_eb = []
            rreg_eb = []
            for i, t in enumerate(idx):
                tp = int(t) - 1
                st = ns_t[tp].unsqueeze(0).expand(n_paths, -1)
                av_b = av_t[tp].unsqueeze(0).expand(n_paths, -1)
                aL_b = aL_t[tp].unsqueeze(0).expand(n_paths, -1, -1)
                iv = v_ser[tp].unsqueeze(0).expand(n_paths, -1)
                ie = e_ser[tp].unsqueeze(0).expand(n_paths, -1)
                iy = nr_t[tp].unsqueeze(0).expand(n_paths, -1)
                iQ = Q_ser[tp].unsqueeze(0).expand(n_paths, -1, -1)
                reg1 = model.encode_regime(st[:1], zeros_sh[:1], av_b[:1], aL_b[:1])
                Ra = np.matmul(aL_np[tp], aL_np[tp].T)
                anchor_eb.append(float(Ra[eq_i, bd_i]))
                rreg_eb.append(float(reg1["R_reg"][0, eq_i, bd_i].item()))
                zg = torch.randn((n_paths, 60, len(CORE_ASSETS)), generator=gen)
                zc = torch.randn((n_paths, 60, 1), generator=gen)
                sim[i] = model.rollout_paths(st, zeros_sh, av_b, aL_b, iv, ie, iy, iQ, 60, zg, zc).numpy() * ret_scale.reshape(1, 1, -1)
            print(f"Anchor EWMA63 mean corr(EQ,BD)={np.mean(anchor_eb):+.4f} vs R_reg={np.mean(rreg_eb):+.4f}")
    elif "base_chol" in ckpt:
        model = NeuralRegimeSVFlow(
            n_assets=len(CORE_ASSETS), state_dim=norm_state.shape[1], shock_dim=6,
            d_reg=margs["d_reg"], base_chol=ckpt["base_chol"], dropout=0.0,
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        bf, bs, af, a_s, gf, gs, _ = model.sv_params()
        print("SV params:")
        for j, nm in enumerate(CORE_ASSETS):
            print(f"  {nm:12s}: bf={bf[j]:.3f} bs={bs[j]:.3f} af={af[j]:.3f} as={a_s[j]:.3f} gf={gf[j]:+.3f} gs={gs[j]:+.3f}")
        use_rf = ckpt.get("use_res_flow", True)
        nfe = margs["nfe_flow"] if use_rf else 0
        with torch.no_grad():
            zeros_all = torch.zeros((len(norm_state), 6), dtype=torch.float32)
            hf_ser, hs_ser = model.filter_causal_series(torch.from_numpy(norm_rets), torch.from_numpy(norm_state), zeros_all)
            zeros_sh = torch.zeros((n_paths, 6), dtype=torch.float32)
            for i, t in enumerate(idx):
                tp = int(t) - 1
                st = torch.from_numpy(norm_state[tp]).unsqueeze(0).expand(n_paths, -1)
                hf = hf_ser[tp].unsqueeze(0).expand(n_paths, -1)
                hs = hs_ser[tp].unsqueeze(0).expand(n_paths, -1)
                zg = torch.randn((n_paths, 60, len(CORE_ASSETS)), generator=gen)
                zc = torch.randn((n_paths, 60, 1), generator=gen)
                sim[i] = model.rollout_paths(st, zeros_sh, hf, hs, 60, nfe, use_rf, zg, zc).numpy() * ret_scale.reshape(1, 1, -1)
    else:
        model = RegimeFlowDiT(
            horizon=60, n_assets=len(CORE_ASSETS), state_dim=norm_state.shape[1], shock_dim=6,
            patch=margs["patch"], d_model=margs["d_model"], depth=margs["depth"], n_heads=margs["n_heads"], dropout=0.0,
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        zeros_sh = torch.zeros((n_paths, 6), dtype=torch.float32)
        scale_t = torch.from_numpy(ret_scale).view(1, 1, -1)
        with torch.no_grad():
            for i, t in enumerate(idx):
                st = torch.from_numpy(norm_state[t - 1]).unsqueeze(0).expand(n_paths, -1)
                sim[i] = (sample_flow_euler_heun(model, st, zeros_sh, n_steps=margs["nfe"], prior_nu=margs["prior_nu"], method="midpoint", generator=gen) * scale_t).numpy()

    print(f"\n=== Diagnostics ({args.split_part}, {len(idx)} windows) ===")
    for j, name in enumerate(CORE_ASSETS):
        r_std = np.std(fut[:, :, j]) * np.sqrt(252) * 100
        s_std = np.std(sim[:, :, :, j]) * np.sqrt(252) * 100
        r_cum = np.sum(fut[:, :, j], axis=1) * 100
        s_cum = np.sum(sim[:, :, :, j], axis=2).ravel() * 100
        print(f"{name:12s} | annVol: real={r_std:5.1f}% sim={s_std:5.1f}% | 60d Q05/Q50/Q95: real=({np.quantile(r_cum,0.05):+5.1f},{np.quantile(r_cum,0.5):+5.1f},{np.quantile(r_cum,0.95):+5.1f}) sim=({np.quantile(s_cum,0.05):+5.1f},{np.quantile(s_cum,0.5):+5.1f},{np.quantile(s_cum,0.95):+5.1f})")

    eq_i, bd_i = CORE_ASSETS.index("US_EQ"), CORE_ASSETS.index("US_AGG_BOND")
    rp = 0.6 * fut[:, :, eq_i] + 0.4 * fut[:, :, bd_i]
    sp = 0.6 * sim[:, :, :, eq_i] + 0.4 * sim[:, :, :, bd_i]
    rmdd = max_drawdown_from_log_returns(rp) * 100
    smdd = max_drawdown_from_log_returns(sp) * 100
    print(f"60/40 MDD Q50/Q95/Q99: real=({np.quantile(rmdd,0.5):.2f}%, {np.quantile(rmdd,0.95):.2f}%, {np.quantile(rmdd,0.99):.2f}%) | sim=({np.quantile(smdd,0.5):.2f}%, {np.quantile(smdd,0.95):.2f}%, {np.quantile(smdd,0.99):.2f}%)")


if __name__ == "__main__":
    main()
