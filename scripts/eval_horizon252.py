"""Evaluate 1-year (H=252) out-of-sample horizon stability for PocketMarket V6 vs hard baselines."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_v6 import evaluate_v6
from src.baselines import BlockBootstrapBaseline, GJRGarchDCCBaseline, GaussianMCBaseline
from src.eval_metrics import evaluate_simulator
from src.features import compute_causal_state_series
from src.model_v6 import PocketMarketV6, compute_causal_ewma_anchors_ms
from src.splits import CORE_ASSETS, CORE_MACROS, extract_anchor_windows, make_chronological_split


def main():
    t0 = time.time()
    split = make_chronological_split(str(ROOT / "data" / "processed" / "panel_pd_core.parquet"), CORE_ASSETS, CORE_MACROS)
    horizon = 252
    n_paths = 300
    stride = 5

    idx, _, mac, fut = extract_anchor_windows(split, split.test_mask, hist_len=60, horizon=horizon, stride=stride)
    print(f"H={horizon} OOS test windows: {len(idx)} ({split.dates[idx[0]].date()} .. {split.dates[idx[-1]].date()})", flush=True)

    train_rets = split.returns[split.train_mask]
    models = [
        ("gaussian_static", GaussianMCBaseline("static_train").fit(train_rets)),
        ("gaussian_rolling252", GaussianMCBaseline("rolling_252")),
        ("block_bootstrap_L10", BlockBootstrapBaseline(mean_block_len=10, causal_mask=None)),
        ("gjr_garch_dcc_tcopula", GJRGarchDCCBaseline().fit(train_rets)),
    ]

    results = {}
    for bname, model in models:
        sim_b = model.sample_windows(split.returns, idx, n_paths, horizon, seed=2026)
        m = evaluate_simulator(sim_b, fut, CORE_ASSETS, stride_days=stride)
        results[bname] = m
        print(
            f"  {bname:24s} ({time.time()-t0:4.1f}s) | mdd95={m['P60_40_252d_mdd95_err_bps']:6.1f} "
            f"q05={m['P60_40_252d_q05_err_bps']:6.1f} daily_sw2={m['daily_sw2_bps']:5.2f} "
            f"term_sw2={m['term252d_sw2_bps']:6.1f} kurt={m['mean_kurtosis_err']:4.2f} acf={m['mean_acf_abs_rmse']:.4f} "
            f"eq_bd={m['eq_bond_corr_sim']:+.3f} (real={m['eq_bond_corr_real']:+.3f})",
            flush=True,
        )

    ckpt = torch.load(ROOT / "checkpoints" / "chronological_v63_s1only" / "best.pt", map_location="cpu", weights_only=False)
    stats = ckpt["stats"]
    ret_scale = np.asarray(stats["ret_scale"], dtype=np.float32)
    norm_rets = (split.returns / ret_scale[None, :]).astype(np.float32)
    raw_state = compute_causal_state_series(split.returns, split.macros, CORE_ASSETS, CORE_MACROS)
    norm_state = np.clip((raw_state - np.asarray(stats["cond_mean"])) / np.asarray(stats["cond_std"]), -8.0, 8.0).astype(np.float32)
    vf, Rf, vs, Rs = compute_causal_ewma_anchors_ms(norm_rets, hl_fast=15.0, hl_slow=42.0)

    pm = PocketMarketV6(len(CORE_ASSETS), norm_state.shape[1], 6, ckpt["args"]["d_reg"], ckpt["init_gjr"], 0.0)
    pm.load_state_dict(ckpt["model_state"])
    sim_pm = evaluate_v6(
        pm, torch.from_numpy(norm_rets), torch.from_numpy(norm_state),
        torch.from_numpy(vf), torch.from_numpy(Rf), torch.from_numpy(vs), torch.from_numpy(Rs),
        ret_scale, idx, n_paths=n_paths, horizon=horizon, device=torch.device("cpu"), seed=2026,
    )
    m = evaluate_simulator(sim_pm, fut, CORE_ASSETS, stride_days=stride)
    results["PM_v63_s1only"] = m
    print(
        f"  {'PM_v63_s1only':24s} ({time.time()-t0:4.1f}s) | mdd95={m['P60_40_252d_mdd95_err_bps']:6.1f} "
        f"q05={m['P60_40_252d_q05_err_bps']:6.1f} daily_sw2={m['daily_sw2_bps']:5.2f} "
        f"term_sw2={m['term252d_sw2_bps']:6.1f} kurt={m['mean_kurtosis_err']:4.2f} acf={m['mean_acf_abs_rmse']:.4f} "
        f"eq_bd={m['eq_bond_corr_sim']:+.3f} (real={m['eq_bond_corr_real']:+.3f})",
        flush=True,
    )

    (ROOT / "reports" / "gate1_horizon252_check.json").write_text(json.dumps(results, indent=2))
    print("\nSaved reports/gate1_horizon252_check.json", flush=True)


if __name__ == "__main__":
    main()
