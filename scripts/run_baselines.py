"""Run hard quantitative finance baselines on strict zero-leakage splits for Gate 1."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baselines import BlockBootstrapBaseline, GJRGarchDCCBaseline, GaussianMCBaseline
from src.eval_metrics import evaluate_simulator
from src.splits import CORE_ASSETS, extract_anchor_windows, make_chronological_split, make_loco_2008_split


def eval_split(split_name: str, split, horizon: int = 60, n_paths: int = 500, stride: int = 5):
    print(f"\n================ {split_name} (H={horizon}, K={n_paths}) ================", flush=True)
    # Build anchor windows for VAL and TEST
    t_idx, _, t_mac, t_fut = extract_anchor_windows(split, split.test_mask, hist_len=60, horizon=horizon, stride=stride)
    # Regime flags on test anchors using ONLY causal anchor state (last day before forecast t-1)
    mac_names = split.macro_names
    be_idx = mac_names.index("BREAKEVEN_10Y")
    fsi_idx = mac_names.index("OFR_FSI")
    anchor_be = t_mac[:, -1, be_idx]
    anchor_fsi = t_mac[:, -1, fsi_idx]
    regimes = {
        "high_breakeven": anchor_be >= 2.35,
        "low_breakeven": anchor_be < 2.20,
        "elevated_stress": anchor_fsi >= 1.0,
        "calm": anchor_fsi < 0.0,
    }
    print(f"Test anchors: {len(t_idx)} ({split.dates[t_idx[0]].date()}..{split.dates[t_idx[-1]].date()})")
    print({k: int(np.sum(v)) for k, v in regimes.items()}, flush=True)

    train_rets = split.returns[split.train_mask]
    results = {}

    # 1a. Gaussian MC (Static Train)
    t0 = time.time()
    g_stat = GaussianMCBaseline("static_train").fit(train_rets)
    sim_gs = g_stat.sample_windows(split.returns, t_idx, n_paths, horizon, seed=101)
    results["gaussian_static"] = evaluate_simulator(sim_gs, t_fut, split.asset_names, regime_flags=regimes)
    print(f"gaussian_static done in {time.time()-t0:.1f}s", flush=True)

    # 1b. Gaussian MC (Rolling 252d)
    t0 = time.time()
    g_roll = GaussianMCBaseline("rolling_252")
    sim_gr = g_roll.sample_windows(split.returns, t_idx, n_paths, horizon, seed=102)
    results["gaussian_rolling252"] = evaluate_simulator(sim_gr, t_fut, split.asset_names, regime_flags=regimes)
    print(f"gaussian_rolling252 done in {time.time()-t0:.1f}s", flush=True)

    # 2. Stationary Historical Block Bootstrap (strictly causal <= train or <= t-1 excluding masked future)
    t0 = time.time()
    # For chronological split: causal_mask is all dates <= t-1 (expanding causal pool)
    # For LOCO-2008: causal_mask must exclude test GFC & post-2019 leakage -> use split.train_mask
    causal_pool = None if split_name == "chronological_test" else split.train_mask
    bb = BlockBootstrapBaseline(mean_block_len=10, causal_mask=causal_pool)
    sim_bb = bb.sample_windows(split.returns, t_idx, n_paths, horizon, seed=103)
    results["block_bootstrap_L10"] = evaluate_simulator(sim_bb, t_fut, split.asset_names, regime_flags=regimes)
    print(f"block_bootstrap_L10 done in {time.time()-t0:.1f}s", flush=True)

    # 3. AR(1)-GJR-GARCH(1,1) + DCC(1,1) + Multivariate Student-t Copula
    t0 = time.time()
    # Note: for LOCO-2008, train_mask has a gap across GFC; fit marginals on longest pre-2019 non-GFC segment (post-GFC 2009-07..2019-12) or full train_rets
    fit_rets = split.returns[split.train_mask]
    garch_dcc = GJRGarchDCCBaseline().fit(fit_rets)
    print(f"  DCC fit: a={garch_dcc.dcc_a_:.4f}, b={garch_dcc.dcc_b_:.4f}, nu_cop={garch_dcc.nu_cop_}", flush=True)
    sim_gd = garch_dcc.sample_windows(split.returns, t_idx, n_paths, horizon, seed=104)
    results["gjr_garch_dcc_tcopula"] = evaluate_simulator(sim_gd, t_fut, split.asset_names, regime_flags=regimes)
    print(f"gjr_garch_dcc_tcopula done in {time.time()-t0:.1f}s", flush=True)

    return results


def main():
    parquet = str(ROOT / "data" / "processed" / "panel_pd_core.parquet")
    out_all = {}

    # 1. Chronological Val (2020-2021 COVID)
    ch = make_chronological_split(parquet, assets=CORE_ASSETS)
    ch_val_as_test = make_chronological_split(parquet, assets=CORE_ASSETS)
    ch_val_as_test.test_mask = ch.val_mask
    out_all["chronological_val_2020_2021"] = eval_split("chronological_val", ch_val_as_test, horizon=60, n_paths=500, stride=5)

    # 2. Chronological Test (2022-2026 Inflation/Rate Shock)
    out_all["chronological_test_2022_2026"] = eval_split("chronological_test", ch, horizon=60, n_paths=500, stride=5)

    # 3. LOCO-2008 GFC
    loco08 = make_loco_2008_split(parquet, assets=CORE_ASSETS)
    out_all["loco_2008_gfc"] = eval_split("loco_2008_gfc", loco08, horizon=60, n_paths=500, stride=5)

    out_path = ROOT / "reports" / "baselines_gate1.json"
    out_path.write_text(json.dumps(out_all, indent=2))
    print(f"\nSaved baseline scorecard to {out_path}", flush=True)

    # Print concise comparison table for 2022-2026 Test
    key_cols = [
        "P60_40_21d_a5_exc_rate", "P60_40_21d_a5_kupiec_p", "P60_40_21d_a5_es_err_bps",
        "P60_40_21d_a1_exc_rate", "P60_40_21d_a1_es_err_bps",
        "P60_40_60d_mdd95_err_bps", "mean_kurtosis_err", "mean_acf_abs_rmse",
        "mean_leverage_rmse", "tail_dep_5pct_real", "tail_dep_5pct_sim",
        "eq_bond_corr_real", "eq_bond_corr_sim",
        "term60d_sw2_bps", "energy_score",
    ]
    print("\n=== SUMMARY: chronological_test_2022_2026 ===")
    df_sum = pd.DataFrame({m: {k: v.get(k) for k in key_cols} for m, v in out_all["chronological_test_2022_2026"].items()})
    print(df_sum.round(4).to_string())


if __name__ == "__main__":
    main()
