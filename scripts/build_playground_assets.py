"""Export a checkpoint to the two FP16 ONNX files and build states.json (market-state snapshots) for the browser demo.

    python scripts/build_playground_assets.py --ckpt checkpoints/production_full_v64_live_d512/best.pt --out-dir web
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.export_v6_onnx import export_v6_modular
from src.features import compute_causal_state_series
from src.model_v6 import PocketMarketV6, compute_causal_ewma_anchors_ms
from src.splits import CORE_ASSETS, CORE_MACROS, load_panel

ANCHOR_PRESETS = [
    ("Latest Market State", "2026-11-30"),
    ("Calm Expansion (Jun 2024)", "2024-06-14"),
    ("Inflation & Rate Peak (Jun 2022)", "2022-06-15"),
    ("Inflation Onset (Jan 2022)", "2022-01-04"),
    ("COVID Crash Peak (Mar 2020)", "2020-03-16"),
    ("Pre-COVID Peak (Feb 2020)", "2020-02-19"),
    ("Taper Tantrum (May 2013)", "2013-05-22"),
    ("GFC Lehman Panic (Oct 2008)", "2008-10-15"),
]


def build_assets(ckpt_path: Path, play_dir: Path, model_name: str = "pocketmarket_v6_live"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    stats = ckpt["stats"]
    ret_scale = np.asarray(stats["ret_scale"], dtype=np.float32)
    cond_mean = np.asarray(stats["cond_mean"], dtype=np.float32)
    cond_std = np.asarray(stats["cond_std"], dtype=np.float32)

    # 1. Export modular FP16 ONNX into playground/models/
    models_dir = play_dir / "models"
    export_v6_modular(ckpt_path, models_dir, name=model_name, block_horizon=21)

    # Copy ort-web runtime assets cleanly into playground/vendor/
    vendor_dir = play_dir / "vendor"
    vendor_dir.mkdir(parents=True, exist_ok=True)
    ort_dist = ROOT / "node_modules" / "onnxruntime-web" / "dist"  # optional: npm install onnxruntime-web
    for pat in ("ort.webgpu.min.js", "ort.webgpu.min.mjs", "*.wasm", "*.mjs"):
        for src in ort_dist.glob(pat):
            if src.is_file():
                shutil.copy2(src, vendor_dir / src.name)

    # 2. Compute strictly causal series across entire core panel for anchor snapshots
    dates, rets, macros, asset_names, macro_names = load_panel(
        str(ROOT / "data" / "processed" / "panel_pd_core.parquet"), CORE_ASSETS, CORE_MACROS
    )
    norm_rets = (rets / ret_scale[None, :]).astype(np.float32)
    raw_state = compute_causal_state_series(rets, macros, asset_names, macro_names)
    norm_state = np.clip((raw_state - cond_mean[None, :]) / cond_std[None, :], -8.0, 8.0).astype(np.float32)
    vf_np, Rf_np, vs_np, Rs_np = compute_causal_ewma_anchors_ms(norm_rets, hl_fast=15.0, hl_slow=42.0)

    core = PocketMarketV6(
        n_assets=len(CORE_ASSETS),
        state_dim=norm_state.shape[1],
        shock_dim=6,
        d_reg=args["d_reg"],
        init_gjr=ckpt.get("init_gjr"),
        dropout=0.0,
    )
    core.load_state_dict(ckpt["model_state"])
    core.eval()
    _, _, _, persist, *_ = core.gjr_params()
    omega_lr = ((1.0 - persist.detach().numpy()).clip(min=0.01)).tolist()
    mu_train_raw = np.mean(rets[dates <= pd.Timestamp("2019-12-31")], axis=0)
    mu_train_norm = (mu_train_raw / ret_scale).tolist()
    cov_train_static = np.cov(rets[dates <= pd.Timestamp("2019-12-31")], rowvar=False)
    chol_static = np.linalg.cholesky(cov_train_static + 1e-10 * np.eye(len(CORE_ASSETS))).tolist()

    zeros_all = torch.zeros((len(norm_state), 6), dtype=torch.float32)
    with torch.no_grad():
        v_ser, e_ser, Q_ser = core.filter_causal_series(
            torch.from_numpy(norm_rets),
            torch.from_numpy(norm_state),
            zeros_all,
            torch.from_numpy(vf_np),
            torch.from_numpy(Rf_np),
            torch.from_numpy(vs_np),
            torch.from_numpy(Rs_np),
        )

    m_idx = {m: i for i, m in enumerate(macro_names)}
    eq_i, bd_i = asset_names.index("US_EQ"), asset_names.index("US_AGG_BOND")

    anchors = []
    for label, d_str in ANCHOR_PRESETS:
        pos = int(np.searchsorted(dates, pd.Timestamp(d_str), side="right")) - 1
        pos = max(252, min(pos, len(dates) - 1))
        dt_actual = str(dates[pos].date())

        # Rolling 252d Gaussian covariance strictly <= pos (causal)
        r_win = rets[max(0, pos - 251) : pos + 1]
        cov_r252 = np.cov(r_win, rowvar=False) + 1e-10 * np.eye(len(CORE_ASSETS))
        chol_r252 = np.linalg.cholesky(cov_r252)

        # Quick summary context for UI display
        vol15_eq = float(np.sqrt(vf_np[pos, eq_i]) * ret_scale[eq_i] * np.sqrt(252.0) * 100.0)
        eb15 = float(Rf_np[pos, eq_i, bd_i])

        anchors.append({
            "id": dt_actual,
            "label": f"{label} [{dt_actual}]",
            "date": dt_actual,
            "context": {
                "eq_ann_vol_pct": round(vol15_eq, 1),
                "eq_bond_corr_15d": round(eb15, 3),
                "dgs10": round(float(macros[pos, m_idx["DGS10"]]), 2),
                "dgs2": round(float(macros[pos, m_idx["DGS2"]]), 2),
                "breakeven10": round(float(macros[pos, m_idx["BREAKEVEN_10Y"]]), 2),
                "ofr_fsi": round(float(macros[pos, m_idx["OFR_FSI"]]), 2),
            },
            "state": norm_state[pos].round(5).tolist(),
            "v_fast": vf_np[pos].round(5).tolist(),
            "R_fast": Rf_np[pos].round(5).tolist(),
            "v_slow": vs_np[pos].round(5).tolist(),
            "R_slow": Rs_np[pos].round(5).tolist(),
            "init_v": v_ser[pos].numpy().round(5).tolist(),
            "init_e": e_ser[pos].numpy().round(5).tolist(),
            "init_y": norm_rets[pos].round(5).tolist(),
            "init_Q": Q_ser[pos].numpy().round(5).tolist(),
            "gauss_roll252_mu": np.mean(r_win, axis=0).round(7).tolist(),
            "gauss_roll252_chol": chol_r252.round(7).tolist(),
        })

    payload = {
        "model_meta_file": f"models/{model_name}_meta.json",
        "assets": CORE_ASSETS,
        "asset_labels": [
            "US S&P 500 (US_EQ)",
            "US Small/Mid (US_SMALL)",
            "Intl EAFE (INTL_EQ)",
            "US Agg Bond (US_AGG_BOND)",
            "US 10Y Treasury (UST_10Y_TR)",
            "US 2Y Treasury (UST_2Y_TR)",
            "Brent Crude (BRENT_OIL)",
            "USD Broad FX (USD_BROAD)",
            "EUR/USD (EUR_USD)",
            "JPY/USD (JPY_USD)",
        ],
        "ret_scale": ret_scale.tolist(),
        "omega_lr": omega_lr,
        "mu_train_raw": mu_train_raw.tolist(),
        "mu_train_norm": mu_train_norm,
        "gauss_static_mu": mu_train_raw.tolist(),
        "gauss_static_chol": chol_static,
        "anchors": anchors,
    }
    out_json = play_dir / "states.json"
    out_json.write_text(json.dumps(payload))
    print(f"Built {out_json} ({out_json.stat().st_size / 1024:.1f} KB, {len(anchors)} anchors)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, default=str(ROOT / "web"))
    p.add_argument("--name", type=str, default="pocketmarket_v6_live")
    args = p.parse_args()
    build_assets(Path(args.ckpt), Path(args.out_dir), args.name)


if __name__ == "__main__":
    main()
