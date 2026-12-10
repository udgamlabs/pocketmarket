"""Print clean Gate 1 comparison tables across all baselines and PocketMarket runs."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REP_DIR = ROOT / "reports"

METRICS = [
    ("5d 5% VaR Exc (tgt=0.05)", "P60_40_5d_a5_exc_rate"),
    ("5d 5% Kupiec p (>0.05)", "P60_40_5d_a5_kupiec_p"),
    ("5d 5% ES Err (bps)", "P60_40_5d_a5_es_err_bps"),
    ("21d 5% VaR Exc (tgt=0.05)", "P60_40_21d_a5_exc_rate"),
    ("21d 5% Kupiec p (>0.05)", "P60_40_21d_a5_kupiec_p"),
    ("21d 5% ES Err (bps)", "P60_40_21d_a5_es_err_bps"),
    ("21d 1% ES Err (bps)", "P60_40_21d_a1_es_err_bps"),
    ("60d MDD95 Err (bps)", "P60_40_60d_mdd95_err_bps"),
    ("Mean Kurtosis Err", "mean_kurtosis_err"),
    ("Mean ACF(|r|) RMSE", "mean_acf_abs_rmse"),
    ("Mean Leverage RMSE", "mean_leverage_rmse"),
    ("5% Lower Tail Dep Real", "tail_dep_5pct_real"),
    ("5% Lower Tail Dep Sim", "tail_dep_5pct_sim"),
    ("Eq-Bond Corr Real", "eq_bond_corr_real"),
    ("Eq-Bond Corr Sim", "eq_bond_corr_sim"),
    ("Eq-Bond Corr Err", "eq_bond_corr_err"),
    ("Eq-Bond High-BE Real", "eq_bond_corr_high_breakeven_real"),
    ("Eq-Bond High-BE Sim", "eq_bond_corr_high_breakeven_sim"),
    ("Eq-Bond Low-BE Real", "eq_bond_corr_low_breakeven_real"),
    ("Eq-Bond Low-BE Sim", "eq_bond_corr_low_breakeven_sim"),
    ("Daily SW2 (bps)", "daily_sw2_bps"),
    ("Daily MMD^2", "daily_mmd2"),
    ("60d Terminal SW2 (bps)", "term60d_sw2_bps"),
    ("Energy Score", "energy_score"),
]


def main():
    base = json.loads((REP_DIR / "baselines_gate1.json").read_text())

    for split_key, pm_glob in [
        ("chronological_test_2022_2026", "pocketmarket_chronological_*.json"),
        ("loco_2008_gfc", "pocketmarket_loco_2008_*.json"),
    ]:
        table = dict(base[split_key])
        for p in sorted(REP_DIR.glob(pm_glob)):
            d = json.loads(p.read_text())
            name = p.stem.replace("pocketmarket_chronological_", "PM_").replace("pocketmarket_loco_2008_", "PM_")
            table[name] = d["test"]

        rows = {}
        for label, key in METRICS:
            rows[label] = {m: table[m].get(key, float("nan")) for m in table}
        df = pd.DataFrame(rows).T
        print(f"\n==================== {split_key} ====================")
        print(df.round(4).to_string())


if __name__ == "__main__":
    main()
