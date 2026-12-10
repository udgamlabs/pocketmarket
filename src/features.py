"""Causal financial state and shock-conditioning feature builder (zero leakage)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class FeatureStats:
    ret_scale: np.ndarray       # [D] train std per asset
    macro_mean: np.ndarray      # [M] train mean per macro
    macro_std: np.ndarray       # [M] train std per macro
    cond_mean: np.ndarray       # [C_raw] train mean of causal state
    cond_std: np.ndarray        # [C_raw] train std of causal state
    shock_mean: np.ndarray      # [5] train mean of forward shock descriptors
    shock_std: np.ndarray       # [5] train std of forward shock descriptors


def _ewma_vol(rets: np.ndarray, halflife: float) -> np.ndarray:
    """Strictly causal EWMA volatility [T, D]."""
    T, D = rets.shape
    lam = 0.5 ** (1.0 / halflife)
    var = np.zeros((T, D), dtype=np.float64)
    init_v = np.var(rets[: min(60, T)], axis=0) + 1e-8
    v = init_v.copy()
    for t in range(T):
        v = lam * v + (1.0 - lam) * (rets[t] ** 2)
        var[t] = v
    return np.sqrt(np.maximum(var, 1e-10))


def compute_causal_state_series(
    returns: np.ndarray,
    macros: np.ndarray,
    asset_names: List[str],
    macro_names: List[str],
) -> np.ndarray:
    """Compute strictly causal state vector s_t using ONLY observations <= t."""
    T, D = returns.shape
    r = returns.astype(np.float64)
    m = macros.astype(np.float64)

    vol5 = np.log(_ewma_vol(r, 5.0) + 1e-6)
    vol21 = np.log(_ewma_vol(r, 21.0) + 1e-6)
    vol60 = np.log(_ewma_vol(r, 60.0) + 1e-6)
    vol_ratio = vol5 - vol21  # short-term vol spike vs medium term

    # Rolling cumulative returns (causal trailing 5d, 21d, 60d)
    csum = np.vstack([np.zeros((1, D)), np.cumsum(r, axis=0)])
    mom5 = np.zeros((T, D), dtype=np.float64)
    mom21 = np.zeros((T, D), dtype=np.float64)
    mom60 = np.zeros((T, D), dtype=np.float64)
    for t in range(T):
        mom5[t] = csum[t + 1] - csum[max(0, t + 1 - 5)]
        mom21[t] = csum[t + 1] - csum[max(0, t + 1 - 21)]
        mom60[t] = csum[t + 1] - csum[max(0, t + 1 - 60)]

    # Causal realized correlations (60d EWMA/rolling)
    idx_map = {n: i for i, n in enumerate(asset_names)}
    eq_i = idx_map.get("US_EQ", 0)
    bd_i = idx_map.get("US_AGG_BOND", idx_map.get("UST_10Y_TR", 1))
    ust10_i = idx_map.get("UST_10Y_TR", bd_i)

    corr_eq_bd = np.zeros((T, 1), dtype=np.float64)
    corr_eq_10y = np.zeros((T, 1), dtype=np.float64)
    avg_risk_corr = np.zeros((T, 1), dtype=np.float64)
    risk_idx = [i for i, n in enumerate(asset_names) if n in ("US_EQ", "US_SMALL", "INTL_EQ", "BRENT_OIL")]
    for t in range(T):
        lo = max(0, t + 1 - 60)
        win = r[lo : t + 1]
        if len(win) >= 15:
            cmat = np.corrcoef(win, rowvar=False)
            cmat = np.nan_to_num(cmat, nan=0.0)
            corr_eq_bd[t, 0] = cmat[eq_i, bd_i]
            corr_eq_10y[t, 0] = cmat[eq_i, ust10_i]
            if len(risk_idx) >= 2:
                sub = cmat[np.ix_(risk_idx, risk_idx)]
                off = sub[~np.eye(len(risk_idx), dtype=bool)]
                avg_risk_corr[t, 0] = float(np.mean(off))

    # Macro levels + 5d and 21d causal deltas
    m_d5 = np.zeros_like(m)
    m_d21 = np.zeros_like(m)
    m_d5[5:] = m[5:] - m[:-5]
    m_d21[21:] = m[21:] - m[:-21]

    raw_state = np.concatenate(
        [vol5, vol21, vol60, vol_ratio, mom5, mom21, mom60, corr_eq_bd, corr_eq_10y, avg_risk_corr, m, m_d5, m_d21],
        axis=1,
    )
    return raw_state.astype(np.float32)


def compute_forward_shocks(
    returns: np.ndarray,
    macros: np.ndarray,
    asset_names: List[str],
    macro_names: List[str],
    anchor_indices: np.ndarray,
    horizon: int = 60,
) -> np.ndarray:
    """Compute realized forward shock descriptors over [t, t+horizon) for training CFG shock conditioning.

    5 structural shock channels (all deltas/maxes relative to causal anchor t-1):
      0: Rate Shock (change in DGS2 over horizon, bp-like %)
      1: Credit/Liquidity Freeze (peak rise in OFR_CREDIT + OFR_FUNDING)
      2: Volatility Spike (peak rise in OFR_VOL)
      3: Equity Crash Intensity (negative of min cumulative US_EQ drawdown over horizon)
      4: Inflation Surge (change/peak rise in BREAKEVEN_10Y)
    """
    m_idx = {n: i for i, n in enumerate(macro_names)}
    a_idx = {n: i for i, n in enumerate(asset_names)}
    dgs2_i = m_idx["DGS2"]
    cred_i = m_idx["OFR_CREDIT"]
    fund_i = m_idx["OFR_FUNDING"]
    vol_i = m_idx["OFR_VOL"]
    be_i = m_idx["BREAKEVEN_10Y"]
    eq_i = a_idx.get("US_EQ", 0)

    shocks = np.zeros((len(anchor_indices), 5), dtype=np.float32)
    for k, t in enumerate(anchor_indices):
        m0 = macros[t - 1]
        mf = macros[t : t + horizon]
        rf_eq = returns[t : t + horizon, eq_i]
        cum = np.concatenate([[0.0], np.cumsum(rf_eq)])
        peak = np.maximum.accumulate(np.exp(cum))
        mdd = float(np.max(1.0 - np.exp(cum) / peak))

        # Rate shock: max positive or net shift in 2Y yield
        rate_chg = float(np.mean(mf[-10:, dgs2_i]) - m0[dgs2_i])
        cred_chg = float(np.max(mf[:, cred_i] + mf[:, fund_i]) - (m0[cred_i] + m0[fund_i]))
        vol_chg = float(np.max(mf[:, vol_i]) - m0[vol_i])
        be_chg = float(np.max(mf[:, be_i]) - m0[be_i])

        shocks[k] = [rate_chg, cred_chg, vol_chg, mdd, be_chg]
    return shocks


def fit_feature_stats(
    returns: np.ndarray,
    macros: np.ndarray,
    raw_state: np.ndarray,
    train_mask: np.ndarray,
    train_shocks: np.ndarray,
) -> FeatureStats:
    """Compute normalization statistics strictly on train_mask (zero leakage)."""
    tr_r = returns[train_mask]
    tr_m = macros[train_mask]
    tr_s = raw_state[train_mask]
    return FeatureStats(
        ret_scale=(np.std(tr_r, axis=0) + 1e-6).astype(np.float32),
        macro_mean=np.mean(tr_m, axis=0).astype(np.float32),
        macro_std=(np.std(tr_m, axis=0) + 1e-6).astype(np.float32),
        cond_mean=np.mean(tr_s, axis=0).astype(np.float32),
        cond_std=(np.std(tr_s, axis=0) + 1e-6).astype(np.float32),
        shock_mean=np.mean(train_shocks, axis=0).astype(np.float32),
        shock_std=(np.std(train_shocks, axis=0) + 1e-6).astype(np.float32),
    )
