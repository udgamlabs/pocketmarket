"""Strict zero-leakage chronological and Leave-One-Crisis-Out (LOCO) dataset splits."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


CORE_ASSETS = [
    "US_EQ",        # TSP C Fund (S&P 500 TR)
    "US_SMALL",     # TSP S Fund (US Small/Mid Cap TR)
    "INTL_EQ",      # TSP I Fund (Intl ex-US Equity TR)
    "US_AGG_BOND",  # TSP F Fund (Bloomberg US Agg TR)
    "UST_10Y_TR",   # 10Y US Treasury CMT Total Return (Fed H.15)
    "UST_2Y_TR",    # 2Y US Treasury CMT Total Return (Fed H.15)
    "BRENT_OIL",    # Brent Crude Spot (EIA - always > 0)
    "USD_BROAD",    # Broad Trade-Weighted USD (Fed H.10)
    "EUR_USD",      # EUR/USD (Fed H.10)
    "JPY_USD",      # JPY/USD (Fed H.10)
]

CORE_MACROS = [
    "OFR_FSI",
    "OFR_CREDIT",
    "OFR_VOL",
    "OFR_FUNDING",
    "OFR_SAFE",
    "OFR_EQ_VAL",
    "OFR_EM",
    "FED_FUNDS",
    "DGS3M",
    "DGS2",
    "DGS10",
    "TERM_10Y_2Y",
    "TERM_10Y_3M",
    "BREAKEVEN_10Y",
    "CP_LIQ_SPREAD",
    "ECB_CISS",
]


@dataclass
class SplitData:
    name: str
    dates: pd.DatetimeIndex
    returns: np.ndarray        # [T, D]
    macros: np.ndarray         # [T, M]
    asset_names: List[str]
    macro_names: List[str]
    train_mask: np.ndarray     # bool [T]
    val_mask: np.ndarray       # bool [T]
    test_mask: np.ndarray      # bool [T]


def load_panel(parquet_path: str, assets: List[str] | None = None, macros: List[str] | None = None) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, List[str], List[str]]:
    df = pd.read_parquet(parquet_path).sort_index()
    assets = assets or CORE_ASSETS
    macros = macros or CORE_MACROS
    ret_cols = [f"ret_{a}" for a in assets]
    mac_cols = [f"macro_{m}" for m in macros]
    sub = df[ret_cols + mac_cols].copy()
    # Forward-fill any residual single-day holiday gaps in macro only (never bfill!)
    sub[mac_cols] = sub[mac_cols].ffill(limit=5)
    sub = sub.dropna()
    return (
        sub.index,
        sub[ret_cols].to_numpy(dtype=np.float32),
        sub[mac_cols].to_numpy(dtype=np.float32),
        assets,
        macros,
    )


def make_chronological_split(parquet_path: str, assets: List[str] | None = None, macros: List[str] | None = None) -> SplitData:
    """Train <= 2019-12-31, Val 2020-2021 (COVID), Test 2022-2026 (Inflation/Rate Shock & Recent)."""
    dates, rets, macs, a_names, m_names = load_panel(parquet_path, assets, macros)
    train_mask = dates <= pd.Timestamp("2019-12-31")
    val_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2021-12-31"))
    test_mask = dates >= pd.Timestamp("2022-01-01")
    return SplitData("chronological", dates, rets, macs, a_names, m_names, train_mask, val_mask, test_mask)


def make_loco_2008_split(parquet_path: str, assets: List[str] | None = None, macros: List[str] | None = None) -> SplitData:
    """Leave-One-Crisis-Out (2008 GFC): Mask 2008-07-01..2009-06-30 from train, test on GFC."""
    dates, rets, macs, a_names, m_names = load_panel(parquet_path, assets, macros)
    gfc_mask = (dates >= pd.Timestamp("2008-07-01")) & (dates <= pd.Timestamp("2009-06-30"))
    val_mask = (dates >= pd.Timestamp("2020-01-01")) & (dates <= pd.Timestamp("2020-12-31"))
    # Train excludes GFC test window AND 2020 val AND post-2021 test
    train_mask = (~gfc_mask) & (dates <= pd.Timestamp("2019-12-31"))
    return SplitData("loco_2008_gfc", dates, rets, macs, a_names, m_names, train_mask, val_mask, gfc_mask)


def make_production_full_split(parquet_path: str, assets: List[str] | None = None, macros: List[str] | None = None) -> SplitData:
    """Gate 2 full-history training (2003-06..2026-08) exposing shock_net to BOTH 2008/2020 & 2022 inflation."""
    dates, rets, macs, a_names, m_names = load_panel(parquet_path, assets, macros)
    train_mask = dates <= pd.Timestamp("2026-08-31")
    val_mask = (dates >= pd.Timestamp("2022-01-01")) & (dates <= pd.Timestamp("2023-12-31"))
    test_mask = dates >= pd.Timestamp("2026-06-01")
    return SplitData("production_full", dates, rets, macs, a_names, m_names, train_mask, val_mask, test_mask)


def extract_anchor_windows(
    split: SplitData,
    target_mask: np.ndarray,
    hist_len: int = 60,
    horizon: int = 60,
    stride: int = 5,
    require_target_end: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract causal anchor windows strictly inside target_mask.

    Returns:
        anchor_idx: [N_win] index t where target window [t : t+horizon] begins (history is [t-hist_len : t])
        hist_rets:  [N_win, hist_len, D]
        hist_mac:   [N_win, hist_len, M]
        fut_rets:   [N_win, horizon, D]
    """
    n_tot = len(split.dates)
    anchors: List[int] = []
    t = hist_len
    while t + horizon <= n_tot:
        if target_mask[t] and (not require_target_end or target_mask[t + horizon - 1]):
            anchors.append(t)
            t += stride
        else:
            t += 1
    anchor_idx = np.asarray(anchors, dtype=np.int64)
    return (
        anchor_idx,
        np.stack([split.returns[i - hist_len : i] for i in anchor_idx], axis=0),
        np.stack([split.macros[i - hist_len : i] for i in anchor_idx], axis=0),
        np.stack([split.returns[i : i + horizon] for i in anchor_idx], axis=0),
    )


def build_valid_anchors(mask: np.ndarray, hist_len: int, horizon: int) -> np.ndarray:
    """Anchors t where [t-hist_len : t+horizon] is valid and [t : t+horizon] lies strictly inside mask."""
    n = len(mask)
    return np.asarray([t for t in range(hist_len, n - horizon + 1) if mask[t : t + horizon].all()], dtype=np.int64)


def build_cont_chunks(mask: np.ndarray, chunk_len: int = 180) -> np.ndarray:
    """Valid chunk start indices s >= 1 such that [s : s+chunk_len] lies strictly inside mask."""
    n = len(mask)
    return np.asarray([s for s in range(1, n - chunk_len + 1) if mask[s : s + chunk_len].all()], dtype=np.int64)
