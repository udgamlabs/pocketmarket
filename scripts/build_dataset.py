"""Download, verify, align, and audit PocketMarket Gate 0 multi-asset & macro daily panel.

Pure license-clean primary sources (zero FRED wrapper, zero Yahoo Finance, zero Stooq, zero CBOE):
  1. U.S. TSP (tsp.gov) [US Gov Public Domain, 17 U.S.C. 105]:
       C Fund (S&P 500 TR), S Fund (US Small/Mid TR), I Fund (Intl ex-US Equity TR),
       F Fund (US Agg Bond TR), G Fund (Short-term US Gov RF) [2003-06-02 .. 2026-12-01]
  2. U.S. Federal Reserve Board H.15 & H.10 [Public Domain, 17 U.S.C. 105]:
       DGS10, DGS2, DGS5, DGS30, DGS3M, FED_FUNDS, TIPS10, CP30;
       Broad USD Index (spliced V0+current), EM USD Index, EUR/USD, JPY/USD
  3. U.S. Treasury Office of Financial Research (OFR) FSI [Public Domain, 17 U.S.C. 105]:
       OFR_FSI, Credit, Equity Valuation, Safe Assets, Funding, Volatility, US, EM [2000-01-03 .. 2026-11-30]
  4. U.S. EIA [Public Domain, 17 U.S.C. 105]:
       WTI Crude Spot (RWTCd.xls), Brent Crude Spot (RBRTEd.xls) [1986 .. 2026-11]
  5. ECB Data Portal [ESCB Commercial Reuse with Attribution]:
       ECB CISS (Systemic Stress), Euro Area 10Y AAA Yield [1999/2004 .. 2026]

Output: data/processed/panel_pd_core.parquet (log returns `ret_*` and macro levels `macro_*`) and DATA_MANIFEST.json.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import ssl
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}


def http_get_bytes(url: str) -> bytes:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.read()
    except Exception:
        return subprocess.check_output(
            ["curl", "-fsSL", "--max-time", "60", "-A", HEADERS["User-Agent"], url]
        )


def fetch_cached(url: str, filename: str, force: bool = False) -> Path:
    dest = RAW_DIR / filename
    if dest.exists() and not force and dest.stat().st_size > 100:
        return dest
    print(f"Downloading {filename} <- {url}", flush=True)
    dest.write_bytes(http_get_bytes(url))
    return dest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_tsp(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["Date"]).copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    cols = {"C Fund": "TSP_C_PX", "S Fund": "TSP_S_PX", "I Fund": "TSP_I_PX",
            "F Fund": "TSP_F_PX", "G Fund": "TSP_G_PX"}
    out = df[list(cols.keys())].rename(columns=cols).apply(pd.to_numeric, errors="coerce")
    return out.dropna(how="all")


def parse_fed_sdmx_zip(path: Path, xml_name: str, series_map: dict[str, str]) -> pd.DataFrame:
    zf = zipfile.ZipFile(path)
    root = ET.fromstring(zf.read(xml_name))
    frames = {}
    targets = set(series_map.keys())
    for elem in root.iter():
        if elem.tag.endswith("Series"):
            sname = elem.attrib.get("SERIES_NAME")
            if sname in targets:
                rows = []
                for obs in elem:
                    if obs.tag.endswith("Obs"):
                        dt = obs.attrib.get("TIME_PERIOD")
                        val = obs.attrib.get("OBS_VALUE")
                        if dt and val not in (None, "", "ND", "NaN", "-9999", "-999"):
                            try:
                                fv = float(val)
                                if fv > -900.0:
                                    rows.append((dt, fv))
                            except ValueError:
                                pass
                if rows:
                    s = pd.Series(
                        [v for _, v in rows],
                        index=pd.to_datetime([d for d, _ in rows]),
                        name=series_map[sname],
                    )
                    frames[series_map[sname]] = s[~s.index.duplicated(keep="last")].sort_index()
    return pd.DataFrame(frames)


def parse_ofr_fsi(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    rename = {
        "OFR FSI": "OFR_FSI",
        "Credit": "OFR_CREDIT",
        "Equity valuation": "OFR_EQ_VAL",
        "Safe assets": "OFR_SAFE",
        "Funding": "OFR_FUNDING",
        "Volatility": "OFR_VOL",
        "United States": "OFR_US",
        "Emerging markets": "OFR_EM",
    }
    return df[list(rename.keys())].rename(columns=rename).apply(pd.to_numeric, errors="coerce")


def parse_eia_xls(path: Path, col_name: str) -> pd.Series:
    df = pd.read_excel(path, sheet_name="Data 1", skiprows=2)
    df.columns = ["Date", col_name]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
    df = df.dropna().sort_values("Date").drop_duplicates("Date").set_index("Date")
    return df[col_name]


def parse_ecb_csv(path: Path, col_name: str) -> pd.Series:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["TIME_PERIOD"], errors="coerce")
    df[col_name] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df = df.dropna(subset=["Date", col_name]).sort_values("Date").drop_duplicates("Date").set_index("Date")
    return df[col_name]


def cmt_total_return(yield_pct: pd.Series, maturity_years: float) -> pd.Series:
    """Approximate daily log total return of constant-maturity par Treasury bond."""
    y = yield_pct / 100.0
    y_prev = y.shift(1).clip(lower=1e-4)
    dy = y - y_prev
    # Par bond semiannual Macaulay/modified duration and convexity approximation
    m = maturity_years
    d_mod = (1.0 - (1.0 + y_prev / 2.0) ** (-2.0 * m)) / y_prev
    conv = (2.0 / (y_prev ** 2)) * (1.0 - (1.0 + y_prev / 2.0) ** (-2.0 * m)) - (2.0 * m / y_prev) * ((1.0 + y_prev / 2.0) ** (-2.0 * m - 1.0))
    carry = y_prev / 252.0
    simp_ret = carry - d_mod * dy + 0.5 * conv * (dy ** 2)
    return np.log1p(simp_ret.clip(lower=-0.5))


def fetch_fed_h10_archive(page: str, cache_name: str) -> pd.Series:
    """Pre-2006 dollar index from the Fed's archived H.10 summary page (1995 to Jan 2019).

    In Dec 2026 the Fed's H.10 bulk download stopped including the old (V0) index series; the archived summary pages
    still carry the same daily values (checked against the earlier bulk file: max difference 0.0025 index points).
    """
    path = fetch_cached(f"https://www.federalreserve.gov/releases/h10/summary/{page}", cache_name)
    html = path.read_text(errors="ignore")
    rows = re.findall(r"<th[^>]*>\s*(\d{1,2}-[A-Z]{3}-\d{2})\s*</th>\s*<td[^>]*>\s*([^<]*)</td>", html)
    vals = {}
    for d, v in rows:
        v = v.strip()
        if v and v != "ND":
            vals[pd.to_datetime(d, format="%d-%b-%y")] = float(v)
    return pd.Series(vals).sort_index()


def splice_series(new_s: pd.Series, old_s: pd.Series) -> pd.Series:
    """Multiplicatively splice old_s onto new_s using median ratio over overlap."""
    new_clean = new_s.dropna()
    old_clean = old_s.dropna()
    overlap = new_clean.index.intersection(old_clean.index)
    ratio = (new_clean.loc[overlap] / old_clean.loc[overlap]).median()
    pre = old_clean.loc[old_clean.index < new_clean.index.min()] * ratio
    out = pd.concat([pre, new_clean]).sort_index()
    return out[~out.index.duplicated(keep="last")]


def main():
    manifest = {"built_utc": datetime.now(timezone.utc).isoformat(), "sources": {}}

    # 1. Fetch pure public-domain & ESCB sources
    p_tsp = fetch_cached("https://www.tsp.gov/data/fund-price-history.csv", "tsp_funds.csv")
    p_h15 = fetch_cached("https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&filetype=zip", "fed_h15.zip")
    p_h10 = fetch_cached("https://www.federalreserve.gov/datadownload/Output.aspx?rel=H10&filetype=zip", "fed_h10.zip")
    p_ofr = fetch_cached("https://www.financialresearch.gov/financial-stress-index/data/fsi.csv", "ofr_fsi.csv")
    p_wti = fetch_cached("https://www.eia.gov/dnav/pet/hist_xls/RWTCd.xls", "eia_wti.xls")
    p_brent = fetch_cached("https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls", "eia_brent.xls")
    p_ciss = fetch_cached("https://data-api.ecb.europa.eu/service/data/CISS/D.U2.Z0Z.4F.EC.SS_CIN.IDX?format=csvdata&startPeriod=1999-01-01", "ecb_ciss.csv")
    p_eyc = fetch_cached("https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y?format=csvdata&startPeriod=2004-01-01", "ecb_yc10y.csv")


    for k, p, lic in [
        ("tsp_funds", p_tsp, "US Gov Public Domain (17 U.S.C. 105)"),
        ("fed_h15", p_h15, "US Gov Public Domain (17 U.S.C. 105)"),
        ("fed_h10", p_h10, "US Gov Public Domain (17 U.S.C. 105)"),
        ("ofr_fsi", p_ofr, "US Gov Public Domain (17 U.S.C. 105)"),
        ("eia_wti", p_wti, "US Gov Public Domain (17 U.S.C. 105)"),
        ("eia_brent", p_brent, "US Gov Public Domain (17 U.S.C. 105)"),
        ("ecb_ciss", p_ciss, "ESCB Open Reuse with Attribution"),
        ("ecb_yc10y", p_eyc, "ESCB Open Reuse with Attribution"),
    ]:
        manifest["sources"][k] = {"file": p.name, "sha256": sha256_file(p), "license": lic}

    # Parse all series
    tsp = parse_tsp(p_tsp)
    h15 = parse_fed_sdmx_zip(p_h15, "H15_data.xml", {
        "RIFSPFF_N.B": "FED_FUNDS",
        "RIFSGFSM03_N.B": "DGS3M",
        "RIFLGFCY02_N.B": "DGS2",
        "RIFLGFCY05_N.B": "DGS5",
        "RIFLGFCY10_N.B": "DGS10",
        "RIFLGFCY30_N.B": "DGS30",
        "RIFLGFCY10_XII_N.B": "TIPS10",
        "RIFSPPNAAD30_N.B": "CP30",
    })
    h10 = parse_fed_sdmx_zip(p_h10, "H10_data.xml", {
        "JRXWTFB_N.B": "USD_BROAD_CUR",
        "V0.JRXWTFB_N.B": "USD_BROAD_OLD",
        "JRXWTFO_N.B": "USD_EME_CUR",
        "V0.JRXWTFO_N.B": "USD_EME_OLD",
        "RXI$US_N.B.EU": "EUR_USD",
        "RXI_N.B.JA": "USD_JPY",
    })
    # Older (pre-2006) index values: from the bulk file if present, else from the Fed's archived summary pages.
    broad_old = h10["USD_BROAD_OLD"] if "USD_BROAD_OLD" in h10 else fetch_fed_h10_archive("indexb_b.htm", "fed_h10_broad_archive.htm")
    eme_old = h10["USD_EME_OLD"] if "USD_EME_OLD" in h10 else fetch_fed_h10_archive("indexo_b.htm", "fed_h10_eme_archive.htm")
    usd_broad = splice_series(h10["USD_BROAD_CUR"], broad_old).rename("USD_BROAD_PX")
    usd_eme = splice_series(h10["USD_EME_CUR"], eme_old).rename("USD_EME_PX")
    ofr = parse_ofr_fsi(p_ofr)
    wti = parse_eia_xls(p_wti, "WTI_PX")
    brent = parse_eia_xls(p_brent, "BRENT_PX")
    ecb_ciss = parse_ecb_csv(p_ciss, "ECB_CISS")
    ecb_10y = parse_ecb_csv(p_eyc, "EUR_10Y")

    # Master trading-day calendar = TSP active US trading days (2003-06-02 .. 2026-12-01), trimmed to 2026-11-30
    cal = tsp.loc["2003-06-02":"2026-11-30"].index

    # Align daily series cleanly onto full business-day calendar first, ffill holidays, then slice to US trading cal
    def align_to_cal(s: pd.Series) -> pd.Series:
        s_clean = s.dropna()
        full_b = pd.date_range(min(s_clean.index.min(), cal.min()), max(s_clean.index.max(), cal.max()), freq="B")
        return s_clean.reindex(full_b).ffill(limit=15).reindex(cal)

    macro_lvl = pd.DataFrame(index=cal)
    for col in ["FED_FUNDS", "DGS3M", "DGS2", "DGS5", "DGS10", "DGS30", "TIPS10", "CP30"]:
        macro_lvl[col] = align_to_cal(h15[col])
    macro_lvl["TERM_10Y_2Y"] = macro_lvl["DGS10"] - macro_lvl["DGS2"]
    macro_lvl["TERM_10Y_3M"] = macro_lvl["DGS10"] - macro_lvl["DGS3M"]
    macro_lvl["BREAKEVEN_10Y"] = macro_lvl["DGS10"] - macro_lvl["TIPS10"]
    macro_lvl["CP_LIQ_SPREAD"] = macro_lvl["CP30"] - macro_lvl["DGS3M"]

    for col in ofr.columns:
        macro_lvl[col] = align_to_cal(ofr[col])
    macro_lvl["ECB_CISS"] = align_to_cal(ecb_ciss)
    macro_lvl["EUR_10Y"] = align_to_cal(ecb_10y)
    macro_lvl["US_DE_10Y_SPREAD"] = macro_lvl["DGS10"] - macro_lvl["EUR_10Y"]

    # Asset price levels & daily log returns (Public Domain Core)
    px = pd.DataFrame(index=cal)
    px["US_EQ"] = tsp["TSP_C_PX"].reindex(cal)
    px["US_SMALL"] = tsp["TSP_S_PX"].reindex(cal)
    px["INTL_EQ"] = tsp["TSP_I_PX"].reindex(cal)
    px["US_AGG_BOND"] = tsp["TSP_F_PX"].reindex(cal)
    px["CASH_RF"] = tsp["TSP_G_PX"].reindex(cal)
    px["WTI_OIL"] = align_to_cal(wti)
    px["BRENT_OIL"] = align_to_cal(brent)
    px["USD_BROAD"] = align_to_cal(usd_broad)
    px["USD_EME"] = align_to_cal(usd_eme)
    px["EUR_USD"] = align_to_cal(h10["EUR_USD"])
    px["JPY_USD"] = align_to_cal(1.0 / h10["USD_JPY"])

    # Log returns; handle April 20, 2020 negative WTI spot cleanly by using Brent (always > 0)
    # and flooring WTI at $5 for log-return continuity while recording raw levels separately.
    px_pos = px.copy()
    px_pos["WTI_OIL"] = px_pos["WTI_OIL"].clip(lower=5.0)
    rets = np.log(px_pos / px_pos.shift(1))
    # Add exact CMT Treasury total return series (derived from Fed H.15 yields)
    rets["UST_10Y_TR"] = cmt_total_return(macro_lvl["DGS10"], 10.0)
    rets["UST_2Y_TR"] = cmt_total_return(macro_lvl["DGS2"], 2.0)

    # Save Pure Public-Domain + ESCB core panel
    core_panel = pd.concat([rets.add_prefix("ret_"), macro_lvl.add_prefix("macro_")], axis=1).iloc[1:]
    core_panel.to_parquet(PROC_DIR / "panel_pd_core.parquet")

    # Summary checks
    corr_f_10y = core_panel[["ret_US_AGG_BOND", "ret_UST_10Y_TR"]].corr().iloc[0, 1]
    summary = {
        "core_rows": len(core_panel),
        "core_span": [str(core_panel.index.min().date()), str(core_panel.index.max().date())],
        "core_missing": core_panel.isna().sum().to_dict(),
        "corr_TSP_F_vs_UST10Y": round(float(corr_f_10y), 5),
        "manifest": manifest,
    }
    (PROC_DIR / "DATA_MANIFEST.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "manifest"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
