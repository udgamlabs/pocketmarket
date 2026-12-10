"""Rigorous FRM & Stylized-Fact Evaluation Suite for PocketMarket.

Evaluates multi-asset conditional trajectory simulators [N_win, K_paths, H, D]
against realized held-out trajectories [N_win, H, D] and causal macro context.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


def kupiec_pof_test(exceedances: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Kupiec Proportion of Failures likelihood-ratio test (chi2 with 1 df)."""
    x = int(np.sum(exceedances))
    n = int(len(exceedances))
    if n == 0:
        return 0.0, 1.0
    p_hat = np.clip(x / n, 1e-9, 1.0 - 1e-9)
    lr = -2.0 * (
        (n - x) * math.log((1.0 - alpha) / (1.0 - p_hat))
        + x * math.log(alpha / p_hat)
    )
    lr = max(0.0, lr)
    pval = float(1.0 - stats.chi2.cdf(lr, df=1))
    return float(x / n), pval


def christoffersen_cc_test(exceedances: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Christoffersen Independence + Conditional Coverage test (chi2 with 2 df)."""
    e = np.asarray(exceedances, dtype=int)
    n = len(e)
    if n < 10:
        return 1.0, 1.0
    _, p_pof = kupiec_pof_test(e, alpha)
    e0, e1 = e[:-1], e[1:]
    n00 = int(np.sum((e0 == 0) & (e1 == 0)))
    n01 = int(np.sum((e0 == 0) & (e1 == 1)))
    n10 = int(np.sum((e0 == 1) & (e1 == 0)))
    n11 = int(np.sum((e0 == 1) & (e1 == 1)))
    pi0 = n01 / max(1, n00 + n01)
    pi1 = n11 / max(1, n10 + n11)
    pi = (n01 + n11) / max(1, n00 + n01 + n10 + n11)
    eps = 1e-9

    def safe_ll(k, m, p):
        p = np.clip(p, eps, 1.0 - eps)
        return k * math.log(p) + (m - k) * math.log(1.0 - p)

    ll_ind = safe_ll(n01, n00 + n01, pi0) + safe_ll(n11, n10 + n11, pi1)
    ll_pool = safe_ll(n01 + n11, n00 + n01 + n10 + n11, pi)
    lr_ind = max(0.0, -2.0 * (ll_pool - ll_ind))
    # Total CC = LR_pof + LR_ind ~ chi2(2)
    x = int(np.sum(e))
    p_hat = np.clip(x / n, eps, 1.0 - eps)
    lr_pof = max(0.0, -2.0 * ((n - x) * math.log((1.0 - alpha) / (1.0 - p_hat)) + x * math.log(alpha / p_hat)))
    p_ind = float(1.0 - stats.chi2.cdf(lr_ind, df=1))
    p_cc = float(1.0 - stats.chi2.cdf(lr_pof + lr_ind, df=2))
    return p_ind, p_cc


def max_drawdown_from_log_returns(log_rets: np.ndarray) -> np.ndarray:
    """Compute max drawdown (positive fraction, e.g. 0.25 = -25%) over axis=-1."""
    cum = np.cumsum(log_rets, axis=-1)
    cum = np.concatenate([np.zeros(cum.shape[:-1] + (1,), dtype=cum.dtype), cum], axis=-1)
    wealth = np.exp(np.clip(cum, -10.0, 10.0))
    peak = np.maximum.accumulate(wealth, axis=-1)
    dd = 1.0 - wealth / np.maximum(peak, 1e-12)
    return np.max(dd, axis=-1)


def acf_abs_returns(rets: np.ndarray, max_lag: int = 60) -> np.ndarray:
    """Average ACF of |r_t| across continuous paths [N, T] for lags 1..max_lag."""
    abs_r = np.abs(rets)
    n, t_len = abs_r.shape
    max_lag = min(max_lag, t_len - 2)
    out = np.zeros(max_lag, dtype=np.float64)
    # Demean per continuous multi-year trajectory
    centered = abs_r - np.mean(abs_r, axis=1, keepdims=True)
    denom = np.mean(centered ** 2, axis=1) + 1e-12
    for lag in range(1, max_lag + 1):
        cov = np.mean(centered[:, :-lag] * centered[:, lag:], axis=1)
        out[lag - 1] = float(np.mean(cov / denom))
    return out


def leverage_corr(rets: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """Cross-correlation corr(r_t, |r_{t+k}|) across continuous paths [N, T]."""
    n, t_len = rets.shape
    max_lag = min(max_lag, t_len - 2)
    abs_r = np.abs(rets)
    cr = rets - np.mean(rets, axis=1, keepdims=True)
    ca = abs_r - np.mean(abs_r, axis=1, keepdims=True)
    denom = (np.std(rets, axis=1) * np.std(abs_r, axis=1)) + 1e-12
    out = np.zeros(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        cov = np.mean(cr[:, :-lag] * ca[:, lag:], axis=1)
        out[lag - 1] = float(np.mean(cov / denom))
    return out


def hill_tail_index(x: np.ndarray, tail_frac: float = 0.05) -> float:
    """Lower-tail Hill estimator on negative losses (-x)."""
    losses = np.sort(-x[x < 0.0])[::-1]
    k = max(10, int(len(losses) * tail_frac))
    if len(losses) <= k or losses[k] <= 1e-12:
        return float("nan")
    top = losses[:k]
    thresh = losses[k]
    inv_alpha = np.mean(np.log(np.maximum(top, 1e-12) / thresh))
    return float(1.0 / max(inv_alpha, 1e-9))


def lower_tail_dependence(r_a: np.ndarray, r_b: np.ndarray, q: float = 0.05) -> float:
    """Empirical lower-tail co-exceedance P(B <= Q_q(B) | A <= Q_q(A))."""
    qa = np.quantile(r_a, q)
    qb = np.quantile(r_b, q)
    mask = r_a <= qa
    if np.sum(mask) == 0:
        return 0.0
    return float(np.mean(r_b[mask] <= qb))


def sliced_wasserstein_2(x: np.ndarray, y: np.ndarray, n_proj: int = 128, seed: int = 42) -> float:
    """Sliced Wasserstein-2 distance between point clouds [N, M] and [M_pts, M]."""
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    dirs = rng.normal(size=(d, n_proj))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
    px = x @ dirs  # [N, P]
    py = y @ dirs  # [M_pts, P]
    # Resample to common grid of quantiles for exact O(Q log Q) W2^2
    q_grid = np.linspace(0.002, 0.998, 250)
    qx = np.quantile(px, q_grid, axis=0)
    qy = np.quantile(py, q_grid, axis=0)
    return float(np.sqrt(np.mean((qx - qy) ** 2)))


def rbf_mmd2(x: np.ndarray, y: np.ndarray, max_samples: int = 1500, seed: int = 42) -> float:
    """Unbiased multi-scale RBF MMD^2 between standardized clouds."""
    rng = np.random.default_rng(seed)
    if len(x) > max_samples:
        x = x[rng.choice(len(x), max_samples, replace=False)]
    if len(y) > max_samples:
        y = y[rng.choice(len(y), max_samples, replace=False)]
    mu = np.mean(y, axis=0, keepdims=True)
    sd = np.std(y, axis=0, keepdims=True) + 1e-6
    xs = (x - mu) / sd
    ys = (y - mu) / sd

    def sq_dists(a, b):
        aa = np.sum(a * a, axis=1, keepdims=True)
        bb = np.sum(b * b, axis=1, keepdims=True).T
        return np.maximum(0.0, aa + bb - 2.0 * (a @ b.T))

    d_xx = sq_dists(xs, xs)
    d_yy = sq_dists(ys, ys)
    d_xy = sq_dists(xs, ys)
    med = float(np.median(d_yy) + 1e-6)
    mmd = 0.0
    for scale in (0.25, 1.0, 4.0):
        gamma = 1.0 / (2.0 * scale * med)
        kxx = np.exp(-gamma * d_xx)
        kyy = np.exp(-gamma * d_yy)
        kxy = np.exp(-gamma * d_xy)
        n, m = len(xs), len(ys)
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
        mmd += (np.sum(kxx) / (n * (n - 1)) + np.sum(kyy) / (m * (m - 1)) - 2.0 * np.mean(kxy))
    return float(max(0.0, mmd / 3.0))


def energy_score_per_window(sim_paths: np.ndarray, real_paths: np.ndarray, max_k: int = 200) -> float:
    """Strictly proper multivariate Energy Score across windows: E||X-y|| - 0.5 E||X-X'||.
    Uses fast BLAS gram matrix instead of O(K^2 * H * D) 3D allocations.
    """
    n_win, k, h, d = sim_paths.shape
    k_use = min(k, max_k)
    s = sim_paths[:, :k_use].reshape(n_win, k_use, h * d).astype(np.float64)
    r = real_paths.reshape(n_win, h * d).astype(np.float64)
    scores = []
    for i in range(n_win):
        x = s[i]
        y = r[i : i + 1]
        term1 = np.mean(np.linalg.norm(x - y, axis=1))
        xx = np.sum(x * x, axis=1, keepdims=True)
        d2 = np.maximum(0.0, xx + xx.T - 2.0 * (x @ x.T))
        term2 = 0.5 * np.mean(np.sqrt(d2 + 1e-12))
        scores.append(term1 - term2)
    return float(np.mean(scores))


def evaluate_simulator(
    sim_paths: np.ndarray,
    real_paths: np.ndarray,
    asset_names: List[str],
    stride_days: int = 5,
    regime_flags: Dict[str, np.ndarray] | None = None,
) -> Dict[str, float]:
    """Compute complete FRM, tail-risk, stylized-fact, and distribution fidelity scorecard.

    Args:
        sim_paths: [N_win, K, H, D] simulated log returns.
        real_paths: [N_win, H, D] realized future log returns for the same anchor windows.
        asset_names: length D list of asset names.
        stride_days: spacing in trading days between adjacent anchor windows (default 5).
        regime_flags: optional dict of boolean masks [N_win].
    """
    n_win, k, h, d = sim_paths.shape
    res: Dict[str, float] = {}

    idx_map = {name: i for i, name in enumerate(asset_names)}
    portfolios: Dict[str, np.ndarray] = {}
    w_eq = np.ones(d) / d
    portfolios["EW_Multi"] = w_eq
    if "US_EQ" in idx_map:
        w = np.zeros(d)
        bond_key = "US_AGG_BOND" if "US_AGG_BOND" in idx_map else ("UST_10Y_TR" if "UST_10Y_TR" in idx_map else None)
        if bond_key:
            w[idx_map["US_EQ"]] = 0.60
            w[idx_map[bond_key]] = 0.40
            portfolios["P60_40"] = w
        w1 = np.zeros(d)
        w1[idx_map["US_EQ"]] = 1.0
        portfolios["US_EQ"] = w1

    # Non-overlapping indices in window space accounting for stride_days!
    h21 = min(21, h)
    step_21 = max(1, math.ceil(h21 / stride_days))
    non_ov_21 = np.arange(0, n_win, step_21)
    step_h = max(1, math.ceil(h / stride_days))
    ov_h = np.arange(0, n_win, step_h)
    step_5 = max(1, math.ceil(5 / stride_days))
    non_ov_5 = np.arange(0, n_win, step_5)

    for p_name, w in portfolios.items():
        sim_p = np.tensordot(sim_paths, w, axes=([3], [0]))  # [N_win, K, H]
        real_p = np.tensordot(real_paths, w, axes=([2], [0]))  # [N_win, H]

        # 5-day weekly non-overlapping VaR/ES (many independent obs for Kupiec & Christoffersen!)
        sim_5 = np.sum(sim_p[non_ov_5, :, :5], axis=2)
        real_5 = np.sum(real_p[non_ov_5, :5], axis=1)
        for alpha in (0.05, 0.01):
            tag5 = f"{p_name}_5d_a{int(alpha*100)}"
            q5 = np.quantile(sim_5, alpha, axis=1)
            exc5 = (real_5 <= q5).astype(int)
            r5, pk5 = kupiec_pof_test(exc5, alpha)
            _, pcc5 = christoffersen_cc_test(exc5, alpha)
            res[f"{tag5}_exc_rate"] = r5
            res[f"{tag5}_kupiec_p"] = pk5
            res[f"{tag5}_cc_p"] = pcc5
            rv5 = float(np.quantile(real_5, alpha))
            sv5 = float(np.quantile(sim_5.ravel(), alpha))
            res5 = float(np.mean(real_5[real_5 <= rv5]))
            ses5 = float(np.mean(sim_5[sim_5 <= sv5]))
            res[f"{tag5}_var_err_bps"] = abs(sv5 - rv5) * 1e4
            res[f"{tag5}_es_err_bps"] = abs(ses5 - res5) * 1e4

        # 21-day monthly non-overlapping VaR/ES
        sim_21 = np.sum(sim_p[non_ov_21, :, :h21], axis=2)
        real_21 = np.sum(real_p[non_ov_21, :h21], axis=1)
        for alpha in (0.05, 0.01):
            tag = f"{p_name}_21d_a{int(alpha*100)}"
            q_sim = np.quantile(sim_21, alpha, axis=1)
            exc = (real_21 <= q_sim).astype(int)
            rate, p_kup = kupiec_pof_test(exc, alpha)
            _, p_cc = christoffersen_cc_test(exc, alpha)
            res[f"{tag}_exc_rate"] = rate
            res[f"{tag}_kupiec_p"] = p_kup
            res[f"{tag}_cc_p"] = p_cc
            es_sim_cond = np.array([
                float(np.mean(sim_21[i, sim_21[i] <= q_sim[i]])) if np.any(sim_21[i] <= q_sim[i]) else float(q_sim[i])
                for i in range(len(non_ov_21))
            ])
            real_var_pool = float(np.quantile(real_21, alpha))
            sim_var_pool = float(np.quantile(sim_21.ravel(), alpha))
            real_es_pool = float(np.mean(real_21[real_21 <= real_var_pool]))
            sim_es_pool = float(np.mean(sim_21[sim_21 <= sim_var_pool]))
            res[f"{tag}_var_err_bps"] = abs(sim_var_pool - real_var_pool) * 1e4
            res[f"{tag}_es_err_bps"] = abs(sim_es_pool - real_es_pool) * 1e4
            if np.sum(exc) > 0:
                res[f"{tag}_es_ratio"] = float(np.mean(real_21[exc == 1]) / np.mean(es_sim_cond[exc == 1]))
            else:
                res[f"{tag}_es_ratio"] = float(real_es_pool / sim_es_pool)

        # Full H-day horizon cumulative & Max Drawdown match
        sim_cum = np.sum(sim_p, axis=2)
        real_cum = np.sum(real_p, axis=1)
        sim_mdd = max_drawdown_from_log_returns(sim_p)
        real_mdd = max_drawdown_from_log_returns(real_p)
        res[f"{p_name}_{h}d_q01_err_bps"] = abs(float(np.quantile(sim_cum, 0.01) - np.quantile(real_cum, 0.01))) * 1e4
        res[f"{p_name}_{h}d_q05_err_bps"] = abs(float(np.quantile(sim_cum, 0.05) - np.quantile(real_cum, 0.05))) * 1e4
        res[f"{p_name}_{h}d_mdd95_err_bps"] = abs(float(np.quantile(sim_mdd, 0.95) - np.quantile(real_mdd, 0.95))) * 1e4
        res[f"{p_name}_{h}d_mdd99_err_bps"] = abs(float(np.quantile(sim_mdd, 0.99) - np.quantile(real_mdd, 0.99))) * 1e4

    # 2. Continuous Non-Overlapping Multi-Year Daily Stream for Stylized Facts (100% test coverage!)
    # Real continuous stream: stitch ov_h blocks -> [1, M_blocks*H, D]
    real_cont = real_paths[ov_h].reshape(1, -1, d)
    # Simulated continuous streams: [K_eval, M_blocks*H, D] (each path k stitched over ov_h blocks)
    k_cont = min(k, 40)
    sim_cont = np.transpose(sim_paths[ov_h, :k_cont], (1, 0, 2, 3)).reshape(k_cont, -1, d)

    sim_flat_d = sim_cont.reshape(-1, d)
    real_flat_d = real_cont.reshape(-1, d)

    kurt_errs, hill_errs, acf_errs, lev_errs = [], [], [], []
    for j, name in enumerate(asset_names):
        rk = float(stats.kurtosis(real_flat_d[:, j], fisher=True))
        sk = float(stats.kurtosis(sim_flat_d[:, j], fisher=True))
        kurt_errs.append(abs(sk - rk))
        rh = hill_tail_index(real_flat_d[:, j])
        sh = hill_tail_index(sim_flat_d[:, j])
        if not (math.isnan(rh) or math.isnan(sh)):
            hill_errs.append(abs(sh - rh))

        r_acf = acf_abs_returns(real_cont[:, :, j], max_lag=60)
        s_acf = acf_abs_returns(sim_cont[:, :, j], max_lag=60)
        acf_errs.append(float(np.sqrt(np.mean((s_acf - r_acf) ** 2))))

        r_lev = leverage_corr(real_cont[:, :, j], max_lag=20)
        s_lev = leverage_corr(sim_cont[:, :, j], max_lag=20)
        lev_errs.append(float(np.sqrt(np.mean((s_lev - r_lev) ** 2))))

        if name in ("US_EQ", "US_AGG_BOND"):
            res[f"{name}_kurt_real"] = rk
            res[f"{name}_kurt_sim"] = sk
            res[f"{name}_acf1_real"] = float(r_acf[0])
            res[f"{name}_acf1_sim"] = float(s_acf[0])
            res[f"{name}_acf10_real"] = float(r_acf[9]) if len(r_acf) > 9 else float("nan")
            res[f"{name}_acf10_sim"] = float(s_acf[9]) if len(s_acf) > 9 else float("nan")
            res[f"{name}_acf40_real"] = float(r_acf[39]) if len(r_acf) > 39 else float("nan")
            res[f"{name}_acf40_sim"] = float(s_acf[39]) if len(s_acf) > 39 else float("nan")
            res[f"{name}_lev1_5_real"] = float(np.mean(r_lev[:5]))
            res[f"{name}_lev1_5_sim"] = float(np.mean(s_lev[:5]))

    res["mean_kurtosis_err"] = float(np.mean(kurt_errs))
    res["mean_hill_err"] = float(np.mean(hill_errs)) if hill_errs else float("nan")
    res["mean_acf_abs_rmse"] = float(np.mean(acf_errs))
    res["mean_leverage_rmse"] = float(np.mean(lev_errs))

    # 3. Crisis Correlation Breakdown & Lower-Tail Dependence
    if "US_EQ" in idx_map:
        eq_i = idx_map["US_EQ"]
        td_real, td_sim = [], []
        for j, name in enumerate(asset_names):
            if j == eq_i or "BOND" in name or "UST" in name:
                continue
            td_real.append(lower_tail_dependence(real_flat_d[:, eq_i], real_flat_d[:, j], 0.05))
            td_sim.append(lower_tail_dependence(sim_flat_d[:, eq_i], sim_flat_d[:, j], 0.05))
        res["tail_dep_5pct_real"] = float(np.mean(td_real))
        res["tail_dep_5pct_sim"] = float(np.mean(td_sim))
        res["tail_dep_5pct_err"] = abs(res["tail_dep_5pct_sim"] - res["tail_dep_5pct_real"])

        bond_key = "US_AGG_BOND" if "US_AGG_BOND" in idx_map else ("UST_10Y_TR" if "UST_10Y_TR" in idx_map else None)
        if bond_key:
            b_i = idx_map[bond_key]
            res["eq_bond_corr_real"] = float(np.corrcoef(real_flat_d[:, eq_i], real_flat_d[:, b_i])[0, 1])
            res["eq_bond_corr_sim"] = float(np.corrcoef(sim_flat_d[:, eq_i], sim_flat_d[:, b_i])[0, 1])
            res["eq_bond_corr_err"] = abs(res["eq_bond_corr_sim"] - res["eq_bond_corr_real"])

            if regime_flags:
                for rname, mask in regime_flags.items():
                    if np.sum(mask) >= 5:
                        rf_d = real_paths[mask].reshape(-1, d)
                        sf_d = sim_paths[mask, :40].reshape(-1, d)
                        res[f"eq_bond_corr_{rname}_real"] = float(np.corrcoef(rf_d[:, eq_i], rf_d[:, b_i])[0, 1])
                        res[f"eq_bond_corr_{rname}_sim"] = float(np.corrcoef(sf_d[:, eq_i], sf_d[:, b_i])[0, 1])

    # 4. Joint Distribution Fidelity (SW2, MMD^2, Energy Score)
    res["daily_sw2_bps"] = sliced_wasserstein_2(sim_flat_d, real_flat_d) * 1e4
    res["daily_mmd2"] = rbf_mmd2(sim_flat_d, real_flat_d)
    sim_term = np.sum(sim_paths[:, :40], axis=2).reshape(-1, d)
    real_term = np.sum(real_paths, axis=1)
    res[f"term{h}d_sw2_bps"] = sliced_wasserstein_2(sim_term, real_term) * 1e4
    res[f"term{h}d_mmd2"] = rbf_mmd2(sim_term, real_term)
    res["energy_score"] = energy_score_per_window(sim_paths, real_paths)

    return res
