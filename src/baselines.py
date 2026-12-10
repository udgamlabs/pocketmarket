"""Real quantitative finance baselines for PocketMarket Gate 1.

1. Gaussian Monte Carlo (Full-Train Static & Rolling 252d Multivariate Normal)
2. Causal Stationary Historical Block Bootstrap (Politis-Romano geometric block lengths)
3. Student-t Copula + AR(1)-GJR-GARCH(1,1) + DCC(1,1) (Institutional Risk Benchmark)
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from arch import arch_model
from scipy import optimize, stats


class GaussianMCBaseline:
    """Multivariate Gaussian Monte Carlo (either causal rolling 252d or static train-fit)."""

    def __init__(self, mode: str = "rolling_252"):
        assert mode in ("rolling_252", "static_train")
        self.mode = mode
        self.mu_: np.ndarray | None = None
        self.cov_: np.ndarray | None = None

    def fit(self, train_rets: np.ndarray):
        self.mu_ = np.mean(train_rets, axis=0)
        self.cov_ = np.cov(train_rets, rowvar=False) + 1e-8 * np.eye(train_rets.shape[1])
        return self

    def sample_windows(
        self,
        full_rets: np.ndarray,
        anchor_idx: np.ndarray,
        n_paths: int,
        horizon: int,
        seed: int = 42,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        d = full_rets.shape[1]
        out = np.empty((len(anchor_idx), n_paths, horizon, d), dtype=np.float32)
        for i, t in enumerate(anchor_idx):
            if self.mode == "rolling_252":
                lo = max(0, int(t) - 252)
                hist = full_rets[lo:t]
                mu = np.mean(hist, axis=0)
                cov = np.cov(hist, rowvar=False) + 1e-8 * np.eye(d)
            else:
                mu, cov = self.mu_, self.cov_
            chol = np.linalg.cholesky(cov)
            z = rng.normal(size=(n_paths, horizon, d))
            out[i] = (mu[None, None, :] + z @ chol.T).astype(np.float32)
        return out


class BlockBootstrapBaseline:
    """Causal Stationary Block Bootstrap using only valid causal history <= t-1."""

    def __init__(self, mean_block_len: int = 10, causal_mask: np.ndarray | None = None):
        self.mean_block_len = mean_block_len
        self.causal_mask = causal_mask

    def sample_windows(
        self,
        full_rets: np.ndarray,
        anchor_idx: np.ndarray,
        n_paths: int,
        horizon: int,
        seed: int = 42,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        d = full_rets.shape[1]
        p_restart = 1.0 / max(1, self.mean_block_len)
        out = np.empty((len(anchor_idx), n_paths, horizon, d), dtype=np.float32)

        for i, t in enumerate(anchor_idx):
            if self.causal_mask is not None:
                valid_idx = np.where(self.causal_mask[:t])[0]
            else:
                valid_idx = np.arange(int(t))
            pool = full_rets[valid_idx]
            n_pool = len(pool)
            # Vectorized stationary bootstrap index generation
            starts = rng.integers(0, n_pool, size=(n_paths, horizon))
            draws = rng.random(size=(n_paths, horizon)) < p_restart
            idx = np.empty((n_paths, horizon), dtype=np.int64)
            idx[:, 0] = starts[:, 0]
            for h in range(1, horizon):
                cont = (idx[:, h - 1] + 1) % n_pool
                idx[:, h] = np.where(draws[:, h], starts[:, h], cont)
            out[i] = pool[idx].astype(np.float32)
        return out


class GJRGarchDCCBaseline:
    """AR(1)-GJR-GARCH(1,1) marginals + DCC(1,1) + Multivariate Student-t Copula.

    Fitted ONLY on contiguous train_mask segment(s) (no leakage), then filtered causally
    from t=0 up to each anchor index t-1 before forward Monte Carlo simulation.
    """

    def __init__(self):
        self.garch_params_: List[dict] = []
        self.dcc_a_: float = 0.03
        self.dcc_b_: float = 0.94
        self.q_bar_: np.ndarray | None = None
        self.nu_cop_: float = 8.0
        self.d_: int = 0

    def fit(self, train_rets: np.ndarray) -> "GJRGarchDCCBaseline":
        # train_rets: [T_train, D] in log returns; standardize each asset to unit variance cleanly
        T, D = train_rets.shape
        self.d_ = D
        self.scales_ = 1.0 / (np.std(train_rets, axis=0) + 1e-8)
        scaled = train_rets * self.scales_[None, :]
        std_resids = np.zeros((T, D), dtype=np.float64)
        self.garch_params_ = []

        for j in range(D):
            am = arch_model(scaled[:, j], mean="AR", lags=1, vol="GARCH", p=1, o=1, q=1, dist="StudentsT", rescale=False)
            res = am.fit(disp="off", show_warning=False)
            p = res.params
            const = float(p.get("Const", 0.0))
            ar1 = float(np.clip(p.get("y[1]", p.get("ar.L1", 0.0)), -0.5, 0.5))
            omega = max(1e-5, float(p["omega"]))
            alpha = max(0.0, float(p["alpha[1]"]))
            gamma = float(p["gamma[1]"])
            beta = max(0.0, float(p["beta[1]"]))
            nu = float(np.clip(p["nu"], 4.2, 60.0))
            # Enforce covariance stationarity strictly inside unit circle
            pers = alpha + 0.5 * gamma + beta
            if pers >= 0.985:
                scale_p = 0.982 / pers
                alpha *= scale_p
                gamma *= scale_p
                beta *= scale_p
            # Re-balance omega slightly if needed for target unconditional variance ~ 1
            self.garch_params_.append({
                "const": const, "ar1": ar1, "omega": omega,
                "alpha": alpha, "gamma": gamma, "beta": beta, "nu": nu,
                "var0": float(np.var(scaled[:, j])),
            })
            z = np.asarray(res.std_resid, dtype=np.float64)
            z = np.nan_to_num(z, nan=0.0)
            std_resids[:, j] = z

        # Transform marginal Student-t standardized residuals -> Gaussian normal scores for DCC Q_bar & MLE
        norm_scores = np.zeros_like(std_resids)
        for j in range(D):
            nu_j = self.garch_params_[j]["nu"]
            # In arch, StudentsT has unit variance -> scale sqrt((nu-2)/nu)
            t_scale = math.sqrt((nu_j - 2.0) / nu_j)
            u = np.clip(stats.t.cdf(std_resids[:, j] / t_scale, df=nu_j), 1e-5, 1.0 - 1e-5)
            norm_scores[:, j] = stats.norm.ppf(u)

        # Skip initial 20 warmup steps
        ns = norm_scores[20:]
        q_bar = np.corrcoef(ns, rowvar=False)
        q_bar = 0.99 * q_bar + 0.01 * np.eye(D)
        self.q_bar_ = q_bar

        # Fit DCC(1,1) (a, b) via Gaussian quasi-likelihood
        def dcc_nll(params):
            a, b = params
            if a < 1e-4 or b < 1e-4 or (a + b) >= 0.995:
                return 1e12
            Q = q_bar.copy()
            nll = 0.0
            for t in range(len(ns)):
                z_t = ns[t : t + 1].T
                d_inv = 1.0 / np.sqrt(np.maximum(np.diag(Q), 1e-8))
                R = (Q * d_inv[:, None]) * d_inv[None, :]
                sign, logdet = np.linalg.slogdet(R)
                if sign <= 0:
                    return 1e12
                try:
                    quad = float((z_t.T @ np.linalg.solve(R, z_t))[0, 0])
                except np.linalg.LinAlgError:
                    return 1e12
                nll += 0.5 * (logdet + quad)
                Q = (1.0 - a - b) * q_bar + a * (z_t @ z_t.T) + b * Q
            return nll

        opt = optimize.minimize(dcc_nll, x0=[0.03, 0.94], method="Nelder-Mead", options={"maxiter": 120})
        a_hat, b_hat = float(opt.x[0]), float(opt.x[1])
        if 0 < a_hat and 0 < b_hat and a_hat + b_hat < 0.995:
            self.dcc_a_, self.dcc_b_ = a_hat, b_hat

        # Estimate Student-t copula df nu_cop on filtered R_t via profile likelihood
        R_list = []
        Q = q_bar.copy()
        for t in range(len(ns)):
            d_inv = 1.0 / np.sqrt(np.maximum(np.diag(Q), 1e-8))
            R_list.append((Q * d_inv[:, None]) * d_inv[None, :])
            z_t = ns[t : t + 1].T
            Q = (1.0 - self.dcc_a_ - self.dcc_b_) * q_bar + self.dcc_a_ * (z_t @ z_t.T) + self.dcc_b_ * Q

        best_nu, best_ll = 8.0, -1e18
        for nu_cand in (4.0, 5.0, 6.0, 8.0, 10.0, 14.0, 20.0, 35.0):
            t_scores = np.zeros_like(ns)
            for j in range(D):
                nu_j = self.garch_params_[j]["nu"]
                t_scale = math.sqrt((nu_j - 2.0) / nu_j)
                u = np.clip(stats.t.cdf(std_resids[20:, j] / t_scale, df=nu_j), 1e-5, 1.0 - 1e-5)
                t_scores[:, j] = stats.t.ppf(u, df=nu_cand)
            ll = 0.0
            c_mv = (
                math.lgamma(0.5 * (nu_cand + D))
                - math.lgamma(0.5 * nu_cand)
                - D * (math.lgamma(0.5 * (nu_cand + 1.0)) - math.lgamma(0.5 * nu_cand))
            )
            for t, R in enumerate(R_list):
                xt = t_scores[t : t + 1].T
                _, logdet = np.linalg.slogdet(R)
                quad = float((xt.T @ np.linalg.solve(R, xt))[0, 0])
                ll_mv = c_mv - 0.5 * logdet - 0.5 * (nu_cand + D) * math.log1p(quad / nu_cand)
                ll_marg = -0.5 * (nu_cand + 1.0) * float(np.sum(np.log1p((t_scores[t] ** 2) / nu_cand)))
                ll += ll_mv - ll_marg
            if ll > best_ll:
                best_ll = ll
                best_nu = nu_cand
        self.nu_cop_ = best_nu
        return self

    def _filter_causal_states(self, full_rets: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Run exact causal AR-GJR-GARCH & DCC filter across full_rets [T, D]."""
        T, D = full_rets.shape
        scaled = full_rets * self.scales_[None, :]
        vars_arr = np.zeros((T, D), dtype=np.float64)
        eps_arr = np.zeros((T, D), dtype=np.float64)
        norm_scores = np.zeros((T, D), dtype=np.float64)

        for j in range(D):
            gp = self.garch_params_[j]
            v = gp["var0"]
            nu_j = gp["nu"]
            t_scale = math.sqrt((nu_j - 2.0) / nu_j)
            for t in range(T):
                prev_y = scaled[t - 1, j] if t > 0 else 0.0
                mu_t = gp["const"] + gp["ar1"] * prev_y
                e_t = scaled[t, j] - mu_t
                if t > 0:
                    e_prev = eps_arr[t - 1, j]
                    v = gp["omega"] + (gp["alpha"] + (gp["gamma"] if e_prev < 0 else 0.0)) * (e_prev ** 2) + gp["beta"] * v
                vars_arr[t, j] = float(np.clip(v, 1e-4, 400.0))
                eps_arr[t, j] = e_t
                z_t = e_t / math.sqrt(vars_arr[t, j])
                u = np.clip(stats.t.cdf(z_t / t_scale, df=nu_j), 1e-5, 1.0 - 1e-5)
                norm_scores[t, j] = stats.norm.ppf(u)

        Q = self.q_bar_.copy()
        Q_list: List[np.ndarray] = []
        a, b = self.dcc_a_, self.dcc_b_
        for t in range(T):
            z_vec = norm_scores[t : t + 1].T
            Q = (1.0 - a - b) * self.q_bar_ + a * (z_vec @ z_vec.T) + b * Q
            Q_list.append(Q.copy())
        return vars_arr, eps_arr, Q_list

    def sample_windows(
        self,
        full_rets: np.ndarray,
        anchor_idx: np.ndarray,
        n_paths: int,
        horizon: int,
        seed: int = 42,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        vars_arr, eps_arr, Q_list = self._filter_causal_states(full_rets)
        D = self.d_
        scaled = full_rets * self.scales_[None, :]
        nu_cop = self.nu_cop_
        out = np.empty((len(anchor_idx), n_paths, horizon, D), dtype=np.float32)

        # Precompute fast spline/linear LUTs for CDF(t_cop) -> invCDF(t_j) and invCDF(norm)
        u_grid = np.linspace(1e-5, 1.0 - 1e-5, 4001)
        x_cop_grid = stats.t.ppf(u_grid, df=nu_cop)
        norm_ppf_grid = stats.norm.ppf(u_grid)
        t_marg_grids = []
        for j in range(D):
            nu_j = self.garch_params_[j]["nu"]
            t_scale = math.sqrt((nu_j - 2.0) / nu_j)
            t_marg_grids.append(stats.t.ppf(u_grid, df=nu_j) * t_scale)

        a, b = self.dcc_a_, self.dcc_b_
        q_bar = self.q_bar_
        eye_d = np.eye(D)[None, :, :]

        for i, t in enumerate(anchor_idx):
            t_prev = int(t) - 1
            v_cur = np.broadcast_to(vars_arr[t_prev], (n_paths, D)).copy()
            e_prev = np.broadcast_to(eps_arr[t_prev], (n_paths, D)).copy()
            y_prev = np.broadcast_to(scaled[t_prev], (n_paths, D)).copy()
            Q_cur = np.broadcast_to(Q_list[t_prev], (n_paths, D, D)).copy()

            for h in range(horizon):
                for j in range(D):
                    gp = self.garch_params_[j]
                    ind = (e_prev[:, j] < 0.0).astype(np.float64)
                    v_next = gp["omega"] + (gp["alpha"] + gp["gamma"] * ind) * (e_prev[:, j] ** 2) + gp["beta"] * v_cur[:, j]
                    v_cur[:, j] = np.clip(v_next, 1e-4, 400.0)

                diag_inv = 1.0 / np.sqrt(np.maximum(np.diagonal(Q_cur, axis1=1, axis2=2), 1e-8))
                R_cur = Q_cur * diag_inv[:, :, None] * diag_inv[:, None, :]
                R_cur = 0.999 * R_cur + 0.001 * eye_d
                L_cur = np.linalg.cholesky(R_cur)

                g_z = rng.normal(size=(n_paths, D, 1))
                corr_z = np.matmul(L_cur, g_z)[:, :, 0]
                chi2_draw = rng.chisquare(df=nu_cop, size=(n_paths, 1))
                mv_t = corr_z * np.sqrt(nu_cop / chi2_draw)

                # Fast monotonic LUT interpolation from Student-t copula draw -> u -> marginal t & normal score
                z_marg = np.empty_like(mv_t)
                norm_sc = np.empty_like(mv_t)
                for j in range(D):
                    u_j = np.interp(mv_t[:, j], x_cop_grid, u_grid)
                    z_marg[:, j] = np.interp(u_j, u_grid, t_marg_grids[j])
                    norm_sc[:, j] = np.interp(u_j, u_grid, norm_ppf_grid)

                e_new = z_marg * np.sqrt(v_cur)
                y_new = np.empty_like(e_new)
                for j in range(D):
                    gp = self.garch_params_[j]
                    y_new[:, j] = gp["const"] + gp["ar1"] * y_prev[:, j] + e_new[:, j]

                out[i, :, h, :] = (y_new / self.scales_[None, :]).astype(np.float32)

                outer = norm_sc[:, :, None] * norm_sc[:, None, :]
                Q_cur = (1.0 - a - b) * q_bar[None, :, :] + a * outer + b * Q_cur
                e_prev = e_new
                y_prev = y_new

        return out
