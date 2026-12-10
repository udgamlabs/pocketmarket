"""PocketMarket V5: Causal Structural-Anchor Regime-GJR-DCC + Sinh-Arcsinh Skew-t Copula + Tail Flow.

Key improvements over V4:
  1. Causal EWMA(hl=63d) Cholesky & variance anchors (zero leakage) blended with macro- & shock-conditioned
     neural deltas -> captures both slow regime flips (2022 positive equity-bond corr) and acute crashes.
  2. Signed per-asset GJR-GARCH(1,1) warm-started/regularized with exact stationarity (<0.985),
     allowing zero/negative leverage on bonds/FX and strong positive leverage on equities.
  3. Exact Sinh-Arcsinh (Jones & Pewsey 2009) marginal tail/skewness transform using pure Exp/Log/Sqrt ops
     (100% ONNX/WebGPU native, closed-form MLE Jacobian, per-asset kurtosis & crash asymmetry).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_causal_ewma_anchors(norm_rets: np.ndarray, halflife: float = 63.0) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal EWMA variance [T, D] and correlation Cholesky [T, D, D] after observing day t."""
    T, D = norm_rets.shape
    lam = 0.5 ** (1.0 / halflife)
    cov = np.eye(D, dtype=np.float64)
    v_out = np.ones((T, D), dtype=np.float32)
    L_out = np.zeros((T, D, D), dtype=np.float32)
    eye = np.eye(D, dtype=np.float64)

    for t in range(T):
        r = norm_rets[t].astype(np.float64)
        # Mild Huber cap on single-day outer update so 1 extreme outlier doesn't corrupt 63d correlation
        r_cap = np.clip(r, -5.0, 5.0)
        cov = lam * cov + (1.0 - lam) * np.outer(r_cap, r_cap)
        diag = np.maximum(np.diag(cov), 1e-4)
        v_out[t] = np.clip(diag, 0.05, 16.0).astype(np.float32)
        d_inv = 1.0 / np.sqrt(diag)
        corr = (cov * d_inv[:, None]) * d_inv[None, :]
        corr = 0.98 * corr + 0.02 * eye
        L_out[t] = np.linalg.cholesky(corr).astype(np.float32)
    return v_out, L_out


class ResMLP(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PocketMarketV5(nn.Module):
    """Macro- & Shock-Conditioned Causal Regime-GJR-DCC + Sinh-Arcsinh Skew-t Copula Model."""

    def __init__(
        self,
        n_assets: int = 10,
        state_dim: int = 121,
        shock_dim: int = 6,
        d_reg: int = 384,
        init_gjr: dict | None = None,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.d_reg = d_reg

        self.state_in = nn.Sequential(nn.Linear(state_dim, d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.shock_in = nn.Sequential(nn.Linear(shock_dim, d_reg), nn.SiLU(), nn.Linear(d_reg, d_reg))
        self.encoder = nn.Sequential(
            ResMLP(d_reg, dropout=dropout),
            ResMLP(d_reg, dropout=dropout),
            nn.LayerNorm(d_reg),
        )

        # Signed GJR-GARCH(1,1) parameters per asset
        if init_gjr is not None:
            self.alpha_raw = nn.Parameter(torch.tensor(init_gjr["alpha_raw"], dtype=torch.float32))
            self.gamma_param = nn.Parameter(torch.tensor(init_gjr["gamma_param"], dtype=torch.float32))
            self.beta_raw = nn.Parameter(torch.tensor(init_gjr["beta_raw"], dtype=torch.float32))
            self.ar1_raw = nn.Parameter(torch.tensor(init_gjr["ar1_raw"], dtype=torch.float32))
        else:
            self.alpha_raw = nn.Parameter(torch.full((n_assets,), -3.0))
            self.gamma_param = nn.Parameter(torch.zeros(n_assets))
            self.beta_raw = nn.Parameter(torch.full((n_assets,), 2.0))
            self.ar1_raw = nn.Parameter(torch.zeros(n_assets))

        # DCC(1,1) parameters: init a ~ 0.02, b ~ 0.96
        self.dcc_logits = nn.Parameter(torch.tensor([-3.5, 3.0, -3.5]))
        # Copula Student-t df
        self.nu_base_logit = nn.Parameter(torch.tensor(0.0))  # ~12

        # Sinh-Arcsinh marginal shape (delta > 0, skew eps) per asset
        self.sas_log_delta = nn.Parameter(torch.zeros(n_assets))  # exp(0) = 1.0
        self.sas_skew = nn.Parameter(torch.zeros(n_assets))       # 0.0 = symmetric

        # Regime modulation heads around causal EWMA anchors
        self.head_drift = nn.Linear(d_reg, n_assets)
        self.head_v_log_mult = nn.Linear(d_reg, n_assets)  # modulates v_target relative to causal EWMA var
        self.head_nu_delta = nn.Linear(d_reg, 1)
        self.head_anchor_mix = nn.Linear(d_reg, 1)         # blend weight between causal anchor & shock target

        tril_idx = torch.tril_indices(n_assets, n_assets)
        self.register_buffer("tril_r", tril_idx[0])
        self.register_buffer("tril_c", tril_idx[1])
        self.n_tril = (n_assets * (n_assets + 1)) // 2
        self.head_chol_delta = nn.Linear(d_reg, self.n_tril)

        for hd in (self.head_drift, self.head_v_log_mult, self.head_nu_delta, self.head_chol_delta, self.head_anchor_mix):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

    def gjr_params(self):
        alpha = F.softplus(self.alpha_raw) * 0.25         # >= 0
        gamma = 0.35 * torch.tanh(self.gamma_param)       # signed [-0.35, +0.35]
        beta = torch.sigmoid(self.beta_raw) * 0.98
        # Enforce strict stationarity alpha + 0.5 * max(0, gamma) + beta <= 0.985
        pers_raw = alpha + 0.5 * F.relu(gamma) + beta
        scale = torch.clamp(0.985 / (pers_raw + 1e-8), max=1.0)
        alpha = alpha * scale
        gamma = gamma * scale
        beta = beta * scale
        persist = alpha + 0.5 * gamma + beta
        ar1 = 0.20 * torch.tanh(self.ar1_raw)
        dcc_w = torch.softmax(self.dcc_logits, dim=-1) * 0.988
        dcc_a, dcc_b = dcc_w[0], dcc_w[1]
        delta = torch.exp(torch.clamp(self.sas_log_delta, -0.5, 0.5))
        skew = 0.35 * torch.tanh(self.sas_skew)
        return alpha, gamma, beta, persist, ar1, dcc_a, dcc_b, delta, skew

    def encode_regime(self, state: torch.Tensor, shock: torch.Tensor, anchor_v: torch.Tensor, anchor_L: torch.Tensor) -> dict:
        z = self.encoder(self.state_in(state) + self.shock_in(shock))
        b = state.shape[0]
        d = self.n_assets

        drift = 0.0025 * torch.tanh(self.head_drift(z))
        # Target variance anchored to causal EWMA63 variance with bounded macro/shock multiplier
        v_target = torch.clamp(anchor_v * torch.exp(0.9 * torch.tanh(self.head_v_log_mult(z))), 0.04, 25.0)

        # Anchor L + macro/shock Cholesky perturbation
        delta_tril = 0.35 * torch.tanh(self.head_chol_delta(z))
        M = anchor_L.clone()
        M[:, self.tril_r, self.tril_c] = M[:, self.tril_r, self.tril_c] + delta_tril
        diag_idx = torch.arange(d, device=state.device)
        M[:, diag_idx, diag_idx] = torch.clamp(M[:, diag_idx, diag_idx], min=0.10)
        row_norm = torch.sqrt(torch.sum(M * M, dim=-1, keepdim=True) + 1e-8)
        L_reg = M / row_norm
        R_reg = torch.bmm(L_reg, L_reg.transpose(1, 2))

        nu_cop = 4.5 + 16.0 * torch.sigmoid(self.nu_base_logit + 2.0 * torch.tanh(self.head_nu_delta(z)))

        return {
            "z_reg": z,
            "drift": drift,
            "v_target": v_target,
            "L_reg": L_reg,
            "R_reg": R_reg,
            "nu_cop": nu_cop,
        }

    @staticmethod
    def _asinh(x: torch.Tensor) -> torch.Tensor:
        return torch.log(x + torch.sqrt(x * x + 1.0) + 1e-9) if False else torch.sign(x) * torch.log(torch.abs(x) + torch.sqrt(x * x + 1.0))

    @staticmethod
    def _sinh(x: torch.Tensor) -> torch.Tensor:
        x_c = torch.clamp(x, -6.0, 6.0)
        return 0.5 * (torch.exp(x_c) - torch.exp(-x_c))

    @staticmethod
    def _cosh(x: torch.Tensor) -> torch.Tensor:
        x_c = torch.clamp(x, -6.0, 6.0)
        return 0.5 * (torch.exp(x_c) + torch.exp(-x_c))

    @staticmethod
    def _chol_batched(R: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        if not onnx_safe and R.device.type in ("cpu", "cuda"):
            return torch.linalg.cholesky(R)
        b, d, _ = R.shape
        rows = []
        zeros_col = torch.zeros((b,), device=R.device, dtype=R.dtype)
        for i in range(d):
            cols = []
            for j in range(d):
                if j > i:
                    cols.append(zeros_col)
                elif j < i:
                    s = R[:, i, j]
                    if j > 0:
                        li = torch.stack(cols[:j], dim=-1)
                        lj = torch.stack([rows[j][:, k] for k in range(j)], dim=-1)
                        s = s - torch.sum(li * lj, dim=-1)
                    cols.append(s / (rows[j][:, j] + 1e-6))
                else:
                    s = R[:, i, i]
                    if i > 0:
                        li = torch.stack(cols[:i], dim=-1)
                        s = s - torch.sum(li * li, dim=-1)
                    cols.append(torch.sqrt(torch.clamp(s, min=1e-5)))
            rows.append(torch.stack(cols, dim=-1))
        return torch.stack(rows, dim=1)

    @staticmethod
    def _solve_lower_tri(L: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        if L.device.type in ("cpu", "cuda"):
            return torch.linalg.solve_triangular(L, rhs.unsqueeze(-1), upper=False).squeeze(-1)
        d = L.shape[-1]
        cols = []
        for k in range(d):
            val = rhs[:, k]
            if k > 0:
                prev = torch.stack(cols, dim=-1)
                val = val - torch.sum(L[:, k, :k] * prev, dim=-1)
            cols.append(val / (L[:, k, k] + 1e-6))
        return torch.stack(cols, dim=-1)

    def sequence_nll(
        self,
        rets_seq: torch.Tensor,
        states_seq: torch.Tensor,
        shocks_seq: torch.Tensor,
        av_seq: torch.Tensor,
        aL_seq: torch.Tensor,
        warmup_steps: int = 60,
    ) -> torch.Tensor:
        """Exact causal GJR-GARCH + Macro-DCC + Sinh-Arcsinh Student-t log-likelihood over [B, T, D]."""
        b, t_len, d = rets_seq.shape
        device, dtype = rets_seq.device, rets_seq.dtype
        alpha, gamma, beta, persist, ar1, dcc_a, dcc_b, delta, skew = self.gjr_params()

        reg = self.encode_regime(
            states_seq.reshape(b * t_len, -1),
            shocks_seq.reshape(b * t_len, -1),
            av_seq.reshape(b * t_len, d),
            aL_seq.reshape(b * t_len, d, d),
        )
        drift_all = reg["drift"].view(b, t_len, d)
        vtarg_all = reg["v_target"].view(b, t_len, d)
        R_reg_all = reg["R_reg"].view(b, t_len, d, d)
        nu_all = reg["nu_cop"].view(b, t_len)

        v_cur = av_seq[:, 0, :].clone()
        Q_cur = R_reg_all[:, 0, :, :].clone()
        e_prev = torch.zeros((b, d), device=device, dtype=dtype)
        y_prev = torch.zeros((b, d), device=device, dtype=dtype)

        nll_sum = 0.0
        count = 0
        eye_d = torch.eye(d, device=device, dtype=dtype).unsqueeze(0)

        for t in range(t_len):
            if t > 0:
                ind = (e_prev < 0.0).to(dtype)
                omega_t = torch.clamp(1.0 - persist, min=0.01) * vtarg_all[:, t, :]
                v_cur = torch.clamp(omega_t + (alpha + gamma * ind) * (e_prev ** 2) + beta * v_cur, 1e-4, 64.0)

            sig = torch.sqrt(v_cur)
            mu_t = drift_all[:, t, :] + ar1 * y_prev
            e_t = rets_seq[:, t, :] - mu_t
            y_std = torch.clamp(e_t / (sig + 1e-6), -12.0, 12.0)

            # Sinh-Arcsinh forward map y_std -> z_sas (unit variance Student-t copula variable)
            arg = delta.unsqueeze(0) * self._asinh(y_std) + skew.unsqueeze(0)
            z_sas = self._sinh(arg)
            log_jac_sas = torch.sum(
                torch.log(delta.unsqueeze(0)) + torch.log(self._cosh(arg) + 1e-8) - 0.5 * torch.log1p(y_std * y_std),
                dim=-1,
            )

            d_inv = 1.0 / torch.sqrt(torch.clamp(torch.diagonal(Q_cur, dim1=1, dim2=2), min=1e-6))
            R_t = Q_cur * d_inv.unsqueeze(2) * d_inv.unsqueeze(1)
            R_t = 0.998 * R_t + 0.002 * eye_d

            if t >= warmup_steps:
                nu = nu_all[:, t]
                L_t = self._chol_batched(R_t, onnx_safe=False)
                logdet_L = torch.sum(torch.log(torch.diagonal(L_t, dim1=1, dim2=2) + 1e-8), dim=-1)
                c_mv = torch.lgamma(0.5 * (nu + d)) - torch.lgamma(0.5 * nu) - 0.5 * d * torch.log(nu * math.pi)
                t_sc = torch.sqrt((nu - 2.0) / nu).unsqueeze(-1)
                w = self._solve_lower_tri(L_t, z_sas / t_sc)
                quad = torch.sum(w * w, dim=-1)
                ll_t = (
                    c_mv - logdet_L - d * torch.log(t_sc.squeeze(-1))
                    - 0.5 * (nu + d) * torch.log1p(quad / nu)
                    + log_jac_sas - torch.sum(torch.log(sig), dim=-1)
                )
                nll_sum = nll_sum - ll_t.mean()
                count += 1

            z_cap = torch.clamp(z_sas, -8.0, 8.0)
            z_outer = torch.bmm(z_cap.unsqueeze(2), z_cap.unsqueeze(1))
            Q_cur = (1.0 - dcc_a - dcc_b) * R_reg_all[:, t, :, :] + dcc_a * z_outer + dcc_b * Q_cur
            e_prev = e_t
            y_prev = rets_seq[:, t, :]

        return nll_sum / float(max(1, count))

    @torch.no_grad()
    def filter_causal_series(
        self,
        full_rets: torch.Tensor,
        full_states: torch.Tensor,
        full_zeros_shock: torch.Tensor,
        full_av: torch.Tensor,
        full_aL: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, D = full_rets.shape
        device, dtype = full_rets.device, full_rets.dtype
        alpha, gamma, beta, persist, ar1, dcc_a, dcc_b, delta, skew = self.gjr_params()

        reg = self.encode_regime(full_states, full_zeros_shock, full_av, full_aL)
        drift_all = reg["drift"]
        vtarg_all = reg["v_target"]
        R_reg_all = reg["R_reg"]

        v_out = torch.zeros((T, D), device=device, dtype=dtype)
        e_out = torch.zeros((T, D), device=device, dtype=dtype)
        Q_out = torch.zeros((T, D, D), device=device, dtype=dtype)

        v_cur = full_av[0].clone()
        Q_cur = R_reg_all[0].clone()
        e_prev = torch.zeros((D,), device=device, dtype=dtype)
        y_prev = torch.zeros((D,), device=device, dtype=dtype)

        for t in range(T):
            if t > 0:
                ind = (e_prev < 0.0).to(dtype)
                omega_t = torch.clamp(1.0 - persist, min=0.01) * vtarg_all[t]
                v_cur = torch.clamp(omega_t + (alpha + gamma * ind) * (e_prev ** 2) + beta * v_cur, 1e-4, 64.0)
            sig = torch.sqrt(v_cur)
            e_t = full_rets[t] - (drift_all[t] + ar1 * y_prev)
            y_std = torch.clamp(e_t / (sig + 1e-6), -12.0, 12.0)
            z_sas = torch.clamp(self._sinh(delta * self._asinh(y_std) + skew), -8.0, 8.0)
            Q_cur = (1.0 - dcc_a - dcc_b) * R_reg_all[t] + dcc_a * torch.outer(z_sas, z_sas) + dcc_b * Q_cur

            v_out[t] = v_cur
            e_out[t] = e_t
            Q_out[t] = Q_cur
            e_prev = e_t
            y_prev = full_rets[t]

        return v_out, e_out, Q_out

    def rollout_paths(
        self,
        state: torch.Tensor,
        shock: torch.Tensor,
        anchor_v: torch.Tensor,
        anchor_L: torch.Tensor,
        init_v: torch.Tensor,
        init_e: torch.Tensor,
        init_y: torch.Tensor,
        init_Q: torch.Tensor,
        horizon: int = 60,
        z_gauss: torch.Tensor | None = None,
        z_chi: torch.Tensor | None = None,
        onnx_safe: bool = False,
    ) -> torch.Tensor:
        """ONNX/WebGPU-native forward rollout of [B, H, D] multi-asset paths."""
        b = state.shape[0]
        d = self.n_assets
        device, dtype = state.device, state.dtype
        alpha, gamma, beta, persist, ar1, dcc_a, dcc_b, delta, skew = self.gjr_params()

        reg = self.encode_regime(state, shock, anchor_v, anchor_L)
        drift = reg["drift"]
        v_targ = reg["v_target"]
        R_reg = reg["R_reg"]
        nu = reg["nu_cop"].view(b, 1, 1)

        if z_gauss is None:
            z_gauss = torch.randn((b, horizon, d), device=device, dtype=dtype)
        if z_chi is None:
            z_chi = torch.randn((b, horizon, 1), device=device, dtype=dtype)

        w_h = torch.clamp(1.0 - 2.0 / (9.0 * nu) + z_chi * torch.sqrt(2.0 / (9.0 * nu)), min=0.25)
        chi_ratio = w_h ** 3
        t_unit_scale = torch.sqrt((nu - 2.0) / nu)

        v_cur = init_v.clone()
        e_prev = init_e.clone()
        y_prev = init_y.clone()
        Q_cur = init_Q.clone()
        eye_d = torch.eye(d, device=device, dtype=dtype).unsqueeze(0)
        omega = torch.clamp(1.0 - persist, min=0.01).unsqueeze(0) * v_targ

        outs = []
        inv_delta = 1.0 / (delta.unsqueeze(0) + 1e-6)
        for t in range(horizon):
            ind = (e_prev < 0.0).to(dtype)
            v_cur = torch.clamp(omega + (alpha + gamma * ind) * (e_prev ** 2) + beta * v_cur, 1e-4, 64.0)
            sig = torch.sqrt(v_cur)

            d_inv = 1.0 / torch.sqrt(torch.clamp(torch.diagonal(Q_cur, dim1=1, dim2=2), min=1e-6))
            R_t = Q_cur * d_inv.unsqueeze(2) * d_inv.unsqueeze(1)
            R_t = 0.998 * R_t + 0.002 * eye_d
            L_t = self._chol_batched(R_t, onnx_safe=onnx_safe)

            corr_g = torch.bmm(L_t, z_gauss[:, t, :].unsqueeze(-1)).squeeze(-1)
            z_sas = torch.clamp(corr_g * (t_unit_scale.squeeze(-1) / torch.sqrt(chi_ratio[:, t, :] + 1e-6)), -10.0, 10.0)

            # Inverse Sinh-Arcsinh map z_sas -> y_std (adds exact asset kurtosis & left-tail crash skew!)
            y_std = torch.clamp(self._sinh((self._asinh(z_sas) - skew.unsqueeze(0)) * inv_delta), -12.0, 12.0)
            e_new = sig * y_std
            y_new = drift + ar1 * y_prev + e_new
            outs.append(y_new)

            z_cap = torch.clamp(z_sas, -8.0, 8.0)
            z_outer = torch.bmm(z_cap.unsqueeze(2), z_cap.unsqueeze(1))
            Q_cur = (1.0 - dcc_a - dcc_b) * R_reg + dcc_a * z_outer + dcc_b * Q_cur
            e_prev = e_new
            y_prev = y_new

        return torch.stack(outs, dim=1)
