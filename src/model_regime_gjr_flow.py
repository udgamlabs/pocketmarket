"""PocketMarket V4: Neural Regime-GJR-DCC + Residual Copula Flow.

Combines:
  1. Macro- & Shock-Conditioned Neural Regime Encoder -> target volatility omega_reg,
     SPD target correlation matrix R_reg = L_reg @ L_reg^T, tail df nu_reg, drift mu_reg.
  2. Exact covariance-stationary GJR-GARCH(1,1) volatility recursion (alpha + 0.5*gamma + beta < 0.985)
     with quadratic shock sensitivity & asymmetric leverage.
  3. Dynamic Conditional Correlation Q_t = (1-a-b) R_reg + a z z^T + b Q_{t-1} anchored to R_reg(macro).
  4. Residual Conditional Tail-Contagion Flow (NFE=2..4) trained via Stage 2 Multi-Horizon Energy Score.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResMLP(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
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


class ResidualTailFlow(nn.Module):
    """Conditional multi-asset residual flow capturing non-elliptical crash co-skewness."""

    def __init__(self, n_assets: int, d_reg: int, hidden: int = 256, depth: int = 3):
        super().__init__()
        self.time_freqs = nn.Parameter(
            torch.exp(-math.log(1000.0) * torch.arange(0, 16, dtype=torch.float32) / 16.0),
            requires_grad=False,
        )
        in_dim = n_assets + 32 + d_reg + n_assets
        layers = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, n_assets))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, z_tau: torch.Tensor, tau: torch.Tensor, z_reg: torch.Tensor, log_sig: torch.Tensor) -> torch.Tensor:
        b, h, d = z_tau.shape
        ang = tau * (2.0 * math.pi) * self.time_freqs.unsqueeze(0) * 50.0
        t_emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).unsqueeze(1).expand(b, h, -1)
        zr = z_reg.unsqueeze(1).expand(b, h, -1)
        return self.scale * torch.tanh(self.net(torch.cat([z_tau, t_emb, zr, log_sig], dim=-1)) * 0.5) * 2.0


class NeuralRegimeGJRDCC(nn.Module):
    """Macro- & Shock-Conditioned GJR-GARCH + DCC + Residual Tail Flow."""

    def __init__(
        self,
        n_assets: int = 10,
        state_dim: int = 121,
        shock_dim: int = 6,
        d_reg: int = 384,
        base_chol: torch.Tensor | None = None,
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

        # GJR-GARCH(1,1) dynamics initialized to realistic financial priors
        # softmax([beta_raw, alpha_raw, half_gamma_raw]) * persist
        self.persist_logit = nn.Parameter(torch.full((n_assets,), 1.8))  # 0.88 + 0.105*sig(1.8) ~ 0.970
        self.share_logits = nn.Parameter(
            torch.tensor([[2.2, -0.8, 0.2]]).repeat(n_assets, 1)  # ~85% beta, ~4% alpha, ~16% gamma (0.5*gamma=8%)
        )
        self.base_log_var = nn.Parameter(torch.zeros(n_assets))
        self.ar1_raw = nn.Parameter(torch.zeros(n_assets))

        # DCC(1,1) persistence (a, b) with a + b < 0.985
        self.dcc_logits = nn.Parameter(torch.tensor([-3.5, 3.0, -3.5]))  # softmax -> a ~ 0.02, b ~ 0.96, rest ~ 0.02

        # Regime modulation heads
        self.head_drift = nn.Linear(d_reg, n_assets)
        self.head_v_target = nn.Linear(d_reg, n_assets)
        self.head_nu = nn.Linear(d_reg, 1)

        # SPD Cholesky correlation target R_reg = L_reg @ L_reg^T
        if base_chol is None:
            base_chol = torch.eye(n_assets)
        self.register_buffer("base_chol", base_chol.clone())
        tril_idx = torch.tril_indices(n_assets, n_assets)
        self.register_buffer("tril_r", tril_idx[0])
        self.register_buffer("tril_c", tril_idx[1])
        self.n_tril = (n_assets * (n_assets + 1)) // 2
        self.head_chol = nn.Linear(d_reg, self.n_tril)

        for hd in (self.head_drift, self.head_v_target, self.head_chol, self.head_nu):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

        self.res_flow = ResidualTailFlow(n_assets, d_reg, hidden=256, depth=3)

    def gjr_params(self):
        persist = 0.88 + 0.105 * torch.sigmoid(self.persist_logit)  # [D] < 0.985
        shares = torch.softmax(self.share_logits, dim=-1)           # [D, 3]
        beta = persist * shares[:, 0]
        alpha = persist * shares[:, 1]
        gamma = 2.0 * persist * shares[:, 2]  # so alpha + 0.5*gamma + beta == persist < 0.985!
        ar1 = 0.25 * torch.tanh(self.ar1_raw)
        dcc_w = torch.softmax(self.dcc_logits, dim=-1) * 0.988
        dcc_a, dcc_b = dcc_w[0], dcc_w[1]
        return alpha, gamma, beta, persist, ar1, dcc_a, dcc_b

    def encode_regime(self, state: torch.Tensor, shock: torch.Tensor) -> dict:
        z = self.encoder(self.state_in(state) + self.shock_in(shock))
        b = state.shape[0]
        d = self.n_assets

        drift = 0.003 * torch.tanh(self.head_drift(z))
        # Target unconditional variance around exp(base_log_var + delta)
        v_target = torch.exp(torch.clamp(self.base_log_var.unsqueeze(0) + 1.8 * torch.tanh(self.head_v_target(z)), -3.0, 3.0))

        # Construct SPD lower-triangular L_reg initialized strictly at base_chol when delta_tril == 0
        delta_tril = 0.50 * torch.tanh(self.head_chol(z))
        M = self.base_chol.unsqueeze(0).expand(b, d, d).clone()
        M[:, self.tril_r, self.tril_c] = M[:, self.tril_r, self.tril_c] + delta_tril
        # Keep positive diagonal without distorting base_chol
        diag_idx = torch.arange(d, device=state.device)
        M[:, diag_idx, diag_idx] = torch.clamp(M[:, diag_idx, diag_idx], min=0.10)
        row_norm = torch.sqrt(torch.sum(M * M, dim=-1, keepdim=True) + 1e-8)
        L_reg = M / row_norm
        R_reg = torch.bmm(L_reg, L_reg.transpose(1, 2))

        nu_cop = 4.5 + 16.0 * torch.sigmoid(self.head_nu(z))  # [B, 1] init ~ 12.5 -> smooth Student-t

        return {
            "z_reg": z,
            "drift": drift,
            "v_target": v_target,
            "L_reg": L_reg,
            "R_reg": R_reg,
            "nu_cop": nu_cop,
        }

    @staticmethod
    def _chol_batched(R: torch.Tensor, onnx_safe: bool = False) -> torch.Tensor:
        """Differentiable Cholesky for [B, D, D]; fast LAPACK/CUDA during training, elementwise for ONNX/WebGPU."""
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
        warmup_steps: int = 60,
    ) -> torch.Tensor:
        """Exact causal GJR-GARCH + Macro-DCC Student-t log-likelihood over contiguous chunk [B, T, D].

        Note: states_seq is [B, T, C] (causal macro state at t-1 for step t!) and shocks_seq [B, T, 6].
        """
        b, t_len, d = rets_seq.shape
        device, dtype = rets_seq.device, rets_seq.dtype
        alpha, gamma, beta, persist, ar1, dcc_a, dcc_b = self.gjr_params()

        # Encode all steps in parallel [B*T, ...]
        reg = self.encode_regime(states_seq.reshape(b * t_len, -1), shocks_seq.reshape(b * t_len, -1))
        drift_all = reg["drift"].view(b, t_len, d)
        vtarg_all = reg["v_target"].view(b, t_len, d)
        R_reg_all = reg["R_reg"].view(b, t_len, d, d)
        nu_all = reg["nu_cop"].view(b, t_len)

        v_cur = vtarg_all[:, 0, :].clone()
        Q_cur = R_reg_all[:, 0, :, :].clone()
        e_prev = torch.zeros((b, d), device=device, dtype=dtype)
        y_prev = torch.zeros((b, d), device=device, dtype=dtype)

        nll_sum = 0.0
        count = 0
        eye_d = torch.eye(d, device=device, dtype=dtype).unsqueeze(0)

        for t in range(t_len):
            if t > 0:
                ind = (e_prev < 0.0).to(dtype)
                omega_t = (1.0 - persist) * vtarg_all[:, t, :]
                v_cur = torch.clamp(omega_t + (alpha + gamma * ind) * (e_prev ** 2) + beta * v_cur, 1e-4, 64.0)

            sig = torch.sqrt(v_cur)
            mu_t = drift_all[:, t, :] + ar1 * y_prev
            e_t = rets_seq[:, t, :] - mu_t
            z_t = torch.clamp(e_t / (sig + 1e-6), -12.0, 12.0)

            # Current correlation matrix R_t from Q_cur
            d_inv = 1.0 / torch.sqrt(torch.clamp(torch.diagonal(Q_cur, dim1=1, dim2=2), min=1e-6))
            R_t = Q_cur * d_inv.unsqueeze(2) * d_inv.unsqueeze(1)
            R_t = 0.998 * R_t + 0.002 * eye_d

            if t >= warmup_steps:
                nu = nu_all[:, t]
                L_t = self._chol_batched(R_t, onnx_safe=False)
                logdet_L = torch.sum(torch.log(torch.diagonal(L_t, dim1=1, dim2=2) + 1e-8), dim=-1)
                c_mv = torch.lgamma(0.5 * (nu + d)) - torch.lgamma(0.5 * nu) - 0.5 * d * torch.log(nu * math.pi)
                # Standard Student-t(nu) has Var = nu/(nu-2); scale z_t into Student-t scale or evaluate directly:
                # wait: z_t is in unit-variance if e_t / sig has Var=1; so if eps ~ t_nu * sqrt((nu-2)/nu), then
                # eps_unscaled = z_t / sqrt((nu-2)/nu), Jacobian -sum log sqrt((nu-2)/nu)!
                t_sc = torch.sqrt((nu - 2.0) / nu).unsqueeze(-1)
                w = self._solve_lower_tri(L_t, z_t / t_sc)
                quad = torch.sum(w * w, dim=-1)
                ll_t = c_mv - logdet_L - d * torch.log(t_sc.squeeze(-1)) - 0.5 * (nu + d) * torch.log1p(quad / nu) - torch.sum(torch.log(sig), dim=-1)
                nll_sum = nll_sum - ll_t.mean()
                count += 1

            # Update DCC Q_cur anchored to macro-conditioned R_reg_all[:, t]
            # Rescale z_t slightly to approximate unit-cov normal score
            z_outer = torch.bmm(z_t.unsqueeze(2), z_t.unsqueeze(1))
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact step-by-step causal filter over [T, D]. Returns (v_series, e_series, Q_series)."""
        T, D = full_rets.shape
        device, dtype = full_rets.device, full_rets.dtype
        alpha, gamma, beta, persist, ar1, dcc_a, dcc_b = self.gjr_params()

        reg = self.encode_regime(full_states, full_zeros_shock)
        drift_all = reg["drift"]
        vtarg_all = reg["v_target"]
        R_reg_all = reg["R_reg"]

        v_out = torch.zeros((T, D), device=device, dtype=dtype)
        e_out = torch.zeros((T, D), device=device, dtype=dtype)
        Q_out = torch.zeros((T, D, D), device=device, dtype=dtype)

        v_cur = vtarg_all[0].clone()
        Q_cur = R_reg_all[0].clone()
        e_prev = torch.zeros((D,), device=device, dtype=dtype)
        y_prev = torch.zeros((D,), device=device, dtype=dtype)

        for t in range(T):
            if t > 0:
                ind = (e_prev < 0.0).to(dtype)
                omega_t = (1.0 - persist) * vtarg_all[t]
                v_cur = torch.clamp(omega_t + (alpha + gamma * ind) * (e_prev ** 2) + beta * v_cur, 1e-4, 64.0)
            sig = torch.sqrt(v_cur)
            e_t = full_rets[t] - (drift_all[t] + ar1 * y_prev)
            z_t = torch.clamp(e_t / (sig + 1e-6), -12.0, 12.0)
            Q_cur = (1.0 - dcc_a - dcc_b) * R_reg_all[t] + dcc_a * torch.outer(z_t, z_t) + dcc_b * Q_cur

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
        init_v: torch.Tensor,
        init_e: torch.Tensor,
        init_y: torch.Tensor,
        init_Q: torch.Tensor,
        horizon: int = 60,
        nfe_flow: int = 2,
        use_res_flow: bool = True,
        z_gauss: torch.Tensor | None = None,
        z_chi: torch.Tensor | None = None,
        onnx_safe: bool = False,
    ) -> torch.Tensor:
        """Differentiable & ONNX/WebGPU-native rollout of [B, H, D] multi-asset paths."""
        b = state.shape[0]
        d = self.n_assets
        device, dtype = state.device, state.dtype
        alpha, gamma, beta, persist, ar1, dcc_a, dcc_b = self.gjr_params()

        reg = self.encode_regime(state, shock)
        drift = reg["drift"]
        v_targ = reg["v_target"]
        R_reg = reg["R_reg"]
        nu = reg["nu_cop"].view(b, 1, 1)

        if z_gauss is None:
            z_gauss = torch.randn((b, horizon, d), device=device, dtype=dtype)
        if z_chi is None:
            z_chi = torch.randn((b, horizon, 1), device=device, dtype=dtype)

        # Wilson-Hilferty Chi2(nu)/nu -> Student-t scale adjusted to exact unit marginal variance sqrt((nu-2)/nu)
        w_h = torch.clamp(1.0 - 2.0 / (9.0 * nu) + z_chi * torch.sqrt(2.0 / (9.0 * nu)), min=0.25)
        chi_ratio = w_h ** 3
        t_unit_scale = torch.sqrt((nu - 2.0) / nu)

        v_cur = init_v.clone()
        e_prev = init_e.clone()
        y_prev = init_y.clone()
        Q_cur = init_Q.clone()
        eye_d = torch.eye(d, device=device, dtype=dtype).unsqueeze(0)
        omega = (1.0 - persist).unsqueeze(0) * v_targ

        outs = []
        z_all = []
        ls_all = []
        for t in range(horizon):
            ind = (e_prev < 0.0).to(dtype)
            v_cur = torch.clamp(omega + (alpha + gamma * ind) * (e_prev ** 2) + beta * v_cur, 1e-4, 64.0)
            sig = torch.sqrt(v_cur)
            ls_all.append(torch.log(sig))

            d_inv = 1.0 / torch.sqrt(torch.clamp(torch.diagonal(Q_cur, dim1=1, dim2=2), min=1e-6))
            R_t = Q_cur * d_inv.unsqueeze(2) * d_inv.unsqueeze(1)
            R_t = 0.998 * R_t + 0.002 * eye_d
            L_t = self._chol_batched(R_t, onnx_safe=onnx_safe)

            # Correlated unit-variance Student-t draw
            corr_g = torch.bmm(L_t, z_gauss[:, t, :].unsqueeze(-1)).squeeze(-1)
            z_t = torch.clamp(corr_g * (t_unit_scale.squeeze(-1) / torch.sqrt(chi_ratio[:, t, :] + 1e-6)), -12.0, 12.0)
            z_all.append(z_t)

            e_new = sig * z_t
            y_new = drift + ar1 * y_prev + e_new
            outs.append(y_new)

            z_outer = torch.bmm(z_t.unsqueeze(2), z_t.unsqueeze(1))
            Q_cur = (1.0 - dcc_a - dcc_b) * R_reg + dcc_a * z_outer + dcc_b * Q_cur
            e_prev = e_new
            y_prev = y_new

        if use_res_flow and nfe_flow > 0:
            z_seq = torch.stack(z_all, dim=1)
            ls_seq = torch.stack(ls_all, dim=1)
            z_cur = z_seq
            dt = 1.0 / nfe_flow
            for s in range(nfe_flow):
                t_s = torch.full((b, 1), s * dt, device=device, dtype=dtype)
                z_cur = z_cur + dt * self.res_flow(z_cur, t_s, reg["z_reg"], ls_seq)
            # Re-integrate refined innovations with same vol & AR path cleanly
            sig_seq = torch.exp(ls_seq)
            return drift.unsqueeze(1) + ar1.view(1, 1, d) * torch.cat([init_y.unsqueeze(1), torch.stack(outs[:-1], dim=1)], dim=1) + sig_seq * z_cur

        return torch.stack(outs, dim=1)
