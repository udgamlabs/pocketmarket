"""PocketMarket RegimeFlowDiT — Causal Regime-Conditioned Flow-Matching Trajectory Generator.

ONNX/WebGPU-friendly (no unsupported ops: uses explicit MHA + Depthwise Conv1d + AdaLN-Zero).
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExplicitMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, c)
        return self.proj(out)


class RegimeDiTBlock(nn.Module):
    """Hybrid Temporal-Conv + Self-Attention + AdaLN-Zero DiT Block."""

    def __init__(self, d_model: int, n_heads: int, mlp_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        # Local depthwise conv captures sharp day-to-day clustering and leverage
        self.conv_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.conv_pw = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = ExplicitMHA(d_model, n_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_mult, d_model),
        )
        # 9 modulation vectors: (shift, scale, gate) x 3 sub-layers
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 9 * d_model))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        s0, sc0, g0, s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(9, dim=-1)

        # 1. Local temporal depthwise conv
        hc = self.conv_norm(x) * (1.0 + sc0.unsqueeze(1)) + s0.unsqueeze(1)
        hc = self.dw_conv(hc.transpose(1, 2)).transpose(1, 2)
        x = x + g0.unsqueeze(1) * self.conv_pw(F.gelu(hc))

        # 2. Global temporal self-attention across horizon
        ha = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        x = x + g1.unsqueeze(1) * self.attn(ha)

        # 3. Channel MLP
        hm = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.mlp(hm)
        return x


class RegimeFlowDiT(nn.Module):
    """Conditional Flow-Matching DiT for multi-asset trajectories [B, H, D].

    Conditioning inputs:
      - x_t:   [B, H, D] interpolated noisy trajectory at flow time tau
      - tau:   [B, 1] flow time in [0, 1]
      - state: [B, C_state] causal financial & macro state at anchor t-1
      - shock: [B, 6] [is_shock_active, rate_shock, credit_freeze, vix_spike, eq_crash, inflation_surge]
    """

    def __init__(
        self,
        horizon: int = 60,
        n_assets: int = 10,
        state_dim: int = 121,
        shock_dim: int = 6,
        patch: int = 1,
        d_model: int = 256,
        depth: int = 6,
        n_heads: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert horizon % patch == 0
        self.horizon = horizon
        self.n_assets = n_assets
        self.patch = patch
        self.n_tok = horizon // patch
        patch_dim = patch * n_assets

        self.in_proj = nn.Sequential(
            nn.Linear(patch_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_tok, d_model) * 0.02)

        # Sinusoidal time embedding -> MLP
        self.time_freqs = nn.Parameter(
            torch.exp(-math.log(10000.0) * torch.arange(0, 32, dtype=torch.float32) / 32.0),
            requires_grad=False,
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(64, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # State + Shock conditioning encoders
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.shock_mlp = nn.Sequential(
            nn.Linear(shock_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cond_fuse = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [RegimeDiTBlock(d_model, n_heads, mlp_mult=4, dropout=dropout) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, patch_dim)

    def _embed_time(self, tau: torch.Tensor) -> torch.Tensor:
        # tau: [B, 1]
        ang = tau * (2.0 * math.pi) * self.time_freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.time_mlp(emb)

    def forward(
        self,
        x_t: torch.Tensor,
        tau: torch.Tensor,
        state: torch.Tensor,
        shock: torch.Tensor,
    ) -> torch.Tensor:
        b = x_t.shape[0]
        xp = x_t.view(b, self.n_tok, self.patch * self.n_assets)
        h = self.in_proj(xp) + self.pos_emb
        c = self.cond_fuse(self._embed_time(tau) + self.state_mlp(state) + self.shock_mlp(shock))
        for blk in self.blocks:
            h = blk(h, c)
        out = self.out_proj(self.out_norm(h))
        return out.view(b, self.horizon, self.n_assets)


@torch.no_grad()
def sample_flow_euler_heun(
    model: RegimeFlowDiT,
    state: torch.Tensor,
    shock: torch.Tensor,
    n_steps: int = 4,
    prior_nu: float = 0.0,
    method: str = "midpoint",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Integrate dx/dtau = v_theta(x, tau, state, shock) from tau=0 to tau=1."""
    b = state.shape[0]
    device = state.device
    shape = (b, model.horizon, model.n_assets)
    z = torch.randn(shape, device=device, dtype=state.dtype, generator=generator)
    if prior_nu > 2.0:
        # Sample Chi2 on CPU to avoid MPS Gamma/Chi2 fallback overhead
        chi2 = torch.distributions.Chi2(torch.tensor(prior_nu)).sample((b, model.horizon, 1)).to(device=device, dtype=state.dtype)
        scale = math.sqrt((prior_nu - 2.0) / prior_nu)
        x = z * torch.sqrt(prior_nu / chi2) * scale
    else:
        x = z

    dt = 1.0 / n_steps
    for s in range(n_steps):
        t0 = torch.full((b, 1), s * dt, device=device, dtype=state.dtype)
        v0 = model(x, t0, state, shock)
        if method == "midpoint" and s < n_steps:
            t_mid = torch.full((b, 1), (s + 0.5) * dt, device=device, dtype=state.dtype)
            x_mid = x + 0.5 * dt * v0
            v_mid = model(x_mid, t_mid, state, shock)
            x = x + dt * v_mid
        else:
            x = x + dt * v0
    return x
