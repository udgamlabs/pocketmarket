"""Export trained PocketMarket V6 into modular FP16 ONNX (regime_init + 21-day recurrent kernel)
so 63d (3x) and 252d 1-year (12x) rollouts run in <1s in Chrome WebGPU with <5 MB total weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.transformers import float16

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model_v6 import PocketMarketV6
from src.splits import CORE_ASSETS, CORE_MACROS


class V6RegimeInitWrapper(torch.nn.Module):
    def __init__(self, core: PocketMarketV6):
        super().__init__()
        self.core = core

    def forward(
        self,
        state: torch.Tensor,
        shock: torch.Tensor,
        v_fast: torch.Tensor,
        R_fast: torch.Tensor,
        v_slow: torch.Tensor,
        R_slow: torch.Tensor,
        init_v: torch.Tensor,
        init_Q: torch.Tensor,
    ):
        return self.core.encode_init(state, shock, v_fast, R_fast, v_slow, R_slow, init_v, init_Q)


class V6StepBlockWrapper(torch.nn.Module):
    def __init__(self, core: PocketMarketV6, block_horizon: int = 21):
        super().__init__()
        self.core = core
        self.block_horizon = block_horizon

    def forward(
        self,
        drift: torch.Tensor,
        omega: torch.Tensor,
        R_reg: torch.Tensor,
        nu: torch.Tensor,
        cur_v: torch.Tensor,
        cur_e: torch.Tensor,
        cur_y: torch.Tensor,
        cur_Q: torch.Tensor,
        z_gauss: torch.Tensor,
        z_chi: torch.Tensor,
    ):
        return self.core.rollout_block(
            drift, omega, R_reg, nu, cur_v, cur_e, cur_y, cur_Q,
            z_gauss, z_chi, horizon=self.block_horizon, onnx_safe=True,
        )


def _export_fp16(mod: torch.nn.Module, inputs: tuple, in_names: list[str], out_names: list[str], out_fp16: Path) -> float:
    dyn = {k: {0: "batch"} for k in in_names + out_names}
    fp32_tmp = out_fp16.with_suffix(".fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(
            mod, inputs, str(fp32_tmp),
            input_names=in_names, output_names=out_names, dynamic_axes=dyn,
            opset_version=17, dynamo=False,
        )
    m_fp16 = float16.convert_float_to_float16(onnx.load(str(fp32_tmp)), keep_io_types=True)
    onnx.save(m_fp16, str(out_fp16))
    fp32_tmp.unlink(missing_ok=True)
    return out_fp16.stat().st_size / (1024 * 1024)


def export_v6_modular(ckpt_path: Path, out_dir: Path, name: str = "pocketmarket_v6", block_horizon: int = 21):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    stats = ckpt["stats"]
    state_dim = len(stats["cond_mean"])
    d = len(CORE_ASSETS)

    core = PocketMarketV6(
        n_assets=d, state_dim=state_dim, shock_dim=6,
        d_reg=args["d_reg"], init_gjr=ckpt.get("init_gjr"), dropout=0.0,
    )
    core.load_state_dict(ckpt["model_state"])
    core.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    b = 4
    st = torch.randn(b, state_dim)
    sh = torch.zeros(b, 6)
    vf = torch.ones(b, d)
    vs = torch.ones(b, d)
    Rf = torch.eye(d).unsqueeze(0).expand(b, d, d).clone()
    Rs = torch.eye(d).unsqueeze(0).expand(b, d, d).clone()
    iv = torch.ones(b, d)
    ie = torch.zeros(b, d)
    iy = torch.zeros(b, d)
    iQ = torch.eye(d).unsqueeze(0).expand(b, d, d).clone()

    init_mod = V6RegimeInitWrapper(core).eval()
    init_path = out_dir / f"{name}_init_fp16.onnx"
    init_mb = _export_fp16(
        init_mod,
        (st, sh, vf, Rf, vs, Rs, iv, iQ),
        ["state", "shock", "v_fast", "R_fast", "v_slow", "R_slow", "init_v", "init_Q"],
        ["drift", "omega", "R_reg", "nu", "v0", "Q0"],
        init_path,
    )

    with torch.no_grad():
        drift, omega, R_reg, nu, v0, Q0 = init_mod(st, sh, vf, Rf, vs, Rs, iv, iQ)

    zg_blk = torch.randn(b, block_horizon, d)
    zc_blk = torch.randn(b, block_horizon, 1)
    step_mod = V6StepBlockWrapper(core, block_horizon=block_horizon).eval()
    step_path = out_dir / f"{name}_step{block_horizon}_fp16.onnx"
    step_mb = _export_fp16(
        step_mod,
        (drift, omega, R_reg, nu, v0, ie, iy, Q0, zg_blk, zc_blk),
        ["drift", "omega", "R_reg", "nu", "cur_v", "cur_e", "cur_y", "cur_Q", "z_gauss", "z_chi"],
        ["sim_blk", "next_v", "next_e", "next_y", "next_Q"],
        step_path,
    )

    # Verify full 63-day (3 blocks) PyTorch vs modular ONNX FP16 parity
    n_blocks = 3
    zg_full = torch.randn(b, n_blocks * block_horizon, d)
    zc_full = torch.randn(b, n_blocks * block_horizon, 1)
    with torch.no_grad():
        pt_full = core.rollout_paths(
            st, sh, vf, Rf, vs, Rs, iv, ie, iy, iQ,
            horizon=n_blocks * block_horizon, z_gauss=zg_full, z_chi=zc_full, onnx_safe=True,
        ).numpy()

    s_init = ort.InferenceSession(str(init_path), providers=["CPUExecutionProvider"])
    s_step = ort.InferenceSession(str(step_path), providers=["CPUExecutionProvider"])
    od, oo, oR, onu, ov, oQ = s_init.run(None, {
        "state": st.numpy(), "shock": sh.numpy(),
        "v_fast": vf.numpy(), "R_fast": Rf.numpy(), "v_slow": vs.numpy(), "R_slow": Rs.numpy(),
        "init_v": iv.numpy(), "init_Q": iQ.numpy(),
    })
    oe, oy = ie.numpy(), iy.numpy()
    blks = []
    for k in range(n_blocks):
        sb, ov, oe, oy, oQ = s_step.run(None, {
            "drift": od, "omega": oo, "R_reg": oR, "nu": onu,
            "cur_v": ov, "cur_e": oe, "cur_y": oy, "cur_Q": oQ,
            "z_gauss": zg_full[:, k * block_horizon : (k + 1) * block_horizon].numpy(),
            "z_chi": zc_full[:, k * block_horizon : (k + 1) * block_horizon].numpy(),
        })
        blks.append(sb)
    ort_full = np.concatenate(blks, axis=1)
    max_diff = float(np.max(np.abs(pt_full - ort_full)))
    mean_diff = float(np.mean(np.abs(pt_full - ort_full)))
    total_mb = init_mb + step_mb

    meta = {
        "name": name,
        "init_onnx": init_path.name,
        "step_onnx": step_path.name,
        "block_horizon": block_horizon,
        "init_size_mb": round(init_mb, 3),
        "step_size_mb": round(step_mb, 3),
        "total_size_mb": round(total_mb, 3),
        "n_params": sum(p.numel() for p in core.parameters()),
        "assets": CORE_ASSETS,
        "macros": CORE_MACROS,
        "stats": stats,
        "parity_63d_max_abs_diff": max_diff,
        "parity_63d_mean_abs_diff": mean_diff,
    }
    meta_path = out_dir / f"{name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"Exported modular V6: init={init_mb:.2f}MB + step{block_horizon}={step_mb:.2f}MB "
        f"(total={total_mb:.2f}MB, params={meta['n_params']/1e6:.2f}M) | "
        f"63d parity max_diff={max_diff:.5f}, mean_diff={mean_diff:.5f}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, default=str(ROOT / "webgpu_bench" / "models"))
    p.add_argument("--name", type=str, default="pocketmarket_v6")
    p.add_argument("--block-horizon", type=int, default=21)
    args = p.parse_args()
    export_v6_modular(Path(args.ckpt), Path(args.out_dir), args.name, args.block_horizon)


if __name__ == "__main__":
    main()
