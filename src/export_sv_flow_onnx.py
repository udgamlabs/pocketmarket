"""Export trained PocketMarket V3 (NeuralRegimeSVFlow) to FP16 ONNX and verify parity."""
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

from src.model_sv_flow import NeuralRegimeSVFlow
from src.splits import CORE_ASSETS, CORE_MACROS


class SVFlowONNXWrapper(torch.nn.Module):
    """ONNX-clean wrapper taking batch inputs (state, shock, init_hf, init_hs, z_gauss, z_chi) -> [B, H, D]."""

    def __init__(self, core: NeuralRegimeSVFlow, horizon: int = 60, nfe_flow: int = 2, use_res_flow: bool = True):
        super().__init__()
        self.core = core
        self.horizon = horizon
        self.nfe_flow = nfe_flow
        self.use_res_flow = use_res_flow

    def forward(
        self,
        state: torch.Tensor,
        shock: torch.Tensor,
        init_hf: torch.Tensor,
        init_hs: torch.Tensor,
        z_gauss: torch.Tensor,
        z_chi: torch.Tensor,
    ) -> torch.Tensor:
        return self.core.rollout_paths(
            state, shock, init_hf, init_hs,
            horizon=self.horizon,
            nfe_flow=self.nfe_flow,
            use_res_flow=self.use_res_flow,
            z_gauss=z_gauss,
            z_chi=z_chi,
        )


def export_sv_flow(ckpt_path: Path, out_dir: Path, name: str = "pocketmarket_svflow", horizon: int = 60) -> Path:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    stats = ckpt["stats"]
    state_dim = len(stats["cond_mean"])
    d = len(CORE_ASSETS)

    core = NeuralRegimeSVFlow(
        n_assets=d,
        state_dim=state_dim,
        shock_dim=6,
        d_reg=args["d_reg"],
        base_chol=ckpt["base_chol"],
        dropout=0.0,
    )
    core.load_state_dict(ckpt["model_state"])
    core.eval()

    use_rf = ckpt.get("use_res_flow", True)
    nfe = args["nfe_flow"] if use_rf else 0
    wrapper = SVFlowONNXWrapper(core, horizon=horizon, nfe_flow=nfe, use_res_flow=use_rf)
    wrapper.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{name}_fp32.onnx"
    fp16_path = out_dir / f"{name}_fp16.onnx"

    b = 4
    st = torch.randn(b, state_dim)
    sh = torch.zeros(b, 6)
    hf = torch.zeros(b, d)
    hs = torch.zeros(b, d)
    zg = torch.randn(b, horizon, d)
    zc = torch.randn(b, horizon, 1)

    with torch.no_grad():
        pt_out = wrapper(st, sh, hf, hs, zg, zc).numpy()
        torch.onnx.export(
            wrapper,
            (st, sh, hf, hs, zg, zc),
            str(fp32_path),
            input_names=["state", "shock", "init_hf", "init_hs", "z_gauss", "z_chi"],
            output_names=["sim_rets"],
            dynamic_axes={
                "state": {0: "batch"},
                "shock": {0: "batch"},
                "init_hf": {0: "batch"},
                "init_hs": {0: "batch"},
                "z_gauss": {0: "batch"},
                "z_chi": {0: "batch"},
                "sim_rets": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

    m_fp32 = onnx.load(str(fp32_path))
    m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True)
    onnx.save(m_fp16, str(fp16_path))
    fp32_path.unlink(missing_ok=True)

    sess = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {
        "state": st.numpy(),
        "shock": sh.numpy(),
        "init_hf": hf.numpy(),
        "init_hs": hs.numpy(),
        "z_gauss": zg.numpy(),
        "z_chi": zc.numpy(),
    })[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    size_mb = fp16_path.stat().st_size / (1024 * 1024)

    meta = {
        "name": name,
        "onnx_file": fp16_path.name,
        "fp16_size_mb": round(size_mb, 3),
        "n_params": sum(p.numel() for p in core.parameters()),
        "horizon": horizon,
        "nfe_flow": nfe,
        "use_res_flow": use_rf,
        "assets": CORE_ASSETS,
        "macros": CORE_MACROS,
        "stats": stats,
        "parity_max_abs_diff": max_diff,
        "parity_mean_abs_diff": mean_diff,
    }
    (out_dir / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Exported {fp16_path} ({size_mb:.2f} MB, params={meta['n_params']/1e6:.2f}M) | parity max_diff={max_diff:.5f}, mean_diff={mean_diff:.5f}")
    return fp16_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, default=str(ROOT / "webgpu_bench" / "models"))
    p.add_argument("--name", type=str, default="pocketmarket_svflow")
    p.add_argument("--horizon", type=int, default=60)
    args = p.parse_args()
    export_sv_flow(Path(args.ckpt), Path(args.out_dir), args.name, args.horizon)


if __name__ == "__main__":
    main()
