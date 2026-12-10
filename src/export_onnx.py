"""Export trained PocketMarket RegimeFlowDiT checkpoint to FP16 ONNX and verify parity."""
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

from src.model import RegimeFlowDiT
from src.splits import CORE_ASSETS, CORE_MACROS


def export_checkpoint(ckpt_path: Path, out_dir: Path, name: str = "pocketmarket_v1") -> Path:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    stats = ckpt["stats"]

    state_dim = len(stats["cond_mean"])
    model = RegimeFlowDiT(
        horizon=60,
        n_assets=len(CORE_ASSETS),
        state_dim=state_dim,
        shock_dim=6,
        patch=args["patch"],
        d_model=args["d_model"],
        depth=args["depth"],
        n_heads=args["n_heads"],
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{name}_fp32.onnx"
    fp16_path = out_dir / f"{name}_fp16.onnx"

    x_t = torch.randn(4, 60, len(CORE_ASSETS), dtype=torch.float32)
    tau = torch.rand(4, 1, dtype=torch.float32)
    st = torch.randn(4, state_dim, dtype=torch.float32)
    sh = torch.zeros(4, 6, dtype=torch.float32)

    with torch.no_grad():
        pt_out = model(x_t, tau, st, sh).numpy()
        torch.onnx.export(
            model,
            (x_t, tau, st, sh),
            str(fp32_path),
            input_names=["x_t", "tau", "state", "shock"],
            output_names=["v_pred"],
            dynamic_axes={
                "x_t": {0: "batch"},
                "tau": {0: "batch"},
                "state": {0: "batch"},
                "shock": {0: "batch"},
                "v_pred": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

    m_fp32 = onnx.load(str(fp32_path))
    m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=True)
    onnx.save(m_fp16, str(fp16_path))
    fp32_path.unlink(missing_ok=True)

    # Parity check against ORT CPU
    sess = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {
        "x_t": x_t.numpy(),
        "tau": tau.numpy(),
        "state": st.numpy(),
        "shock": sh.numpy(),
    })[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    size_mb = fp16_path.stat().st_size / (1024 * 1024)

    meta = {
        "name": name,
        "onnx_file": fp16_path.name,
        "fp16_size_mb": round(size_mb, 3),
        "n_params": sum(p.numel() for p in model.parameters()),
        "horizon": 60,
        "nfe_recommended": args["nfe"],
        "prior_nu": args["prior_nu"],
        "assets": CORE_ASSETS,
        "macros": CORE_MACROS,
        "stats": stats,
        "parity_max_abs_diff": max_diff,
        "parity_mean_abs_diff": mean_diff,
    }
    (out_dir / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Exported {fp16_path} ({size_mb:.2f} MB) | parity max_diff={max_diff:.5f}, mean_diff={mean_diff:.5f}")
    return fp16_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out-dir", type=str, default=str(ROOT / "webgpu_bench" / "models"))
    p.add_argument("--name", type=str, default="pocketmarket_v1")
    args = p.parse_args()
    export_checkpoint(Path(args.ckpt), Path(args.out_dir), args.name)


if __name__ == "__main__":
    main()
