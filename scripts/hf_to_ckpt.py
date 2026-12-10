"""Turn the released Hugging Face files into a training checkpoint (best.pt) that the scripts here understand.

    python scripts/hf_to_ckpt.py --out checkpoints/released/best.pt
"""
import argparse, json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="udgamlabs/PocketMarket")
    p.add_argument("--out", default="checkpoints/released/best.pt")
    a = p.parse_args()
    state = json.load(open(hf_hub_download(a.repo, "train_state.json")))
    weights = load_file(hf_hub_download(a.repo, "pocketmarket.safetensors"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": weights, "args": state["args"], "stats": state["stats"],
                "init_gjr": state["init_gjr"], "val_metrics": {}}, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
