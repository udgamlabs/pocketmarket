# Earlier versions (kept for the record)

These are the training scripts for the versions that came before the released model. They still run against the
model classes in `src/` and are kept so the path to the final design can be checked. The released model is
`src/model_v6.py`, trained with `scripts/train_v6.py`.

| Script | Model | What happened |
|---|---|---|
| `train_pocketmarket.py` | `src/model.py` (V2, direct flow matching over 600 numbers per path) | Crash volatility came out about half of the real level (13.9% against 26.4% on 2020–2021). Dropped. |
| `train_sv_flow.py` | `src/model_sv_flow.py` (V3, two-scale log-EGARCH) | Reacted too little to sudden shocks (12.5% against 26.4% in COVID). |
| `train_v4.py` | `src/model_regime_gjr_flow.py` (V4, GJR-GARCH + DCC) | Halved the validation loss, but forced the wrong sign of leverage on bonds and FX, and pulled the 2022–2026 stock–bond correlation to −0.244 (real +0.188). |
| `train_v5.py` | `src/model_v5.py` (V5, causal anchors + sinh-arcsinh tails) | Better drawdowns, but the stock–bond correlation still sank to −0.005 and the 1% tail was too wide. |
| `diagnose_model.py` | V2, V3, V5 | Diagnostics used along the way. |

V6 fixed these with separate causal correlation anchors, a gated shock network, normalized tails and a corrected
GARCH saturation. Details: `docs/REPORT.md`.
