<h1 align="center">Contrastive Growth</h1>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

<h4 align="center">Controlled Multi-Scale (x + 1) Contrastive Twin Studies of Function-Preserving FFN Expansion, Plato's Key Representation Geometry, and OCV-Gated Continual Learning</h4>

## Overview

**Contrastive Growth** is a self-contained, single-GPU empirical study investigating two linked questions about in-place Transformer expansion and continual learning:

1. **Part 1 — Contrastive `(x + 1)` Twin Geometry:** If we train a base Transformer $M_0$ (FFN width $d_{\text{ff}}$) alongside $x = 3$ matched twin models $M_1, M_2, M_3$ (width $d_{\text{ff}} + n$) initialized **bit-for-bit identically** on all shared weights, with **exact `0.00000000` step-0 function preservation** on the appended $+n$ FFN key-value slots (`W_in_extra ~ N(0, 0.02)` across 3 independent random seeds, `W_out_extra = 0`) and **identical batch order**, how do raw weights, representation geometry (after [Plato's Key](https://arxiv.org/abs/2612.33762) Procrustes alignment), and the $+n$-D orthogonal complement behave across model scales?
2. **Part 2 — OCV-Gated In-Place FFN Key-Value Continual Growth:** Because a Transformer FFN is a sum of independent key-value slots ($\mathrm{FFN}(h) = \sum_k \sigma(h \cdot k_k)\,v_k$), can we append $+n$ new FFN slots **in-place without shifting a single existing weight or altering `RMSNorm` width**, freeze the core model, and guard the new slots with an [OCV](https://github.com/ramongougis/ocv)-style `ReLU(h · k - τ)` dormancy threshold calibrated on the old domain to eliminate catastrophic forgetting on a sharp domain shift (**WikiText-103 → TinyStories**)?

### Headline Findings
- **Massive Raw Weight Drift, Near-Total Platonic Manifold Invariance (Part 1):** Across both scales (`S1: d=128 → +32` and `S2: d=256 → +64`), appending $+25\%$ FFN slots with `0.00000000` step-0 logit difference causes **`52%–72%` relative drift in shared weights** and drops raw residual cosine to `0.52–0.77`—yet **Plato's Key rigid orthogonal rotation recovers `0.818–0.898` cosine (`R² = +0.69–0.82`)**, and **`99.96%–99.99%` of all expanded FFN activation variance stays strictly inside $M_0$'s original subspace**!
- **96.6% Reduction in Catastrophic Forgetting & +46% Higher Net Gain (Part 2):** On **WikiText-103 → TinyStories**, standard full fine-tuning suffers **`+2.5054` nats** of catastrophic forgetting (and unfrozen `+64` growth is even worse at **`+2.6366`** nats). Appending **`+128` Frozen-Core FFN slots with OCV ReLU Dormancy Gating ($\tau$ at 90th percentile of WT-103) + 10% old-domain replay** slashes forgetting by **`29.3×` (`+2.5054 → +0.0854` nats)** while retaining **`99.2%`** of frozen-core new-domain learning (`+1.5501` nats), beating Full Fine-Tuning on Net `(Gain − Forget)` by **`+46%` (`+1.4647` vs. `+1.0031`)**!

---

## Experimental Setup & Exact Initial Conditions

All experiments were executed from scratch on a single consumer NVIDIA RTX 2060 (6 GB VRAM) using [`contrastive_growth.py`](contrastive_growth.py):

| Parameter | Exact Specification |
| :--- | :--- |
| **Architecture** | Custom minimal **nanoGPT-style** Pre-LN decoder-only Transformer (`MiniGPT`), built from scratch in PyTorch (NOT pre-trained GPT-2 weights): `RMSNorm`, causal `scaled_dot_product_attention`, tied GPT-2 BPE (`50,257` vocab) token embeddings, learned `128`-token positional embeddings, explicit key-value SiLU FFN (`W_in [d, d_ff] → SiLU → W_out [d_ff, d]`). |
| **Model Scales Tested** | **`S1_small`:** `L=4, d=128, n_heads=4, d_ff=128` (`6.76M` params) → appended `+32` FFN slots (`+25%`, `d_ff=160`).<br>**`S2_wider`:** `L=4, d=256, n_heads=4, d_ff=256` (`14.47M` params) → appended `+64` (`+25%`, `d_ff=320`) in Part 1 and `+64 / +128` in Part 2. |
| **Weight Initialization** | Base model `M_0`: `N(0, 0.02)` (`torch.manual_seed(42)`). Appended $+n$ slots: **asymmetric function-preserving init** (`W_in_extra ~ N(0, 0.02)` with independent seeds `1000..3000+l`, `W_out_extra = 0`) → verified **`max |logits(M_twin) − logits(M_0)| = 0.00000000`** at step 0. |
| **Domain A (Base Pre-Training)** | **WikiText-103** (`wikitext-103-raw-v1`, GPT-2 BPE): first **`2,000,000` train tokens (`~1.7%` of full `117M`-token WT-103)**; held-out `val_A` = first **`120,000` tokens** of canonical WT-103 `validation`. Trained `400` steps × `B=16` × `T=128` = **`819,200` tokens seen** (`AdamW`, `lr=1.2e-3`, `wd=0.01`, `fp16` AMP, identical batch seed `1337` across all `x + 1` twins). |
| **Domain B (Continual Shift)** | **TinyStories** narrative prose (`roneneldan/TinyStories`, GPT-2 BPE): **`277,824` train tokens**; held-out `val_B` = **`60,986` tokens**. Trained `250` steps × `B=16` × `T=128` = **`512,000` tokens seen** (`seed=2026`; `lr=1.0e-3` for unfrozen arms, `lr=4.0e-3` for frozen-core new-slot arms). |
| **OCV Dormancy Calibration (Arms 4–6)** | Appended `W_in_extra` keys seeded via contrastive SVD (`Domain B − mean(Domain A)`) on `2,048` validation hidden vectors; per-slot dormancy thresholds $\tau_k$ frozen at the **`90th` percentile** of Domain A (`WT-103`) pre-activations (`ReLU(h · k − τ_k)`). |
| **Plato's Key Alignment** | Closed-form map per [Cheng et al. (2026)](https://arxiv.org/abs/2612.33762): centering + orthogonal Procrustes rotation (`SVD`) + uniform scalar scale, fit on 1,024 held-out Layer-2 token vectors and evaluated on 1,024 disjoint token vectors. |

---

## Results

### Part 1: Multi-Scale `(x + 1)` Contrastive Twin Geometry (`WT-103`)

Full raw JSON: [`results/contrastive_growth_results.json`](results/contrastive_growth_results.json)

| Scale (`+25%` FFN Slots) | Base `M_0` Val | Twin Mean Val (`M_1..M_3`) | Shared Weight Rel. Drift (L2) | Extra Per-Slot Energy Share | Raw Cos → **Plato's Key Cos (`R²`)** | `+n`-D Orth Complement `VarFrac` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1_small`** (`d=128, d_ff=128→+32`) | `6.2330` | **`6.1933`** (`-0.040`) | `52.4%` | `0.541×` | `0.762` → **`0.898`** (`R²=+0.815`) | **`0.04%`** (`99.96%` inside `M_0`) |
| **`S2_wider`** (`d=256, d_ff=256→+64`) | `6.3318` | `6.3769` (`+0.045`) | `72.1%` | `0.644×` | `0.574` → **`0.818`** (`R²=+0.686`) | **`0.01%`** (`99.99%` inside `M_0`) |

**Key Observations:**
1. **Asymmetric zero-output slots wake up reliably across scales:** Starting from exact zero output (`W_out_extra = 0`), appended slots consistently climb to **`0.54×–0.64×`** of an original neuron's per-slot energy across all 6 independent twins.
2. **Butterfly redistribution is mostly an orthogonal rotation inside the same Platonic manifold:** Raw shared weights drift **`52%–72%`** despite identical initial weights and batch order, yet Plato's Key snaps residual representations back to **`0.818–0.898` cosine** and **`99.96%–99.99%`** of FFN activation variance remains contained within $M_0$'s original subspace.
3. **Capacity-starvation signature:** On the tighter `S1` model (`d=128`), `+32` slots improved held-out loss across **3/3 twins** (`-0.040` nats mean), whereas the wider `S2` model (`d=256`) was not yet capacity-starved at `819K` tokens (`VarFrac = 0.01%`).

---

### Part 2: Continual Learning via In-Place FFN Key-Value Growth (`WT-103 → TinyStories`)

Starting from trained **`S2_wider` `M_0`** (`d=256, d_ff=256`, `WT-103 Val = 6.3318`, `TinyStories Val = 7.8173`):

| Continual Learning Strategy (`250` steps on TinyStories) | Old `WT-103` Val (↓) | **Forgetting Δ (↓)** | New `TinyStories` Val (↓) | **Learning Gain (↑)** | **Net `Gain − Forget` (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BASE M_0` (before TinyStories)** | `6.3318` | `+0.0000` | `7.8173` | `+0.0000` | `+0.0000` |
| **1. Full Fine-Tune (`d_ff=256`, no growth)** | `8.8372` | `+2.5054` | **`4.3088`** | **`+3.5084`** | `+1.0031` |
| **2. Append `+64` FFN (Full Unfrozen)** | `8.9684` | `+2.6366` | `4.3148` | `+3.5024` | `+0.8658` |
| **3. Append `+64` FFN (Frozen Core, SiLU)** | `7.4444` | `+1.1126` | `6.2715` | `+1.5458` | `+0.4332` |
| **4. Append `+64` FFN (Frozen Core + OCV ReLU Gate)** | `7.2121` | `+0.8803` | `6.2787` | `+1.5385` | `+0.6582` |
| **5. Append `+128` FFN (Frozen Core + OCV ReLU Gate)** | `7.3143` | `+0.9825` | `6.2541` | `+1.5631` | `+0.5806` |
| **6. Append `+128` FFN (Frozen Core + OCV Gate + 10% Replay)** | **`6.4172`** | **`+0.0854`** | `6.2672` | `+1.5501` | **`+1.4647`** |

**Key Takeaways:**
1. **Unfrozen growth alone does NOT prevent forgetting:** Arm 2 (`+2.6366` forgetting) forgets slightly *more* than standard fine-tuning (`+2.5054`), confirming Part 1's butterfly redistribution warning.
2. **Freezing the core cuts forgetting >55%, and adding OCV's ReLU dormancy gate cuts another 21% with zero replay:** Arm 4 (`+0.8803`) vs. Arm 3 (`+1.1126`) achieves `99.5%` identical TinyStories learning (`+1.5385` vs. `+1.5458`) while lifting Net `Gain − Forget` by **`+52%`**.
3. **OCV-Gated Frozen-Core FFN Growth + 10% Replay wins decisively:** Arm 6 cuts catastrophic forgetting **`29.3×` (`+2.5054 → +0.0854` nats, `96.6%` forgetting eliminated!)** with virtually zero drop in new-domain plasticity (`+1.5501` vs. `+1.5631`), achieving **`+1.4647` Net `Gain − Forget` (`+46%` higher than Full Fine-Tuning)** while keeping 100% of original weights untouched!

---

## Reproducing Locally

```bash
pip install torch tiktoken numpy datasets
python contrastive_growth.py                  # Full Part 1 (S1 + S2) + Part 2
python contrastive_growth.py --part2-only     # Fast Part 2 Continual Learning ablation (~4 min on RTX 2060)
```

---

## Related Work & Sibling Projects
- **Plato's Key:** Cheng, Liu, Sul, Baig, Yau & Ré (2026), [*Plato's Key: The Shared Geometry of Language Models*](https://arxiv.org/abs/2612.33762)
- **HyperCloning:** Samragh et al. (2024), [*Scaling Smart: Accelerating LLM Pre-training with Small Model Initialization*](https://arxiv.org/abs/2409.12903)
- **Key-Value FFNs & Patching:** Geva et al. (2021), *Transformer Feed-Forward Layers Are Key-Value Memories*; Huang et al. (2023), [*T-Patcher*](https://arxiv.org/abs/2301.09785)
- **Objective Concept Vectors (OCV):** [github.com/ramongougis/ocv](https://github.com/ramongougis/ocv)

## License

Apache License 2.0
