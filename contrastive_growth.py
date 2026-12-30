# Copyright 2025-2026 Ramon Gougis
# Licensed under the Apache License, Version 2.0

"""contrastive_growth.py — Standalone Multi-Scale Contrastive Twin Geometry (Plato's Key)
& OCV-Gated In-Place FFN Key-Value Continual Growth Benchmark.

Self-contained PyTorch script reproducing all results in README.md on a single consumer GPU:
  - Architecture: Minimal GPT-style Pre-LN Transformer (nanoGPT-style: RMSNorm, causal SDPA,
    tied GPT-2 50,257-vocab embeddings, learned pos embeddings, explicit key-value SiLU FFN).
  - Part 1: Multi-scale (x + 1 = 4) Contrastive Twin Training (S1: d=128, d_ff=128->+32;
    S2: d=256, d_ff=256->+64) with bit-exact 0.00000000 step-0 function preservation, measuring
    raw shared-weight butterfly drift, per-slot energy share, Plato's Key Procrustes alignment,
    and +n-D orthogonal complement variance containment.
  - Part 2: Continual Learning via In-Place FFN Key-Value Slot Appending (WT-103 -> TinyStories)
    across 6 arms (Full FT, Unfrozen Growth, Frozen-Core SiLU, Frozen-Core + OCV ReLU Dormancy
    Gate tau at +64 / +128 slots, and +10% Replay).

Usage:
    python contrastive_growth.py                  # Run full Part 1 (S1 + S2) + Part 2 (~12-18 min)
    python contrastive_growth.py --part2-only     # Run S2 base + Part 2 continual learning only (~4 min)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class KeyValueFFN(nn.Module):
    """Explicit key-value FFN: sum_k sigma(h . k_k) * v_k with optional OCV-gated appended slots."""

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.d = d
        self.d_ff = d_ff
        self.w_in = nn.Linear(d, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d, bias=False)
        self.n_extra: int = 0
        self.w_in_extra: Optional[nn.Linear] = None
        self.w_out_extra: Optional[nn.Linear] = None
        self.use_ocv_gate: bool = False
        self.register_buffer("extra_tau", torch.zeros(1))

    def append_slots(self, n_extra: int, seed: int, init_std: float = 0.02, use_ocv_gate: bool = False) -> None:
        """Append n_extra key-value slots with bit-exact 0.00000000 step-0 function preservation (W_out_extra = 0)."""
        dev = self.w_in.weight.device
        dtype = self.w_in.weight.dtype
        self.n_extra = int(n_extra)
        self.use_ocv_gate = bool(use_ocv_gate)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.w_in_extra = nn.Linear(self.d, n_extra, bias=False).to(device=dev, dtype=dtype)
        self.w_out_extra = nn.Linear(n_extra, self.d, bias=False).to(device=dev, dtype=dtype)
        with torch.no_grad():
            w_init = torch.randn(n_extra, self.d, generator=gen, dtype=torch.float32) * init_std
            self.w_in_extra.weight.copy_(w_init.to(device=dev, dtype=dtype))
            self.w_out_extra.weight.zero_()
        self.extra_tau = torch.zeros(n_extra, device=dev, dtype=torch.float32)

    @torch.no_grad()
    def seed_extra_keys_and_tau(self, h_old: torch.Tensor, h_new: torch.Tensor, quantile: float = 0.90) -> None:
        """Seed appended keys via contrastive SVD (Domain B - mean(Domain A)) & harden OCV ReLU tau on Domain A."""
        if self.w_in_extra is None:
            return
        dev = self.w_in_extra.weight.device
        mu_a = h_old.float().mean(dim=0)
        diff = h_new.float() - mu_a.unsqueeze(0)
        _, _, Vh = torch.linalg.svd(diff, full_matrices=False)
        k_use = min(self.n_extra, Vh.shape[0])
        keys = self.w_in_extra.weight.float().clone()
        keys[:k_use] = F.normalize(Vh[:k_use].to(dev), dim=-1) * 0.25 + keys[:k_use] * 0.05
        self.w_in_extra.weight.copy_(keys.to(device=dev, dtype=self.w_in_extra.weight.dtype))
        act_a = h_old.float().to(dev) @ self.w_in_extra.weight.float().T
        self.extra_tau = torch.quantile(act_a, quantile, dim=0).to(dev)

    def forward_with_acts(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a_core = F.silu(self.w_in(h))
        out = self.w_out(a_core)
        if self.w_in_extra is not None and self.w_out_extra is not None:
            pre_ex = self.w_in_extra(h)
            a_ex = F.relu(pre_ex - self.extra_tau.to(pre_ex.dtype)) if self.use_ocv_gate else F.silu(pre_ex)
            out = out + self.w_out_extra(a_ex)
            return out, torch.cat([a_core, a_ex], dim=-1)
        return out, a_core

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_acts(h)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, d_ff: int):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = RMSNorm(d)
        self.ffn = KeyValueFFN(d, d_ff)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        h1 = self.ln1(x)
        q, k, v = self.qkv(h1).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(att)
        ffn_out, ffn_acts = self.ffn.forward_with_acts(self.ln2(x))
        x = x + ffn_out
        return x, ffn_acts


class MiniGPT(nn.Module):
    """Minimal nanoGPT-style Pre-LN Transformer (RMSNorm, causal SDPA, tied GPT-2 embeddings, KV-FFN)."""

    def __init__(self, vocab_size: int = 50257, d: int = 256, n_layers: int = 4, n_heads: int = 4, d_ff: int = 256, max_t: int = 128):
        super().__init__()
        self.d = d
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.max_t = max_t
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(max_t, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, capture: bool = False):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        res_states, ffn_acts, ffn_inputs = [], [], []
        for blk in self.blocks:
            if capture:
                h1 = blk.ln1(x)
                q, k, v = blk.qkv(h1).chunk(3, dim=-1)
                q = q.view(B, T, blk.n_heads, blk.head_dim).transpose(1, 2)
                k = k.view(B, T, blk.n_heads, blk.head_dim).transpose(1, 2)
                v = v.view(B, T, blk.n_heads, blk.head_dim).transpose(1, 2)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, self.d)
                x_mid = x + blk.proj(att)
                h2 = blk.ln2(x_mid)
                ffn_inputs.append(h2.detach())
                ffn_out, acts = blk.ffn.forward_with_acts(h2)
                x = x_mid + ffn_out
                res_states.append(x.detach())
                ffn_acts.append(acts.detach())
            else:
                x, _ = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        if capture:
            return logits, loss, res_states, ffn_acts, ffn_inputs
        return logits, loss


def plato_key_align(X_src: np.ndarray, Y_tgt: np.ndarray) -> Dict[str, Optional[float]]:
    """Exact Plato's Key closed-form map (Cheng et al., Dec 2026): centering + orthogonal Procrustes + uniform scale."""
    X, Y = X_src.astype(np.float64), Y_tgt.astype(np.float64)
    n_tr = len(X) // 2
    X_tr, X_te = X[:n_tr], X[n_tr:]
    Y_tr, Y_te = Y[:n_tr], Y[n_tr:]

    mx, my = X_tr.mean(axis=0, keepdims=True), Y_tr.mean(axis=0, keepdims=True)
    Xc_tr, Yc_tr = X_tr - mx, Y_tr - my
    Xc_te, Yc_te = X_te - mx, Y_te - my

    U, _, Vt = np.linalg.svd(Xc_tr.T @ Yc_tr, full_matrices=False)
    Q = U @ Vt
    proj_tr = Xc_tr @ Q
    scale = float(np.sum(proj_tr * Yc_tr) / max(np.sum(proj_tr ** 2), 1e-12))

    Yhat_te = scale * (Xc_te @ Q) + my
    r2 = 1.0 - float(np.sum((Y_te - Yhat_te) ** 2)) / max(float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2)), 1e-12)
    yh_c = Yhat_te - my
    cos_rows = np.sum(yh_c * Yc_te, axis=1) / np.maximum(np.linalg.norm(yh_c, axis=1) * np.linalg.norm(Yc_te, axis=1), 1e-12)

    raw_cos = None
    if X_te.shape[1] == Y_te.shape[1]:
        rc = np.sum(Xc_te * Yc_te, axis=1) / np.maximum(np.linalg.norm(Xc_te, axis=1) * np.linalg.norm(Yc_te, axis=1), 1e-12)
        raw_cos = round(float(np.mean(rc)), 5)

    return {"plato_r2": round(r2, 5), "plato_cos": round(float(np.mean(cos_rows)), 5), "raw_cos": raw_cos, "scale": round(scale, 4)}


def extract_orthogonal_complement(X_wide: np.ndarray, Y_base: np.ndarray) -> Tuple[np.ndarray, float]:
    """Project (d+n)-dim activations into the exact n-D orthogonal complement Q^perp of Procrustes alignment to Y_base."""
    X, Y = X_wide.astype(np.float64), Y_base.astype(np.float64)
    Xc, Yc = X - X.mean(axis=0, keepdims=True), Y - Y.mean(axis=0, keepdims=True)
    U_full, _, _ = np.linalg.svd(Xc.T @ Yc, full_matrices=True)
    Q_perp = U_full[:, Y.shape[1] :]
    Z_perp = Xc @ Q_perp
    var_frac = float(np.sum(Z_perp ** 2) / max(np.sum(Xc ** 2), 1e-12))
    return Z_perp.astype(np.float32), var_frac


def load_domains(enc) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load Domain A (WikiText-103 2M-token slice) and Domain B (TinyStories ~340K-token slice).

    Uses local `.cache/` if present, otherwise downloads cleanly via HuggingFace `datasets`.
    """
    cache_dir = REPO_ROOT / ".cache"
    cache_dir.mkdir(exist_ok=True)
    local_cache = cache_dir / "domains_wt103_ts_gpt2.pt"
    if local_cache.exists():
        d = torch.load(local_cache, weights_only=False)
        return d["tr_a"].long(), d["va_a"].long(), d["tr_b"].long(), d["va_b"].long()

    # Check optional sibling WaveletLM cache for instant zero-download WT-103 loading
    sib_wt = REPO_ROOT.parent / "WaveletLM" / ".cache" / "wikitext-103_gpt2.pt"
    if sib_wt.exists():
        c = torch.load(sib_wt, weights_only=False)
        tr_a, va_a = c["train"][:2_000_000].long(), c["val"][:120_000].long()
    else:
        from datasets import load_dataset
        ds_wt = load_dataset("wikitext", "wikitext-103-raw-v1")
        tr_toks, va_toks = [], []
        for row in ds_wt["train"]:
            if row["text"].strip():
                tr_toks.extend(enc.encode(row["text"] + "\n\n", disallowed_special=()))
                if len(tr_toks) >= 2_000_000:
                    break
        for row in ds_wt["validation"]:
            if row["text"].strip():
                va_toks.extend(enc.encode(row["text"] + "\n\n", disallowed_special=()))
                if len(va_toks) >= 120_000:
                    break
        tr_a = torch.tensor(tr_toks[:2_000_000], dtype=torch.long)
        va_a = torch.tensor(va_toks[:120_000], dtype=torch.long)

    # TinyStories Domain B
    from datasets import load_dataset
    ds_ts = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    ts_toks: List[int] = []
    for row in ds_ts:
        ts_toks.extend(enc.encode(row["text"] + "\n\n", disallowed_special=()))
        if len(ts_toks) >= 340_000:
            break
    ts_t = torch.tensor(ts_toks[:340_000], dtype=torch.long)
    sp = int(0.82 * len(ts_t))
    tr_b, va_b = ts_t[:sp], ts_t[sp:]
    torch.save({"tr_a": tr_a.int(), "va_a": va_a.int(), "tr_b": tr_b.int(), "va_b": va_b.int()}, local_cache)
    return tr_a, va_a, tr_b, va_b


@torch.no_grad()
def eval_loss(model: MiniGPT, data: torch.Tensor, dev: str, B: int = 16, T: int = 128, n_batches: int = 24) -> float:
    model.eval()
    rng = torch.Generator(device="cpu").manual_seed(777)
    losses = []
    for _ in range(n_batches):
        ix = torch.randint(0, len(data) - T - 1, (B,), generator=rng)
        x = torch.stack([data[i : i + T] for i in ix]).to(dev)
        y = torch.stack([data[i + 1 : i + T + 1] for i in ix]).to(dev)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def train_loop(
    model: MiniGPT,
    data: torch.Tensor,
    dev: str,
    steps: int,
    lr: float = 1.2e-3,
    B: int = 16,
    T: int = 128,
    batch_seed: int = 1337,
    replay_data: Optional[torch.Tensor] = None,
    replay_frac: float = 0.0,
) -> None:
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    rng = torch.Generator(device="cpu").manual_seed(batch_seed)

    for _ in range(steps):
        if replay_data is not None and replay_frac > 0.0:
            n_rep = max(1, int(round(B * replay_frac)))
            n_new = B - n_rep
            ix_n = torch.randint(0, len(data) - T - 1, (n_new,), generator=rng)
            ix_r = torch.randint(0, len(replay_data) - T - 1, (n_rep,), generator=rng)
            x = torch.cat([torch.stack([data[i : i + T] for i in ix_n]), torch.stack([replay_data[i : i + T] for i in ix_r])], dim=0).to(dev)
            y = torch.cat([torch.stack([data[i + 1 : i + T + 1] for i in ix_n]), torch.stack([replay_data[i + 1 : i + T + 1] for i in ix_r])], dim=0).to(dev)
        else:
            ix = torch.randint(0, len(data) - T - 1, (B,), generator=rng)
            x = torch.stack([data[i : i + T] for i in ix]).to(dev)
            y = torch.stack([data[i + 1 : i + T + 1] for i in ix]).to(dev)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
            _, loss = model(x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()


@torch.no_grad()
def capture_eval_reps(model: MiniGPT, data: torch.Tensor, dev: str, B: int = 16, T: int = 128, n_batches: int = 4):
    model.eval()
    rng = torch.Generator(device="cpu").manual_seed(999)
    res_l = [[] for _ in range(model.n_layers)]
    act_l = [[] for _ in range(model.n_layers)]
    inp_l = [[] for _ in range(model.n_layers)]
    for _ in range(n_batches):
        ix = torch.randint(0, len(data) - T - 1, (B,), generator=rng)
        x = torch.stack([data[i : i + T] for i in ix]).to(dev)
        _, _, rs, acts, inps = model(x, capture=True)
        for l in range(model.n_layers):
            res_l[l].append(rs[l][:, ::4, :].reshape(-1, model.d).float().cpu().numpy())
            act_l[l].append(acts[l][:, ::4, :].reshape(-1, acts[l].shape[-1]).float().cpu().numpy())
            inp_l[l].append(inps[l][:, ::4, :].reshape(-1, model.d).float().cpu())
    return [np.concatenate(v, axis=0) for v in res_l], [np.concatenate(v, axis=0) for v in act_l], [torch.cat(v, dim=0) for v in inp_l]


def main() -> None:
    ap = argparse.ArgumentParser(description="Contrastive-Growth: Multi-Scale Twin Geometry & OCV-Gated FFN Continual Learning")
    ap.add_argument("--part2-only", action="store_true", help="Skip Part 1 twins and run S2 base + Part 2 continual learning only")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = tiktoken.get_encoding("gpt2")
    print("=" * 96)
    print(f"Contrastive-Growth: Multi-Scale Twin Geometry (Plato's Key) & OCV-Gated FFN Growth ({dev})")
    print("=" * 96, flush=True)

    tr_a, va_a, tr_b, va_b = load_domains(enc)
    print(f"[Data] Domain A (WT-103): tr={len(tr_a):,} va={len(va_a):,} | Domain B (TinyStories): tr={len(tr_b):,} va={len(va_b):,}", flush=True)

    scale_configs = [
        ("S1_small (d=128, d_ff=128->+32)", 128, 128, 32, 400),
        ("S2_wider (d=256, d_ff=256->+64)", 256, 256, 64, 400),
    ]
    part1_by_scale = {}
    m0 = None
    m0_val_a = m0_val_b = 0.0
    inp_0_a = None

    if args.part2_only:
        torch.manual_seed(42)
        m0 = MiniGPT(d=256, n_layers=4, n_heads=4, d_ff=256, max_t=128).to(dev)
        train_loop(m0, tr_a, dev, steps=400, lr=1.2e-3, batch_seed=1337)
        m0_val_a, m0_val_b = eval_loss(m0, va_a, dev), eval_loss(m0, va_b, dev)
        _, _, inp_0_a = capture_eval_reps(m0, va_a, dev)
        scale_configs = []

    for sc_label, d_dim, dff_dim, n_add, n_steps in scale_configs:
        print(f"\n--- PART 1 [{sc_label}]: Contrastive Twin Training (M_0 vs M_1, M_2, M_3) ---", flush=True)
        torch.manual_seed(42)
        base_init = MiniGPT(d=d_dim, n_layers=4, n_heads=4, d_ff=dff_dim, max_t=128).to(dev)
        init_sd = copy.deepcopy(base_init.state_dict())

        m_test = MiniGPT(d=d_dim, n_layers=4, n_heads=4, d_ff=dff_dim, max_t=128).to(dev)
        m_test.load_state_dict(init_sd)
        for l, blk in enumerate(m_test.blocks):
            blk.ffn.append_slots(n_add, seed=100 + l, init_std=0.02, use_ocv_gate=False)
        probe_x = va_a[:128].unsqueeze(0).to(dev)
        with torch.no_grad():
            step0_diff = float((base_init(probe_x)[0] - m_test(probe_x)[0]).abs().max().item())
        print(f"  [Step-0 Function Preservation Check] max |logits(M_twin) - logits(M_0)| = {step0_diff:.8f}", flush=True)
        del m_test, base_init

        m0_cur = MiniGPT(d=d_dim, n_layers=4, n_heads=4, d_ff=dff_dim, max_t=128).to(dev)
        m0_cur.load_state_dict(init_sd)
        train_loop(m0_cur, tr_a, dev, steps=n_steps, lr=1.2e-3, batch_seed=1337)
        va0_a, va0_b = eval_loss(m0_cur, va_a, dev), eval_loss(m0_cur, va_b, dev)
        res_0, act_0, inp0_a = capture_eval_reps(m0_cur, va_a, dev)
        print(f"  [M_0  d_ff={dff_dim}] WT-103 Val={va0_a:.4f} (PPL={math.exp(va0_a):.1f}) | TinyStories Val={va0_b:.4f}", flush=True)

        twin_acts, twin_reports = [], []
        l_probe = 2
        for k in range(3):
            mk = MiniGPT(d=d_dim, n_layers=4, n_heads=4, d_ff=dff_dim, max_t=128).to(dev)
            mk.load_state_dict(init_sd)
            for l, blk in enumerate(mk.blocks):
                blk.ffn.append_slots(n_add, seed=1000 * (k + 1) + l, init_std=0.02, use_ocv_gate=False)
            train_loop(mk, tr_a, dev, steps=n_steps, lr=1.2e-3, batch_seed=1337)
            va_k = eval_loss(mk, va_a, dev)
            rk, ak, _ = capture_eval_reps(mk, va_a, dev)
            twin_acts.append(ak)

            w_core_0 = m0_cur.blocks[l_probe].ffn.w_in.weight.detach().float()
            w_core_k = mk.blocks[l_probe].ffn.w_in.weight.detach().float()
            w_ex_out = mk.blocks[l_probe].ffn.w_out_extra.weight.detach().float()
            w_core_out = mk.blocks[l_probe].ffn.w_out.weight.detach().float()
            shared_drift = float((w_core_k - w_core_0).norm().item() / w_core_0.norm().item())
            per_slot_ratio = float((w_ex_out.pow(2).sum().item() / n_add) / max(w_core_out.pow(2).sum().item() / dff_dim, 1e-12))

            plato_res = plato_key_align(rk[l_probe], res_0[l_probe])
            plato_ffn = plato_key_align(ak[l_probe], act_0[l_probe])
            twin_reports.append({
                "twin": f"M_{k+1}", "val_a": round(va_k, 4),
                "shared_weight_rel_drift_L2": round(shared_drift, 4),
                "per_slot_energy_share_L2": round(per_slot_ratio, 4),
                "plato_residual_L2": plato_res, "plato_ffn_to_core_L2": plato_ffn,
            })
            print(
                f"  [M_{k+1} d_ff={dff_dim+n_add}] Val={va_k:.4f} | SharedDrift={shared_drift:.3f} | "
                f"PerSlotShare={per_slot_ratio:.3f}x | PlatoRes Cos={plato_res['plato_cos']:.4f} (Raw={plato_res['raw_cos']:.4f}, R2={plato_res['plato_r2']:.4f})",
                flush=True,
            )
            del mk

        z_perps, var_fracs = [], []
        for k in range(3):
            zp, vf = extract_orthogonal_complement(twin_acts[k][l_probe], act_0[l_probe])
            z_perps.append(zp)
            var_fracs.append(vf)
        pair_al = [plato_key_align(z_perps[0], z_perps[1]), plato_key_align(z_perps[0], z_perps[2]), plato_key_align(z_perps[1], z_perps[2])]
        mean_perp_r2 = float(np.mean([p["plato_r2"] for p in pair_al]))
        mean_perp_cos = float(np.mean([p["plato_cos"] for p in pair_al]))

        rng_np = np.random.default_rng(123)
        Q_r1, _ = np.linalg.qr(rng_np.standard_normal((dff_dim + n_add, n_add)))
        Q_r2, _ = np.linalg.qr(rng_np.standard_normal((dff_dim + n_add, n_add)))
        ctrl_al = plato_key_align(
            (twin_acts[0][l_probe] - twin_acts[0][l_probe].mean(0)) @ Q_r1,
            (twin_acts[1][l_probe] - twin_acts[1][l_probe].mean(0)) @ Q_r2,
        )
        print(
            f"  [+{n_add}-D Orth Complement Q_k^perp @ L2] VarFrac={np.mean(var_fracs)*100:.2f}% | "
            f"Cross-Twin Plato Cos={mean_perp_cos:.4f} (R2={mean_perp_r2:+.4f}) vs RandSubspace Cos={ctrl_al['plato_cos']:.4f}",
            flush=True,
        )
        part1_by_scale[sc_label] = {
            "d": d_dim, "d_ff": dff_dim, "n_extra": n_add, "step0_max_logit_diff": step0_diff,
            "base_m0_val_a": round(va0_a, 4), "base_m0_val_b": round(va0_b, 4),
            "twins": twin_reports,
            "orth_complement_L2": {
                "mean_var_frac": round(float(np.mean(var_fracs)), 4),
                "cross_twin_plato_cos": round(mean_perp_cos, 4),
                "cross_twin_plato_r2": round(mean_perp_r2, 4),
                "random_subspace_ctrl_cos": ctrl_al["plato_cos"],
                "random_subspace_ctrl_r2": ctrl_al["plato_r2"],
            },
        }
        m0, m0_val_a, m0_val_b, inp_0_a = m0_cur, va0_a, va0_b, inp0_a

    print(f"\n--- PART 2: Continual Learning In-Place FFN Growth (d={m0.d}, d_ff={m0.d_ff}: WT-103 -> TinyStories) ---", flush=True)
    m0_trained_sd = copy.deepcopy(m0.state_dict())
    _, _, inp_0_b = capture_eval_reps(m0, va_b, dev)

    def run_cl_arm(name: str, n_extra: int, freeze_core: bool, use_ocv_gate: bool, replay_frac: float = 0.0, lr: float = 1.5e-3) -> Dict:
        m = MiniGPT(d=m0.d, n_layers=4, n_heads=4, d_ff=m0.d_ff, max_t=128).to(dev)
        m.load_state_dict(m0_trained_sd)
        if n_extra > 0:
            for l, blk in enumerate(m.blocks):
                blk.ffn.append_slots(n_extra, seed=555 + l, init_std=0.02, use_ocv_gate=use_ocv_gate)
                if use_ocv_gate:
                    blk.ffn.seed_extra_keys_and_tau(inp_0_a[l], inp_0_b[l], quantile=0.90)
        if freeze_core and n_extra > 0:
            for p in m.parameters():
                p.requires_grad_(False)
            for blk in m.blocks:
                blk.ffn.w_in_extra.weight.requires_grad_(True)
                blk.ffn.w_out_extra.weight.requires_grad_(True)

        train_loop(m, tr_b, dev, steps=250, lr=lr, batch_seed=2026, replay_data=tr_a if replay_frac > 0 else None, replay_frac=replay_frac)
        va_old, va_new = eval_loss(m, va_a, dev), eval_loss(m, va_b, dev)
        forget, gain = va_old - m0_val_a, m0_val_b - va_new
        print(
            f"  {name:<50} | Old(WT103)={va_old:.4f} (Forget={forget:+.4f}) | "
            f"New(TS)={va_new:.4f} (Gain={gain:+.4f}) | Net(Gain-Forget)={gain - forget:+.4f}",
            flush=True,
        )
        return {
            "arm": name, "old_val_wt103": round(va_old, 4), "forgetting_delta": round(forget, 4),
            "new_val_tinystories": round(va_new, 4), "learning_gain": round(gain, 4),
            "net_gain_minus_forget": round(gain - forget, 4),
        }

    print(f"  {'BASE M_0 (before Domain B)':<50} | Old(WT103)={m0_val_a:.4f} (Forget=+0.0000) | New(TS)={m0_val_b:.4f} (Gain=+0.0000)", flush=True)
    cl_results = [
        run_cl_arm("1. Full Fine-Tune (d_ff=256, no growth)", 0, False, False, lr=1.0e-3),
        run_cl_arm("2. Append +64 FFN (Full Unfrozen)", 64, False, False, lr=1.0e-3),
        run_cl_arm("3. Append +64 FFN (Frozen Core, SiLU)", 64, True, False, lr=4.0e-3),
        run_cl_arm("4. Append +64 FFN (Frozen Core + OCV ReLU Gate)", 64, True, True, lr=4.0e-3),
        run_cl_arm("5. Append +128 FFN (Frozen Core + OCV ReLU Gate)", 128, True, True, lr=4.0e-3),
        run_cl_arm("6. Append +128 FFN (Frozen Core + OCV + 10% Rep)", 128, True, True, replay_frac=0.10, lr=4.0e-3),
    ]

    out = {"device": dev, "part1_multiscale_twins": part1_by_scale, "part2_continual_learning": cl_results, "elapsed_s": round(time.perf_counter() - t0, 1)}
    out_path = REPO_ROOT / "results" / "contrastive_growth_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Saved {out_path} in {time.perf_counter() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
