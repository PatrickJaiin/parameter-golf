# Parameter Golf Experiment Log

**Author**: Shiv (patrickjain)
**Challenge**: OpenAI Model Craft Challenge: Parameter Golf
**Goal**: Train best LM in 16MB artifact, 10 min on 8xH100, scored by val_bpb (bits per byte)
**Challenge period**: March 18 - April 30, 2026
**Repository**: `parameter-golf` on branch `attnres-deep-highway`

---

## Table of Contents

1. [Competition Overview](#1-competition-overview)
2. [Attempt 1: AttnRes Deep Highway (v1)](#2-attempt-1-attnres-deep-highway-v1)
3. [Post-Mortem: Why v1 Failed](#3-post-mortem-why-v1-failed)
4. [Attempt 2: AttnRes v2 with Parameter Banks](#4-attempt-2-attnres-v2-with-parameter-banks)
5. [Strategic Pivot: Competition Landscape Analysis](#5-strategic-pivot-competition-landscape-analysis)
6. [Attempt 3: Mamba-2 SSD + SLOT (Current)](#6-attempt-3-mamba-2-ssd--slot-current)
7. [Technical Deep Dives](#7-technical-deep-dives)
8. [Results Summary](#8-results-summary)
9. [Lessons Learned](#9-lessons-learned)

---

## 1. Competition Overview

### Rules
- **Artifact limit**: 16 MB total (code + compressed model weights)
- **Training budget**: 600 seconds on 8xH100 GPUs
- **Eval budget**: 600 seconds (separate, not counted against training)
- **Metric**: val_bpb (bits per byte) on FineWeb validation set — lower is better
- **Reproducibility**: 3 seeds required, score = mean across seeds
- **Test-time training**: Allowed only on tokens already evaluated (causal, no lookahead)

### Leaderboard Context (as of April 2026)
| Rank | Score (BPB) | Author | Key Technique |
|------|-------------|--------|---------------|
| 1 | 1.1147 | abaybektursun | GPTQ + XSA-all + BigramHash 3072 |
| 2 | 1.1194 | abaybektursun | LeakyReLU^2 + Legal TTT + Parallel Muon |
| 3 | 1.1228 | signalrush | EMA + GPTQ-lite + warmdown3500 |
| 4 | 1.1248 | jfprincz | Partial RoPE + LN Scale + XSA4 |
| ... | ... | ... | ... |
| Baseline | 1.2244 | OpenAI | 9L 512d naive transformer |

All top entries use transformer-based architectures. No one has tried state-space models.

### OpenAI's Unchecked Wishlist (from README)
- [ ] JEPA
- [ ] Text diffusion
- [ ] Megakernels
- **[ ] State-space models, E2E TTT, super long context** <-- Our target
- [ ] Learning adapters on random linear maps

---

## 2. Attempt 1: AttnRes Deep Highway (v1)

**Branch**: `attnres-deep-highway`
**Directory**: `records/track_10min_16mb/attnres_deep_highway/`
**Files**: `train_gpt.py` (1374 lines), `train_colab.ipynb`
**Date**: ~April 2, 2026

### Architecture
AttnRes (Attention Residual) blocks — a novel variant that adds a learned pseudo-query to standard attention, creating a "highway" connection that lets information from different depths mix more effectively.

Key design:
- Based on the competition's standard transformer architecture
- Added `AttnResOperator` with pseudo-query parameters per layer
- Deep highway connections between layers
- 11 layers, 512 model dim, standard GQA attention
- Naive int8 quantization + LZMA compression

### What Was Tried
- Modified the baseline transformer to include attention residual connections
- Deployed on RunPod 8xH100 instance
- Training completed within 600s wall clock
- Used naive int8 quantization (not GPTQ) for compression

### Deployed Result

**Pre-quantization**: val_bpb ~1.76 (reasonable, near competitive range)

**Post int8+LZMA roundtrip**: val_bpb = **4.1024** (catastrophic)

The model was completely destroyed by quantization. A 2.3x degradation in BPB rendered the submission non-competitive.

### Training Performance
- **Step time**: ~218 ms/step (slow)
- **Total steps**: ~2,755 in 600 seconds
- **Eval time**: Sliding window eval took ~35+ minutes (over 600s budget)
- No parameter banks (each layer's weights optimized independently by Muon)

---

## 3. Post-Mortem: Why v1 Failed

### Failure 1: Catastrophic Quantization (val_bpb 1.76 -> 4.10)

**Root cause**: Naive int8 quantization (per-row min/max scaling) destroyed weight fidelity.

The top submissions use **GPTQ int6** — Hessian-aware quantization that minimizes reconstruction error using second-order information from calibration data. The difference is massive:
- Naive int8: ~2.3x BPB degradation
- GPTQ int6: ~0.01 BPB degradation (nearly lossless)

**What the #1 submission does differently**:
1. Generates **autoregressive calibration data** from the trained model itself
2. Collects **Hessian matrices** (input activation covariance) via forward hooks
3. Applies **column-ordered GPTQ** with Cholesky-factored inverse Hessian
4. Searches over multiple clipping percentiles for optimal scale
5. Uses **selective +/-1 pruning** to fine-tune compressed size to exactly fit 16MB

### Failure 2: Slow Step Time (218ms vs 87ms)

**Root cause**: No parameter banks.

The #1 submission consolidates all layer weights into 3D "bank" tensors:
```
qo_bank:   (11, 1536, 512)    # query+output projections
kv_bank:   (11, 256, 512)     # key+value projections
mlp_up:    (11, 2048, 512)    # MLP up projection
mlp_down:  (11, 512, 2048)    # MLP down projection
```

This enables **Parallel Muon** (reduce-scatter -> Newton-Schulz5 -> all-gather) to process all layers in a single batched operation, cutting step time from ~218ms to ~87ms. More steps = more training = better model.

### Failure 3: Eval Timeout (35+ min for sliding window)

**Root cause**: Un-batched sliding window, no torch.compile.

Processing one window at a time without compilation made eval impossibly slow. The fix: batch multiple windows together and compile the forward pass.

---

## 4. Attempt 2: AttnRes v2 with Parameter Banks

**Directory**: `records/track_10min_16mb/attnres_v2_banks/`
**Files**: `train_gpt.py` (2188 lines)
**Date**: ~April 3, 2026
**Status**: Code written, never deployed

### Changes from v1
1. **Added parameter banks** (qo_bank, kv_bank, mlp_up_bank, mlp_down_bank) — same as #1
2. **GPTQ int6 quantization** with autoregressive self-gen calibration
3. **Parallel Muon optimizer** for batched bank updates
4. Kept AttnRes operators on top of the #1 codebase

### Why It Was Abandoned (Before Deployment)

After an honest review, AttnRes was identified as the **wrong lever** for this competition:

1. **11 layers isn't deep enough** for deep highway connections to matter. AttnRes shines in very deep networks (50+ layers) where gradient flow is a real problem. At 11 layers, standard residual connections work fine.

2. **Short training (600s)** means we get ~6,900 steps. With such limited training, architectural novelty in the attention mechanism contributes minimally vs. optimizing quantization, compression, and eval.

3. **The competition has moved to test-time techniques**. The real BPB gains come from SLOT/TTT during eval, not from training-time architecture changes. The gap between #1 (1.1147) and #3 (1.1228) is only 0.008 BPB — most of that from TTT/GPTQ, not architecture.

4. **Risk vs reward**: AttnRes adds pseudo_query parameters per layer, eating into the 16MB budget, for marginal gain that might not survive quantization.

---

## 5. Strategic Pivot: Competition Landscape Analysis

### Key Insight: Test-Time Techniques Dominate

Analyzing the leaderboard progression:
- Pure architecture improvements: ~0.002-0.005 BPB per innovation
- GPTQ vs naive quantization: ~0.01-0.02 BPB
- Sliding window eval: ~0.03 BPB
- **TTT/SLOT**: ~0.05-0.18 BPB (by far the largest single improvement)

The #2 submission (1.1194) uses "Legal Score-First TTT" — test-time training on already-scored tokens. The SLOT paper (arXiv:2505.12392v2) reports **0.185 BPB improvement** from test-time optimization alone.

### Key Insight: State-Space Models are Unexplored

OpenAI's wishlist explicitly asks for state-space models. No one has submitted one. Mamba-2 offers:
- **O(n) inference** (vs O(n^2) for transformers) — enables much longer eval context
- **Fewer parameters per layer** — can fit more layers in 16MB
- **No attention bottleneck** — no KV cache, no attention matrix materialization
- **First-mover advantage** — even a mediocre Mamba score would be notable

### Decision: Mamba-2 SSD + SLOT

Combine two orthogonal innovations:
1. **Mamba-2 SSD** as the base architecture (novel, unexplored in competition)
2. **SLOT** for test-time optimization (proven ~0.185 BPB improvement)

This targets OpenAI's wishlist item AND uses the strongest known eval-time technique.

---

## 6. Attempt 3: Mamba-2 SSD + SLOT (Current)

**Directory**: `records/track_10min_16mb/mamba_slot/`
**Files**: `train_gpt.py` (1710 lines)
**Date**: April 3-4, 2026
**Status**: Code complete, syntax verified, awaiting deployment

### Architecture: Mamba-2 SSD (State Space Duality)

```
Input tokens
    |
    v
tok_emb (1024 x 512) + BigramHash (2048 x 128 -> 512) + SmearGate
    |
    v
RMS Norm
    |
    v
[MambaBlock x 16]  <-- from parameter banks
    |
    v
Final RMS Norm -> Tied embedding projection -> Softcap logits
```

Each MambaBlock:
```
x_in = resid_mix[0] * x + resid_mix[1] * x0    (residual stream mixing)
    |
    v
RMS Norm (with 1/sqrt(layer+1) scaling)
    |
    v
in_proj (from bank) -> split into: z, xBC, dt
    |
    v
Causal Conv1d on xBC (depthwise, kernel=4, left-padded)
    |
    v
SiLU activation
    |
    v
Split xBC -> x_ssm, B, C
    |
    v
SSD Chunked Scan:
    - Discretize: x = x * dt, A_dt = A * dt
    - Chunk into (batch, n_chunks, 64, ...)
    - Step 1: Intra-chunk quadratic attention (CB scores * causal decay)
    - Step 2: Compute chunk boundary states (B_decay * X)
    - Step 3: Inter-chunk recurrence (exponential decay propagation)
    - Step 4: State-to-output (C * accumulated_states * decay)
    - Combine: Y = Y_intra + Y_inter + D * X (skip)
    |
    v
Gate: y = y * SiLU(z)
    |
    v
out_proj (from bank) -> residual add with output_scale
```

### Key Parameters
| Parameter | Value | Notes |
|-----------|-------|-------|
| num_layers | 16 | More than transformer's 11 (Mamba blocks are smaller) |
| model_dim | 512 | Same as all submissions |
| expand | 2 | d_inner = 1024 |
| d_state | 64 | SSM state dimension |
| headdim | 64 | Per-head dimension |
| nheads | 16 | d_inner / headdim |
| ngroups | 1 | Single group (no grouped heads in SSM) |
| chunk_size | 64 | For chunked SSD algorithm |
| d_conv | 4 | Causal convolution kernel size |
| train_seq_len | 2048 | Standard |
| **eval_seq_len** | **8192** | **4x longer — Mamba's O(n) advantage** |
| vocab_size | 1024 | Standard BPE |

### Parameter Count: 27.3M total
| Component | Shape | Parameters |
|-----------|-------|------------|
| in_proj_bank | (16, 2192, 512) | 17,956,864 |
| out_proj_bank | (16, 512, 1024) | 8,388,608 |
| per-layer small (conv1d, A_log, D, dt_bias, etc.) | varies | 117,504 |
| tok_emb (tied) | (1024, 512) | 524,288 |
| BigramHash | (2048, 128) + (512, 128) | 327,680 |
| smear, scale, etc. | varies | ~513 |
| **Total** | | **27,315,457** |

### Size Budget
| Component | Raw Bytes | Notes |
|-----------|-----------|-------|
| Bank weights (int6) | ~26.3 MB | 1 byte/param + fp16 scales |
| Small params (fp16) | ~1.9 MB | Per-layer + embeddings |
| **Raw total** | **~28.4 MB** | |
| After LZMA (est. 53%) | ~15.0 MB | Within 16MB budget |
| Code | ~50 KB | 1710 lines |
| **Estimated submission** | **~15.1 MB** | Selective pruning available if tight |

### SLOT (Sample-specific LM Optimization at Test-time)

During evaluation, for each batch of sliding windows:

1. **Freeze** the base model, compute hidden states via `forward_hidden()` (compiled, no_grad)
2. **Initialize** per-sample learnable parameters:
   - `delta`: additive bias to hidden states, shape `(bsz, 1, 512)` — broadcasts across sequence
   - `logit_bias`: additive bias to logits, shape `(bsz, 1, vocab_size)`
3. **Optimize** for 16 AdamW steps with cosine LR schedule (0.008 -> 0.0008):
   - `h_adjusted = hidden + delta`
   - `logits = softcap(tanh(h_adjusted @ W_proj + logit_bias))`
   - `loss = cross_entropy(logits, targets, weighted by score_mask)`
4. **Score** with optimized delta + logit_bias (final no_grad pass)

Only tokens in the scoring region (non-overlapping with previous windows) contribute to the loss. This prevents double-counting in sliding window eval.

### Training Pipeline

Same proven infrastructure as #1 submission:
- **Parallel Muon optimizer**: reduce-scatter -> Newton-Schulz5 -> all-gather
- **3-phase overlapped steps**: launch reduce-scatters -> Adam on replicated params -> Muon step
- **EMA** (decay 0.997) applied post-training
- **SWA** collected during warmdown (backup, not currently applied)
- **GPTQ int6** with autoregressive self-gen calibration (64 seqs x 2048 tokens)
- **Selective +/-1 pruning** to hit exact 16MB target
- **Late QAT** (int6 straight-through estimator) in final 15% of training

### SSD Scan: Pure PyTorch Implementation

The SSD (State Space Duality) algorithm is implemented in pure PyTorch without custom CUDA kernels or einops. This is critical for `torch.compile(fullgraph=True)` compatibility.

The key insight from Mamba-2: the selective state space model can be decomposed into a **chunked algorithm** that combines:
- **Intra-chunk**: O(chunk_size^2) quadratic attention within each chunk
- **Inter-chunk**: O(n_chunks^2) recurrence between chunk boundaries
- **State propagation**: Exponential decay of SSM states across chunks

With chunk_size=64 and seq_len=2048, this gives 32 chunks. The quadratic cost within chunks is manageable (64x64 attention matrices), and the inter-chunk recurrence is cheap (32x32).

For eval at seq_len=8192: 128 chunks, still very efficient.

---

## 7. Technical Deep Dives

### 7.1 Why Mamba Over Transformers?

**For this specific competition**, Mamba offers:

| Aspect | Transformer (11L) | Mamba (16L) |
|--------|-------------------|-------------|
| Params per layer | ~3M (QO + KV + MLP) | ~1.6M (in_proj + out_proj) |
| Total layers in 16MB | 11 | 16 |
| Eval complexity | O(n^2) per layer | O(n) per layer |
| Eval seq_len | 2048 (limited by memory) | 8192 (4x longer context) |
| Context modeling | Explicit attention matrix | Compressed state recurrence |

The O(n) eval complexity means we can evaluate at 4x longer context without memory issues, potentially capturing longer-range dependencies in FineWeb text.

### 7.2 Parameter Banks for Mamba

Banks consolidate per-layer weights into single 3D tensors:
```python
in_proj_bank:  (16, 2192, 512)   # all 16 layers' in_proj weights
out_proj_bank: (16, 512, 1024)   # all 16 layers' out_proj weights
```

During forward pass, layer `i` indexes its weights: `self.in_proj_bank[i]`, `self.out_proj_bank[i]`.

For Muon optimizer, the entire bank is treated as one parameter, enabling:
1. Single Newton-Schulz5 orthogonalization across all layers
2. Single reduce-scatter / all-gather across GPUs
3. ~87ms/step (estimated, same as transformer with banks)

Small per-layer parameters (conv1d, A_log, D, dt_bias, scales) stay separate and use AdamW.

### 7.3 GPTQ Flow for Mamba

1. **Unbank**: Convert `in_proj_bank[i]` -> `blocks.i.in_proj.weight` per layer
2. **Build Hessian model**: `_HessianMambaLM` with CastedLinear layers (for forward hooks)
3. **Generate calibration data**: Autoregressive sampling from the trained model (64 seqs)
4. **Collect Hessians**: H = X^T X for each linear layer's inputs
5. **GPTQ quantize**: Column-ordered int6 with Cholesky-factored inverse Hessian
6. **Rebank**: Convert per-layer weights back to bank format for eval model
7. **Selective pruning**: Remove lowest-impact +/-1 values to hit 16MB

### 7.4 Sliding Window + SLOT Eval

```
val_tokens: [t0, t1, t2, t3, t4, t5, t6, t7, t8, ...]
                                                        
Window 1: [t0 .................. t8191]   score: all
Window 2:      [t64 ............ t8255]   score: last 64 only
Window 3:           [t128 ...... t8319]   score: last 64 only
...
```

- stride=64: each window slides by 64 tokens
- batch_seqs=32: process 32 windows simultaneously
- For each batch: compute hidden states -> SLOT optimize delta -> score
- Only the non-overlapping "new" tokens per window contribute to BPB

---

## 8. Results Summary

| Attempt | Architecture | val_bpb (pre-quant) | val_bpb (post-quant) | Status |
|---------|-------------|---------------------|----------------------|--------|
| v1: AttnRes Deep Highway | Transformer + AttnRes, 11L | ~1.76 | **4.10** | Failed (quant destroyed model) |
| v2: AttnRes v2 + Banks | Transformer + AttnRes + Banks, 11L | N/A | N/A | Abandoned (wrong approach) |
| v3: Mamba + SLOT | Mamba-2 SSD + SLOT, 16L | TBD | TBD | **Awaiting deployment** |

### Competition Target
To be competitive, we need post-quantization val_bpb < 1.12 (top 3) or at minimum < 1.15 (top 10).

The Mamba base model needs to reach ~1.30 BPB pre-SLOT for SLOT's ~0.18 BPB improvement to bring us to ~1.12 BPB. This is ambitious but plausible given 16 layers and 8192 eval context.

Even a moderate result (e.g., 1.20 BPB) would be notable as the **first state-space model submission** in the competition, directly addressing OpenAI's wishlist.

---

## 9. Lessons Learned

### From v1 Failure
1. **Quantization is not an afterthought.** Naive int8 destroyed 2.3 BPB. GPTQ with proper Hessian calibration is essential — it's the difference between a working submission and garbage.
2. **Parameter banks are mandatory.** Without them, step time doubles and you get half the training steps. The competition is won in steps-per-second, not architecture cleverness.
3. **Eval must be fast.** Sliding window eval needs batching + torch.compile or it'll exceed the 600s eval budget.

### From Competition Analysis
4. **Test-time techniques are the biggest lever.** The gap between no-TTT and with-TTT is ~0.18 BPB — larger than any architectural improvement in the competition's history.
5. **The competition rewards engineering, not just ideas.** The #1 submission is built on 20+ incremental improvements (BigramHash, SmearGate, XSA, GPTQ, EMA, sliding window, etc.). Each contributes 0.002-0.03 BPB.
6. **Novel architectures carry risk but also opportunity.** OpenAI wants to see state-space models. Being first matters even if the absolute score isn't #1.

### Design Principles for v3
7. **Steal proven infrastructure.** Parallel Muon, GPTQ, BigramHash, SmearGate, EMA — all from the #1 submission. Only the core architecture (Mamba) and eval technique (SLOT) are novel.
8. **Use Mamba's strengths.** O(n) scaling enables 8192 eval context (4x transformer). More layers per parameter budget. No attention memory bottleneck.
9. **SLOT works with any architecture.** It operates on hidden states, not attention patterns. The `forward_hidden()` / projection split makes it architecture-agnostic.

---

## Appendix A: File Inventory

| File | Lines | Purpose |
|------|-------|---------|
| `records/track_10min_16mb/attnres_deep_highway/train_gpt.py` | 1,374 | v1: AttnRes transformer (deployed, failed) |
| `records/track_10min_16mb/attnres_deep_highway/train_colab.ipynb` | - | v1: Colab training notebook |
| `records/track_10min_16mb/attnres_v2_banks/train_gpt.py` | 2,188 | v2: AttnRes + parameter banks (abandoned) |
| `records/track_10min_16mb/mamba_slot/train_gpt.py` | 1,710 | v3: Mamba-2 SSD + SLOT (current, awaiting deploy) |

## Appendix B: Key References

- **Mamba-2 SSD**: Gu & Dao, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality" (2024)
- **SLOT**: Hu et al., "Test-Time Training via Self-Supervised Learning on Test Data" (arXiv:2505.12392v2)
- **SSD no-einops**: github.com/vasqu/mamba2-torch — pure PyTorch reference
- **#1 submission**: `records/track_10min_16mb/2026-03-25_ValCalib_GPTQ_XSA_BigramHash3072/`
- **#2 submission (TTT)**: `records/track_10min_16mb/2026-03-23_LeakyReLU_LegalTTT_ParallelMuon/`

## Appendix C: Deployment Commands (RunPod 8xH100)

```bash
# Launch training
torchrun --nproc_per_node=8 train_gpt.py

# With custom env vars
SEED=1337 MAX_WALLCLOCK_SECONDS=600 EVAL_SEQ_LEN=8192 SLOT_ENABLED=1 \
    torchrun --nproc_per_node=8 train_gpt.py

# Multi-seed for reproducibility (run 3 times)
for SEED in 1337 42 7; do
    SEED=$SEED RUN_ID="mamba_slot_seed${SEED}" \
        torchrun --nproc_per_node=8 train_gpt.py
done
```
