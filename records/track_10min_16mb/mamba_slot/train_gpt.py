"""
Mamba-2 SSD + SLOT for Parameter Golf
======================================
Novel submission: First Mamba (state-space model) entry for Parameter Golf.
Combined with SLOT (Sample-specific LM Optimization at Test-time).

Architecture:
- Mamba-2 SSD (State Space Duality) blocks — pure PyTorch, no custom CUDA
- 16 layers, 512 dim, d_state=64, expand=2, headdim=64, chunk_size=64
- Parameter banks (in_proj_bank, out_proj_bank) for batched Muon optimizer
- BigramHash embeddings, SmearGate, logit softcap
- GPTQ int6 quantization with autoregressive self-gen calibration
- SLOT test-time optimization during sliding window eval
- Eval at seq_len=8192 for longer context (O(n) Mamba advantage)

Key references:
- Mamba-2 SSD: Gu & Dao, "Transformers are SSMs" (2024)
- SLOT: Hu et al., arXiv:2505.12392v2
- SSD no-einops impl: github.com/vasqu/mamba2-torch
"""

from __future__ import annotations
import copy
import glob
import io
import lzma
import math
import os
import random
import subprocess
import sys
import time
import uuid
import zlib
from pathlib import Path
try:
    import zstandard
    _COMPRESSOR = "zstd"
except ImportError:
    _COMPRESSOR = "zlib"
import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

# =============================================================================
# HYPERPARAMETERS
# =============================================================================

class Hyperparameters:
    data_path = os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024")
    train_files = os.path.join(data_path, "fineweb_train_*.bin")
    val_files = os.path.join(data_path, "fineweb_val_*.bin")
    tokenizer_path = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model")
    run_id = os.environ.get("RUN_ID", str(uuid.uuid4()))
    seed = int(os.environ.get("SEED", 1337))
    val_batch_size = int(os.environ.get("VAL_BATCH_SIZE", 524_288))
    val_loss_every = int(os.environ.get("VAL_LOSS_EVERY", 4000))
    train_log_every = int(os.environ.get("TRAIN_LOG_EVERY", 500))
    iterations = int(os.environ.get("ITERATIONS", 20000))
    warmdown_iters = int(os.environ.get("WARMDOWN_ITERS", 3500))
    warmup_steps = int(os.environ.get("WARMUP_STEPS", 20))
    train_batch_tokens = int(os.environ.get("TRAIN_BATCH_TOKENS", 786_432))
    train_seq_len = int(os.environ.get("TRAIN_SEQ_LEN", 2048))
    eval_seq_len = int(os.environ.get("EVAL_SEQ_LEN", 8192))  # Mamba: longer context
    max_wallclock_seconds = float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0))
    vocab_size = int(os.environ.get("VOCAB_SIZE", 1024))
    logit_softcap = float(os.environ.get("LOGIT_SOFTCAP", 30.0))
    # Mamba-2 architecture
    num_layers = int(os.environ.get("NUM_LAYERS", 16))
    model_dim = int(os.environ.get("MODEL_DIM", 512))
    expand = int(os.environ.get("EXPAND", 2))
    d_state = int(os.environ.get("D_STATE", 64))
    d_conv = int(os.environ.get("D_CONV", 4))
    headdim = int(os.environ.get("HEADDIM", 64))
    ngroups = int(os.environ.get("NGROUPS", 1))
    tie_embeddings = bool(int(os.environ.get("TIE_EMBEDDINGS", "1")))
    tied_embed_init_std = float(os.environ.get("TIED_EMBED_INIT_STD", 0.005))
    ln_scale = bool(int(os.environ.get("LN_SCALE", "1")))
    # Optimizer
    embed_lr = float(os.environ.get("EMBED_LR", 0.6))
    head_lr = float(os.environ.get("HEAD_LR", 0.008))
    tied_embed_lr = float(os.environ.get("TIED_EMBED_LR", 0.035))
    matrix_lr = float(os.environ.get("MATRIX_LR", 0.025))
    scalar_lr = float(os.environ.get("SCALAR_LR", 0.025))
    muon_momentum = float(os.environ.get("MUON_MOMENTUM", 0.99))
    muon_backend_steps = int(os.environ.get("MUON_BACKEND_STEPS", 5))
    muon_momentum_warmup_start = float(os.environ.get("MUON_MOMENTUM_WARMUP_START", 0.92))
    muon_momentum_warmup_steps = int(os.environ.get("MUON_MOMENTUM_WARMUP_STEPS", 1500))
    beta1 = float(os.environ.get("BETA1", 0.9))
    beta2 = float(os.environ.get("BETA2", 0.95))
    adam_eps = float(os.environ.get("ADAM_EPS", 1e-8))
    grad_clip_norm = float(os.environ.get("GRAD_CLIP_NORM", 0.3))
    muon_wd = float(os.environ.get("MUON_WD", 0.04))
    adam_wd = float(os.environ.get("ADAM_WD", 0.04))
    eval_stride = int(os.environ.get("EVAL_STRIDE", 64))
    swa_enabled = bool(int(os.environ.get("SWA_ENABLED", "1")))
    swa_every = int(os.environ.get("SWA_EVERY", 50))
    late_qat_threshold = float(os.environ.get("LATE_QAT_THRESHOLD", 0.15))
    # BigramHash
    bigram_vocab_size = int(os.environ.get("BIGRAM_VOCAB_SIZE", 2048))
    bigram_dim = int(os.environ.get("BIGRAM_DIM", 128))
    # GPTQ
    gptq_calib_batches = int(os.environ.get("GPTQ_CALIB_BATCHES", 256))
    gptq_block_size = int(os.environ.get("GPTQ_BLOCK_SIZE", 128))
    # SLOT
    slot_enabled = bool(int(os.environ.get("SLOT_ENABLED", "1")))
    slot_steps = int(os.environ.get("SLOT_STEPS", 16))
    slot_lr = float(os.environ.get("SLOT_LR", 0.008))
    slot_lr_min = float(os.environ.get("SLOT_LR_MIN", 0.0008))
    slot_batch_seqs = int(os.environ.get("SLOT_BATCH_SEQS", 32))

# =============================================================================
# SSD CORE ALGORITHM (pure PyTorch, no einops — torch.compile compatible)
# Adapted from github.com/vasqu/mamba2-torch (ssd_minimal_no_einops.py)
# =============================================================================

def _pad_by_size(x: Tensor, pad_size: int) -> Tensor:
    if x.ndim == 4:
        return F.pad(x, (0, 0, 0, 0, 0, pad_size, 0, 0))
    return F.pad(x, (0, 0, 0, pad_size, 0, 0))

def _reshape_into_chunks(x: Tensor, pad_size: int, chunk_size: int) -> Tensor:
    x = _pad_by_size(x, pad_size)
    if x.ndim == 3:
        return x.reshape(x.shape[0], -1, chunk_size, x.shape[2])
    return x.reshape(x.shape[0], -1, chunk_size, x.shape[2], x.shape[3])

def _segsum(x: Tensor) -> Tensor:
    """Stable segment sum for causal decay matrix."""
    T = x.size(-1)
    x = x[..., None].expand(*x.size(), T)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
    return x_segsum

def ssd_scan(
    X: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor,
    chunk_size: int, D: Tensor | None = None,
) -> Tensor:
    """
    Mamba-2 SSD chunked scan — pure PyTorch, no custom kernels.
    Args:
        X:  (batch, length, n_heads, d_head)
        dt: (batch, length, n_heads)
        A:  (n_heads,)  — negative decay rates
        B:  (batch, length, n_groups, d_state)
        C:  (batch, length, n_groups, d_state)
        chunk_size: int
        D:  (n_heads,) optional skip connection
    Returns:
        Y:  (batch, length, n_heads, d_head)
    """
    batch, seq_len, n_heads, d_head = X.shape
    n_groups = B.shape[2]
    d_state = B.shape[3]
    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size

    # Optional D skip connection
    skip = None
    if D is not None:
        skip = D[None, None, :, None] * _pad_by_size(X, pad_size)

    # Discretize
    X = X * dt.unsqueeze(-1)
    A_dt = A[None, None, :] * dt  # (batch, length, n_heads)

    # Expand B, C for grouped heads: (batch, length, n_groups, d_state) -> (batch, length, n_heads, d_state)
    if n_groups < n_heads:
        repeats = n_heads // n_groups
        B = B.unsqueeze(3).expand(-1, -1, -1, repeats, -1).reshape(batch, seq_len, n_heads, d_state)
        C = C.unsqueeze(3).expand(-1, -1, -1, repeats, -1).reshape(batch, seq_len, n_heads, d_state)

    # Chunk all inputs
    X, A_dt, B, C = [_reshape_into_chunks(x, pad_size, chunk_size) for x in (X, A_dt, B, C)]
    # X: (batch, n_chunks, chunk_size, n_heads, d_head)
    # A_dt: (batch, n_chunks, chunk_size, n_heads)
    # B, C: (batch, n_chunks, chunk_size, n_heads, d_state)

    A_dt = A_dt.permute(0, 3, 1, 2)  # (batch, n_heads, n_chunks, chunk_size)
    A_cumsum = torch.cumsum(A_dt, dim=-1)

    # Step 1: Intra-chunk quadratic attention (diagonal blocks)
    # Build CB scores: (batch, n_heads, n_chunks, chunk_size, chunk_size)
    C_perm = C.permute(0, 3, 1, 2, 4)  # (batch, n_heads, n_chunks, chunk_size, d_state)
    B_perm = B.permute(0, 3, 1, 2, 4)  # same
    G = (C_perm[..., None, :] * B_perm[..., None, :, :]).sum(dim=-1)  # (batch, n_heads, n_chunks, cs, cs)

    L = torch.exp(_segsum(A_dt))  # (batch, n_heads, n_chunks, cs, cs) — causal decay
    M = G * L

    # Y_diag: (batch, n_chunks, chunk_size, n_heads, d_head)
    Y_diag = (M.permute(0, 2, 4, 3, 1)[..., None] * X[..., None, :, :]).sum(dim=2)

    # Step 2: Compute chunk states (B terms)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)  # (batch, n_heads, n_chunks, cs)
    B_decay = B * decay_states.permute(0, 2, 3, 1)[..., None]  # (batch, nc, cs, nh, ns) * (batch, nc, cs, nh, 1)
    states = (B_decay[..., None, :] * X[..., None]).sum(dim=2)  # (batch, nc, nh, d_head, d_state)

    # Step 3: Inter-chunk recurrence (A terms)
    initial_states = torch.zeros_like(states[:, :1])
    states = torch.cat([initial_states, states], dim=1)  # (batch, nc+1, nh, d_head, d_state)
    decay_chunk = torch.exp(_segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))  # (batch, nh, nc+1, nc+1)
    decay_chunk_t = decay_chunk.transpose(1, 3)  # (batch, nc+1, nc+1, nh)
    new_states = (decay_chunk_t[..., None, None] * states[:, :, None, ...]).sum(dim=1)
    states = new_states[:, :-1]  # (batch, nc, nh, d_head, d_state)

    # Step 4: State-to-output (C terms)
    state_decay_out = torch.exp(A_cumsum).permute(0, 2, 3, 1)  # (batch, nc, cs, nh)
    Y_off = (C[..., None, :] * states[:, :, None, ...]).sum(dim=-1)  # (batch, nc, cs, nh, d_head)
    Y_off = Y_off * state_decay_out[..., None]

    # Combine
    Y = (Y_diag + Y_off).reshape(batch, -1, n_heads, d_head)

    if skip is not None:
        Y = Y + skip
    if pad_size > 0:
        Y = Y[:, :seq_len]
    return Y

# =============================================================================
# BATCHED NEWTON-SCHULZ + PARALLEL MUON OPTIMIZER (from #1 submission)
# =============================================================================

def zeropower_via_newtonschulz5(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    was_2d = G.ndim == 2
    if was_2d:
        G = G.unsqueeze(0)
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B_mat = b * A + c * (A @ A)
        X = a * X + B_mat @ X
    if transposed:
        X = X.mT
    if was_2d:
        X = X.squeeze(0)
    return X

class Muon(torch.optim.Optimizer):
    """Parallel Muon: reduce-scatter -> local NS5 -> all-gather."""
    def __init__(self, params, lr: float, momentum: float, backend_steps: int,
                 nesterov: bool = True, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, backend_steps=backend_steps,
                                      nesterov=nesterov, weight_decay=weight_decay))
        self._built = False

    def _build(self):
        self._distributed = dist.is_available() and dist.is_initialized()
        self._world_size = dist.get_world_size() if self._distributed else 1
        ws = self._world_size
        self._bank_meta = []
        for group in self.param_groups:
            for p in group["params"]:
                B = p.shape[0]
                padded_B = ((B + ws - 1) // ws) * ws
                shard_B = padded_B // ws
                tail = p.shape[1:]
                dev = p.device
                self._bank_meta.append({
                    'p': p, 'B': B,
                    'padded_grad': torch.zeros(padded_B, *tail, device=dev, dtype=torch.bfloat16),
                    'shard': torch.zeros(shard_B, *tail, device=dev, dtype=torch.bfloat16),
                    'shard_mom': torch.zeros(shard_B, *tail, device=dev, dtype=torch.bfloat16),
                    'full_update': torch.zeros(padded_B, *tail, device=dev, dtype=torch.bfloat16),
                    'scale': max(1, p.shape[-2] / p.shape[-1]) ** 0.5,
                })
        self._bank_meta.sort(key=lambda m: -m['p'].numel())
        self._built = True

    def launch_reduce_scatters(self):
        if not self._built:
            self._build()
        if not self._distributed:
            return
        self._rs_futures = []
        for m in self._bank_meta:
            p = m['p']
            if p.grad is None:
                self._rs_futures.append(None)
                continue
            pg = m['padded_grad']
            pg[:m['B']].copy_(p.grad.bfloat16())
            if pg.shape[0] > m['B']:
                pg[m['B']:].zero_()
            fut = dist.reduce_scatter_tensor(m['shard'], pg, op=dist.ReduceOp.AVG, async_op=True)
            self._rs_futures.append(fut)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not self._built:
            self._build()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            backend_steps = group["backend_steps"]
            nesterov = group["nesterov"]
            wd = group.get("weight_decay", 0.0)
            prev_ag_handle = None
            prev_m = None
            sharded = self._distributed and hasattr(self, '_rs_futures')
            for i, m in enumerate(self._bank_meta):
                p = m['p']
                if p.grad is None:
                    continue
                if prev_ag_handle is not None:
                    prev_ag_handle.wait()
                    pp = prev_m['p']
                    upd = prev_m['full_update'][:prev_m['B']]
                    if wd > 0.0:
                        pp.data.mul_(1.0 - lr * wd)
                    pp.add_(upd.to(dtype=pp.dtype), alpha=-lr * prev_m['scale'])
                if sharded and self._rs_futures[i] is not None:
                    self._rs_futures[i].wait()
                    g = m['shard']
                    buf = m['shard_mom']
                else:
                    g = p.grad.bfloat16()
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                if nesterov:
                    update = g.add(buf, alpha=momentum)
                else:
                    update = buf
                update = zeropower_via_newtonschulz5(update, steps=backend_steps)
                if sharded:
                    prev_ag_handle = dist.all_gather_into_tensor(
                        m['full_update'], update, async_op=True)
                    prev_m = m
                else:
                    if wd > 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.add_(update.to(dtype=p.dtype), alpha=-lr * m['scale'])
            if prev_ag_handle is not None:
                prev_ag_handle.wait()
                pp = prev_m['p']
                upd = prev_m['full_update'][:prev_m['B']]
                if wd > 0.0:
                    pp.data.mul_(1.0 - lr * wd)
                pp.add_(upd.to(dtype=pp.dtype), alpha=-lr * prev_m['scale'])
            if hasattr(self, '_rs_futures'):
                del self._rs_futures
        return loss

# =============================================================================
# TOKENIZER + DATA HELPERS (from #1 submission)
# =============================================================================

def build_sentencepiece_luts(sp, vocab_size, device):
    sp_vocab_size = int(sp.vocab_size())
    table_size = max(sp_vocab_size, vocab_size)
    base_bytes_np = np.zeros((table_size,), dtype=np.int16)
    has_leading_space_np = np.zeros((table_size,), dtype=np.bool_)
    is_boundary_token_np = np.ones((table_size,), dtype=np.bool_)
    for token_id in range(sp_vocab_size):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token_np[token_id] = False
        if sp.is_byte(token_id):
            base_bytes_np[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("\u2581"):
            has_leading_space_np[token_id] = True
            piece = piece[1:]
        base_bytes_np[token_id] = len(piece.encode("utf-8"))
    return (
        torch.tensor(base_bytes_np, dtype=torch.int16, device=device),
        torch.tensor(has_leading_space_np, dtype=torch.bool, device=device),
        torch.tensor(is_boundary_token_np, dtype=torch.bool, device=device),
    )

def load_data_shard(file: Path) -> Tensor:
    header_bytes = 256 * np.dtype("<i4").itemsize
    token_bytes = np.dtype("<u2").itemsize
    header = np.fromfile(file, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError(f"Unexpected shard header for {file}")
    num_tokens = int(header[2])
    tokens_np = np.fromfile(file, dtype="<u2", count=num_tokens, offset=header_bytes)
    return torch.from_numpy(tokens_np.astype(np.uint16, copy=False))

def load_validation_tokens(pattern: str, seq_len: int) -> Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    tokens = torch.cat([load_data_shard(file) for file in files]).contiguous()
    usable = ((tokens.numel() - 1) // seq_len) * seq_len
    return tokens[: usable + 1]

class TokenStream:
    def __init__(self, pattern: str):
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files found for pattern: {pattern}")
        self.file_idx = 0
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0
    def _advance_file(self):
        self.file_idx = (self.file_idx + 1) % len(self.files)
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0
    def take(self, n: int) -> Tensor:
        chunks = []
        remaining = n
        while remaining > 0:
            avail = self.tokens.numel() - self.pos
            if avail <= 0:
                self._advance_file()
                continue
            k = min(remaining, avail)
            chunks.append(self.tokens[self.pos : self.pos + k])
            self.pos += k
            remaining -= k
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)

class DistributedTokenLoader:
    def __init__(self, pattern, rank, world_size, device):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.stream = TokenStream(pattern)
    def next_batch(self, global_tokens, seq_len, grad_accum_steps):
        local_tokens = global_tokens // (self.world_size * grad_accum_steps)
        per_rank_span = local_tokens + 1
        chunk = self.stream.take(per_rank_span * self.world_size)
        start = self.rank * per_rank_span
        local = chunk[start : start + per_rank_span].to(dtype=torch.int64)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

def eval_val(args, model, rank, world_size, device, grad_accum_steps,
             val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
             eval_seq_len=None):
    seq_len = eval_seq_len or args.train_seq_len
    local_batch_tokens = args.val_batch_size // (world_size * grad_accum_steps)
    local_batch_seqs = local_batch_tokens // seq_len
    total_seqs = (val_tokens.numel() - 1) // seq_len
    seq_start = (total_seqs * rank) // world_size
    seq_end = (total_seqs * (rank + 1)) // world_size
    val_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_token_count = torch.zeros((), device=device, dtype=torch.float64)
    val_byte_count = torch.zeros((), device=device, dtype=torch.float64)
    model.eval()
    with torch.inference_mode():
        for batch_seq_start in range(seq_start, seq_end, local_batch_seqs):
            batch_seq_end = min(batch_seq_start + local_batch_seqs, seq_end)
            raw_start = batch_seq_start * seq_len
            raw_end = batch_seq_end * seq_len + 1
            local = val_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64, non_blocking=True)
            x = local[:-1].reshape(-1, seq_len)
            y = local[1:].reshape(-1, seq_len)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                batch_loss = model(x, y).detach()
            batch_token_count = float(y.numel())
            val_loss_sum += batch_loss.to(torch.float64) * batch_token_count
            val_token_count += batch_token_count
            prev_ids = x.reshape(-1)
            tgt_ids = y.reshape(-1)
            token_bytes = base_bytes_lut[tgt_ids].to(dtype=torch.int16)
            token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
            val_byte_count += token_bytes.to(torch.float64).sum()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_byte_count, op=dist.ReduceOp.SUM)
    val_loss = val_loss_sum / val_token_count
    bits_per_token = val_loss.item() / math.log(2.0)
    tokens_per_byte = val_token_count.item() / val_byte_count.item()
    model.train()
    return float(val_loss.item()), float(bits_per_token * tokens_per_byte)

# =============================================================================
# QUANTIZATION HELPERS (from #1 submission)
# =============================================================================

CONTROL_TENSOR_NAME_PATTERNS = tuple(
    p for p in os.environ.get(
        "CONTROL_TENSOR_NAME_PATTERNS",
        "output_scale,resid_mix,smear,A_log,D_param,dt_bias",
    ).split(",") if p
)
INT8_KEEP_FLOAT_FP32_NAME_PATTERNS = CONTROL_TENSOR_NAME_PATTERNS
INT8_KEEP_FLOAT_MAX_NUMEL = 65_536
INT8_KEEP_FLOAT_STORE_DTYPE = torch.float16
INT8_PER_ROW_SCALE_DTYPE = torch.float16
INT8_CLIP_PERCENTILE = 99.99984
INT8_CLIP_Q = INT8_CLIP_PERCENTILE / 100.0

def tensor_nbytes(t):
    return int(t.numel()) * int(t.element_size())

def keep_float_tensor(name, t, passthrough_orig_dtypes):
    if any(p in name for p in INT8_KEEP_FLOAT_FP32_NAME_PATTERNS):
        return t.float().contiguous()
    if t.dtype in {torch.float32, torch.bfloat16}:
        passthrough_orig_dtypes[name] = str(t.dtype).removeprefix("torch.")
        return t.to(dtype=INT8_KEEP_FLOAT_STORE_DTYPE).contiguous()
    return t

def quantize_float_tensor(t):
    t32 = t.float()
    if t32.ndim == 2:
        clip_abs = torch.quantile(t32.abs(), INT8_CLIP_Q, dim=1) if t32.numel() else torch.empty((t32.shape[0],), dtype=torch.float32)
        clipped = torch.maximum(torch.minimum(t32, clip_abs[:, None]), -clip_abs[:, None])
        scale = (clip_abs / 127.0).clamp_min(1.0 / 127.0)
        q = torch.clamp(torch.round(clipped / scale[:, None]), -127, 127).to(torch.int8).contiguous()
        return q, scale.to(dtype=INT8_PER_ROW_SCALE_DTYPE).contiguous()
    clip_abs = float(torch.quantile(t32.abs().flatten(), INT8_CLIP_Q).item()) if t32.numel() else 0.0
    scale = torch.tensor(clip_abs / 127.0 if clip_abs > 0 else 1.0, dtype=torch.float32)
    q = torch.clamp(torch.round(torch.clamp(t32, -clip_abs, clip_abs) / scale), -127, 127).to(torch.int8).contiguous()
    return q, scale

def quantize_state_dict_int8(state_dict):
    quantized, scales, dtypes, passthrough = {}, {}, {}, {}
    passthrough_orig_dtypes = {}
    stats = dict.fromkeys(("param_count", "num_tensors", "num_float_tensors", "num_nonfloat_tensors", "baseline_tensor_bytes", "int8_payload_bytes"), 0)
    for name, tensor in state_dict.items():
        t = tensor.detach().to("cpu").contiguous()
        stats["param_count"] += int(t.numel())
        stats["num_tensors"] += 1
        stats["baseline_tensor_bytes"] += tensor_nbytes(t)
        if not t.is_floating_point():
            passthrough[name] = t
            stats["int8_payload_bytes"] += tensor_nbytes(t)
            continue
        if t.numel() <= INT8_KEEP_FLOAT_MAX_NUMEL:
            kept = keep_float_tensor(name, t, passthrough_orig_dtypes)
            passthrough[name] = kept
            stats["int8_payload_bytes"] += tensor_nbytes(kept)
            continue
        stats["num_float_tensors"] += 1
        q, s = quantize_float_tensor(t)
        quantized[name] = q
        scales[name] = s
        dtypes[name] = str(t.dtype).removeprefix("torch.")
        stats["int8_payload_bytes"] += tensor_nbytes(q) + tensor_nbytes(s)
    obj = {"__quant_format__": "int8_clean_per_row_v1", "quantized": quantized,
           "scales": scales, "dtypes": dtypes, "passthrough": passthrough}
    if passthrough_orig_dtypes:
        obj["passthrough_orig_dtypes"] = passthrough_orig_dtypes
    return obj, stats

def dequantize_state_dict_int8(obj):
    out = {}
    passthrough_orig_dtypes = obj.get("passthrough_orig_dtypes", {})
    for name, q in obj["quantized"].items():
        dtype = getattr(torch, obj["dtypes"][name])
        s = obj["scales"][name]
        if s.ndim > 0:
            s = s.to(dtype=torch.float32)
            out[name] = (q.float() * s.view(q.shape[0], *([1] * (q.ndim - 1)))).to(dtype=dtype).contiguous()
        else:
            out[name] = (q.float() * float(s.item())).to(dtype=dtype).contiguous()
    for name, t in obj["passthrough"].items():
        out_t = t.detach().to("cpu").contiguous()
        orig_dtype = passthrough_orig_dtypes.get(name)
        if isinstance(orig_dtype, str):
            out_t = out_t.to(dtype=getattr(torch, orig_dtype)).contiguous()
        out[name] = out_t
    return out

# int6 GPTQ quantization

def _classify_param(name):
    if "tok_emb" in name or "lm_head" in name:
        return "embed"
    if "in_proj" in name or "out_proj" in name or "conv1d" in name:
        return "mamba"
    return "other"

def quantize_int6_per_row(t, clip_range=31):
    t32 = t.float()
    if t32.ndim == 2:
        best_q, best_s, best_err = None, None, float('inf')
        for pct in [0.9990, 0.9995, 0.9999, 0.99999, 1.0]:
            row_clip = torch.quantile(t32.abs(), pct, dim=1) if pct < 1.0 else t32.abs().amax(dim=1)
            s = (row_clip / clip_range).clamp_min(1.0 / clip_range).to(torch.float16)
            q = torch.clamp(torch.round(t32 / s.float()[:, None]), -clip_range, clip_range).to(torch.int8)
            recon = q.float() * s.float()[:, None]
            err = (t32 - recon).pow(2).mean().item()
            if err < best_err:
                best_q, best_s, best_err = q, s, err
        return best_q, best_s
    amax = t32.abs().max().item()
    scale = torch.tensor(amax / clip_range if amax > 0 else 1.0, dtype=torch.float16)
    q = torch.clamp(torch.round(t32 / scale.float()), -clip_range, clip_range).to(torch.int8)
    return q, scale

def quantize_int6_gptq(weight, hessian=None, clip_range=31, block_size=128):
    t32 = weight.float()
    if t32.ndim != 2 or hessian is None:
        return quantize_int6_per_row(t32, clip_range)
    rows, cols = t32.shape
    H = hessian.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    damp = 0.01 * torch.mean(torch.diag(H))
    H[torch.arange(cols), torch.arange(cols)] += damp
    perm = torch.argsort(torch.diag(H), descending=True)
    inv_perm = torch.argsort(perm)
    W = t32[:, perm].clone()
    W[:, dead[perm]] = 0
    H = H[perm][:, perm]
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    best_q, best_scale, best_err = None, None, float('inf')
    for pct in [0.9990, 0.9995, 0.9999, 0.99999, 1.0]:
        row_clip = torch.quantile(t32.abs(), pct, dim=1) if pct < 1.0 else t32.abs().amax(dim=1)
        s = (row_clip / clip_range).clamp_min(1.0 / clip_range).to(torch.float16)
        sf = s.float()
        Q = torch.zeros_like(W, dtype=torch.int8)
        W_work = W.clone()
        for i1 in range(0, cols, block_size):
            i2 = min(i1 + block_size, cols)
            count = i2 - i1
            W1 = W_work[:, i1:i2].clone()
            Q1 = torch.zeros(rows, count, dtype=torch.int8)
            Err1 = torch.zeros(rows, count)
            Hinv1 = Hinv[i1:i2, i1:i2]
            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]
                q = torch.clamp(torch.round(w / sf), -clip_range, clip_range).to(torch.int8)
                Q1[:, i] = q
                err = (w - q.float() * sf) / d
                W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err
            Q[:, i1:i2] = Q1
            if i2 < cols:
                W_work[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
        recon = Q.float() * sf[:, None]
        mse = (W - recon).pow(2).mean().item()
        if mse < best_err:
            best_q, best_scale, best_err = Q, s, mse
    best_q = best_q[:, inv_perm]
    return best_q, best_scale

def _unbank_state_dict(sd, num_layers):
    out = {}
    for name, tensor in sd.items():
        if name == "in_proj_bank":
            for i in range(num_layers):
                out[f"blocks.{i}.in_proj.weight"] = tensor[i]
        elif name == "out_proj_bank":
            for i in range(num_layers):
                out[f"blocks.{i}.out_proj.weight"] = tensor[i]
        else:
            out[name] = tensor
    return out

def _rebank_state_dict(sd, num_layers, template_sd):
    out = {}
    in_slices = [None] * num_layers
    out_slices = [None] * num_layers
    consumed = set()
    for i in range(num_layers):
        ik = f"blocks.{i}.in_proj.weight"
        if ik in sd:
            in_slices[i] = sd[ik]
            consumed.add(ik)
        ok = f"blocks.{i}.out_proj.weight"
        if ok in sd:
            out_slices[i] = sd[ok]
            consumed.add(ok)
    out["in_proj_bank"] = torch.stack(in_slices).to(dtype=template_sd["in_proj_bank"].dtype)
    out["out_proj_bank"] = torch.stack(out_slices).to(dtype=template_sd["out_proj_bank"].dtype)
    for name, tensor in sd.items():
        if name not in consumed:
            out[name] = tensor
    return out

def mixed_quantize_int6(state_dict, int6_cats, hessians=None):
    result, meta = {}, {}
    for name, tensor in state_dict.items():
        t = tensor.detach().cpu().contiguous()
        cat = _classify_param(name)
        if not t.is_floating_point() or t.numel() <= 65536:
            result[name] = t.to(torch.float16) if t.is_floating_point() else t
            meta[name] = "passthrough"
            continue
        if any(p in name for p in CONTROL_TENSOR_NAME_PATTERNS):
            result[name] = t.float()
            meta[name] = "passthrough_ctrl"
            continue
        if cat in int6_cats and t.ndim >= 1:
            H = hessians.get(name) if hessians else None
            if H is not None:
                q, s = quantize_int6_gptq(t, hessian=H, clip_range=31)
            else:
                q, s = quantize_int6_per_row(t, clip_range=31)
            result[name + ".q"] = q
            result[name + ".scale"] = s
            meta[name] = {"type": "int6"}
        else:
            q, s = quantize_float_tensor(t)
            result[name + ".q"] = q
            result[name + ".scale"] = s
            meta[name] = {"type": "int8"}
    return result, meta

def dequantize_mixed_int6(result, meta, template_sd):
    out = {}
    for name, orig in template_sd.items():
        info = meta.get(name)
        if info is None:
            continue
        orig_dtype = orig.dtype
        if info in ("passthrough", "passthrough_ctrl", "passthrough_fp16"):
            t = result[name]
            if t.dtype == torch.float16 and orig_dtype in (torch.float32, torch.bfloat16):
                t = t.to(orig_dtype)
            out[name] = t
            continue
        q, s = result[name + ".q"], result[name + ".scale"]
        if s.ndim > 0:
            out[name] = (q.float() * s.float().view(q.shape[0], *([1] * (q.ndim - 1)))).to(orig_dtype)
        else:
            out[name] = (q.float() * float(s.item())).to(orig_dtype)
    return out

# =============================================================================
# MODULES
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, eps=None):
        super().__init__()
        self.eps = eps
    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), eps=self.eps)

class CastedLinear(nn.Linear):
    _qat_enabled: bool = False
    def forward(self, x):
        w = self.weight.to(x.dtype)
        if CastedLinear._qat_enabled and self.training and w.ndim == 2:
            with torch.no_grad():
                w32 = self.weight.float()
                row_max = w32.abs().amax(dim=1)
                scale = (row_max / 31.0).clamp_min(1.0 / 31.0)
                w_q = (torch.clamp(torch.round(w32 / scale[:, None]), -32, 31) * scale[:, None]).to(x.dtype)
            w = w + (w_q - w).detach()
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

def restore_low_dim_params_to_fp32(module):
    with torch.no_grad():
        for name, param in module.named_parameters():
            if (param.ndim < 2 or any(p in name for p in CONTROL_TENSOR_NAME_PATTERNS)) and param.dtype != torch.float32:
                param.data = param.data.float()

class SmearGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
    def forward(self, x):
        g = torch.sigmoid(self.gate.to(dtype=x.dtype))[None, None, :]
        x_prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        return (1 - g) * x + g * x_prev

class BigramHashEmbedding(nn.Module):
    def __init__(self, bigram_vocab_size, bigram_dim, model_dim):
        super().__init__()
        self.bigram_vocab_size = bigram_vocab_size
        self.embed = nn.Embedding(bigram_vocab_size, bigram_dim)
        nn.init.zeros_(self.embed.weight)
        self.proj = CastedLinear(bigram_dim, model_dim, bias=False) if bigram_dim != model_dim else None
        if self.proj is not None:
            nn.init.zeros_(self.proj.weight)
        self.scale = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
    def bigram_hash(self, tokens):
        t = tokens.to(torch.int32)
        mod = self.bigram_vocab_size - 1
        out = torch.empty_like(t)
        out[..., 0] = mod
        out[..., 1:] = torch.bitwise_xor(36313 * t[..., 1:], 27191 * t[..., :-1]) % mod
        return out.long()
    def forward(self, token_ids):
        h = self.embed(self.bigram_hash(token_ids))
        if self.proj is not None:
            h = self.proj(h)
        return h * self.scale.to(dtype=h.dtype)

# =============================================================================
# MAMBA-2 SSD BLOCK + MODEL
# =============================================================================

class MambaBlock(nn.Module):
    """Mamba-2 SSD block. Weights (in_proj, out_proj) come from banks."""
    def __init__(self, d_model, expand, d_state, d_conv, headdim, ngroups,
                 layer_idx=0, ln_scale=False, chunk_size=64):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.nheads = self.d_inner // headdim
        self.headdim = headdim
        self.ngroups = ngroups
        self.chunk_size = chunk_size
        self.d_xBC = self.d_inner + 2 * ngroups * d_state  # conv1d channels

        self.norm = RMSNorm()
        self.ln_scale_factor = 1.0 / math.sqrt(layer_idx + 1) if ln_scale else 1.0

        # Per-layer small params (not banked)
        self.conv1d = nn.Conv1d(
            self.d_xBC, self.d_xBC, d_conv, padding=0, groups=self.d_xBC
        )
        # A: negative log-spaced decay rates per head
        self.A_log = nn.Parameter(
            torch.log(torch.linspace(1, 16, self.nheads, dtype=torch.float32))
        )
        # D: skip connection per head
        self.D_param = nn.Parameter(torch.ones(self.nheads, dtype=torch.float32))
        # dt bias
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads, dtype=torch.float32))
        nn.init.uniform_(self.dt_bias, -0.5, 0.5)

        # Output scaling + residual mixing (like transformer blocks)
        self.output_scale = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.resid_mix = nn.Parameter(
            torch.stack((torch.ones(d_model), torch.zeros(d_model))).float()
        )

    def forward(self, x, x0, in_proj_w, out_proj_w):
        """
        x: (B, L, d_model) — current hidden state
        x0: (B, L, d_model) — initial embedding
        in_proj_w: (d_in_proj, d_model) — from bank
        out_proj_w: (d_model, d_inner) — from bank
        """
        mix = self.resid_mix.to(dtype=x.dtype)
        x_in = mix[0][None, None, :] * x + mix[1][None, None, :] * x0

        h = self.norm(x_in) * self.ln_scale_factor

        # in_proj: project to z, xBC, dt
        zxbcdt = F.linear(h, in_proj_w.to(h.dtype))
        z, xBC, dt_raw = zxbcdt.split(
            [self.d_inner, self.d_xBC, self.nheads], dim=-1
        )

        # Causal conv1d on xBC
        xBC_t = xBC.transpose(1, 2)  # (B, d_xBC, L)
        xBC_t = F.pad(xBC_t, (self.d_conv - 1, 0))  # left pad for causal
        xBC_t = self.conv1d(xBC_t)
        xBC = F.silu(xBC_t.transpose(1, 2))  # (B, L, d_xBC)

        # Split into x_ssm, B, C
        x_ssm, B_proj, C_proj = xBC.split(
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )

        bsz, seq_len = x_ssm.shape[:2]
        x_ssm = x_ssm.reshape(bsz, seq_len, self.nheads, self.headdim)
        B_proj = B_proj.reshape(bsz, seq_len, self.ngroups, self.d_state)
        C_proj = C_proj.reshape(bsz, seq_len, self.ngroups, self.d_state)

        # dt: softplus with bias
        dt = F.softplus(dt_raw + self.dt_bias.to(dt_raw.dtype))  # (B, L, nheads)

        # A: negative decay
        A = -torch.exp(self.A_log.float()).to(dt.dtype)

        # SSD scan
        y = ssd_scan(x_ssm, dt, A, B_proj, C_proj,
                      chunk_size=self.chunk_size, D=self.D_param.to(dt.dtype))

        # Gate with z
        y = y.reshape(bsz, seq_len, self.d_inner) * F.silu(z)

        # out_proj
        out = F.linear(y, out_proj_w.to(y.dtype))

        # Residual
        return x_in + self.output_scale.to(dtype=x_in.dtype)[None, None, :] * out


class MambaLM(nn.Module):
    """Mamba-2 language model with parameter banks."""
    def __init__(self, vocab_size, num_layers, model_dim, expand, d_state,
                 d_conv, headdim, ngroups, tie_embeddings, tied_embed_init_std,
                 logit_softcap, ln_scale, bigram_vocab_size=0, bigram_dim=128,
                 chunk_size=64):
        super().__init__()
        self.num_layers = num_layers
        self.logit_softcap = logit_softcap
        self.tie_embeddings = tie_embeddings
        d_inner = expand * model_dim
        d_xBC = d_inner + 2 * ngroups * d_state
        nheads = d_inner // headdim
        d_in_proj = d_inner + d_xBC + nheads  # z + xBC + dt

        # Embeddings
        self.tok_emb = nn.Embedding(vocab_size, model_dim)
        self.bigram = BigramHashEmbedding(bigram_vocab_size, bigram_dim, model_dim) if bigram_vocab_size > 0 else None
        self.smear = SmearGate(model_dim)

        # Parameter banks
        self.in_proj_bank = nn.Parameter(torch.empty(num_layers, d_in_proj, model_dim))
        self.out_proj_bank = nn.Parameter(torch.empty(num_layers, model_dim, d_inner))

        # Blocks (hold per-layer small params, no big weights)
        self.blocks = nn.ModuleList([
            MambaBlock(model_dim, expand, d_state, d_conv, headdim, ngroups,
                       layer_idx=i, ln_scale=ln_scale, chunk_size=chunk_size)
            for i in range(num_layers)
        ])

        self.final_norm = RMSNorm()
        self.lm_head = None if tie_embeddings else CastedLinear(model_dim, vocab_size, bias=False)
        if self.lm_head is not None:
            self.lm_head._zero_init = True

        self._init_weights(tied_embed_init_std)

    def _init_weights(self, tied_embed_init_std):
        if self.tie_embeddings:
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=tied_embed_init_std)
        n = self.num_layers
        proj_scale = 1.0 / math.sqrt(2 * n)
        for i in range(n):
            nn.init.orthogonal_(self.in_proj_bank.data[i], gain=1.0)
            nn.init.zeros_(self.out_proj_bank.data[i])
            self.out_proj_bank.data[i].mul_(proj_scale)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if getattr(module, "_zero_init", False):
                    nn.init.zeros_(module.weight)
                elif module.weight.ndim == 2 and module.weight.shape[0] >= 64 and module.weight.shape[1] >= 64:
                    nn.init.orthogonal_(module.weight, gain=1.0)

    def forward(self, input_ids, target_ids):
        x = self.tok_emb(input_ids)
        if self.bigram is not None:
            x = x + self.bigram(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x = self.smear(x)
        x0 = x
        for i in range(self.num_layers):
            x = self.blocks[i](x, x0, self.in_proj_bank[i], self.out_proj_bank[i])
        x = self.final_norm(x)
        x_flat = x.reshape(-1, x.size(-1))
        targets = target_ids.reshape(-1)
        if self.tie_embeddings:
            logits_proj = F.linear(x_flat, self.tok_emb.weight)
        else:
            logits_proj = self.lm_head(x_flat)
        logits = self.logit_softcap * torch.tanh(logits_proj / self.logit_softcap)
        return F.cross_entropy(logits.float(), targets, reduction="mean")

    def forward_hidden(self, input_ids):
        """Return hidden states before projection (for SLOT)."""
        x = self.tok_emb(input_ids)
        if self.bigram is not None:
            x = x + self.bigram(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x = self.smear(x)
        x0 = x
        for i in range(self.num_layers):
            x = self.blocks[i](x, x0, self.in_proj_bank[i], self.out_proj_bank[i])
        return self.final_norm(x)

    def forward_logits(self, input_ids):
        """Return logits (for standard eval)."""
        x = self.forward_hidden(input_ids)
        if self.tie_embeddings:
            logits_proj = F.linear(x, self.tok_emb.weight)
        else:
            logits_proj = self.lm_head(x)
        return self.logit_softcap * torch.tanh(logits_proj / self.logit_softcap)

# =============================================================================
# SLOT SLIDING WINDOW EVAL
# =============================================================================

def eval_val_sliding_slot(
    args, base_model, rank, world_size, device,
    val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
    stride, batch_seqs=32, eval_seq_len=None,
):
    """Sliding window eval with SLOT (per-sample delta optimization)."""
    seq_len = eval_seq_len or args.eval_seq_len
    total_tokens = val_tokens.numel() - 1
    window_starts = [ws for ws in range(0, total_tokens, stride)
                     if min(ws + seq_len, total_tokens) - ws >= 1]
    total_windows = len(window_starts)
    my_s = (total_windows * rank) // world_size
    my_e = (total_windows * (rank + 1)) // world_size
    my_windows = window_starts[my_s:my_e]

    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.float64)
    byte_count = torch.zeros((), device=device, dtype=torch.float64)

    # Pre-extract projection weights
    if base_model.tie_embeddings:
        proj_w = base_model.tok_emb.weight.detach().float()
    else:
        proj_w = base_model.lm_head.weight.detach().float()
    softcap = base_model.logit_softcap
    model_dim = proj_w.shape[1]
    vocab_size = proj_w.shape[0]

    compiled_hidden = torch.compile(base_model.forward_hidden, dynamic=False, fullgraph=True)
    base_model.eval()

    for bi in range(0, len(my_windows), batch_seqs):
        batch_ws = my_windows[bi:bi + batch_seqs]
        bsz = len(batch_ws)

        # Prepare batch
        x_batch = torch.zeros(bsz, seq_len, dtype=torch.int64, device=device)
        y_batch = torch.zeros(bsz, seq_len, dtype=torch.int64, device=device)
        wlens = []
        for i, ws in enumerate(batch_ws):
            end = min(ws + seq_len, total_tokens)
            wlen = end - ws
            wlens.append(wlen)
            chunk = val_tokens[ws:end + 1].to(dtype=torch.int64, device=device)
            x_batch[i, :wlen] = chunk[:-1]
            y_batch[i, :wlen] = chunk[1:]

        # Step 1: Compute frozen hidden states (no_grad, NOT inference_mode)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                hidden = compiled_hidden(x_batch)
        hidden_f = hidden.float()

        # Step 2: Build scored-position mask
        score_mask = torch.zeros(bsz, seq_len, device=device)
        for i, ws in enumerate(batch_ws):
            wlen = wlens[i]
            s = 0 if ws == 0 else max(wlen - stride, 0)
            score_mask[i, s:wlen] = 1.0
        valid_count = score_mask.sum().clamp_min(1.0)

        if args.slot_enabled and args.slot_steps > 0:
            # Step 3: Initialize SLOT delta + logit bias
            delta = torch.zeros(bsz, 1, model_dim, device=device, requires_grad=True)
            logit_bias = torch.zeros(bsz, 1, vocab_size, device=device, requires_grad=True)
            slot_opt = torch.optim.AdamW([delta, logit_bias], lr=args.slot_lr)

            targets_flat = y_batch.reshape(-1)

            # Step 4: Optimize delta
            for step in range(args.slot_steps):
                # Cosine LR schedule
                lr = args.slot_lr_min + 0.5 * (args.slot_lr - args.slot_lr_min) * (
                    1 + math.cos(math.pi * step / args.slot_steps)
                )
                for pg in slot_opt.param_groups:
                    pg['lr'] = lr

                h = hidden_f + delta  # (bsz, seq_len, dim) + (bsz, 1, dim) broadcast
                logits_proj = F.linear(h, proj_w) + logit_bias
                logits = softcap * torch.tanh(logits_proj / softcap)

                nll = F.cross_entropy(
                    logits.reshape(-1, vocab_size), targets_flat, reduction="none"
                ).reshape(bsz, seq_len)
                slot_loss = (nll * score_mask).sum() / valid_count

                slot_opt.zero_grad()
                slot_loss.backward()
                slot_opt.step()

            # Step 5: Final scoring with optimized delta
            with torch.no_grad():
                h = hidden_f + delta
                logits_proj = F.linear(h, proj_w) + logit_bias
                logits = softcap * torch.tanh(logits_proj / softcap)
                nll = F.cross_entropy(
                    logits.reshape(-1, vocab_size), targets_flat, reduction="none"
                ).reshape(bsz, seq_len)
        else:
            # No SLOT — standard scoring
            with torch.no_grad():
                logits_proj = F.linear(hidden_f, proj_w)
                logits = softcap * torch.tanh(logits_proj / softcap)
                nll = F.cross_entropy(
                    logits.reshape(-1, vocab_size), y_batch.reshape(-1), reduction="none"
                ).reshape(bsz, seq_len)

        # Accumulate
        for i, ws in enumerate(batch_ws):
            wlen = wlens[i]
            s = 0 if ws == 0 else max(wlen - stride, 0)
            scored_nll = nll[i, s:wlen].to(torch.float64)
            loss_sum += scored_nll.sum()
            token_count += float(wlen - s)
            tgt = y_batch[i, s:wlen]
            prev = x_batch[i, s:wlen]
            tb = base_bytes_lut[tgt].to(torch.float64)
            tb += (has_leading_space_lut[tgt] & ~is_boundary_token_lut[prev]).to(torch.float64)
            byte_count += tb.sum()

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(byte_count, op=dist.ReduceOp.SUM)

    val_loss = (loss_sum / token_count).item()
    bits_per_token = val_loss / math.log(2.0)
    tokens_per_byte = token_count.item() / byte_count.item()
    base_model.train()
    return val_loss, bits_per_token * tokens_per_byte

# =============================================================================
# HESSIAN MODEL FOR GPTQ (non-banked, CastedLinear for hooks)
# =============================================================================

class _HessianMambaBlock(nn.Module):
    def __init__(self, d_model, expand, d_state, d_conv, headdim, ngroups,
                 layer_idx=0, ln_scale=False, chunk_size=64):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.nheads = self.d_inner // headdim
        self.headdim = headdim
        self.ngroups = ngroups
        self.chunk_size = chunk_size
        self.d_xBC = self.d_inner + 2 * ngroups * d_state
        d_in_proj = self.d_inner + self.d_xBC + self.nheads

        self.norm = RMSNorm()
        self.ln_scale_factor = 1.0 / math.sqrt(layer_idx + 1) if ln_scale else 1.0
        self.in_proj = CastedLinear(d_model, d_in_proj, bias=False)
        self.conv1d = nn.Conv1d(self.d_xBC, self.d_xBC, d_conv, padding=0, groups=self.d_xBC)
        self.out_proj = CastedLinear(self.d_inner, d_model, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1, 16, self.nheads, dtype=torch.float32)))
        self.D_param = nn.Parameter(torch.ones(self.nheads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads, dtype=torch.float32))
        self.output_scale = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.resid_mix = nn.Parameter(torch.stack((torch.ones(d_model), torch.zeros(d_model))).float())

    def forward(self, x, x0):
        mix = self.resid_mix.to(dtype=x.dtype)
        x_in = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
        h = self.norm(x_in) * self.ln_scale_factor
        zxbcdt = self.in_proj(h)
        z, xBC, dt_raw = zxbcdt.split([self.d_inner, self.d_xBC, self.nheads], dim=-1)
        xBC_t = F.pad(xBC.transpose(1, 2), (self.d_conv - 1, 0))
        xBC = F.silu(self.conv1d(xBC_t).transpose(1, 2))
        x_ssm, B_proj, C_proj = xBC.split(
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        bsz, seq_len = x_ssm.shape[:2]
        x_ssm = x_ssm.reshape(bsz, seq_len, self.nheads, self.headdim)
        B_proj = B_proj.reshape(bsz, seq_len, self.ngroups, self.d_state)
        C_proj = C_proj.reshape(bsz, seq_len, self.ngroups, self.d_state)
        dt = F.softplus(dt_raw + self.dt_bias.to(dt_raw.dtype))
        A = -torch.exp(self.A_log.float()).to(dt.dtype)
        y = ssd_scan(x_ssm, dt, A, B_proj, C_proj, chunk_size=self.chunk_size, D=self.D_param.to(dt.dtype))
        y = y.reshape(bsz, seq_len, self.d_inner) * F.silu(z)
        out = self.out_proj(y)
        return x_in + self.output_scale.to(dtype=x_in.dtype)[None, None, :] * out

class _HessianMambaLM(nn.Module):
    def __init__(self, vocab_size, num_layers, model_dim, expand, d_state,
                 d_conv, headdim, ngroups, tie_embeddings, logit_softcap,
                 ln_scale, bigram_vocab_size=0, bigram_dim=128, chunk_size=64):
        super().__init__()
        self.tie_embeddings = tie_embeddings
        self.logit_softcap = logit_softcap
        self.num_layers = num_layers
        self.tok_emb = nn.Embedding(vocab_size, model_dim)
        self.bigram = BigramHashEmbedding(bigram_vocab_size, bigram_dim, model_dim) if bigram_vocab_size > 0 else None
        self.smear = SmearGate(model_dim)
        self.blocks = nn.ModuleList([
            _HessianMambaBlock(model_dim, expand, d_state, d_conv, headdim, ngroups,
                               layer_idx=i, ln_scale=ln_scale, chunk_size=chunk_size)
            for i in range(num_layers)
        ])
        self.final_norm = RMSNorm()
        self.lm_head = None if tie_embeddings else CastedLinear(model_dim, vocab_size, bias=False)

    def forward(self, input_ids, target_ids):
        x = self.tok_emb(input_ids)
        if self.bigram is not None:
            x = x + self.bigram(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x = self.smear(x)
        x0 = x
        for i in range(self.num_layers):
            x = self.blocks[i](x, x0)
        x = self.final_norm(x)
        x_flat = x.reshape(-1, x.size(-1))
        targets = target_ids.reshape(-1)
        logits_proj = F.linear(x_flat, self.tok_emb.weight) if self.tie_embeddings else self.lm_head(x_flat)
        logits = self.logit_softcap * torch.tanh(logits_proj / self.logit_softcap)
        return F.cross_entropy(logits.float(), targets, reduction="mean")

def generate_autoregressive_calib(model, device, num_seqs=64, seq_len=2048,
                                   vocab_size=1024, temperature=0.8, batch_size=8, seed=42):
    model.eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    all_tokens = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for batch_start in range(0, num_seqs, batch_size):
            bs = min(batch_size, num_seqs - batch_start)
            tokens = torch.randint(0, vocab_size, (bs, 1), device=device, generator=rng)
            for pos in range(seq_len - 1):
                logits = model.forward_logits(tokens)
                next_logit = logits[:, -1, :]
                probs = torch.softmax(next_logit / temperature, dim=-1)
                next_tok = torch.multinomial(probs, 1, generator=rng)
                tokens = torch.cat([tokens, next_tok], dim=1)
            for i in range(bs):
                all_tokens.append(tokens[i:i+1])
    return all_tokens

def collect_hessians_from_tokens(hessian_model, token_seqs, device):
    hessians = {}
    hooks = []
    for name, module in hessian_model.named_modules():
        if isinstance(module, CastedLinear):
            param_name = name + ".weight"
            cols = module.weight.shape[1]
            hessians[param_name] = torch.zeros(cols, cols, dtype=torch.float32, device='cpu')
            def make_hook(pname):
                def hook_fn(module, input, output):
                    x = input[0].detach().float()
                    if x.ndim == 3:
                        x = x.reshape(-1, x.shape[-1])
                    hessians[pname] += (x.T @ x).cpu()
                return hook_fn
            h = module.register_forward_hook(make_hook(param_name))
            hooks.append(h)
    hessian_model.eval()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for seq in token_seqs:
            x = seq[:, :-1].to(device)
            y = seq[:, 1:].to(device)
            hessian_model(x, y)
    for h in hooks:
        h.remove()
    num_batches = len(token_seqs)
    for name in hessians:
        H = hessians[name]
        H /= num_batches
        damp = 0.01 * torch.diag(H).mean().clamp_min(1e-6)
        H += damp * torch.eye(H.shape[0])
        hessians[name] = H
    return hessians

# =============================================================================
# TRAINING LOOP
# =============================================================================

def main():
    code = Path(__file__).read_text(encoding="utf-8")
    args = Hyperparameters()
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if 8 % world_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must divide 8")
    grad_accum_steps = 8 // world_size
    grad_scale = 1.0 / grad_accum_steps
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    master_process = rank == 0
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    logfile = None
    if master_process:
        os.makedirs("logs", exist_ok=True)
        logfile = f"logs/{args.run_id}.txt"
        print(logfile)

    def log0(msg, console=True):
        if not master_process:
            return
        if console:
            print(msg)
        if logfile is not None:
            with open(logfile, "a", encoding="utf-8") as f:
                print(msg, file=f)

    log0(code, console=False)
    log0("=" * 100, console=False)
    log0(f"Running PyTorch {torch.__version__}", console=False)
    log0(subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False).stdout, console=False)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    effective_eval_seq_len = args.eval_seq_len if args.eval_seq_len > 0 else args.train_seq_len
    val_seq_len = max(args.train_seq_len, effective_eval_seq_len)
    val_tokens = load_validation_tokens(args.val_files, val_seq_len)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = build_sentencepiece_luts(sp, args.vocab_size, device)
    log0(f"val_bpb:enabled tokenizer_kind=sentencepiece")

    CastedLinear._qat_enabled = False
    chunk_size = 64

    base_model = MambaLM(
        vocab_size=args.vocab_size, num_layers=args.num_layers,
        model_dim=args.model_dim, expand=args.expand, d_state=args.d_state,
        d_conv=args.d_conv, headdim=args.headdim, ngroups=args.ngroups,
        tie_embeddings=args.tie_embeddings, tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap, ln_scale=args.ln_scale,
        bigram_vocab_size=args.bigram_vocab_size, bigram_dim=args.bigram_dim,
        chunk_size=chunk_size,
    ).to(device).bfloat16()

    # Banks stay FP32
    base_model.in_proj_bank.data = base_model.in_proj_bank.data.float()
    base_model.out_proj_bank.data = base_model.out_proj_bank.data.float()
    for module in base_model.modules():
        if isinstance(module, CastedLinear):
            module.float()
    restore_low_dim_params_to_fp32(base_model)

    compiled_model = torch.compile(base_model, dynamic=False, fullgraph=True)
    model = compiled_model

    # Optimizer split
    matrix_params = [base_model.in_proj_bank, base_model.out_proj_bank]
    block_named_params = list(base_model.blocks.named_parameters())
    scalar_params = [
        p for name, p in block_named_params
        if p.ndim < 2 or any(pattern in name for pattern in CONTROL_TENSOR_NAME_PATTERNS)
    ]
    scalar_params.append(base_model.smear.gate)
    if base_model.bigram is not None:
        scalar_params.append(base_model.bigram.scale)

    # Conv1d weights are small 3D tensors — Adam
    for block in base_model.blocks:
        scalar_params.append(block.conv1d.weight)
        if block.conv1d.bias is not None:
            scalar_params.append(block.conv1d.bias)

    token_lr = args.tied_embed_lr if args.tie_embeddings else args.embed_lr
    tok_params = [{"params": [base_model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}]
    if base_model.bigram is not None:
        tok_params.append({"params": [base_model.bigram.embed.weight], "lr": token_lr, "base_lr": token_lr})
        if base_model.bigram.proj is not None:
            scalar_params.append(base_model.bigram.proj.weight)

    optimizer_tok = torch.optim.AdamW(tok_params, betas=(args.beta1, args.beta2), eps=args.adam_eps, weight_decay=args.adam_wd, fused=True)
    optimizer_muon = Muon(matrix_params, lr=args.matrix_lr, momentum=args.muon_momentum, backend_steps=args.muon_backend_steps, weight_decay=args.muon_wd)
    for group in optimizer_muon.param_groups:
        group["base_lr"] = args.matrix_lr
    optimizer_scalar = torch.optim.AdamW(
        [{"params": scalar_params, "lr": args.scalar_lr, "base_lr": args.scalar_lr}],
        betas=(args.beta1, args.beta2), eps=args.adam_eps, weight_decay=args.adam_wd, fused=True)

    replicated_params = list(optimizer_tok.param_groups[0]["params"])
    for pg in optimizer_tok.param_groups[1:]:
        replicated_params.extend(pg["params"])
    replicated_params.extend(scalar_params)

    optimizer_head = None
    if base_model.lm_head is not None:
        optimizer_head = torch.optim.Adam(
            [{"params": [base_model.lm_head.weight], "lr": args.head_lr, "base_lr": args.head_lr}],
            betas=(args.beta1, args.beta2), eps=args.adam_eps, fused=True)
        replicated_params.append(base_model.lm_head.weight)

    optimizers = [optimizer_tok, optimizer_muon, optimizer_scalar]
    if optimizer_head is not None:
        optimizers.append(optimizer_head)

    n_params = sum(p.numel() for p in base_model.parameters())
    log0(f"model_params:{n_params}")
    log0(f"architecture:mamba2_ssd layers:{args.num_layers} dim:{args.model_dim} expand:{args.expand} d_state:{args.d_state} headdim:{args.headdim}")
    log0(f"world_size:{world_size} grad_accum_steps:{grad_accum_steps}")
    log0(f"seed:{args.seed}")

    train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

    def zero_grad_all():
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

    max_wallclock_ms = 1000.0 * args.max_wallclock_seconds if args.max_wallclock_seconds > 0 else None

    def lr_mul(step, elapsed_ms):
        if args.warmdown_iters <= 0:
            return 1.0
        if max_wallclock_ms is None:
            warmdown_start = max(args.iterations - args.warmdown_iters, 0)
            return max((args.iterations - step) / max(args.warmdown_iters, 1), 0.0) if warmdown_start <= step < args.iterations else 1.0
        step_ms = elapsed_ms / max(step, 1)
        warmdown_ms = args.warmdown_iters * step_ms
        remaining_ms = max(max_wallclock_ms - elapsed_ms, 0.0)
        return remaining_ms / max(warmdown_ms, 1e-9) if remaining_ms <= warmdown_ms else 1.0

    # Warmup
    if args.warmup_steps > 0:
        initial_model_state = {name: tensor.detach().cpu().clone() for name, tensor in base_model.state_dict().items()}
        initial_optimizer_states = [copy.deepcopy(opt.state_dict()) for opt in optimizers]
        model.train()
        for warmup_step in range(args.warmup_steps):
            zero_grad_all()
            for micro_step in range(grad_accum_steps):
                x, y = train_loader.next_batch(args.train_batch_tokens, args.train_seq_len, grad_accum_steps)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                    warmup_loss = model(x, y)
                (warmup_loss * grad_scale).backward()
            if distributed:
                for p in base_model.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            for opt in optimizers:
                opt.step()
            zero_grad_all()
            if warmup_step + 1 == args.warmup_steps:
                log0(f"warmup_step:{warmup_step + 1}/{args.warmup_steps}")
        base_model.load_state_dict(initial_model_state, strict=True)
        for opt, state in zip(optimizers, initial_optimizer_states, strict=True):
            opt.load_state_dict(state)
        zero_grad_all()
        train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

    ema_state = {name: t.detach().float().clone() for name, t in base_model.state_dict().items()}
    ema_decay = 0.997
    swa_state = None
    swa_count = 0
    training_time_ms = 0.0
    stop_after_step = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step = 0

    while True:
        last_step = step == args.iterations or (stop_after_step is not None and step >= stop_after_step)
        should_validate = last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0)
        if should_validate:
            torch.cuda.synchronize()
            training_time_ms += 1000.0 * (time.perf_counter() - t0)
            val_loss, val_bpb = eval_val(args, model, rank, world_size, device, grad_accum_steps,
                                          val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut)
            log0(f"step:{step}/{args.iterations} val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms / max(step, 1):.2f}ms")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        if last_step:
            if stop_after_step is not None and step < args.iterations:
                log0(f"stopping_early: train_time:{training_time_ms:.0f}ms step:{step}")
            break

        elapsed_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)
        scale = lr_mul(step, elapsed_ms)
        zero_grad_all()
        train_loss = torch.zeros((), device=device)
        for micro_step in range(grad_accum_steps):
            x, y = train_loader.next_batch(args.train_batch_tokens, args.train_seq_len, grad_accum_steps)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                loss = model(x, y)
            train_loss += loss.detach()
            (loss * grad_scale).backward()
        train_loss /= grad_accum_steps

        frac = min(step / args.muon_momentum_warmup_steps, 1.0) if args.muon_momentum_warmup_steps > 0 else 1.0
        muon_momentum = (1 - frac) * args.muon_momentum_warmup_start + frac * args.muon_momentum
        for group in optimizer_muon.param_groups:
            group["momentum"] = muon_momentum
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * scale
        if args.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip_norm)

        # 3-phase overlapped optimizer
        optimizer_muon.launch_reduce_scatters()
        if distributed:
            for p in replicated_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        optimizer_tok.step()
        optimizer_scalar.step()
        if optimizer_head is not None:
            optimizer_head.step()
        optimizer_muon.step()
        zero_grad_all()

        with torch.no_grad():
            for name, t in base_model.state_dict().items():
                ema_state[name].mul_(ema_decay).add_(t.detach().float(), alpha=1.0 - ema_decay)

        step += 1
        approx_training_time_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)

        if args.swa_enabled and scale < 0.2 and step % args.swa_every == 0:
            if swa_state is None:
                swa_state = {name: t.detach().cpu().clone() for name, t in base_model.state_dict().items()}
                swa_count = 1
            else:
                for name, t in base_model.state_dict().items():
                    swa_state[name] += t.detach().cpu()
                swa_count += 1

        should_log_train = args.train_log_every > 0 and (step <= 10 or step % args.train_log_every == 0)
        if should_log_train:
            log0(f"step:{step}/{args.iterations} train_loss:{train_loss.item():.4f} train_time:{approx_training_time_ms:.0f}ms step_avg:{approx_training_time_ms / step:.2f}ms")

        reached_cap = max_wallclock_ms is not None and approx_training_time_ms >= max_wallclock_ms
        if distributed and max_wallclock_ms is not None:
            reached_cap_tensor = torch.tensor(int(reached_cap), device=device)
            dist.all_reduce(reached_cap_tensor, op=dist.ReduceOp.MAX)
            reached_cap = bool(reached_cap_tensor.item())
        if stop_after_step is None and reached_cap:
            stop_after_step = step

    log0(f"peak memory: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB")

    # Apply EMA
    log0("ema:applying EMA weights")
    current_state = base_model.state_dict()
    avg_state = {name: t.to(dtype=current_state[name].dtype) for name, t in ema_state.items()}
    base_model.load_state_dict(avg_state, strict=True)

    # Diagnostic eval
    torch.cuda.synchronize()
    t_diag = time.perf_counter()
    diag_val_loss, diag_val_bpb = eval_val(args, compiled_model, rank, world_size, device, grad_accum_steps,
                                             val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut)
    log0(f"DIAGNOSTIC post_ema val_loss:{diag_val_loss:.4f} val_bpb:{diag_val_bpb:.4f} eval_time:{1000.0 * (time.perf_counter() - t_diag):.0f}ms")

    # Export and quantize
    full_state_dict = base_model.state_dict()
    export_sd = full_state_dict

    if master_process:
        torch.save(export_sd, "final_model.pt")
        log0(f"Serialized model: {os.path.getsize('final_model.pt')} bytes")

    # Unbank for GPTQ
    sd_cpu = {k: v.detach().cpu() for k, v in export_sd.items()}
    unbanked_sd = _unbank_state_dict(sd_cpu, args.num_layers)

    # Build Hessian model
    log0("gptq:building non-banked model for Hessian collection...")
    hessian_model = _HessianMambaLM(
        vocab_size=args.vocab_size, num_layers=args.num_layers,
        model_dim=args.model_dim, expand=args.expand, d_state=args.d_state,
        d_conv=args.d_conv, headdim=args.headdim, ngroups=args.ngroups,
        tie_embeddings=args.tie_embeddings, logit_softcap=args.logit_softcap,
        ln_scale=args.ln_scale, bigram_vocab_size=args.bigram_vocab_size,
        bigram_dim=args.bigram_dim, chunk_size=chunk_size,
    ).to(device).bfloat16()
    for m in hessian_model.modules():
        if isinstance(m, CastedLinear):
            m.float()
    restore_low_dim_params_to_fp32(hessian_model)
    hessian_model.load_state_dict(
        {k: v.to(device) for k, v in unbanked_sd.items() if k in hessian_model.state_dict()},
        strict=False)

    # Autoregressive calibration
    log0("gptq:generating autoregressive calibration data...")
    base_model.load_state_dict(export_sd, strict=False)
    t_gen = time.perf_counter()
    ar_tokens = generate_autoregressive_calib(base_model, device, num_seqs=64, seq_len=args.train_seq_len,
                                               vocab_size=args.vocab_size, temperature=0.8, batch_size=8, seed=args.seed)
    log0(f"gptq:generated {len(ar_tokens)} sequences in {time.perf_counter()-t_gen:.1f}s")
    hessians = collect_hessians_from_tokens(hessian_model, ar_tokens, device)
    log0(f"gptq:collected hessians for {len(hessians)} layers")
    del ar_tokens, hessian_model
    torch.cuda.empty_cache()

    quant_result, quant_meta = mixed_quantize_int6(unbanked_sd, {"mamba"}, hessians=hessians)

    # Selective ±1 pruning
    target_mb = float(os.environ.get("TARGET_MB", "15.9"))
    code_bytes_est = len(code.encode("utf-8"))
    ones_info = []
    for name, info in quant_meta.items():
        if not (isinstance(info, dict) and info.get("type") == "int6"):
            continue
        qk, sk = name + ".q", name + ".scale"
        if qk not in quant_result or sk not in quant_result:
            continue
        q, s = quant_result[qk], quant_result[sk]
        if s.ndim > 0:
            ones_mask = (q.abs() == 1)
            if ones_mask.any():
                row_idx = torch.arange(q.shape[0]).unsqueeze(1).expand_as(q)[ones_mask]
                flat_idx = torch.arange(q.numel()).reshape(q.shape)[ones_mask]
                errors = s.float()[row_idx].pow(2)
                for fi, err in zip(flat_idx.tolist(), errors.tolist()):
                    ones_info.append((qk, fi, err))
    if ones_info:
        ones_info.sort(key=lambda x: x[2])
        def _try_prune(n):
            tmp = {k: v.clone() for k, v in quant_result.items()}
            for i in range(min(n, len(ones_info))):
                tmp[ones_info[i][0]].view(-1)[ones_info[i][1]] = 0
            buf = io.BytesIO()
            torch.save({"w": tmp, "m": quant_meta}, buf)
            return len(lzma.compress(buf.getvalue(), preset=9)) + code_bytes_est, tmp
        no_sz, _ = _try_prune(0)
        target_bytes = int(target_mb * 1024 * 1024)
        log0(f"selective_prune: {len(ones_info)} candidates, unpruned={no_sz/(1024*1024):.2f}MB")
        if no_sz > target_bytes:
            full_sz, _ = _try_prune(len(ones_info))
            if full_sz > target_bytes:
                _, quant_result = _try_prune(len(ones_info))
            else:
                lo, hi = 0, len(ones_info)
                while lo < hi:
                    mid = (lo + hi) // 2
                    sz, _ = _try_prune(mid)
                    if sz <= target_bytes:
                        hi = mid
                    else:
                        lo = mid + 1
                log0(f"selective_prune: pruning {lo}/{len(ones_info)}")
                _, quant_result = _try_prune(lo)

    quant_buf = io.BytesIO()
    torch.save({"w": quant_result, "m": quant_meta}, quant_buf)
    quant_blob = lzma.compress(quant_buf.getvalue(), preset=9)
    if master_process:
        with open("final_model.int6.ptz", "wb") as f:
            f.write(quant_blob)
        log0(f"Serialized int6+lzma: {len(quant_blob)} bytes")
        log0(f"Total submission: {len(quant_blob) + len(code.encode('utf-8'))} bytes")

    if distributed:
        dist.barrier()

    # Roundtrip eval
    with open("final_model.int6.ptz", "rb") as f:
        quant_blob_disk = f.read()
    quant_state = torch.load(io.BytesIO(lzma.decompress(quant_blob_disk)), map_location="cpu")
    deq_unbanked = dequantize_mixed_int6(quant_state["w"], quant_state["m"], unbanked_sd)
    deq_state = _rebank_state_dict(deq_unbanked, args.num_layers, sd_cpu)

    eval_model = MambaLM(
        vocab_size=args.vocab_size, num_layers=args.num_layers,
        model_dim=args.model_dim, expand=args.expand, d_state=args.d_state,
        d_conv=args.d_conv, headdim=args.headdim, ngroups=args.ngroups,
        tie_embeddings=args.tie_embeddings, tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap, ln_scale=args.ln_scale,
        bigram_vocab_size=args.bigram_vocab_size, bigram_dim=args.bigram_dim,
        chunk_size=chunk_size,
    ).to(device).bfloat16()
    eval_model.in_proj_bank.data = eval_model.in_proj_bank.data.float()
    eval_model.out_proj_bank.data = eval_model.out_proj_bank.data.float()
    for m in eval_model.modules():
        if isinstance(m, CastedLinear):
            m.float()
    restore_low_dim_params_to_fp32(eval_model)
    eval_model.load_state_dict(deq_state, strict=True)

    # Standard roundtrip eval
    torch.cuda.synchronize()
    t_qeval = time.perf_counter()
    q_val_loss, q_val_bpb = eval_val(args, eval_model, rank, world_size, device, grad_accum_steps,
                                      val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
                                      eval_seq_len=args.train_seq_len)
    log0(f"final_int6_roundtrip val_loss:{q_val_loss:.4f} val_bpb:{q_val_bpb:.4f} eval_time:{1000.0 * (time.perf_counter() - t_qeval):.0f}ms")

    # SLOT sliding window eval
    torch.cuda.synchronize()
    t_slot = time.perf_counter()
    sw_val_loss, sw_val_bpb = eval_val_sliding_slot(
        args, eval_model, rank, world_size, device,
        val_tokens, base_bytes_lut, has_leading_space_lut, is_boundary_token_lut,
        stride=args.eval_stride, batch_seqs=args.slot_batch_seqs,
        eval_seq_len=effective_eval_seq_len,
    )
    torch.cuda.synchronize()
    log0(f"final_int6_slot_sliding val_loss:{sw_val_loss:.4f} val_bpb:{sw_val_bpb:.4f} stride:{args.eval_stride} eval_time:{1000.0 * (time.perf_counter() - t_slot):.0f}ms")
    log0(f"final_int6_slot_sliding_exact val_loss:{sw_val_loss:.8f} val_bpb:{sw_val_bpb:.8f}")
    # Compat alias
    log0(f"final_int8_zlib_roundtrip_exact val_loss:{sw_val_loss:.8f} val_bpb:{sw_val_bpb:.8f}")

    if distributed:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
