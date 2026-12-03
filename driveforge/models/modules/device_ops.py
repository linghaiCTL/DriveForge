"""Device-specific attention and real-valued rotary embedding operations."""
import torch
import torch.nn.functional as F


def real_rope(x, freqs, num_heads):
    """Interleaved cos/sin table; no complex or float64 tensors on the accelerator."""
    original_dtype = x.dtype
    pairs = x.float().reshape(*x.shape[:2], num_heads, -1, 2)
    trig = freqs.float().reshape(*freqs.shape[:-1], -1, 2)
    real, imag = pairs.unbind(-1)
    cosine, sine = trig.unbind(-1)
    return torch.stack((real*cosine-imag*sine, real*sine+imag*cosine), -1).flatten(2).to(original_dtype)


_wide_attention_logged = False


def chunked_attention(q, k, v, attn_mask=None, scale=None,
                      query_chunk_size=128, key_chunk_size=1024):
    """Exact single/multi-head attention using tiled FP32 online softmax.

    This handles the frozen Wan VAE's wide heads without changing the head
    count or materializing the full query-by-key score matrix. Each score tile
    is at most query_chunk_size * key_chunk_size elements; K/V storage is
    linear in sequence length. The frozen VAE runs without autograd. Gradients
    are supported for correctness, but autograd may retain intermediate tiles.
    Boolean masks use PyTorch's True=keep convention (including zero output
    for fully masked rows). No causal mask or dropout is implicit.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Chunked attention expects BNSD tensors")
    if q.shape[:2] != k.shape[:2] or k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("Unsupported chunked Q/K/V shape")
    if min(*q.shape, *k.shape) < 1:
        raise ValueError("Chunked attention requires non-empty dimensions")
    if query_chunk_size < 1 or key_chunk_size < 1:
        raise ValueError("Attention chunk sizes must be positive")
    batch, heads, queries, dim = q.shape
    keys = k.shape[2]
    mask = None
    if attn_mask is not None:
        if attn_mask.dtype != torch.bool or attn_mask.ndim != 4 or attn_mask.shape[1] != 1:
            raise ValueError("Expected a boolean [batch,1,query_or_1,key] keep mask")
        # broadcast_to returns a view; the full mask is never copied.
        mask = torch.broadcast_to(attn_mask, (batch, heads, queries, keys))
    scale = dim ** -0.5 if scale is None else scale
    batches = []
    # A surrounding mixed-precision context must not downcast the online
    # softmax accumulators or the matrix multiplications back to BF16.
    with torch.autocast(device_type=q.device.type, enabled=False):
        for b in range(batch):
            head_outputs = []
            for h in range(heads):
                key = k[b, h].float()
                value = v[b, h].float()
                query_outputs = []
                for qs in range(0, queries, query_chunk_size):
                    query = q[b, h, qs:qs + query_chunk_size].float()
                    row_max = query.new_full((query.shape[0], 1), -float("inf"))
                    denominator = query.new_zeros((query.shape[0], 1))
                    numerator = query.new_zeros((query.shape[0], dim))
                    for ks in range(0, keys, key_chunk_size):
                        score = torch.matmul(query, key[ks:ks + key_chunk_size].transpose(0, 1)) * scale
                        if mask is not None:
                            keep = mask[b, h, qs:qs + query.shape[0], ks:ks + key_chunk_size]
                            score = score.masked_fill(~keep, -float("inf"))
                        next_max = torch.maximum(row_max, score.amax(dim=-1, keepdim=True))
                        # Initially/all-masked rows have max=-inf. Subtracting
                        # a finite zero there yields exp(-inf)=0, not NaN.
                        safe_max = torch.where(torch.isfinite(next_max), next_max, torch.zeros_like(next_max))
                        previous_weight = torch.exp(row_max - safe_max)
                        weights = torch.exp(score - safe_max)
                        numerator = numerator * previous_weight + torch.matmul(weights, value[ks:ks + key_chunk_size])
                        denominator = denominator * previous_weight + weights.sum(dim=-1, keepdim=True)
                        row_max = next_max
                    # Valid rows include their maximum, hence denominator>=1.
                    # Empty rows have numerator=0 and remain exactly zero.
                    query_outputs.append((numerator / denominator.clamp_min(1.0)).to(q.dtype))
                head_outputs.append(torch.cat(query_outputs, dim=0))
            batches.append(torch.stack(head_outputs, dim=0))
    return torch.stack(batches, dim=0)


def npu_attention(q, k, v, attn_mask=None, scale=None, fusion=None):
    """BNSD attention. PyTorch True=keep; Ascend True=mask-out.

    Tile masked queries to bound materialized masks. Wide VAE heads use tiled
    math attention; normal DiT heads retain the fused NPU path. Neither path
    constructs a full sequence-by-sequence score matrix in frozen VAE use.
    fusion is injectable solely for CPU numerical contract tests.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("NPU fusion attention expects BNSD tensors")
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Use matching BF16/FP16 Q/K/V for NPU fusion attention")
    if q.shape[-1] != k.shape[-1] or k.shape != v.shape:
        raise ValueError("Unsupported NPU Q/K/V shape")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    if q.shape[-1] > 768:
        global _wide_attention_logged
        if not _wide_attention_logged:
            print(f"NPU_ATTENTION_FALLBACK head_dim={q.shape[-1]} "
                  "backend=chunked_math query_chunk=128 key_chunk=1024 "
                  "accumulation=float32", flush=True)
            _wide_attention_logged = True
        return chunked_attention(q, k, v, attn_mask=attn_mask, scale=scale)
    if fusion is None:
        import torch_npu
        fusion = torch_npu.npu_fusion_attention
    def run(a, b, c, mask=None):
        return fusion(a.contiguous(), b.contiguous(), c.contiguous(), a.shape[1], "BNSD",
                      atten_mask=mask, scale=scale, keep_prob=1.0,
                      pre_tockens=2147483647, next_tockens=2147483647, sparse_mode=0)[0]
    if attn_mask is None:
        return run(q, k, v)
    if attn_mask.dtype != torch.bool:
        raise ValueError("This NPU video attention adapter requires a boolean keep mask")
    if attn_mask.ndim != 4 or attn_mask.shape[1] != 1:
        raise ValueError("Expected [batch,1,query_or_1,key] NPU attention mask")
    batch, heads, queries, _ = q.shape
    keys = k.shape[2]
    mask = torch.broadcast_to(attn_mask, (batch, heads, queries, keys))
    outputs = []
    # Every mask in the current video path is shared across attention heads.
    for b in range(batch):
        chunks = []
        for start in range(0, queries, 256):
            keep = mask[b:b+1, :1, start:start+256]
            valid = keep.any(-1, keepdim=True)
            safe = keep | ~valid  # all-masked row: run safely, then force zero.
            out = run(q[b:b+1, :, start:start+256], k[b:b+1], v[b:b+1], (~safe).contiguous())
            chunks.append(out * valid.to(out.dtype))
        outputs.append(torch.cat(chunks, dim=2))
    return torch.cat(outputs, dim=0)


def scaled_dot_product_attention(q, k, v, attn_mask=None):
    if q.device.type == "npu":
        return npu_attention(q, k, v, attn_mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
