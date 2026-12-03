"""Chunk-causal attention with prefix slices, without a dense temporal mask."""
import torch
import torch.nn.functional as F


def chunk_ranges(frames, block=3, strategy="first_chunk_plus_one"):
    if frames < 1 or block < 1 or strategy != "first_chunk_plus_one":
        raise ValueError("Require positive frames/block and first_chunk_plus_one")
    result = []
    start = 0
    while start < frames:
        end = min(frames, start + block + (1 if start == 0 else 0))
        result.append((start, end))
        start = end
    if len(result) > 1 and result[-1][1] - result[-1][0] < block:
        result[-2:] = [(result[-2][0], frames)]
    return tuple(result)


def prefix_attention(q, k, v, ends, valid_tokens):
    """[batch, heads, padded tokens, dim]; same chunk is bidirectional."""
    if not ends or ends[-1] != valid_tokens or any(a >= b for a, b in zip((0,)+tuple(ends[:-1]), ends)):
        raise ValueError("Invalid chunk ends")
    if valid_tokens > min(q.shape[-2], k.shape[-2], v.shape[-2]):
        raise ValueError("Sequence shorter than valid token count")
    outputs = []
    start = 0
    for end in ends:
        outputs.append(F.scaled_dot_product_attention(
            q[..., start:end, :], k[..., :end, :], v[..., :end, :],
            dropout_p=0.0, is_causal=False,
        ))
        start = end
    if q.shape[-2] > valid_tokens:
        outputs.append(q[..., valid_tokens:, :] * 0)
    return torch.cat(outputs, dim=-2)


def sample_frame_timesteps(frames, device, minimum=1, maximum=1000, block=3):
    """Old causal teacher mixture: same/incremental/anchor/clean prefix."""
    ranges = chunk_ranges(frames, block)
    mode = int(torch.multinomial(torch.tensor([.1, .4, .4, .1], device=device), 1))
    base = torch.randint(minimum, maximum+1, (1,), device=device)
    times = [base]
    for _ in ranges[1:]:
        times.append((torch.rand(1, device=device) * times[-1].clamp_min(1).float()).long())
    times.reverse()
    if mode == 0:
        times = [base] * len(ranges)
    if mode == 3 and len(ranges) > 1:
        clean = int(torch.randint(1, len(ranges), (1,), device=device))
        times[:clean] = [torch.zeros_like(base)] * clean
    result = torch.empty(frames, device=device, dtype=torch.float32)
    for (start, end), t in zip(ranges, times):
        result[start:end] = t
    result[0] = 0
    return result, mode
