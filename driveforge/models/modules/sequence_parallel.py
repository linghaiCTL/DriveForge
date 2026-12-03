"""Temporal Ulysses for multiview DiTs; no optional distributed library required.

SP ranks have replicated parameters and disjoint complete latent frames. Training
uses DDP/ZeRO-2 over the WORLD group: the gather's SUM backward compensates for
the WORLD gradient average when each SP rank evaluates the same full loss.
"""
from dataclasses import dataclass
import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from .chunk_causal import prefix_attention
from .device_ops import scaled_dot_product_attention


def _exchange(x, group, scatter_dim, gather_dim):
    size = dist.get_world_size(group)
    if x.shape[scatter_dim] % size:
        raise ValueError(f"Dimension {scatter_dim} ({x.shape[scatter_dim]}) must divide by SP={size}")
    chunks = x.chunk(size, dim=scatter_dim)
    # all_to_all_single splits dimension zero, so explicitly pack destinations.
    packed = torch.stack(chunks, dim=0).contiguous()
    received = torch.empty_like(packed)
    dist.all_to_all_single(received, packed, group=group)
    return torch.cat(received.unbind(0), dim=gather_dim).contiguous()


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, scatter_dim, gather_dim):
        ctx.group, ctx.scatter_dim, ctx.gather_dim = group, scatter_dim, gather_dim
        return _exchange(x, group, scatter_dim, gather_dim)

    @staticmethod
    def backward(ctx, grad):
        return _exchange(grad, ctx.group, ctx.gather_dim, ctx.scatter_dim), None, None, None


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, dim):
        x = x.contiguous()
        ctx.group, ctx.dim = group, dim
        ctx.rank = dist.get_rank(group)
        ctx.length = x.shape[dim]
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, x, group=group)
        return torch.cat(parts, dim=dim)

    @staticmethod
    def backward(ctx, grad):
        # The gathered *prediction* is small (latent channels, not hidden dim).
        # SUM then slice also works with Gloo, unlike NCCL-only reduce_scatter.
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad.narrow(ctx.dim, ctx.rank * ctx.length, ctx.length).contiguous(), None, None


@dataclass(frozen=True)
class SequenceParallelAttentionInfo:
    freqs: torch.Tensor
    group: object
    valid_tokens: int
    chunk_ends: tuple = ()
    streaming: bool = False
    history: object = None
    cache_output: object = None
    cache_key: object = None
    prefix_tokens: int = 0


def sequence_parallel_attention(q, k, v, num_heads, info):
    size = dist.get_world_size(info.group)
    if num_heads % size:
        raise ValueError(f"Attention heads={num_heads} must be divisible by SP={size}")
    def distribute(x):
        x = x.unflatten(-1, (num_heads, x.shape[-1] // num_heads))
        # [B, local_sequence, all_heads, D] -> [B, full_sequence, local_heads, D]
        return _AllToAll.apply(x, info.group, 2, 1).transpose(1, 2)
    q, k, v = (distribute(x) for x in (q, k, v))
    if info.streaming:
        out = streaming_attention_heads(q,k,v,info).transpose(1,2)
        return _AllToAll.apply(out,info.group,1,2).flatten(2)
    if info.chunk_ends:
        out = prefix_attention(q, k, v, info.chunk_ends, info.valid_tokens).transpose(1, 2)
        return _AllToAll.apply(out, info.group, 1, 2).flatten(2)
    # Supplied teacher CUDA path: same valid key domain, no dense padding mask.
    # Causal-prefix and streaming branches above remain unchanged.
    k, v = k[:, :, :info.valid_tokens], v[:, :, :info.valid_tokens]
    out = scaled_dot_product_attention(q, k, v).transpose(1, 2)
    return _AllToAll.apply(out, info.group, 1, 2).flatten(2)


def streaming_attention_heads(q,k,v,info):
    """KV is cached AFTER Ulysses: global valid tokens and local head partition.

    History tensors are immutable, detached snapshots. Only a separate no_grad
    clean-t0 commit may write the new output mapping; padded slots never enter it.
    """
    current_k=k[...,:info.valid_tokens,:]
    current_v=v[...,:info.valid_tokens,:]
    if info.history is None:
        if info.prefix_tokens: raise ValueError('Missing clean KV prefix')
        keys,values=current_k,current_v
    else:
        hk,hv=info.history
        if hk.requires_grad or hv.requires_grad: raise ValueError('History retains graph')
        if hk.shape[-2]!=info.prefix_tokens or hk.shape[:-2]!=k.shape[:-2]:
            raise ValueError('Wrong local-head/global-token KV layout')
        # Immutable detached histories may live on CPU; restore only this layer.
        hk=hk.to(device=current_k.device,dtype=current_k.dtype)
        hv=hv.to(device=current_v.device,dtype=current_v.dtype)
        keys=torch.cat((hk,current_k),dim=-2)
        values=torch.cat((hv,current_v),dim=-2)
    if info.cache_output is not None:
        if torch.is_grad_enabled():raise ValueError('KV commit must be no_grad clean t0')
        if info.cache_key in info.cache_output:raise ValueError('Duplicate KV layer commit')
        if os.environ.get('DRIVEFORGE_KV_CACHE_CPU') == '1':
            info.cache_output[info.cache_key]=(keys.detach().cpu(),values.detach().cpu())
        else:
            info.cache_output[info.cache_key]=(keys.detach(),values.detach())
    valid=F.scaled_dot_product_attention(q[...,:info.valid_tokens,:],keys,values,dropout_p=0.0)
    if q.shape[-2]>info.valid_tokens:
        valid=torch.cat((valid,q[...,info.valid_tokens:,:]*0),dim=-2)
    return valid


@dataclass(frozen=True)
class TemporalShard:
    frames: int
    group: object

    @property
    def size(self):
        return dist.get_world_size(self.group)

    @property
    def local_frames(self):
        return math.ceil(self.frames / self.size)

    def split(self, x, dim):
        if x.shape[dim] != self.frames:
            raise ValueError(f"Expected {self.frames} frames on dimension {dim}, got {x.shape}")
        padding = self.local_frames * self.size - self.frames
        if padding:
            shape = list(x.shape)
            shape[dim] = padding
            x = torch.cat((x, x.new_zeros(shape)), dim=dim)
        return x.narrow(dim, dist.get_rank(self.group) * self.local_frames, self.local_frames).contiguous()

    def gather(self, x, dim):
        return _Gather.apply(x, self.group, dim).narrow(dim, 0, self.frames).contiguous()


@dataclass(frozen=True)
class SequenceParallelContext:
    size: int = 1
    rank: int = 0
    source_rank: int = 0
    data_parallel_size: int = 1
    data_parallel_rank: int = 0
    group: object = None

    @property
    def enabled(self):
        return self.size > 1

    @property
    def is_leader(self):
        return self.rank == 0

    def broadcast(self, value, device):
        """Broadcast structure metadata, then tensors (never pickle image tensors)."""
        if not self.enabled:
            return value
        tensors = []
        def pack(x):
            if isinstance(x, torch.Tensor):
                if x.requires_grad:
                    raise ValueError("SP input broadcast requires frozen VAE/text encoders")
                tensors.append(x.detach().to(device).contiguous())
                return ("tensor", len(tensors) - 1, tuple(x.shape), x.dtype)
            if isinstance(x, dict):
                return ("dict", [(k, pack(v)) for k, v in x.items()])
            if isinstance(x, (list, tuple)):
                return ("tuple" if isinstance(x, tuple) else "list", [pack(v) for v in x])
            if x is None or isinstance(x, (str, int, float, bool)):
                return ("value", x)
            raise TypeError(f"Unsupported SP payload: {type(x)}")
        metadata = [None]
        if self.is_leader:
            try:
                metadata[0] = (None, pack(value))
            except Exception as exc:
                metadata[0] = (f"{type(exc).__name__}: {exc}", None)
        comm_device = device if dist.get_backend(self.group) == "nccl" else torch.device("cpu")
        dist.broadcast_object_list(metadata, src=self.source_rank, group=self.group, device=comm_device)
        error, structure = metadata[0]
        if error:
            raise RuntimeError(f"SP leader failed to prepare broadcast: {error}")
        def unpack(item):
            kind = item[0]
            if kind == "tensor":
                _, idx, shape, dtype = item
                tensor = tensors[idx] if self.is_leader else torch.empty(shape, dtype=dtype, device=device)
                dist.broadcast(tensor, src=self.source_rank, group=self.group)
                return tensor
            if kind == "dict":
                return {k: unpack(v) for k, v in item[1]}
            if kind in ("list", "tuple"):
                values = [unpack(v) for v in item[1]]
                return tuple(values) if kind == "tuple" else values
            return item[1]
        return unpack(structure)

    def leader_call(self, fn, device):
        value, error = None, None
        if self.is_leader:
            try:
                value = fn()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        payload = self.broadcast({"error": error, "value": value}, device)
        if payload["error"]:
            raise RuntimeError(f"SP leader preparation failed: {payload['error']}")
        return payload["value"]

    def sync_rng(self, device):
        if not self.enabled:
            return
        device = torch.device(device)
        state = None
        if self.is_leader:
            state = {"cpu": torch.get_rng_state()}
            if device.type == "cuda":
                state["cuda"] = torch.cuda.get_rng_state(device)
        state = self.broadcast(state, device)
        torch.set_rng_state(state["cpu"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"].cpu(), device)

    def seed_training_rng(self, seed, device):
        """Start reproducible per-DP torch RNG streams after distributed setup.

        Initialization must keep a common seed; call this only after model,
        optimizer and DDP/DeepSpeed preparation. This is not RNG-state resume.
        """
        stream_seed = (int(seed) + self.data_parallel_rank) % (2 ** 63)
        torch.manual_seed(stream_seed)
        self.sync_rng(device)
        return stream_seed

    def synchronize_module(self, module):
        if self.enabled:
            for value in list(module.parameters()) + list(module.buffers()):
                dist.broadcast(value.detach(), src=self.source_rank, group=self.group)


def create_sequence_parallel_context(size):
    if size < 1:
        raise ValueError("sequence_parallel_size must be >= 1")
    initialized = dist.is_available() and dist.is_initialized()
    world = dist.get_world_size() if initialized else 1
    rank = dist.get_rank() if initialized else 0
    if world % size:
        raise ValueError(f"WORLD_SIZE={world} must be divisible by sequence_parallel_size={size}")
    if size == 1:
        return SequenceParallelContext(source_rank=rank, data_parallel_size=world, data_parallel_rank=rank)
    group = None
    for first in range(0, world, size):
        candidate = dist.new_group(list(range(first, first + size)))
        if first <= rank < first + size:
            group = candidate
    return SequenceParallelContext(size, rank % size, rank // size * size, world // size, rank // size, group)


def init_inference_sequence_parallel(size):
    """torchrun inference uses one SP group; only its leader writes output."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != size:
        raise ValueError(f"Inference requires WORLD_SIZE == sequence_parallel_size ({world} != {size})")
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    return create_sequence_parallel_context(size)

