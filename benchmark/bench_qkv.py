"""Current packed CE versus the specialized three-source CE path.

Target geometry:
    torchrun --standalone --nproc_per_node=8 benchmark/bench_qkv.py \
        --batch 1 --seq-local 36800 --heads 40 --head-dim 128 --dtype bfloat16 \
        --input-layout fused

``packed_ce`` starts from an already-packed QKV tensor and leaves the result packed. It isolates
the current v0.2.1 collective. ``multi_source_ce`` starts from three tensors and returns three
contiguous tensors, but carries the same bytes under one barrier pair. ``packed_usable`` includes
the torch.cat packing pass and three post-unpack copies needed to produce the same contiguous
Q/K/V contract as ``multi_source_ce``. All allocations are fixed before timing.
"""

from __future__ import annotations

import argparse
import os
import statistics

import torch
import torch.distributed as dist

from fast_ulysses import UlyssesGroup

DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def sample(fn, warmup: int, iterations: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(iterations):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(float(start.elapsed_time(end)))
    return values


def raw_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq-local", type=int, default=36800)
    parser.add_argument("--heads", type=int, default=40, help="global query heads before SP scatter")
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    parser.add_argument(
        "--input-layout",
        choices=("fused", "contiguous"),
        default="fused",
        help="fused reproduces Q/K/V views split from [B,S,3*H*D]",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--allow-non-nvlink", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = DTYPES[args.dtype]

    if min(args.batch, args.seq_local, args.heads, args.head_dim) <= 0:
        raise SystemExit("batch, seq-local, heads and head-dim must be positive")
    if args.heads % ws:
        raise SystemExit(f"heads ({args.heads}) must divide world size ({ws})")
    if args.head_dim * torch.empty((), dtype=dtype).element_size() % 16:
        raise SystemExit("head-dim * element-size must be 16-byte aligned")

    torch.manual_seed(2027 + rank)
    shape = (args.batch, args.seq_local, args.heads, args.head_dim)
    if args.input_layout == "fused":
        fused = torch.randn(
            args.batch,
            args.seq_local,
            3 * args.heads * args.head_dim,
            dtype=dtype,
            device=device,
        )
        q, k, v = (
            tensor.view(shape)
            for tensor in fused.split(args.heads * args.head_dim, dim=-1)
        )
    else:
        q, k, v = (torch.randn(shape, dtype=dtype, device=device) for _ in range(3))
    packed = torch.empty(
        args.batch, args.seq_local, args.heads, 3 * args.head_dim, dtype=dtype, device=device
    )
    torch.cat((q, k, v), dim=-1, out=packed)

    group = UlyssesGroup(require_nvlink=not args.allow_non_nvlink)
    packed_out = group.empty_output(packed)
    multi_out = group.empty_qkv_output(q)
    unpacked_out = tuple(torch.empty_like(t) for t in multi_out)
    packed_views = packed_out.chunk(3, dim=-1)

    def packed_ce() -> None:
        group.all_to_all_4d(packed, out=packed_out)

    def multi_source_ce() -> None:
        group.all_to_all_qkv_4d(q, k, v, out=multi_out)

    def packed_usable() -> None:
        torch.cat((q, k, v), dim=-1, out=packed)
        group.all_to_all_4d(packed, out=packed_out)
        for dst, src in zip(unpacked_out, packed_views, strict=True):
            dst.copy_(src)

    # Warm both allocations before any measurement. The calls below use fixed symmetric addresses
    # and contain only opening barrier, CE copies, closing barrier.
    packed_ce()
    multi_source_ce()
    torch.cuda.synchronize()

    results = {}
    for name, fn in (
        ("packed_ce", packed_ce),
        ("multi_source_ce", multi_source_ce),
        ("packed_usable", packed_usable),
    ):
        dist.barrier()
        results[name] = sample(fn, args.warmup, args.iters)

    # End on matching inputs and verify both semantic and bitwise equality. This is outside timing;
    # the contiguous reference copies are exactly the work packed_usable includes.
    packed_usable()
    e0 = group._handle.epoch_debug(multi_out[0], 0)
    multi_source_ce()
    torch.cuda.synchronize()
    e1 = group._handle.epoch_debug(multi_out[0], 0)
    equal = [torch.equal(got, want) for got, want in zip(multi_out, unpacked_out, strict=True)]
    raw = [raw_equal(got, want) for got, want in zip(multi_out, unpacked_out, strict=True)]
    contiguous = [tensor.is_contiguous() for tensor in multi_out]
    local_ok = all(equal) and all(raw) and all(contiguous) and e1 - e0 == 2
    verdict = torch.tensor([int(local_ok)], device=device)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN)

    if rank == 0:
        medians = {name: statistics.median(values) for name, values in results.items()}
        crossed = 3 * q.nbytes * (ws - 1) / ws
        print(
            f"# B={args.batch} Slocal={args.seq_local} H={args.heads} D={args.head_dim} "
            f"ws={ws} dtype={args.dtype} input_layout={args.input_layout} "
            f"crossed={crossed / 2**30:.3f} GiB/rank"
        )
        print(f"# source strides: q={q.stride()} k={k.stride()} v={v.stride()}")
        print(f"{'path':>20} {'median_ms':>12} {'vs packed CE':>14}")
        for name in ("packed_ce", "multi_source_ce", "packed_usable"):
            print(f"{name:>20} {medians[name]:12.3f} {medians['packed_ce'] / medians[name]:14.3f}x")
        print(
            f"# usable speedup multi-source / packed = "
            f"{medians['packed_usable'] / medians['multi_source_ce']:.3f}x"
        )
        print(
            f"# parity torch.equal={equal} raw_bytes={raw} contiguous={contiguous} "
            f"epoch_delta={e1 - e0} all_ranks={bool(verdict.item())}"
        )

    group.destroy()
    dist.destroy_process_group()
    if not verdict.item():
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
