"""Three-source CE parity and API/lifecycle contract.

    torchrun --standalone --nproc_per_node=8 test/distributed/qkv.py

The reference is the v0.2.1 packed zero-copy path. Q/K/V are packed on the last axis, exchanged,
then made contiguous separately. The specialized path must match both value equality and raw bytes,
while its returned tensors are already contiguous views over one symmetric allocation. Its owned
window's epoch must advance by exactly two: one opening and one closing barrier for all sources.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from fast_ulysses import UlyssesGroup


def raw_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def main() -> None:
    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1701 + rank)

    group = UlyssesGroup(require_nvlink=False)
    failed = 0
    for dtype in (torch.float16, torch.bfloat16):
        shape = (2, 17, 3 * ws, 128)
        if dtype == torch.bfloat16:
            # The C3 model shape: three disjoint views of a fused projection row. Their [H,D]
            # rows are dense but consecutive sequence rows are 3*H*D apart.
            fused = torch.randn(
                shape[0], shape[1], 3 * shape[2] * shape[3], dtype=dtype, device=dev
            )
            q, k, v = (
                tensor.view(shape)
                for tensor in fused.split(shape[2] * shape[3], dim=-1)
            )
            layout = "fused"
            expected_stride = (
                shape[1] * 3 * shape[2] * shape[3],
                3 * shape[2] * shape[3],
                shape[3],
                1,
            )
            if any(tensor.stride() != expected_stride for tensor in (q, k, v)):
                failed += 1
                print(f"FAIL rank={rank}: fused Q/K/V strides were not reproduced", flush=True)
        else:
            q, k, v = (torch.randn(shape, dtype=dtype, device=dev) for _ in range(3))
            layout = "contiguous"
        packed = torch.cat((q, k, v), dim=-1)
        packed_out = group.empty_output(packed)
        out = group.empty_qkv_output(q)

        plane_bytes = out[0].numel() * out[0].element_size()
        backing = out[0].untyped_storage()
        layout_ok = (
            all(t.is_contiguous() for t in out)
            and all(t.untyped_storage().data_ptr() == backing.data_ptr() for t in out)
            and [t.data_ptr() - backing.data_ptr() for t in out]
            == [0, plane_bytes, 2 * plane_bytes]
            and backing.nbytes() >= 3 * plane_bytes
        )
        if not layout_ok:
            failed += 1
            print(
                f"FAIL rank={rank} dtype={dtype} layout={layout}: "
                "Q/K/V are not three contiguous backing planes"
            )

        # Repeated calls exercise reuse of the same window. New values prevent a stale plane from
        # comparing equal, and sampling this owned window proves one barrier epoch covers all 3.
        for iteration in range(5):
            q.normal_()
            k.normal_()
            v.normal_()
            torch.cat((q, k, v), dim=-1, out=packed)
            group.all_to_all_4d(packed, out=packed_out)
            expected = tuple(t.contiguous() for t in packed_out.chunk(3, dim=-1))

            e0 = group._handle.epoch_debug(out[0], 0)
            got = group.all_to_all_qkv_4d(q, k, v, out=out)
            torch.cuda.synchronize()
            e1 = group._handle.epoch_debug(out[0], 0)
            for plane, (actual, want) in enumerate(zip(got, expected, strict=True)):
                if not torch.equal(actual, want) or not raw_equal(actual, want):
                    failed += 1
                    print(
                        f"FAIL rank={rank} dtype={dtype} layout={layout} iteration={iteration} "
                        f"plane={plane}: "
                        "packed/multi-source parity",
                        flush=True,
                    )
            if e1 - e0 != 2:
                failed += 1
                print(
                    f"FAIL rank={rank} dtype={dtype} layout={layout} iteration={iteration}: "
                    f"epoch moved "
                    f"{e1 - e0}, expected 2",
                    flush=True,
                )

        # The convenience form owns three ordinary outputs; it remains contiguous and bit-exact,
        # but pays three post-window copies and is not the benchmarked steady-state path.
        plain = group.all_to_all_qkv_4d(q, k, v)
        for plane, (actual, want) in enumerate(zip(plain, expected, strict=True)):
            if not actual.is_contiguous() or not torch.equal(actual, want) or not raw_equal(actual, want):
                failed += 1
                print(
                    f"FAIL rank={rank} dtype={dtype} layout={layout} plain plane={plane}",
                    flush=True,
                )

        # The owned output fixes all destination addresses and the shape has been warmed, so the
        # complete three-source call is capturable as one CUDA graph node sequence. The device-side
        # epoch must remain live on replay rather than becoming the capture-time constant.
        graph = torch.cuda.CUDAGraph()
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                group.all_to_all_qkv_4d(q, k, v, out=out)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                group.all_to_all_qkv_4d(q, k, v, out=out)

            q.normal_()
            k.normal_()
            v.normal_()
            torch.cat((q, k, v), dim=-1, out=packed)
            group.all_to_all_4d(packed, out=packed_out)
            expected = tuple(t.contiguous() for t in packed_out.chunk(3, dim=-1))
            e0 = group._handle.epoch_debug(out[0], 0)
            graph.replay()
            torch.cuda.synchronize()
            e1 = group._handle.epoch_debug(out[0], 0)
            if e1 - e0 != 2 or any(
                not torch.equal(actual, want) or not raw_equal(actual, want)
                for actual, want in zip(out, expected, strict=True)
            ):
                failed += 1
                print(
                    f"FAIL rank={rank} dtype={dtype} layout={layout}: "
                    f"CUDA graph replay parity/epoch "
                    f"(delta={e1 - e0})",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001 -- capture failure itself is the assertion
            failed += 1
            print(
                f"FAIL rank={rank} dtype={dtype} layout={layout}: CUDA graph capture: {exc}",
                flush=True,
            )

    verdict = torch.tensor([failed], device=dev)
    dist.all_reduce(verdict)
    if rank == 0:
        if verdict.item() == 0:
            print(
                "QKV PASS (packed torch.equal/raw-byte parity, contiguous planes, "
                "epoch +2/call and CUDA-graph replay)"
            )
        else:
            print(f"FAILED {int(verdict.item())} checks")
    group.destroy()
    dist.destroy_process_group()
    if verdict.item():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
