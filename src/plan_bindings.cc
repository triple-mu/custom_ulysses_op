// Exposes the pure-host plan builder to Python so test/test_plan.py can replay it over numpy
// buffers on a machine with no GPU. a2a_plan.cc itself stays free of torch and CUDA; this file is
// the only place the two meet. A separate TU is safe here, unlike the operator schemas in
// bindings.cc: this schema names no custom class, so static-initialisation order does not matter.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <tuple>

#include <fast_ulysses/a2a_plan.hpp>

namespace ulysses {
namespace {

// peer, src_off, dst_off, src_pitch, dst_pitch, width, rows, depth, src_slice, dst_slice
constexpr int64_t kOpFields = 10;

at::Tensor copy_ops_debug(const std::vector<CopyOp>& plan_ops)
{
    at::Tensor ops =
        at::empty({static_cast<int64_t>(plan_ops.size()), kOpFields}, at::TensorOptions().dtype(at::kLong));
    auto a = ops.accessor<int64_t, 2>();
    for (size_t i = 0; i < plan_ops.size(); ++i) {
        a[i][0] = plan_ops[i].peer;
        a[i][1] = plan_ops[i].src_offset;
        a[i][2] = plan_ops[i].dst_offset;
        a[i][3] = plan_ops[i].src_pitch;
        a[i][4] = plan_ops[i].dst_pitch;
        a[i][5] = plan_ops[i].width;
        a[i][6] = plan_ops[i].rows;
        a[i][7] = plan_ops[i].depth;
        a[i][8] = plan_ops[i].src_slice;
        a[i][9] = plan_ops[i].dst_slice;
    }
    return ops;
}

std::tuple<std::vector<int64_t>, int64_t, at::Tensor> a2a_plan_debug(int64_t              b,
                                                                     int64_t              d,
                                                                     int64_t              rank,
                                                                     int64_t              world_size,
                                                                     std::vector<int64_t> seq_splits,
                                                                     std::vector<int64_t> head_splits,
                                                                     int64_t              mode,
                                                                     int64_t              elem_size)
{
    A2ADims dims;
    dims.b           = b;
    dims.d           = d;
    dims.rank        = static_cast<int>(rank);
    dims.world_size  = static_cast<int>(world_size);
    dims.seq_splits  = std::move(seq_splits);
    dims.head_splits = std::move(head_splits);

    const A2APlan plan = build_plan(dims, static_cast<int>(mode), elem_size);

    return {plan.output_shape, plan.window_numel, copy_ops_debug(plan.ops)};
}

std::tuple<std::vector<int64_t>, int64_t, int64_t, at::Tensor> qkv_plan_debug(int64_t b,
                                                                              int64_t s_local,
                                                                              int64_t h_global,
                                                                              int64_t d,
                                                                              int64_t rank,
                                                                              int64_t world_size,
                                                                              int64_t elem_size)
{
    TORCH_CHECK(h_global >= 0 && world_size > 0 && h_global % world_size == 0,
                "fast_ulysses: h_global must divide world_size, got ",
                h_global,
                " and ",
                world_size);
    A2ADims dims;
    dims.b           = b;
    dims.d           = d;
    dims.rank        = static_cast<int>(rank);
    dims.world_size  = static_cast<int>(world_size);
    dims.seq_splits.assign(static_cast<size_t>(world_size), s_local);
    dims.head_splits.assign(static_cast<size_t>(world_size), h_global / world_size);

    const QKVA2APlan plan = build_qkv_plan(dims, elem_size);
    return {plan.tensor.output_shape, plan.plane_numel, plan.window_numel, copy_ops_debug(plan.source_ops[0])};
}

std::tuple<std::vector<int64_t>, int64_t, int64_t, std::vector<at::Tensor>> qkv_strided_plan_debug(
    int64_t                          b,
    int64_t                          s_local,
    int64_t                          h_global,
    int64_t                          d,
    int64_t                          rank,
    int64_t                          world_size,
    int64_t                          elem_size,
    std::vector<std::vector<int64_t>> source_strides)
{
    TORCH_CHECK(source_strides.size() == 3, "source_strides must have three [row, batch] entries");
    std::array<QKVSourceLayout, 3> layouts;
    for (size_t source = 0; source < layouts.size(); ++source) {
        TORCH_CHECK(source_strides[source].size() == 2,
                    "source_strides[",
                    source,
                    "] must be [row_stride, batch_stride]");
        layouts[source] = {source_strides[source][0], source_strides[source][1]};
    }

    TORCH_CHECK(h_global >= 0 && world_size > 0 && h_global % world_size == 0,
                "fast_ulysses: h_global must divide world_size, got ",
                h_global,
                " and ",
                world_size);
    A2ADims dims;
    dims.b           = b;
    dims.d           = d;
    dims.rank        = static_cast<int>(rank);
    dims.world_size  = static_cast<int>(world_size);
    dims.seq_splits.assign(static_cast<size_t>(world_size), s_local);
    dims.head_splits.assign(static_cast<size_t>(world_size), h_global / world_size);

    const QKVA2APlan plan = build_qkv_plan(dims, elem_size, layouts);
    std::vector<at::Tensor> ops;
    ops.reserve(3);
    for (const auto& source_ops : plan.source_ops) {
        ops.push_back(copy_ops_debug(source_ops));
    }
    return {plan.tensor.output_shape, plan.plane_numel, plan.window_numel, std::move(ops)};
}

}  // namespace
}  // namespace ulysses

TORCH_LIBRARY_FRAGMENT(fast_ulysses, m)
{
    m.def("a2a_plan_debug(int b, int d, int rank, int world_size, int[] seq_splits, "
          "int[] head_splits, int mode, int elem_size) -> (int[], int, Tensor)",
          &ulysses::a2a_plan_debug);
    m.def("qkv_plan_debug(int b, int s_local, int h_global, int d, int rank, int world_size, "
          "int elem_size) -> (int[], int, int, Tensor)",
          &ulysses::qkv_plan_debug);
    m.def("qkv_strided_plan_debug(int b, int s_local, int h_global, int d, int rank, int world_size, "
          "int elem_size, int[][] source_strides) -> (int[], int, int, Tensor[])",
          &ulysses::qkv_strided_plan_debug);
}
