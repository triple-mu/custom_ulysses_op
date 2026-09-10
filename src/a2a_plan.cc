#include <fast_ulysses/a2a_plan.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ulysses {

namespace {

[[noreturn]] void fail(const std::string& message)
{
    throw std::invalid_argument("fast_ulysses: " + message);
}

// A peer's entry in seq_splits/head_splits is bounded by nothing, and a product that wraps gives a
// negative window_numel, which every downstream size check reads as "small enough".
int64_t checked_mul(int64_t a, int64_t b, const std::string& what)
{
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
        fail(what + " overflows int64 (" + std::to_string(a) + " * " + std::to_string(b) + ")");
    }
    return a * b;
}

int64_t checked_sum(const std::vector<int64_t>& values, const std::string& what)
{
    int64_t total = 0;
    for (int64_t v : values) {
        if (v > std::numeric_limits<int64_t>::max() - total) {
            fail(what + " overflows int64");
        }
        total += v;
    }
    return total;
}

// checked_mul above covers window_numel, which is in ELEMENTS and bounds none of the BYTE
// quantities build_plan emits. Each of those -- offsets, pitches, widths, batch strides -- is a
// product of some of these five factors, so one bound covers them all, and signed overflow is UB
// rather than a negative that a later check might catch. An empty axis counts as 1: it stops a copy
// being emitted, it does not make the other factors smaller.
void check_byte_products(const A2ADims& dims, int64_t seq_total, int64_t head_total, int64_t elem_size)
{
    int64_t bound = 1;
    for (int64_t factor : {dims.b, seq_total, head_total, dims.d, elem_size}) {
        bound = checked_mul(bound, std::max<int64_t>(factor, 1), "the exchange in bytes");
    }
}

std::vector<int64_t> exclusive_prefix_sum(const std::vector<int64_t>& values)
{
    std::vector<int64_t> offsets(values.size(), 0);
    int64_t              running = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        offsets[i] = running;
        running += values[i];
    }
    return offsets;
}

// Emit `depth` batch repetitions of `op`, `src_stride` / `dst_stride` bytes apart, as one 3D copy
// when that is both expressible and worth it, and as `depth` 2D copies otherwise.
//
// Only MULTI-ROW copies are fused: a single-row copy is a flat memcpy, and folding b of them into
// one 3D copy would move them onto the strided path, while a pitched copy is already strided and
// fusing removes (b-1) launches. cudaMemcpy3DParms also takes no slice stride -- it derives one as
// pitch * ysize -- so a stride is expressible only when it divides the pitch and fits the rows.
void push_batched(std::vector<CopyOp>& out, CopyOp op, int64_t depth, int64_t src_stride, int64_t dst_stride)
{
    const bool worth_fusing = depth > 1 && op.rows > 1;
    const bool expressible  = worth_fusing && op.src_pitch > 0 && op.dst_pitch > 0 && src_stride % op.src_pitch == 0
                             && dst_stride % op.dst_pitch == 0 && src_stride / op.src_pitch >= op.rows
                             && dst_stride / op.dst_pitch >= op.rows;
    if (expressible) {
        op.depth     = depth;
        op.src_slice = src_stride;
        op.dst_slice = dst_stride;
        out.push_back(op);
        return;
    }
    for (int64_t i = 0; i < depth; ++i) {
        CopyOp one = op;
        one.src_offset += i * src_stride;
        one.dst_offset += i * dst_stride;
        out.push_back(one);
    }
}

}  // namespace

int64_t A2ADims::seq_total() const
{
    return checked_sum(seq_splits, "seq_splits total");
}

int64_t A2ADims::head_total() const
{
    return checked_sum(head_splits, "head_splits total");
}

std::vector<int64_t> A2ADims::seq_offsets() const
{
    return exclusive_prefix_sum(seq_splits);
}

std::vector<int64_t> A2ADims::head_offsets() const
{
    return exclusive_prefix_sum(head_splits);
}

void A2ADims::validate() const
{
    if (world_size <= 0) {
        fail("world_size must be positive, got " + std::to_string(world_size));
    }
    if (rank < 0 || rank >= world_size) {
        fail("rank " + std::to_string(rank) + " out of range for world_size " + std::to_string(world_size));
    }
    if (b <= 0 || d <= 0) {
        fail("b and d must be positive, got b=" + std::to_string(b) + " d=" + std::to_string(d));
    }
    if (static_cast<int>(seq_splits.size()) != world_size) {
        fail("seq_splits has " + std::to_string(seq_splits.size()) + " entries, expected "
             + std::to_string(world_size));
    }
    if (static_cast<int>(head_splits.size()) != world_size) {
        fail("head_splits has " + std::to_string(head_splits.size()) + " entries, expected "
             + std::to_string(world_size));
    }
    // Zero-length shards are allowed (a rank can end up with no sequence), negatives are not.
    for (int p = 0; p < world_size; ++p) {
        if (seq_splits[p] < 0) {
            fail("seq_splits[" + std::to_string(p) + "] is negative");
        }
        if (head_splits[p] < 0) {
            fail("head_splits[" + std::to_string(p) + "] is negative");
        }
    }
}

A2APlan build_plan(const A2ADims& dims, int mode, int64_t elem_size)
{
    dims.validate();
    if (elem_size <= 0) {
        fail("elem_size must be positive, got " + std::to_string(elem_size));
    }
    if (mode != kScatterHead && mode != kGatherHead) {
        fail("mode must be 0 (scatter head) or 1 (gather head), got " + std::to_string(mode));
    }

    const int64_t              seq_total   = dims.seq_total();
    const int64_t              head_total  = dims.head_total();
    const std::vector<int64_t> seq_offset  = dims.seq_offsets();
    const std::vector<int64_t> head_offset = dims.head_offsets();
    const int64_t              s_me        = dims.seq_splits[dims.rank];
    const int64_t              n_me        = dims.head_splits[dims.rank];
    check_byte_products(dims, seq_total, head_total, elem_size);
    const int64_t d_bytes = dims.d * elem_size;

    A2APlan plan;
    plan.output_shape = (mode == kScatterHead) ? std::vector<int64_t>{dims.b, seq_total, n_me, dims.d} :
                                                 std::vector<int64_t>{dims.b, s_me, head_total, dims.d};

    // Window size: the largest receive over all ranks (see A2APlan::window_numel).
    for (int p = 0; p < dims.world_size; ++p) {
        const int64_t rows       = (mode == kScatterHead) ? seq_total : dims.seq_splits[p];
        const int64_t heads      = (mode == kScatterHead) ? dims.head_splits[p] : head_total;
        const int64_t peer_numel = checked_mul(
            checked_mul(checked_mul(dims.b, rows, "window size"), heads, "window size"), dims.d, "window size");
        plan.window_numel = std::max(plan.window_numel, peer_numel);
    }

    for (int p = 0; p < dims.world_size; ++p) {
        if (mode == kScatterHead) {
            // Send peer p the head columns it owns, for every local sequence position; they land in
            // the slice of p's window that this rank's sequence shard occupies. The window rows are
            // contiguous, so this reads strided and writes contiguous.
            const int64_t row = dims.head_splits[p] * d_bytes;
            if (row == 0 || s_me == 0) {
                continue;
            }
            CopyOp op;
            op.peer       = p;
            op.src_offset = head_offset[p] * d_bytes;
            op.src_pitch  = head_total * d_bytes;
            op.dst_offset = seq_offset[dims.rank] * row;
            op.dst_pitch  = row;
            op.width      = row;
            op.rows       = s_me;
            push_batched(plan.ops, op, dims.b, s_me * head_total * d_bytes, seq_total * row);
        }
        else {
            // The inverse: send peer p the sequence rows it owns, carrying only this rank's head
            // columns, into p's window at this rank's head offset -- a strided write. Landing them
            // contiguously in a per-sender segment is not available here: the window IS the
            // returned tensor, so there is no local pass to interleave them afterwards.
            const int64_t row = n_me * d_bytes;
            const int64_t s_p = dims.seq_splits[p];
            if (row == 0 || s_p == 0) {
                continue;
            }
            CopyOp op;
            op.peer       = p;
            op.src_offset = seq_offset[p] * row;
            op.src_pitch  = row;
            op.dst_offset = head_offset[dims.rank] * d_bytes;
            op.dst_pitch  = head_total * d_bytes;
            op.width      = row;
            op.rows       = s_p;
            push_batched(plan.ops, op, dims.b, seq_total * row, s_p * head_total * d_bytes);
        }
    }
    return plan;
}

QKVA2APlan build_qkv_plan(const A2ADims& dims, int64_t elem_size)
{
    dims.validate();
    const int64_t row_stride   = checked_mul(dims.head_total(), dims.d, "QKV dense row stride");
    const int64_t batch_stride = checked_mul(dims.seq_splits.at(dims.rank), row_stride, "QKV dense batch stride");
    const QKVSourceLayout dense{row_stride, batch_stride};
    return build_qkv_plan(dims, elem_size, {dense, dense, dense});
}

QKVA2APlan build_qkv_plan(const A2ADims&                         dims,
                          int64_t                                elem_size,
                          const std::array<QKVSourceLayout, 3>& layouts)
{
    dims.validate();
    const auto all_equal = [](const std::vector<int64_t>& values) {
        return std::all_of(values.begin(), values.end(), [&](int64_t v) { return v == values.front(); });
    };
    if (!all_equal(dims.seq_splits) || !all_equal(dims.head_splits)) {
        fail("all_to_all_qkv_4d requires even sequence and head shards");
    }
    if (dims.seq_splits.front() == 0 || dims.head_splits.front() == 0) {
        fail("all_to_all_qkv_4d moves no data: sequence and head shards must be nonzero");
    }

    const int64_t row_numel = checked_mul(dims.head_total(), dims.d, "QKV source row size");
    for (size_t source = 0; source < layouts.size(); ++source) {
        const QKVSourceLayout& layout = layouts[source];
        if (layout.row_stride < 0 || layout.batch_stride < 0) {
            fail("QKV source " + std::to_string(source) + " has a negative row or batch stride");
        }

        // Prove the B/S grid of dense [H,D] rows does not overlap. Sorting the two outer axes by
        // stride is the ordinary dense-layout test with padding allowed: each next stride must
        // begin beyond the full span formed by the faster axes.
        std::array<std::pair<int64_t, int64_t>, 2> axes = {
            std::make_pair(layout.row_stride, dims.seq_splits[dims.rank]),
            std::make_pair(layout.batch_stride, dims.b)};
        std::sort(axes.begin(), axes.end());
        int64_t span = row_numel;
        for (const auto& [stride, size] : axes) {
            if (size <= 1) {
                continue;
            }
            if (stride < span) {
                fail("QKV source " + std::to_string(source)
                     + " is internally overlapping: an outer stride is " + std::to_string(stride)
                     + " elements but the faster axes span " + std::to_string(span));
            }
            const int64_t extension = checked_mul(size - 1, stride, "QKV source span");
            if (extension > std::numeric_limits<int64_t>::max() - span) {
                fail("QKV source span overflows int64");
            }
            span += extension;
        }
        checked_mul(layout.row_stride, elem_size, "QKV source row pitch in bytes");
        checked_mul(layout.batch_stride, elem_size, "QKV source batch pitch in bytes");
    }

    QKVA2APlan plan;
    plan.tensor = build_plan(dims, kScatterHead, elem_size);
    // With even shards every rank's output is the largest output, so the one-tensor window size is
    // also the exact dense plane stride. Keep the equality explicit: changing build_plan's window
    // layout must not silently turn the three views into overlapping regions.
    plan.plane_numel = checked_mul(
        checked_mul(checked_mul(dims.b, dims.seq_total(), "QKV plane size"), dims.head_splits[dims.rank],
                    "QKV plane size"),
        dims.d,
        "QKV plane size");
    if (plan.tensor.window_numel != plan.plane_numel) {
        fail("internal QKV plan error: an even output does not fill one window plane");
    }
    plan.window_numel = checked_mul(3, plan.plane_numel, "QKV window size");

    const std::vector<int64_t> seq_offset  = dims.seq_offsets();
    const std::vector<int64_t> head_offset = dims.head_offsets();
    const int64_t              d_bytes     = checked_mul(dims.d, elem_size, "QKV head size in bytes");
    for (size_t source = 0; source < layouts.size(); ++source) {
        const int64_t src_pitch = checked_mul(layouts[source].row_stride, elem_size, "QKV source row pitch");
        const int64_t src_batch =
            checked_mul(layouts[source].batch_stride, elem_size, "QKV source batch pitch");
        for (int p = 0; p < dims.world_size; ++p) {
            const int64_t row = checked_mul(dims.head_splits[p], d_bytes, "QKV peer row size");
            CopyOp       op;
            op.peer       = p;
            op.src_offset = checked_mul(head_offset[p], d_bytes, "QKV source head offset");
            op.src_pitch  = src_pitch;
            op.dst_offset = checked_mul(seq_offset[dims.rank], row, "QKV destination sequence offset");
            op.dst_pitch  = row;
            op.width      = row;
            op.rows       = dims.seq_splits[dims.rank];
            push_batched(plan.source_ops[source],
                         op,
                         dims.b,
                         src_batch,
                         checked_mul(dims.seq_total(), row, "QKV destination batch pitch"));
        }
    }
    return plan;
}

}  // namespace ulysses
