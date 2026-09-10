// The torch op layer: validate the tensor, take the plan and the window from the group, then
// barrier, transfer, barrier, copy out.
//
// The group owns everything that survives a call -- windows, plans, staging buffers -- so the
// Python side is a constructor and two forwards.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <optional>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <limits>
#include <map>
#include <string>
#include <tuple>

#include <fast_ulysses/common.hpp>
#include <fast_ulysses/group.hpp>
#include <fast_ulysses/nvlink.hpp>
#include <fast_ulysses/transfer.hpp>
#include <fast_ulysses/work.hpp>

namespace ulysses {

namespace {

// Before any CUDAGuard: constructing one from a CPU tensor aborts inside c10 with a message that
// names neither this library nor the argument. docs/api.md promises this wording.
void require_cuda(const at::Tensor& input)
{
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor, got one on ", input.device());
}

// The windows live on one device and the barrier kernel dereferences their flag pointers, so a
// tensor from another device would launch that kernel on the wrong one. Per-tensor, so it stays out
// of the plan cache key.
void require_group_device(const UlyssesGroup& group, const at::Tensor& input)
{
    // static_cast: c10::DeviceIndex is int8_t, so streaming it prints a CHARACTER. Device 0 is a
    // NUL, which truncates the rest of the message.
    TORCH_CHECK(input.device().index() == group.device_index(),
                "input is on cuda:",
                static_cast<int64_t>(input.device().index()),
                " but this UlyssesGroup was built for cuda:",
                group.device_index(),
                "; one group serves exactly one device");
}

// vmap has no batching rule for these ops, so it falls back to a for-loop and turns one call into
// one per batch element -- silently. For a collective that is the failure this library documents
// most loudly: ranks whose batch sizes differ then issue different NUMBERS of collectives and
// hang, with nothing raised and nothing timed out. The loop is also wrong for the ops that
// allocate, since each iteration would rendezvous.
//
// One boxed kernel serves every op in the table; it only ever throws. Boxed because
// torch::CppFunction has no makeError().
void refuse_vmap(const c10::OperatorHandle& op, c10::Stack*)
{
    TORCH_CHECK(false,
                op.schema().operator_name().name,
                " does not support torch.vmap: it is a collective, and vmap would run it once "
                "per batch element -- ranks that disagree on the batch size would then hang. "
                "Call it once, outside vmap, on the full tensor. Reached from "
                "torch.autograd.grad(is_grads_batched=True) too, which batches the backward "
                "through the same for-loop.");
}

// Byte intervals [a, a+a_bytes) and [b, b+b_bytes) intersect.
bool intervals_overlap(const void* a, int64_t a_bytes, const void* b, int64_t b_bytes)
{
    const auto* pa = static_cast<const char*>(a);
    const auto* pb = static_cast<const char*>(b);
    return pa < pb + b_bytes && pb < pa + a_bytes;
}

// The validated input, the destination, the window the transfer fills, and whether those last two
// are the same buffer.
struct Call {
    at::Tensor     x;
    at::Tensor     output;
    const A2APlan* plan          = nullptr;
    const Window*  win           = nullptr;
    bool           out_is_window = false;
};

// Everything here runs BEFORE the call's first barrier, so a rejected argument leaves no rank
// waiting on peers that did not reject it.
Call prepare(const c10::intrusive_ptr<UlyssesGroup>&    group,
             const at::Tensor&                          input,
             int64_t                                    mode,
             const std::optional<std::vector<int64_t>>& seq_splits,
             const std::optional<std::vector<int64_t>>& head_splits,
             const std::optional<at::Tensor>&           out,
             WindowRole                                 role,
             bool                                       lend)
{
    Call call;
    // Here rather than deeper in: window() and make_output() also check, but the zero-copy path
    // reaches neither, and by the time anything else would notice the opening barrier has already
    // been issued -- so the rank that noticed would be waiting on peers instead of throwing.
    group->check_alive();
    // Released buffers go back to the allocator here, before this call takes any Window& out of
    // owned_. make_output() is the only other place that can prune, so a caller who takes one
    // buffer from empty_output() and drops it would otherwise pin it until destroy().
    group->prune_owned();
    require_cuda(input);
    require_group_device(*group, input);
    call.x    = input.contiguous();
    call.plan = &group->plan(call.x.sizes(), mode, call.x.scalar_type(), seq_splits, head_splits);

    if (out.has_value()) {
        call.output = *out;
        TORCH_CHECK(call.output.is_cuda() && call.output.is_contiguous(), "out must be a contiguous CUDA tensor");
        TORCH_CHECK(call.output.device().index() == group->device_index(),
                    "out is on cuda:",
                    static_cast<int64_t>(call.output.device().index()),
                    " but this UlyssesGroup was built for cuda:",
                    group->device_index());
        TORCH_CHECK(call.output.scalar_type() == call.x.scalar_type(),
                    "out has dtype ",
                    call.output.scalar_type(),
                    ", expected ",
                    call.x.scalar_type());
        TORCH_CHECK(call.output.sizes() == at::IntArrayRef(call.plan->output_shape),
                    "out has shape ",
                    call.output.sizes(),
                    ", expected ",
                    at::IntArrayRef(call.plan->output_shape));
        // A buffer from empty_output() IS a window, and the peers write it directly. Compared in
        // BYTES: a window is found by address, so the dtype it was allocated for need not be this
        // call's, and comparing the two element counts would admit a buffer too small to hold what
        // the peers are about to write into it.
        const Window* owned = group->window_of(call.output);
        if (owned != nullptr && owned->tensor.nbytes() >= call.plan->window_numel * call.x.element_size()) {
            call.win           = owned;
            call.out_is_window = true;
        }
    }
    else if (lend) {
        // No `out`, but the caller accepts a lent window: the peers write it directly and the
        // result IS that window, so there is no copy-out and the caller owns no buffer. Which
        // window is a rotation the group drives, not a choice this call makes -- see lend_window().
        const Window& lent = group->lend_window(call.x.scalar_type(), call.plan->window_numel);
        call.win           = &lent;
        call.out_is_window = true;
        call.output =
            lent.tensor.narrow(0, 0, c10::multiply_integers(call.plan->output_shape)).view(call.plan->output_shape);
    }
    else {
        call.output = at::empty(call.plan->output_shape, call.x.options());
    }

    if (call.win == nullptr) {
        call.win = &group->window(role, call.x.scalar_type(), call.plan->window_numel);
    }

    // Refuse a call whose input, or whose `out`, shares bytes with the window it is about to fill
    // -- it would be read while every peer writes it. `out` BEING the window is the zero-copy path
    // and the one legitimate case. Intervals, not a pointer comparison, because an overlap can
    // start past the window's base. The window's OWN byte size, for the reason above.
    const void*   base  = reinterpret_cast<const void*>(call.win->peer_ptrs[group->rank()]);
    const int64_t bytes = call.win->tensor.nbytes();
    TORCH_CHECK(!intervals_overlap(call.x.data_ptr(), call.x.nbytes(), base, bytes),
                "input overlaps the window this call fills: it would be read while every peer "
                "writes it. Pass a separate output buffer, or let the call allocate one.");
    if (!call.out_is_window) {
        TORCH_CHECK(!intervals_overlap(call.output.data_ptr(), call.output.nbytes(), base, bytes),
                    "out overlaps the window this call fills without being it, which neither "
                    "writes correctly nor copies out correctly. Pass a whole buffer from "
                    "group.empty_output(), or one outside symmetric memory.");
    }
    return call;
}

// Records the staging release on scope exit, INCLUDING when the transfer throws. Without it a
// throw after the copies were issued leaves the release event unrecorded, and the next call for
// that shape overwrites the staging buffer while the comm stream is still reading it -- silently,
// because waiting on an unrecorded event succeeds and does nothing.
struct StagingRelease {
    UlyssesGroup*          group;
    UlyssesGroup::Staging* slot;
    cudaStream_t           comm;

    ~StagingRelease()
    {
        // The slot this call used, not "the last one staged": several calls of one shape can be in
        // flight, and each has to release its own.
        group->release_staging(slot, comm);  // noexcept; see the header
    }
};

// Barrier, transfer, barrier: everything the call does to the window, ordered on `stream`.
void transfer_on_stream(const c10::intrusive_ptr<UlyssesGroup>& group, const Call& call, cudaStream_t stream)
{
    const int rank = static_cast<int>(group->rank());

    // WRITERS WAIT FOR READERS, before writing anything. The window is single-buffered, so this
    // call is about to overwrite what the previous one produced, which a peer may still be
    // reading; the closing barrier below proves everyone's WRITES landed and nothing about their
    // READS. It guards the START of a call rather than the end of the previous one because on the
    // zero-copy path the result is read by the caller at a time the operator never sees.
    fast_barrier(stream, call.win->flag_ptrs, rank);

    launch_a2a_ce(call.x.data_ptr(), call.win->peer_ptrs, *call.plan, group->xfer_stream(), rank, stream);

    // That a completed peer memcpy is VISIBLE at the destination when this kernel's release store
    // arrives is an ASSUMPTION, not a documented guarantee -- test/distributed/ce_ordering.py is
    // the negative control for it.
    fast_barrier(stream, call.win->flag_ptrs, rank);
}

// Window -> the caller's tensor, ordered after the closing barrier on the same stream. Every
// rank's result is dense from the window base, so this is one flat device-to-device copy -- this
// rank's own share included, since it travels through the window like every peer's.
void copy_out(const Call& call, cudaStream_t stream, int rank)
{
    ULYSSES_CUDA_CHECK(cudaMemcpyAsync(call.output.data_ptr(),
                                       reinterpret_cast<const void*>(call.win->peer_ptrs[rank]),
                                       static_cast<size_t>(call.output.nbytes()),
                                       cudaMemcpyDeviceToDevice,
                                       stream));
}

at::Tensor run(const c10::intrusive_ptr<UlyssesGroup>&    group,
               const at::Tensor&                          input,
               int64_t                                    mode,
               const std::optional<std::vector<int64_t>>& seq_splits,
               const std::optional<std::vector<int64_t>>& head_splits,
               const std::optional<at::Tensor>&           out,
               WindowRole                                 role,
               cudaStream_t                               stream,
               bool                                       lend)
{
    const Call call = prepare(group, input, mode, seq_splits, head_splits, out, role, lend);
    transfer_on_stream(group, call, stream);
    if (!call.out_is_window) {
        copy_out(call, stream, static_cast<int>(group->rank()));
    }
    return call.output;
}

}  // namespace

// The one collective, in two forms.
//
// They are two ops rather than one with an optional `out` because a single op cannot be both
// honest and differentiable. Declaring the alias `out` really has -- Tensor(a!) -- makes the
// schema mutable, and torch/library.py refuses to register an autograd formula for a mutable
// operator. Splitting gives the functional form autograd and a meta kernel, and gives the
// out-variant an annotation that matches what it does. `-> ()` rather than `-> Tensor(a!)`
// because can_auto_functionalize accepts only that shape, so only that shape can enter a graph.
at::Tensor all_to_all_4d(const c10::intrusive_ptr<UlyssesGroup>&    group,
                         const at::Tensor&                          input,
                         int64_t                                    mode,
                         const std::optional<std::vector<int64_t>>& seq_splits,
                         const std::optional<std::vector<int64_t>>& head_splits)
{
    require_cuda(input);
    const at::cuda::CUDAGuard guard(input.device());
    return run(group,
               input,
               mode,
               seq_splits,
               head_splits,
               std::nullopt,
               kSyncWindow,
               at::cuda::getCurrentCUDAStream(),
               /*lend=*/false);
}

// Shape propagation for FakeTensor and AOTAutograd. CompositeExplicitAutograd already covers the
// Meta key, so without this a fake tensor reaches the real kernel and dies on require_cuda -- a
// message about a CUDA tensor, for what is really an untraceable-op problem. A direct Meta
// registration takes precedence over the alias.
//
// The arithmetic stays in group->plan(): it is pure host code that allocates nothing on the device,
// so it is safe here, and it runs every shape, dtype and splits check on the way. Rewriting the
// uneven-splits rule in Python would put a second copy of it somewhere test_plan.py cannot reach --
// which is the whole reason a2a_plan.cc is a torch-free, CUDA-free translation unit.
//
// The group is a real object on this path: FakeTensorMode's conversion only touches tensors, so the
// ScriptObject arrives intact and world_size is available -- which it is not from the input shape
// alone when the splits are absent.
at::Tensor all_to_all_4d_meta(const c10::intrusive_ptr<UlyssesGroup>&    group,
                              const at::Tensor&                          input,
                              int64_t                                    mode,
                              const std::optional<std::vector<int64_t>>& seq_splits,
                              const std::optional<std::vector<int64_t>>& head_splits)
{
    const A2APlan& plan = group->plan(input.sizes(), mode, input.scalar_type(), seq_splits, head_splits);
    return at::empty(plan.output_shape, input.options());
}

// empty_output is a COLLECTIVE allocation, so it cannot be traced at all: replaying a trace would
// put the rendezvous wherever the graph happens to place it rather than where every rank's own
// program reaches it. Say that, instead of letting it fall through to a CUDA-tensor complaint.
at::Tensor empty_output_meta(const c10::intrusive_ptr<UlyssesGroup>&,
                             const at::Tensor&,
                             int64_t,
                             const std::optional<std::vector<int64_t>>&,
                             const std::optional<std::vector<int64_t>>&)
{
    TORCH_CHECK(false,
                "empty_output is a collective allocation and cannot be traced: every rank has to "
                "reach it at the same point in its own program. Call it eagerly, outside the "
                "region being traced, and pass the buffer in.");
}

// Fills `out`. A buffer from empty_output() IS the window, so the peers write it directly and the
// copy-out disappears; any other contiguous tensor of the output shape is copied into.
void all_to_all_4d_out(const c10::intrusive_ptr<UlyssesGroup>&    group,
                       const at::Tensor&                          input,
                       int64_t                                    mode,
                       const std::optional<std::vector<int64_t>>& seq_splits,
                       const std::optional<std::vector<int64_t>>& head_splits,
                       const at::Tensor&                          out)
{
    require_cuda(input);
    const at::cuda::CUDAGuard guard(input.device());
    run(group,
        input,
        mode,
        seq_splits,
        head_splits,
        out,
        kSyncWindow,
        at::cuda::getCurrentCUDAStream(),
        /*lend=*/false);
}

// The out-variant's share of the shape rule. Without it a fake tensor reaches the real kernel and
// dies on require_cuda -- the misleading message all_to_all_4d_meta exists to prevent -- on the very
// variant the schema split was made for, since `-> ()` is the only shape can_auto_functionalize
// accepts. Nothing to return: the caller's buffer is the result and its shape is checked, not
// derived.
void all_to_all_4d_out_meta(const c10::intrusive_ptr<UlyssesGroup>&    group,
                            const at::Tensor&                          input,
                            int64_t                                    mode,
                            const std::optional<std::vector<int64_t>>& seq_splits,
                            const std::optional<std::vector<int64_t>>& head_splits,
                            const at::Tensor&                          out)
{
    const A2APlan& plan = group->plan(input.sizes(), mode, input.scalar_type(), seq_splits, head_splits);
    TORCH_CHECK(out.scalar_type() == input.scalar_type(),
                "out has dtype ",
                out.scalar_type(),
                ", expected ",
                input.scalar_type());
    TORCH_CHECK(out.sizes() == at::IntArrayRef(plan.output_shape),
                "out has shape ",
                out.sizes(),
                ", expected ",
                at::IntArrayRef(plan.output_shape));
}

// The async form's device-side half. Python has already made the comm stream current; `caller` is
// the stream the user was on, which is where the input is staged.
//
// Everything both staged forms share, so the split above costs one wrapper rather than a
// duplicated body.
namespace {

at::Tensor run_staged(const c10::intrusive_ptr<UlyssesGroup>&    group,
                      const at::Tensor&                          input,
                      int64_t                                    mode,
                      const std::optional<std::vector<int64_t>>& seq_splits,
                      const std::optional<std::vector<int64_t>>& head_splits,
                      const std::optional<at::Tensor>&           out,
                      int64_t                                    caller_stream_id,
                      int64_t                                    caller_device_index,
                      bool                                       lend)
{
    // Both before stage(), unlike every other check, which prepare() runs. destroy() returns early
    // the second time, so a staging entry created after it is never freed and its event leaks with
    // the group. And the staging buffer takes the INPUT's device while being cached by shape and
    // dtype alone, so one wrong-device call would leave a buffer on that device behind and every
    // later call for that shape would copy across devices before failing this same check. The comm
    // stream below is read through the current device too, which a guard on the wrong one moves.
    group->check_alive();
    require_cuda(input);
    require_group_device(*group, input);
    const at::cuda::CUDAGuard guard(input.device());
    cudaStream_t              comm = at::cuda::getCurrentCUDAStream();
    // Rebuilt from torch's own identifiers rather than wrapped from a raw handle, so the caching
    // allocator sees the same stream object the caller was using.
    const c10::cuda::CUDAStream caller(c10::Stream::unpack3(
        caller_stream_id, static_cast<c10::DeviceIndex>(caller_device_index), c10::DeviceType::CUDA));
    // Stage on the caller's stream, so the caller's tensor is never read by the comm stream --
    // record_stream would instead pin every freed input until the comm stream caught up. The
    // staging copy also absorbs a strided input, which is why nothing calls contiguous() here:
    // doing so would launch that copy on the comm stream, which is exactly what this avoids.
    UlyssesGroup::Staging* slot = group->stage(input, caller, comm);
    const StagingRelease   release{group.get(), slot, comm};
    return run(group, slot->tensor, mode, seq_splits, head_splits, out, kAsyncWindow, comm, lend);
}

}  // namespace

at::Tensor all_to_all_4d_staged(const c10::intrusive_ptr<UlyssesGroup>&    group,
                                const at::Tensor&                          input,
                                int64_t                                    mode,
                                const std::optional<std::vector<int64_t>>& seq_splits,
                                const std::optional<std::vector<int64_t>>& head_splits,
                                int64_t                                    caller_stream_id,
                                int64_t                                    caller_device_index,
                                bool                                       lend)
{
    return run_staged(
        group, input, mode, seq_splits, head_splits, std::nullopt, caller_stream_id, caller_device_index, lend);
}

void all_to_all_4d_staged_out(const c10::intrusive_ptr<UlyssesGroup>&    group,
                              const at::Tensor&                          input,
                              int64_t                                    mode,
                              const std::optional<std::vector<int64_t>>& seq_splits,
                              const std::optional<std::vector<int64_t>>& head_splits,
                              const at::Tensor&                          out,
                              int64_t                                    caller_stream_id,
                              int64_t                                    caller_device_index)
{
    run_staged(group, input, mode, seq_splits, head_splits, out, caller_stream_id, caller_device_index, /*lend=*/false);
}

// The staged pair REFUSES to be traced, the way empty_output does, rather than propagating a
// shape it could perfectly well compute.
//
// Returning a shape here is not half an answer, it is a wrong one, because this op is only ever
// reached through all_to_all_4d_async and the Python around it is eager-only. Let the op return
// and that wrapper goes on to record a completion event on the comm stream and hand it to torch's
// work registry, then call record_stream on the result: a traced call therefore leaves a real
// Work in a process-global registry that nothing will ever wait on, and returns an
// AsyncCollectiveTensor whose wait() claims a transfer that was never issued. The arguments say
// the same thing -- caller_stream_id and caller_device_index name a live CUDA stream, and a graph
// that has one baked into it is wrong everywhere it is replayed.
//
// The shape half is available from all_to_all_4d, which moves exactly the same bytes.
at::Tensor all_to_all_4d_staged_meta(const c10::intrusive_ptr<UlyssesGroup>&,
                                     const at::Tensor&,
                                     int64_t,
                                     const std::optional<std::vector<int64_t>>&,
                                     const std::optional<std::vector<int64_t>>&,
                                     int64_t,
                                     int64_t,
                                     bool)
{
    TORCH_CHECK(false,
                "all_to_all_4d_async cannot be traced: it completes through a CUDA event bound to "
                "torch's work registry and takes the caller's stream as an argument, neither of "
                "which a traced call has. Trace all_to_all_4d instead, which moves the same bytes.");
}

// Same refusal, same reason: the out-variant's completion is registered against `out`.
void all_to_all_4d_staged_out_meta(const c10::intrusive_ptr<UlyssesGroup>&,
                                   const at::Tensor&,
                                   int64_t,
                                   const std::optional<std::vector<int64_t>>&,
                                   const std::optional<std::vector<int64_t>>&,
                                   const at::Tensor&,
                                   int64_t,
                                   int64_t)
{
    TORCH_CHECK(false,
                "all_to_all_4d_async cannot be traced: it completes through a CUDA event bound to "
                "torch's work registry and takes the caller's stream as an argument, neither of "
                "which a traced call has. Trace all_to_all_4d(out=...) instead, which moves the "
                "same bytes.");
}

// Re-enter the DISPATCHER with the autograd keys excluded.
//
// Not a direct call to all_to_all_4d(): that would leave dispatch for good, and every key below
// Autograd -- Python, and through it FakeTensorMode, and Meta -- would never be consulted, so a
// fake tensor would reach the real kernel and die in cudaMemcpy3DAsync.
//
// The guard is what stops op.call from arriving back at the Autograd kernel. GradMode being off
// is not enough: it governs graph construction, not which kernel the dispatcher picks.
at::Tensor dispatch_below_autograd(const c10::intrusive_ptr<UlyssesGroup>&    group,
                                   const at::Tensor&                          input,
                                   int64_t                                    mode,
                                   const std::optional<std::vector<int64_t>>& seq_splits,
                                   const std::optional<std::vector<int64_t>>& head_splits)
{
    at::AutoDispatchBelowADInplaceOrView guard;
    static auto                          op = c10::Dispatcher::singleton()
                         .findSchemaOrThrow("fast_ulysses::all_to_all_4d", "")
                         .typed<at::Tensor(const c10::intrusive_ptr<UlyssesGroup>&,
                                           const at::Tensor&,
                                           int64_t,
                                           const std::optional<std::vector<int64_t>>&,
                                           const std::optional<std::vector<int64_t>>&)>();
    return op.call(group, input, mode, seq_splits, head_splits);
}

// The adjoint of the collective is the collective in the other direction.
//
// mode 0 is a bijection on the global element set -- rank r's (batch, s, n, k) lands at rank
// owner(n) position (batch, seq_offset[r]+s, n-head_offset[p], k) -- and mode 1 with the SAME
// splits is `build_plan`'s scatter branch read right to left, i.e. its inverse. The Jacobian of a
// permutation is a permutation matrix, whose transpose is its inverse, so the vjp is `1 - mode`.
//
// The splits do NOT swap. That is worth stating because all_to_all_single's backward DOES swap its
// input and output split sizes: those describe one call's send and receive counts, so reversing the
// direction reverses their roles. seq_splits[p] / head_splits[p] are a different object -- rank p's
// sequence and head shard, a property of the GROUP that holds whichever way the data moves. `mode`
// selects which axis arrives already sharded, not what the lists mean. test_plan.py's round trip
// builds both plans from one pair of genuinely uneven lists and confirms it numerically.
//
// Absent splits pass through too: mode 0 with none derives seq=[x1]*ws, head=[x2/ws]*ws, and mode 1
// with none on that output shape derives the same pair -- and can never fail a divisibility check
// the forward did not already pass, since the axis it tests is ws times something.
class A2AFunction: public torch::autograd::Function<A2AFunction> {
public:
    static at::Tensor forward(torch::autograd::AutogradContext*          ctx,
                              const c10::intrusive_ptr<UlyssesGroup>&    group,
                              const at::Tensor&                          input,
                              int64_t                                    mode,
                              const std::optional<std::vector<int64_t>>& seq_splits,
                              const std::optional<std::vector<int64_t>>& head_splits)
    {
        // The graph holds the group alive. A graph that outlives destroy() raises from backward,
        // which is the right answer -- there is nothing left to run the collective on.
        ctx->saved_data["group"] = group;
        ctx->saved_data["mode"]  = mode;
        ctx->saved_data["seq"]   = seq_splits.has_value() ? c10::IValue(*seq_splits) : c10::IValue();
        ctx->saved_data["head"]  = head_splits.has_value() ? c10::IValue(*head_splits) : c10::IValue();

        return dispatch_below_autograd(group, input, mode, seq_splits, head_splits);
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list    grads)
    {
        // Five entries, one per non-ctx forward argument; only `input` is differentiable.
        if (!grads[0].defined()) {
            return {at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
        }
        auto          group = ctx->saved_data["group"].toCustomClass<UlyssesGroup>();
        const int64_t mode  = ctx->saved_data["mode"].toInt();

        std::optional<std::vector<int64_t>> seq, head;
        if (!ctx->saved_data["seq"].isNone()) {
            seq = ctx->saved_data["seq"].toIntVector();
        }
        if (!ctx->saved_data["head"].isNone()) {
            head = ctx->saved_data["head"].toIntVector();
        }

        // The copying form, never `out` from empty_output(): that is a collective allocation, and
        // putting one inside backward would hand the rendezvous position to the autograd engine's
        // node order rather than to the caller's own program. A gradient also belongs to the
        // engine, which may accumulate into it or hold it, while a window is single-buffered.
        //
        // apply(), not the plain function, so grad-of-grad routes back through here.
        return {at::Tensor(),
                A2AFunction::apply(group, grads[0].contiguous(), 1 - mode, seq, head),
                at::Tensor(),
                at::Tensor(),
                at::Tensor()};
    }
};

namespace {

// The node apply() allocates is dead weight when nothing will use it, and this operator runs twice
// per attention layer per step.
at::Tensor with_reverse_ad(const c10::intrusive_ptr<UlyssesGroup>&    group,
                           const at::Tensor&                          input,
                           int64_t                                    mode,
                           const std::optional<std::vector<int64_t>>& seq_splits,
                           const std::optional<std::vector<int64_t>>& head_splits)
{
    if (!at::GradMode::is_enabled() || !input.requires_grad()) {
        return dispatch_below_autograd(group, input, mode, seq_splits, head_splits);
    }
    return A2AFunction::apply(group, input, mode, seq_splits, head_splits);
}

// The only forward-AD level torch has.
constexpr uint64_t kFwLevel = 0;

}  // namespace

at::Tensor all_to_all_4d_autograd(const c10::intrusive_ptr<UlyssesGroup>&    group,
                                  const at::Tensor&                          input,
                                  int64_t                                    mode,
                                  const std::optional<std::vector<int64_t>>& seq_splits,
                                  const std::optional<std::vector<int64_t>>& head_splits)
{
    // Forward mode is handled HERE, not in A2AFunction: torch::autograd::Function has no jvp hook
    // in C++, so a dual input reaching apply() raises, and one taking with_reverse_ad's fast path
    // would have its tangent dropped without a word. The jvp of a permutation is the permutation, so
    // the tangent goes through the same call -- one more collective, which every rank issues,
    // because every rank runs this graph.
    const at::Tensor tangent = input._fw_grad(kFwLevel);
    if (!tangent.defined()) {
        return with_reverse_ad(group, input, mode, seq_splits, head_splits);
    }
    // The primal keeps the reverse-mode history and carries no tangent, so apply() may see it.
    at::Tensor result = with_reverse_ad(group, input._fw_primal(kFwLevel), mode, seq_splits, head_splits);
    result._set_fw_grad(with_reverse_ad(group, tangent, mode, seq_splits, head_splits),
                        kFwLevel,
                        /*is_inplace_op=*/false);
    return result;
}

// A buffer shaped like this call's output, in symmetric memory, for the caller to pass back as
// `out`. COLLECTIVE.
at::Tensor empty_output(const c10::intrusive_ptr<UlyssesGroup>&    group,
                        const at::Tensor&                          input,
                        int64_t                                    mode,
                        const std::optional<std::vector<int64_t>>& seq_splits,
                        const std::optional<std::vector<int64_t>>& head_splits)
{
    require_cuda(input);
    const at::cuda::CUDAGuard guard(input.device());
    const A2APlan&            plan = group->plan(input.sizes(), mode, input.scalar_type(), seq_splits, head_splits);
    return group->make_output(plan.output_shape, input.scalar_type(), plan.window_numel);
}

namespace {

using TensorTriplet = std::array<at::Tensor, 3>;

struct QKVCall {
    TensorTriplet       x;
    TensorTriplet       output;
    const QKVA2APlan*   plan          = nullptr;
    const Window*       win           = nullptr;
    bool                out_is_window = false;
};

void check_qkv_geometry(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v)
{
    for (const auto& named : {std::make_pair("k", &k), std::make_pair("v", &v)}) {
        const at::Tensor& tensor = *named.second;
        TORCH_CHECK(tensor.device() == q.device(), named.first, " is on ", tensor.device(), ", expected ", q.device());
        TORCH_CHECK(tensor.scalar_type() == q.scalar_type(),
                    named.first,
                    " has dtype ",
                    tensor.scalar_type(),
                    ", expected ",
                    q.scalar_type());
        TORCH_CHECK(tensor.sizes() == q.sizes(),
                    named.first,
                    " has shape ",
                    tensor.sizes(),
                    ", expected ",
                    q.sizes());
    }
}

QKVSourceLayout qkv_source_layout(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.dim() == 4, name, " must be 4D, got ", tensor.dim(), " dims");
    TORCH_CHECK(tensor.stride(3) == 1 && tensor.stride(2) == tensor.size(3),
                name,
                " must have a dense [heads, head_dim] row: got strides ",
                tensor.strides(),
                " for shape ",
                tensor.sizes());
    return {tensor.stride(1), tensor.stride(0)};
}

int64_t tensor_span_bytes(const at::Tensor& tensor)
{
    int64_t span = 1;
    for (int dim = 0; dim < tensor.dim(); ++dim) {
        TORCH_CHECK(tensor.stride(dim) >= 0, "QKV inputs with negative strides are not supported");
        if (tensor.size(dim) <= 1) {
            continue;
        }
        TORCH_CHECK(tensor.stride(dim) <= (std::numeric_limits<int64_t>::max() - span) / (tensor.size(dim) - 1),
                    "QKV input span overflows int64");
        span += (tensor.size(dim) - 1) * tensor.stride(dim);
    }
    TORCH_CHECK(span <= std::numeric_limits<int64_t>::max() / tensor.element_size(),
                "QKV input byte span overflows int64");
    return span * tensor.element_size();
}

QKVCall prepare_qkv(const c10::intrusive_ptr<UlyssesGroup>& group,
                    const at::Tensor&                       q,
                    const at::Tensor&                       k,
                    const at::Tensor&                       v,
                    const std::optional<TensorTriplet>&     out)
{
    group->check_alive();
    group->prune_owned();
    require_cuda(q);
    require_cuda(k);
    require_cuda(v);
    require_group_device(*group, q);
    check_qkv_geometry(q, k, v);
    require_group_device(*group, k);
    require_group_device(*group, v);
    TORCH_CHECK(!(at::GradMode::is_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad()))
                    && !q._fw_grad(0).defined() && !k._fw_grad(0).defined() && !v._fw_grad(0).defined(),
                "all_to_all_qkv_4d does not support autograd; use three all_to_all_4d calls when gradients are needed");

    QKVCall call;
    call.x = {q, k, v};
    const std::array<QKVSourceLayout, 3> layouts = {
        qkv_source_layout(q, "q"), qkv_source_layout(k, "k"), qkv_source_layout(v, "v")};
    call.plan = &group->qkv_plan(call.x[0].sizes(), call.x[0].scalar_type(), layouts);
    const int64_t plane_bytes = call.plan->plane_numel * call.x[0].element_size();

    if (out.has_value()) {
        call.output = *out;
        for (int plane = 0; plane < 3; ++plane) {
            const at::Tensor& tensor = call.output[plane];
            TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous(),
                        "out[",
                        plane,
                        "] must be a contiguous CUDA tensor");
            TORCH_CHECK(tensor.device() == q.device(),
                        "out[",
                        plane,
                        "] is on ",
                        tensor.device(),
                        ", expected ",
                        q.device());
            TORCH_CHECK(tensor.scalar_type() == q.scalar_type(),
                        "out[",
                        plane,
                        "] has dtype ",
                        tensor.scalar_type(),
                        ", expected ",
                        q.scalar_type());
            TORCH_CHECK(tensor.sizes() == at::IntArrayRef(call.plan->tensor.output_shape),
                        "out[",
                        plane,
                        "] has shape ",
                        tensor.sizes(),
                        ", expected ",
                        at::IntArrayRef(call.plan->tensor.output_shape));
        }

        // empty_qkv_output lays the three views at exact plane strides in one owned window. The
        // first view starts at the allocation base, which is the key window_of() uses.
        const Window* owned = group->window_of(call.output[0]);
        bool          exact = owned != nullptr && owned->tensor.nbytes() >= 3 * plane_bytes;
        if (exact) {
            const auto* base = static_cast<const uint8_t*>(call.output[0].data_ptr());
            for (int plane = 1; plane < 3; ++plane) {
                exact = exact && call.output[plane].data_ptr() == base + plane * plane_bytes;
            }
        }
        if (exact) {
            call.win           = owned;
            call.out_is_window = true;
        }
    }
    else {
        for (at::Tensor& tensor : call.output) {
            tensor = at::empty(call.plan->tensor.output_shape, q.options());
        }
    }

    // Plain outputs are supported, but they must be disjoint: the three post-window flat copies
    // run in Q/K/V order and overlapping destinations would silently overwrite one another.
    for (int a = 0; a < 3; ++a) {
        for (int b = a + 1; b < 3; ++b) {
            TORCH_CHECK(!intervals_overlap(call.output[a].data_ptr(),
                                           call.output[a].nbytes(),
                                           call.output[b].data_ptr(),
                                           call.output[b].nbytes()),
                        "out[",
                        a,
                        "] overlaps out[",
                        b,
                        "]; Q, K and V outputs must be disjoint");
        }
    }

    if (call.win == nullptr) {
        call.win = &group->window(kSyncWindow, q.scalar_type(), call.plan->window_numel);
    }
    const void*   base  = reinterpret_cast<const void*>(call.win->peer_ptrs[group->rank()]);
    const int64_t bytes = call.win->tensor.nbytes();
    for (int plane = 0; plane < 3; ++plane) {
        TORCH_CHECK(!intervals_overlap(call.x[plane].data_ptr(), tensor_span_bytes(call.x[plane]), base, bytes),
                    "input ",
                    "qkv"[plane],
                    " overlaps the window this call fills");
        if (!call.out_is_window) {
            TORCH_CHECK(!intervals_overlap(call.output[plane].data_ptr(), call.output[plane].nbytes(), base, bytes),
                        "out[",
                        plane,
                        "] overlaps the window this call fills without being its exact Q/K/V view");
        }
    }
    return call;
}

void transfer_qkv_on_stream(const c10::intrusive_ptr<UlyssesGroup>& group,
                            const QKVCall&                          call,
                            cudaStream_t                            stream)
{
    const int rank = static_cast<int>(group->rank());
    fast_barrier(stream, call.win->flag_ptrs, rank);
    const std::array<const void*, 3> srcs = {
        call.x[0].data_ptr(), call.x[1].data_ptr(), call.x[2].data_ptr()};
    launch_a2a_qkv_ce(srcs,
                      call.win->peer_ptrs,
                      *call.plan,
                      call.plan->plane_numel * call.x[0].element_size(),
                      group->xfer_stream(),
                      rank,
                      stream);
    fast_barrier(stream, call.win->flag_ptrs, rank);
}

std::vector<at::Tensor> qkv_outputs(const QKVCall& call)
{
    return {call.output[0], call.output[1], call.output[2]};
}

}  // namespace

std::vector<at::Tensor> all_to_all_qkv_4d(const c10::intrusive_ptr<UlyssesGroup>& group,
                                          const at::Tensor&                       q,
                                          const at::Tensor&                       k,
                                          const at::Tensor&                       v)
{
    require_cuda(q);
    const at::cuda::CUDAGuard guard(q.device());
    const QKVCall             call = prepare_qkv(group, q, k, v, std::nullopt);
    cudaStream_t              stream = at::cuda::getCurrentCUDAStream();
    transfer_qkv_on_stream(group, call, stream);
    const auto* base = reinterpret_cast<const uint8_t*>(call.win->peer_ptrs[group->rank()]);
    const int64_t plane_bytes = call.plan->plane_numel * q.element_size();
    for (int plane = 0; plane < 3; ++plane) {
        ULYSSES_CUDA_CHECK(cudaMemcpyAsync(call.output[plane].data_ptr(),
                                           base + plane * plane_bytes,
                                           static_cast<size_t>(plane_bytes),
                                           cudaMemcpyDeviceToDevice,
                                           stream));
    }
    return qkv_outputs(call);
}

void all_to_all_qkv_4d_out(const c10::intrusive_ptr<UlyssesGroup>& group,
                           const at::Tensor&                       q,
                           const at::Tensor&                       k,
                           const at::Tensor&                       v,
                           const at::Tensor&                       out_q,
                           const at::Tensor&                       out_k,
                           const at::Tensor&                       out_v)
{
    require_cuda(q);
    const at::cuda::CUDAGuard guard(q.device());
    const QKVCall call = prepare_qkv(group, q, k, v, TensorTriplet{out_q, out_k, out_v});
    cudaStream_t  stream = at::cuda::getCurrentCUDAStream();
    transfer_qkv_on_stream(group, call, stream);
    if (!call.out_is_window) {
        const auto* base = reinterpret_cast<const uint8_t*>(call.win->peer_ptrs[group->rank()]);
        const int64_t plane_bytes = call.plan->plane_numel * q.element_size();
        for (int plane = 0; plane < 3; ++plane) {
            ULYSSES_CUDA_CHECK(cudaMemcpyAsync(call.output[plane].data_ptr(),
                                               base + plane * plane_bytes,
                                               static_cast<size_t>(plane_bytes),
                                               cudaMemcpyDeviceToDevice,
                                               stream));
        }
    }
}

std::vector<at::Tensor> all_to_all_qkv_4d_meta(const c10::intrusive_ptr<UlyssesGroup>& group,
                                               const at::Tensor&                       q,
                                               const at::Tensor&                       k,
                                               const at::Tensor&                       v)
{
    check_qkv_geometry(q, k, v);
    const std::array<QKVSourceLayout, 3> layouts = {
        qkv_source_layout(q, "q"), qkv_source_layout(k, "k"), qkv_source_layout(v, "v")};
    const QKVA2APlan& plan = group->qkv_plan(q.sizes(), q.scalar_type(), layouts);
    return {at::empty(plan.tensor.output_shape, q.options()),
            at::empty(plan.tensor.output_shape, q.options()),
            at::empty(plan.tensor.output_shape, q.options())};
}

void all_to_all_qkv_4d_out_meta(const c10::intrusive_ptr<UlyssesGroup>& group,
                                const at::Tensor&                       q,
                                const at::Tensor&                       k,
                                const at::Tensor&                       v,
                                const at::Tensor&                       out_q,
                                const at::Tensor&                       out_k,
                                const at::Tensor&                       out_v)
{
    const auto expected = all_to_all_qkv_4d_meta(group, q, k, v);
    const TensorTriplet out = {out_q, out_k, out_v};
    for (int plane = 0; plane < 3; ++plane) {
        TORCH_CHECK(out[plane].scalar_type() == q.scalar_type(),
                    "out[",
                    plane,
                    "] has dtype ",
                    out[plane].scalar_type(),
                    ", expected ",
                    q.scalar_type());
        TORCH_CHECK(out[plane].sizes() == expected[plane].sizes(),
                    "out[",
                    plane,
                    "] has shape ",
                    out[plane].sizes(),
                    ", expected ",
                    expected[plane].sizes());
    }
}

std::vector<at::Tensor> empty_qkv_output(const c10::intrusive_ptr<UlyssesGroup>& group, const at::Tensor& like)
{
    require_cuda(like);
    require_group_device(*group, like);
    const at::cuda::CUDAGuard guard(like.device());
    TORCH_CHECK(like.dim() == 4, "like must be 4D, got ", like.dim(), " dims");
    TORCH_CHECK(like.size(2) == 0
                    || like.size(3) <= std::numeric_limits<int64_t>::max() / like.size(2),
                "QKV dense row stride overflows int64");
    const int64_t row_stride   = like.size(2) * like.size(3);
    TORCH_CHECK(like.size(1) == 0
                    || row_stride <= std::numeric_limits<int64_t>::max() / like.size(1),
                "QKV dense batch stride overflows int64");
    const int64_t batch_stride = like.size(1) * row_stride;
    const QKVSourceLayout dense{row_stride, batch_stride};
    const QKVA2APlan& plan = group->qkv_plan(like.sizes(), like.scalar_type(), {dense, dense, dense});
    return group->make_qkv_output(
        plan.tensor.output_shape, like.scalar_type(), plan.plane_numel, plan.window_numel);
}

std::vector<at::Tensor> empty_qkv_output_meta(const c10::intrusive_ptr<UlyssesGroup>&, const at::Tensor&)
{
    TORCH_CHECK(false,
                "empty_qkv_output is a collective allocation and cannot be traced: allocate it "
                "eagerly outside the traced region and pass the three buffers with out=");
}

// Benchmark-only: the copying call with CUDA events between its stages, strictly ordered on one
// stream so they sum to the whole call. `transfer` covers the peer copies plus this rank's own
// share, which runs on the caller's stream underneath them and so cannot be timed apart.
std::tuple<at::Tensor, std::vector<double>> all_to_all_4d_timed(const c10::intrusive_ptr<UlyssesGroup>&    group,
                                                                const at::Tensor&                          input,
                                                                int64_t                                    mode,
                                                                const std::optional<std::vector<int64_t>>& seq_splits,
                                                                const std::optional<std::vector<int64_t>>& head_splits)
{
    require_cuda(input);
    const at::cuda::CUDAGuard guard(input.device());
    const Call   call = prepare(group, input, mode, seq_splits, head_splits, std::nullopt, kSyncWindow, /*lend=*/false);
    const int    rank = static_cast<int>(group->rank());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    // Default flags, not cudaEventDisableTiming: cudaEventElapsedTime below needs the timestamps.
    const Event marks[5];
    ULYSSES_CUDA_CHECK(cudaEventRecord(marks[0], stream));
    fast_barrier(stream, call.win->flag_ptrs, rank);
    ULYSSES_CUDA_CHECK(cudaEventRecord(marks[1], stream));
    launch_a2a_ce(call.x.data_ptr(), call.win->peer_ptrs, *call.plan, group->xfer_stream(), rank, stream);
    ULYSSES_CUDA_CHECK(cudaEventRecord(marks[2], stream));
    fast_barrier(stream, call.win->flag_ptrs, rank);
    ULYSSES_CUDA_CHECK(cudaEventRecord(marks[3], stream));
    copy_out(call, stream, rank);
    ULYSSES_CUDA_CHECK(cudaEventRecord(marks[4], stream));

    ULYSSES_CUDA_CHECK(cudaEventSynchronize(marks[4]));
    std::vector<double> stages(4, 0.0);
    for (int i = 0; i < 4; ++i) {
        float ms = 0.0F;
        ULYSSES_CUDA_CHECK(cudaEventElapsedTime(&ms, marks[i], marks[i + 1]));
        stages[i] = static_cast<double>(ms);
    }
    return {call.output, stages};
}

// Refuses, like empty_output's, rather than returning the shape with four zeros.
//
// Half of what this op returns is a measurement, and a traced call performs nothing to measure. A
// zeroed vector is not a missing answer, it is a wrong one: whoever reads it gets four durations
// with the units and the shape of real ones, and a benchmark that averages them reports a call
// that took no time. The shape half is available from all_to_all_4d, which is the same collective;
// this op exists only to time it, and timing wants the eager call.
std::tuple<at::Tensor, std::vector<double>> all_to_all_4d_timed_meta(const c10::intrusive_ptr<UlyssesGroup>&,
                                                                     const at::Tensor&,
                                                                     int64_t,
                                                                     const std::optional<std::vector<int64_t>>&,
                                                                     const std::optional<std::vector<int64_t>>&)
{
    TORCH_CHECK(false,
                "all_to_all_4d_timed cannot be traced: it returns CUDA event timings, and a traced "
                "call runs nothing to time. Call it eagerly, or trace all_to_all_4d instead.");
}

}  // namespace ulysses

TORCH_LIBRARY(fast_ulysses, m)
{
    m.class_<ulysses::UlyssesGroup>("UlyssesGroup")
        .def(torch::init<std::string, int64_t, int64_t, int64_t>())
        .def("destroy", &ulysses::UlyssesGroup::destroy)
        // TESTS ONLY, and a method rather than a pybind function because the group is a torchbind
        // object, which pybind cannot take. test/distributed/cudagraph.py needs it: torn data is a
        // SUFFICIENT signal that the handshake died, not a necessary one -- a replay where no peer
        // happened to be late comes back clean either way, and only the epoch says whether the
        // barrier was alive. Synchronising; `like` carries the dtype that keys the window.
        .def("epoch_debug",
             [](const c10::intrusive_ptr<ulysses::UlyssesGroup>& self, const at::Tensor& probe, int64_t role) {
                 return self->epoch(probe, static_cast<ulysses::WindowRole>(role));
             })
        // TESTS ONLY, same reason. test/distributed/correctness.py needs it: several same-shaped
        // async calls in flight at once is what the staging pool exists for, and the results
        // cannot show it -- sharing one slot is CORRECT, it only serialises the calls on the
        // caller's stream. The slot count separates the two. `like` carries the (shape, dtype).
        .def("staging_slots_debug", [](const c10::intrusive_ptr<ulysses::UlyssesGroup>& self, const at::Tensor& like) {
            return self->staging_slots(like);
        });

    // BOTH batching keys, for every op below.
    //
    // FuncTorchBatched is the one torch.vmap uses, and it wins over an op's Autograd kernel, so it
    // also covers a vmap over a grad-requiring input and a nested vmap. Batched is the LEGACY
    // vmap's key, and it is still reachable from a supported public API: torch.autograd.grad(...,
    // is_grads_batched=True) -- and torch.autograd.functional.* with vectorize=True through it --
    // goes through torch._vmap_internals, not functorch. Registering only the first leaves that
    // path looping one collective per row of the batch, which is the failure being refused.
    //
    // Neither fires when the tensor handed to the collective is a closed-over constant, which is a
    // genuinely-once call inside somebody else's vmap and stays legal.
    auto refuse_batching = [&m](const char* name) {
        for (const c10::DispatchKey key : {c10::DispatchKey::FuncTorchBatched, c10::DispatchKey::Batched}) {
            m.impl(name, key, torch::CppFunction::makeFromBoxedFunction<&ulysses::refuse_vmap>());
        }
    };

    // Functional: no alias, so it can carry an autograd formula and a meta kernel.
    m.def("all_to_all_4d(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, Tensor input, "
          "int mode, int[]? seq_splits=None, int[]? head_splits=None) -> Tensor");
    m.impl("all_to_all_4d", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::all_to_all_4d);
    m.impl("all_to_all_4d", c10::DispatchKey::Autograd, &ulysses::all_to_all_4d_autograd);
    // Explicit Meta, overriding the alias above. Deliberately NOT also torch.library.register_fake:
    // on 2.13 that silently replaces an existing Meta kernel, leaving two shape rules and no error
    // saying which one ran.
    m.impl("all_to_all_4d", c10::DispatchKey::Meta, &ulysses::all_to_all_4d_meta);
    refuse_batching("all_to_all_4d");

    // Mutating, and says so. Not differentiable: the gradient would have to flow back out of a
    // buffer the caller owns and may already have overwritten.
    m.def("all_to_all_4d_out(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, Tensor input, "
          "int mode, int[]? seq_splits, int[]? head_splits, Tensor(a!) out) -> ()");
    m.impl("all_to_all_4d_out", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::all_to_all_4d_out);
    m.impl("all_to_all_4d_out", c10::DispatchKey::Meta, &ulysses::all_to_all_4d_out_meta);
    // Registered although torch's for-loop fallback already refuses out-variants: that refusal is
    // torch's own, for its own reasons, and a torch that grew an out= batching fallback would make
    // this op start looping silently. One line makes it a property of this library instead.
    refuse_batching("all_to_all_4d_out");

    m.def("all_to_all_4d_staged(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, "
          "Tensor input, int mode, int[]? seq_splits, int[]? head_splits, "
          "int caller_stream_id, int caller_device_index, bool lend=False) -> Tensor");
    m.impl("all_to_all_4d_staged", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::all_to_all_4d_staged);
    m.impl("all_to_all_4d_staged", c10::DispatchKey::Meta, &ulysses::all_to_all_4d_staged_meta);
    refuse_batching("all_to_all_4d_staged");

    m.def("all_to_all_4d_staged_out(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, "
          "Tensor input, int mode, int[]? seq_splits, int[]? head_splits, Tensor(a!) out, "
          "int caller_stream_id, int caller_device_index) -> ()");
    m.impl("all_to_all_4d_staged_out", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::all_to_all_4d_staged_out);
    m.impl("all_to_all_4d_staged_out", c10::DispatchKey::Meta, &ulysses::all_to_all_4d_staged_out_meta);
    refuse_batching("all_to_all_4d_staged_out");

    m.def("empty_output(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, Tensor input, "
          "int mode, int[]? seq_splits=None, int[]? head_splits=None) -> Tensor");
    m.impl("empty_output", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::empty_output);
    m.impl("empty_output", c10::DispatchKey::Meta, &ulysses::empty_output_meta);
    // A fresh buffer has no data dependence on the tensor whose shape it was taken from, so it must
    // not inherit that tensor's requires_grad. Without this the Autograd key falls back to
    // autogradNotImplementedFallback, which builds a node over the buffer and hands back a non-leaf
    // the caller cannot even detach in place.
    m.impl("empty_output", c10::DispatchKey::Autograd, torch::CppFunction::makeFallthrough());
    // The loop would rendezvous once per batch element, which is the same hang with an extra way in.
    refuse_batching("empty_output");

    // Three independent source pointers, one barrier pair, and one three-plane backing window.
    // Specialized to the mode-0/even MHA path; no split or mode arguments are intentionally
    // exposed, so all ranks derive the same plane stride from the input geometry.
    m.def("all_to_all_qkv_4d(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, "
          "Tensor q, Tensor k, Tensor v) -> Tensor[]");
    m.impl("all_to_all_qkv_4d", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::all_to_all_qkv_4d);
    // The specialized inference path has no three-tensor backward. Registering the real function
    // on Autograd makes it raise before its first barrier instead of falling through and silently
    // dropping gradients.
    m.impl("all_to_all_qkv_4d", c10::DispatchKey::Autograd, &ulysses::all_to_all_qkv_4d);
    m.impl("all_to_all_qkv_4d", c10::DispatchKey::Meta, &ulysses::all_to_all_qkv_4d_meta);
    refuse_batching("all_to_all_qkv_4d");

    m.def("all_to_all_qkv_4d_out(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, "
          "Tensor q, Tensor k, Tensor v, Tensor(a!) out_q, Tensor(b!) out_k, Tensor(c!) out_v) -> ()");
    m.impl("all_to_all_qkv_4d_out",
           c10::DispatchKey::CompositeExplicitAutograd,
           &ulysses::all_to_all_qkv_4d_out);
    m.impl("all_to_all_qkv_4d_out", c10::DispatchKey::Autograd, &ulysses::all_to_all_qkv_4d_out);
    m.impl("all_to_all_qkv_4d_out", c10::DispatchKey::Meta, &ulysses::all_to_all_qkv_4d_out_meta);
    refuse_batching("all_to_all_qkv_4d_out");

    m.def("empty_qkv_output(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, Tensor like) -> Tensor[]");
    m.impl("empty_qkv_output", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::empty_qkv_output);
    m.impl("empty_qkv_output", c10::DispatchKey::Meta, &ulysses::empty_qkv_output_meta);
    m.impl("empty_qkv_output", c10::DispatchKey::Autograd, torch::CppFunction::makeFallthrough());
    refuse_batching("empty_qkv_output");

    m.def("all_to_all_4d_timed(__torch__.torch.classes.fast_ulysses.UlyssesGroup group, "
          "Tensor input, int mode, int[]? seq_splits=None, int[]? head_splits=None) "
          "-> (Tensor, float[])");
    m.impl("all_to_all_4d_timed", c10::DispatchKey::CompositeExplicitAutograd, &ulysses::all_to_all_4d_timed);
    m.impl("all_to_all_4d_timed", c10::DispatchKey::Meta, &ulysses::all_to_all_4d_timed_meta);
    // Same as empty_output: it measures, it does not differentiate.
    m.impl("all_to_all_4d_timed", c10::DispatchKey::Autograd, torch::CppFunction::makeFallthrough());
    refuse_batching("all_to_all_4d_timed");
}

// Python `import _C` needs PyInit__C; TORCH_LIBRARY already registered at dlopen time.
PYBIND11_MODULE(_C, m)
{
    // The async wrapper is Python-side, so this is the one piece that has to be here: c10d::Work
    // is a C++ interface. Not a torch op -- it takes a raw stream handle and mutates a
    // process-wide registry, neither of which belongs in a schema.
    m.def("register_stream_completion", [](const at::Tensor& tensor, int64_t comm_stream) {
        return ulysses::register_stream_completion(tensor, reinterpret_cast<cudaStream_t>(comm_stream));
    });

    // {(i, j): joined by NVLink} over CUDA device indices, or None when NVML cannot say.
    m.def("nvlink_matrix", [](const std::vector<int64_t>& devices) -> py::object {
        const auto matrix = ulysses::nvlink_matrix(devices);
        if (!matrix.has_value()) {
            return py::none();
        }
        py::dict out;
        for (const auto& entry : *matrix) {
            out[py::make_tuple(entry.first.first, entry.first.second)] = py::bool_(entry.second);
        }
        return out;
    });

    // Empty when every pair is NVLink-joined, or when NVML cannot say.
    m.def("check_nvlink", &ulysses::check_nvlink);

    // TESTS ONLY. Underscored, and not a torch op, because arming it deliberately breaks the
    // operator: it is the negative control for test/distributed/ce_ordering.py.
    m.def("_set_ce_fault", &ulysses::set_ce_fault);

    m.def("build_info", []() {
        std::map<std::string, std::string> out;
        out["version"]        = FAST_ULYSSES_VERSION;
        out["cuda_arch_list"] = FAST_ULYSSES_CUDA_ARCH_LIST;
        return out;
    });
}
