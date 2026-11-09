#include "models/qwen4/execution/ple.h"
#include "models/qwen4/execution/workspace.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/indexing.h"

namespace ninfer::models::qwen4::execution {

void ple(const Tensor& embedding, const TextConfig& c, const PleParameters& p,
         const BatchView& batch, const ops::PleConvStateView& before,
         std::optional<ops::PleConvStateView> after, ops::PleConvRecordWindowView records,
         const HcParameters& next, Tensor& residual, Tensor& normalized, MemoryArena& arena,
         CudaExecutionView cuda, const PackedPrefillState* packed,
         bool serial_projection_columns) {
    const auto h = dimension(c.hidden), streams = dimension(c.hc.streams);
    const auto channels = dimension(c.residual_width());
    auto scope          = arena.scope();
    const auto t = batch.tokens, b = batch.batch, m = t * b;
    const bool grouped_projection = serial_projection_columns && t > 1;
    auto buffers = workspace::ple(arena, c, m, packed != nullptr, grouped_projection ? b : 0);
    {
        auto scratch = arena.scope();
        if (!grouped_projection) {
            ops::linear(embedding.view({dimension(c.ple->embedding), m}), p.projection.weight,
                        buffers.projection, p.projection.policy, arena, cuda);
        } else {
            const auto input = embedding.view({dimension(c.ple->embedding), t, b});
            auto projection = buffers.projection.view(
                {dimension(c.residual_width() + c.hidden), t, b});
            for (int token = 0; token < t; ++token) {
                ops::gather_bf16_token_batch(input, token, buffers.grouped_projection_input, cuda);
                {
                    auto projection_scratch = arena.scope();
                    ops::linear(buffers.grouped_projection_input, p.projection.weight,
                                buffers.grouped_projection_output, p.projection.policy, arena, cuda);
                }
                ops::scatter_bf16_token_batch(buffers.grouped_projection_output, token, projection,
                                              cuda);
            }
        }
    }
    const auto parent = buffers.projection.view({dimension(c.residual_width() + c.hidden), t, b});
    Tensor key(parent.data, parent.device, DType::BF16, {h, streams, t, b});
    key.nb[2]            = parent.nb[1];
    key.nb[3]            = parent.nb[2];
    const auto value     = parent.slice(0, channels, h);
    auto residual_view   = residual.view({h, streams, t, b});
    auto normalized_view = normalized.view({h, streams, t, b});
    if (packed) {
        if (!records.values.data)
            records = {buffers.records.view({channels, t, b}), batch.record_offsets};
        auto gated = buffers.gated.view({h, streams, t, b});
        ops::ple_gate({key, value}, residual_view, p.gate, {batch.valid_columns}, records, gated,
                      cuda);
        const auto values = records.values.view({channels, m});
        ops::ple_conv_add_norm(residual_view, gated, p.convolution, packed->ragged, before, values,
                               next.norm, p.gate.rms_epsilon, residual_view, normalized_view, cuda);
        ops::ple_state_extract(before, values, packed->ragged, *after, cuda);
        return;
    }
    const ops::PleConvNormOutput norm{next.norm, p.gate.rms_epsilon, normalized_view};
    const std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate> destination =
        after ? std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{
                    ops::PleConvStateUpdate{*after, batch.live_rows}}
              : std::variant<ops::PleConvRecordWindowView, ops::PleConvStateUpdate>{records};
    ops::ple_gate_conv_add({key, value}, residual_view, p.gate, p.convolution,
                           {batch.valid_columns}, before, destination, residual_view, &norm, arena,
                           cuda);
}

} // namespace ninfer::models::qwen4::execution
