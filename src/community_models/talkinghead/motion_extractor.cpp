#include "engine/community_models/talkinghead/motion_extractor.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <chrono>
#include <map>
#include <stdexcept>
#include <string>

namespace engine::community_models::talkinghead {
namespace m = engine::modules;
using core::TensorShape;
using core::TensorValue;

class ConvNeXtMotionRuntime::Impl {
public:
    core::ExecutionContext & execution;
    std::shared_ptr<core::BackendWeightStore> weights;
    std::map<std::string, TensorValue> tensors;
    std::unique_ptr<core::PreparedGraph> graph;
    TensorValue input;
    std::array<TensorValue, 7> output;

    Impl(const assets::TensorSource & source, core::ExecutionContext & e)
        : execution(e), weights(std::make_shared<core::BackendWeightStore>(
              e.backend(), e.backend_type(), "talkinghead.motion_extractor.weights", 4ull << 20)) {
        for (const auto & tensor : source.tensors()) {
            if (tensor.name.rfind("motion.detector.", 0) != 0)
                throw std::invalid_argument("ConvNeXt motion requires the portrait_motion bank only");
            const bool norm = tensor.name.find(".norm.") != std::string::npos ||
                tensor.name.find(".grn.") != std::string::npos ||
                tensor.name.rfind("motion.detector.downsample_layers.0.1.", 0) == 0 ||
                tensor.name.rfind("motion.detector.downsample_layers.1.0.", 0) == 0 ||
                tensor.name.rfind("motion.detector.downsample_layers.2.0.", 0) == 0 ||
                tensor.name.rfind("motion.detector.downsample_layers.3.0.", 0) == 0;
            tensors.emplace(tensor.name, weights->load_tensor(source, tensor.name,
                norm ? assets::TensorStorageType::F32 : assets::TensorStorageType::F16, tensor.shape));
        }
        weights->upload();
    }

    // Autocast rounds both operands before projection and rounds once after
    // the bias. Graph activations remain F32 carriers of those F16 values.
    TensorValue linear(core::ModuleBuildContext & ctx, const TensorValue & x, const std::string & prefix) {
        const auto & weight = tensors.at(prefix + ".weight");
        const auto & bias = tensors.at(prefix + ".bias");
        auto rounded = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
        const auto bias_f32 = core::wrap_tensor(ggml_cast(ctx.ggml, bias.tensor, GGML_TYPE_F32), bias.shape);
        auto result = m::LinearModule({weight.shape.dims[1], weight.shape.dims[0], true, GGML_PREC_F32})
            .build(ctx, rounded, {weight, bias_f32});
        return core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, result.tensor, GGML_TYPE_F16), GGML_TYPE_F32), result.shape);
    }

    TensorValue downsample(core::ModuleBuildContext & ctx, const TensorValue & x,
                           const std::string & prefix, int stride) {
        const auto & weight = tensors.at(prefix + ".weight");
        const auto & bias = tensors.at(prefix + ".bias");
        auto rounded = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
        const auto bias_f32 = core::wrap_tensor(ggml_cast(ctx.ggml, bias.tensor, GGML_TYPE_F32), bias.shape);
        m::Conv2dConfig config;
        config.in_channels = weight.shape.dims[1];
        config.out_channels = weight.shape.dims[0];
        config.kernel_height = weight.shape.dims[2];
        config.kernel_width = weight.shape.dims[3];
        config.stride_height = config.stride_width = stride;
        auto result = m::Conv2dModule(config).build(ctx, rounded, {weight, bias_f32});
        return core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, result.tensor, GGML_TYPE_F16), GGML_TYPE_F32), result.shape);
    }

    // Upstream util.LayerNorm(channels_first) is NOT F.layer_norm: its
    // separate F16 square can overflow before the variance reduction. Work
    // in contiguous BHWC so framework reductions still operate over C.
    TensorValue channel_norm(core::ModuleBuildContext & ctx, const TensorValue & x,
                             const std::string & prefix, bool half_input) {
        auto mean = m::ReduceMeanModule({3}).build(ctx, x);
        if (half_input) mean = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, mean.tensor, GGML_TYPE_F16), GGML_TYPE_F32), mean.shape);
        auto centered = core::wrap_tensor(ggml_sub(ctx.ggml, x.tensor,
            ggml_repeat(ctx.ggml, mean.tensor, x.tensor)), x.shape);
        if (half_input) centered = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, centered.tensor, GGML_TYPE_F16), GGML_TYPE_F32), centered.shape);
        auto square = m::MulModule().build(ctx, centered, centered);
        if (half_input) square = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, square.tensor, GGML_TYPE_F16), GGML_TYPE_F32), square.shape);
        auto variance = m::ReduceMeanModule({3}).build(ctx, square);
        if (half_input) variance = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, variance.tensor, GGML_TYPE_F16), GGML_TYPE_F32), variance.shape);
        auto denominator = m::ScaleBiasModule({1.f, 1e-6f}).build(ctx, variance);
        if (half_input) denominator = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, denominator.tensor, GGML_TYPE_F16), GGML_TYPE_F32), denominator.shape);
        denominator = m::SqrtModule().build(ctx, denominator);
        if (half_input) denominator = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, denominator.tensor, GGML_TYPE_F16), GGML_TYPE_F32), denominator.shape);
        auto normalized = core::wrap_tensor(ggml_div(ctx.ggml, centered.tensor,
            ggml_repeat(ctx.ggml, denominator.tensor, centered.tensor)), centered.shape);
        if (half_input) normalized = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, normalized.tensor, GGML_TYPE_F16), GGML_TYPE_F32), normalized.shape);
        const auto shape = TensorShape::from_dims({1, 1, 1, x.shape.dims[3]});
        auto result = m::MulModule(true).build(ctx, normalized,
            core::reshape_tensor(ctx, tensors.at(prefix + ".weight"), shape));
        return m::AddModule(false, true).build(ctx, result,
            core::reshape_tensor(ctx, tensors.at(prefix + ".bias"), shape));
    }

    TensorValue grn(core::ModuleBuildContext & ctx, const TensorValue & x, const std::string & prefix) {
        const auto flat = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
            TensorShape::from_dims({x.shape.dims[1] * x.shape.dims[2], x.shape.dims[3]}));
        // torch.norm accumulates in F32, then rounds Gx. Unlike custom CF LN,
        // neither the squares nor the sum are rounded to F16 internally.
        auto energy = m::SqrtModule().build(ctx,
            m::ReduceSumModule({0}).build(ctx, m::MulModule().build(ctx, flat, flat)));
        energy = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, energy.tensor, GGML_TYPE_F16), GGML_TYPE_F32), energy.shape);
        auto denominator = m::ReduceMeanModule({1}).build(ctx, energy);
        denominator = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, denominator.tensor, GGML_TYPE_F16), GGML_TYPE_F32), denominator.shape);
        denominator = m::ScaleBiasModule({1.f, 1e-6f}).build(ctx, denominator);
        denominator = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, denominator.tensor, GGML_TYPE_F16), GGML_TYPE_F32), denominator.shape);
        auto response = core::wrap_tensor(ggml_div(ctx.ggml, energy.tensor,
            ggml_repeat(ctx.ggml, denominator.tensor, energy.tensor)), energy.shape);
        response = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, response.tensor, GGML_TYPE_F16), GGML_TYPE_F32), response.shape);
        response = core::reshape_tensor(ctx, response, TensorShape::from_dims({1, 1, 1, x.shape.dims[3]}));
        auto scaled = m::MulModule(true).build(ctx, x, response);
        scaled = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, scaled.tensor, GGML_TYPE_F16), GGML_TYPE_F32), scaled.shape);
        scaled = m::MulModule(true).build(ctx, scaled, tensors.at(prefix + ".gamma"));
        scaled = m::AddModule(false, true).build(ctx, scaled, tensors.at(prefix + ".beta"));
        return m::AddModule().build(ctx, scaled, x);
    }

    void prepare() {
        if (graph) return;
        graph = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"talkinghead.motion_extractor", 32ull << 20, 16384});
        auto & ctx = graph->build_context();
        input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 3, 256, 256}));
        ggml_set_input(input.tensor);
        const std::string root = "motion.detector.";
        constexpr std::array<int, 4> depths{3, 3, 9, 3};
        auto x = input;
        for (size_t stage = 0; stage < depths.size(); ++stage) {
            const auto down = root + "downsample_layers." + std::to_string(stage);
            if (stage) {
                x = core::ensure_backend_addressable_layout(ctx,
                    m::TransposeModule({{0, 2, 3, 1}, 4}).build(ctx, x));
                x = channel_norm(ctx, x, down + ".0", stage > 1);
                x = core::ensure_backend_addressable_layout(ctx,
                    m::TransposeModule({{0, 3, 1, 2}, 4}).build(ctx, x));
            }
            x = downsample(ctx, x, down + (stage ? ".1" : ".0"), stage ? 2 : 4);
            x = core::ensure_backend_addressable_layout(ctx,
                m::TransposeModule({{0, 2, 3, 1}, 4}).build(ctx, x));
            if (!stage) x = channel_norm(ctx, x, down + ".1", true);
            for (int block = 0; block < depths[stage]; ++block) {
                const auto prefix = root + "stages." + std::to_string(stage) + "." + std::to_string(block);
                const auto residual = x;
                const auto & dw_weight = tensors.at(prefix + ".dwconv.weight");
                const auto & dw_bias = tensors.at(prefix + ".dwconv.bias");
                x = core::wrap_tensor(ggml_cast(ctx.ggml,
                    ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
                m::DepthwiseConv2dConfig dw;
                dw.channels = x.shape.dims[3];
                dw.kernel_height = dw.kernel_width = 7;
                dw.padding_height = dw.padding_width = 3;
                x = m::DepthwiseConv2dModule(dw).build(ctx, x,
                    {dw_weight, core::wrap_tensor(ggml_cast(ctx.ggml, dw_bias.tensor, GGML_TYPE_F32), dw_bias.shape)},
                    m::Conv2dLayout::ChannelsLast);
                x = core::wrap_tensor(ggml_cast(ctx.ggml,
                    ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
                x = m::LayerNormModule({dw.channels, 1e-6f, true, true}).build(ctx, x,
                    {tensors.at(prefix + ".norm.weight"), tensors.at(prefix + ".norm.bias")});
                x = core::wrap_tensor(ggml_cast(ctx.ggml,
                    ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
                x = linear(ctx, x, prefix + ".pwconv1");
                x = m::GeluModule({m::GeluApproximation::ExactErf}).build(ctx, x);
                x = core::wrap_tensor(ggml_cast(ctx.ggml,
                    ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
                x = linear(ctx, grn(ctx, x, prefix + ".grn"), prefix + ".pwconv2");
                x = m::AddModule().build(ctx, residual, x);
                if (stage) x = core::wrap_tensor(ggml_cast(ctx.ggml,
                    ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
            }
            x = core::ensure_backend_addressable_layout(ctx,
                m::TransposeModule({{0, 3, 1, 2}, 4}).build(ctx, x));
        }
        x = core::reshape_tensor(ctx, x, TensorShape::from_dims({x.shape.dims[1], x.shape.dims[2] * x.shape.dims[3]}));
        x = m::ReduceMeanModule({1}).build(ctx, x);
        x = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x), TensorShape::from_dims({1, x.shape.dims[0]}));
        x = m::LayerNormModule({x.shape.dims[1], 1e-6f, true, true}).build(ctx, x,
            {tensors.at(root + "norm.weight"), tensors.at(root + "norm.bias")});
        x = core::wrap_tensor(ggml_cast(ctx.ggml,
            ggml_cast(ctx.ggml, x.tensor, GGML_TYPE_F16), GGML_TYPE_F32), x.shape);
        const std::array<const char *, 7> heads{"pitch", "yaw", "roll", "t", "exp", "scale", "kp"};
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] = linear(ctx, x, root + "fc_" + heads[i]);
            ggml_set_output(output[i].tensor);
            ggml_build_forward_expand(graph->graph(), output[i].tensor);
        }
        graph->allocate();
    }
};

ConvNeXtMotionRuntime::ConvNeXtMotionRuntime(const assets::TensorSource & source, core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(source, execution)) {}
ConvNeXtMotionRuntime::~ConvNeXtMotionRuntime() = default;

std::array<std::vector<float>, 7> ConvNeXtMotionRuntime::extract(const std::vector<float> & rgb) {
    const auto started = std::chrono::steady_clock::now();
    if (rgb.size() != 3 * 256 * 256) throw std::invalid_argument("ConvNeXt motion requires planar RGB 3x256x256");
    impl_->prepare();
    core::write_tensor_f32(impl_->input, rgb);
    impl_->graph->compute();
    std::array<std::vector<float>, 7> result;
    for (size_t i = 0; i < result.size(); ++i) result[i] = core::read_tensor_f32(impl_->output[i].tensor);
    debug::timing_log_scalar("talkinghead.motion_extractor.wall_ms", debug::elapsed_ms(started));
    return result;
}

}  // namespace engine::community_models::talkinghead
