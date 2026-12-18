#include "graph.h"
#include "engine/framework/audio/kaldi_fbank.h"

#include <optional>
#include <utility>

namespace engine::community_models::speaker_encoders {
namespace {
struct WeSpeaker final : Encoder {
    struct Block {
        modules::Conv2dWeights first, second;
        std::optional<modules::Conv2dWeights> shortcut;
    };
    modules::Conv2dWeights stem;
    std::vector<Block> blocks;

    std::vector<float> features(const std::vector<float> & mono) const override {
        audio::KaldiFbankOptions options;
        options.lfr_m = options.lfr_n = 1;
        options.upscale_samples = true;
        auto f = audio::extract_kaldi_fbank(mono, options);
        for (int col = 0; col < f.feature_dim; ++col) {
            double sum = 0;
            for (int i = 0; i < f.frames; ++i)
                sum += f.values[i * f.feature_dim + col];
            for (int i = 0; i < f.frames; ++i)
                f.values[i * f.feature_dim + col] -= float(sum / f.frames);
        }
        return std::move(f.values);
    }

    TensorValue build(ModuleBuildContext & ctx, const TensorValue & input) const override {
        const modules::ReluModule relu;
        auto frames = modules::TransposeModule({{1, 0}, 2}).build(ctx, input);
        auto grid = reshape_tensor(ctx, ensure_backend_addressable_layout(ctx, frames),
                                   TensorShape::from_dims({1, 1, feature_width, input.shape.at(0)}));
        auto x = relu.build(ctx, project_patches(ctx, grid, stem));
        for (const auto & block : blocks) {
            auto y = relu.build(ctx, project_patches(ctx, x, block.first, block.shortcut ? 2 : 1));
            y = project_patches(ctx, y, block.second);
            if (block.shortcut) x = project_patches(ctx, x, *block.shortcut, 2);
            x = relu.build(ctx, modules::ResidualAddModule().build(ctx, x, y));
        }
        x = reshape_tensor(ctx, x, TensorShape::from_dims({2560, x.shape.last_dim()}));
        auto [mean, deviation] = frame_statistics(ctx, x, 0);
        auto stats = modules::ConcatModule({0}).build(ctx, mean, deviation);
        return reshape_tensor(ctx, stats, TensorShape::from_dims({5120}));
    }
};
}  // namespace

std::unique_ptr<Encoder> bind_wespeaker(core::BackendWeightStore & store, const assets::TensorSource & source) {
    auto model = std::make_unique<WeSpeaker>();
    model->feature_width = 80;
    model->stem = binding::conv2d_from_source(store, source, "stem", f32, 32, 1, 3, 3, true);
    int in = 32, out = 32, stage = 0;
    for (int count : {3, 4, 6, 3}) {
        for (int i = 0; i < count; ++i) {
            const auto p = "s" + std::to_string(stage) + ".b" + std::to_string(i) + ".";
            auto & block = model->blocks.emplace_back();
            block.first = binding::conv2d_from_source(store, source, p + "conv1", f32, out, in, 3, 3, true);
            block.second = binding::conv2d_from_source(store, source, p + "conv2", f32, out, out, 3, 3, true);
            if (in != out)
                block.shortcut = binding::conv2d_from_source(store, source, p + "shortcut", f32, out, in, 1, 1, true);
            in = out;
        }
        ++stage;
        out *= 2;
    }
    model->head = binding::linear_from_source(store, source, "head", f32, 256, 5120, true);
    return model;
}
}  // namespace engine::community_models::speaker_encoders
