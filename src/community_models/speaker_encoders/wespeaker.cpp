#include "graph.h"
#include "engine/framework/audio/kaldi_fbank.h"

#include <utility>

namespace engine::community_models::speaker_encoders {
namespace {

std::vector<float> fbank(const std::vector<float> & mono) {
    audio::KaldiFbankOptions options;
    options.lfr_m = options.lfr_n = 1;
    options.upscale_samples = true;
    auto f = audio::extract_kaldi_fbank(mono, options);
    for (int col = 0; col < 80; ++col) {
        double sum = 0;
        for (int i = 0; i < f.frames; ++i)
            sum += f.values[i * 80 + col];
        for (int i = 0; i < f.frames; ++i)
            f.values[i * 80 + col] -= float(sum / f.frames);
    }
    return std::move(f.values);
}

struct WeSpeaker : Graph {
    Tensor build(Tensor features) {
        auto x = relu(conv(transpose(features), "stem", 32));
        int channels = 32;
        int stage_index = 0;
        for (int blocks : {3, 4, 6, 3}) {
            const auto p = "s" + std::to_string(stage_index++) + ".";
            for (int i = 0; i < blocks; ++i) {
                const auto b = p + "b" + std::to_string(i) + ".";
                bool down = i == 0 && channels > 32;
                auto y = relu(conv(x, b + "conv1", channels, 3, 3, down ? 2 : 1));
                y = conv(y, b + "conv2", channels);
                if (down) x = conv(x, b + "shortcut", channels, 1, 1, 2);
                x = relu(add(x, y));
            }
            channels *= 2;
        }
        x = ggml_reshape_2d(c, x, x->ne[0], 2560);
        auto mean = ggml_mean(c, x);
        auto stats = ggml_concat(c, mean, deviation(x, mean, 0), 1);
        return linear(ggml_reshape_1d(c, stats, 5120), "head", 256);
    }
};
}  // namespace

EncoderGraph build_wespeaker(Graph graph, const std::vector<float> & mono) {
    auto data = fbank(mono);
    auto input = ggml_new_tensor_2d(graph.c, GGML_TYPE_F32, 80, data.size() / 80);
    return {input, WeSpeaker{graph}.build(input), std::move(data)};
}

}  // namespace engine::community_models::speaker_encoders
