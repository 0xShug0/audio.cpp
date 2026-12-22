#pragma once
#include "engine/framework/core/execution_context.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/modules/convnext_modules.h"
#include <memory>
#include <string>
#include <vector>

namespace engine::modules {
struct VocosBackboneWeights {
    Conv1dWeights embed;
    NormWeights input_norm, final_norm;
    LinearWeights head;
    std::vector<ConvNeXt1dWeights> blocks;
};
// Shared F5/ZipVoice backbone, logical [batch, frames, mel] -> spectral rows.
core::TensorValue build_vocos_backbone(core::ModuleBuildContext & ctx,
    const core::TensorValue & mel, const VocosBackboneWeights & weights);

struct VocosVocoderConfig {
    int64_t mel_bins = 100, n_fft = 1024, hop_length = 256;
    bool center_padding = true;
};

// Generalized F5/Vocos mel-24khz graph: Conv1d, ConvNeXt, LN, spectral head.
// Owns backend weights and one runtime graph/ISTFT workspace. The execution context is
// borrowed and must outlive this object. Callers serialize decode calls.
class VocosVocoder {
public:
    VocosVocoder(const std::string & checkpoint, core::ExecutionContext & execution);
    VocosVocoder(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & execution,
        VocosVocoderConfig config);
    ~VocosVocoder();
    VocosVocoder(const VocosVocoder &) = delete;
    VocosVocoder & operator=(const VocosVocoder &) = delete;
    std::vector<float> decode(const std::vector<float> & mel_rows);
    void release_runtime_graphs();
    size_t cached_graph_count() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}
