#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/runtime/session.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::modules {


struct S3TokenizerConfig {
    assets::TensorStorageType weight_storage_type = assets::TensorStorageType::Native;
    std::string tensor_prefix = "tokenizer";
    int64_t input_mels = 128;
    int64_t channels = 1280;
    int64_t heads = 20;
    int64_t ffn_channels = 5120;
    float norm_epsilon = 1.0e-5f;
    float rope_base = 10000.0f;
    int64_t conv_stride = 2;
    int64_t conv_kernel = 3;
    int64_t fsmn_kernel = 31;
    int64_t quantizer_dim = 8;
    float quantizer_scale = 0.9990000128746033F;
    size_t weight_context_bytes = 768ull * 1024ull * 1024ull;
};

struct S3TokenizerOutputs {
    std::vector<int32_t> tokens;
    int64_t token_count = 0;
};

audio::MelSpectrogramFeatures s3_log_mel(const runtime::AudioBuffer & input, int64_t bins = 128);

// One runtime per session. The execution context must outlive the runtime.
// Only the last exact input shape is retained. Releasing it keeps weights resident.
class S3TokenizerRuntime {
public:
    S3TokenizerRuntime(const core::ExecutionContext & execution, const assets::TensorSource & source,
                       const S3TokenizerConfig & config = {});
    ~S3TokenizerRuntime();
    S3TokenizerRuntime(S3TokenizerRuntime &&) noexcept;
    S3TokenizerRuntime & operator=(S3TokenizerRuntime &&) noexcept;

    // Cap the mel input before attention, in units of output speech tokens.
    S3TokenizerOutputs tokenize(const runtime::AudioBuffer & audio,
                                std::optional<int64_t> max_tokens = std::nullopt) const;
    void release_graphs();
    size_t cached_graph_count() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::modules
