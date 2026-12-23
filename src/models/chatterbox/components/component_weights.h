#pragma once

#include "engine/models/chatterbox/components.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/audio/wav_reader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace engine::models::chatterbox::components {

struct S3TokenizerLogMelOutputs {
    std::vector<float> log_mel;
    int64_t n_mels = 0;
    int64_t frames = 0;
};

struct S3PromptMelOutputs {
    std::vector<float> mel;
    int64_t n_mels = 0;
    int64_t frames = 0;
};

struct CampplusFbankOutputs {
    std::vector<float> features;
    int64_t frames = 0;
    int64_t dims = 0;
};

uint64_t choose_seed(uint64_t seed);

S3TokenizerLogMelOutputs compute_s3tokenizer_log_mel(const runtime::AudioBuffer & audio);
S3PromptMelOutputs compute_s3_prompt_mel(const runtime::AudioBuffer & audio);
CampplusFbankOutputs compute_campplus_fbank(const runtime::AudioBuffer & audio);

std::vector<float> read_f32_tensor(
    const engine::assets::TensorSource & source,
    const std::string & name,
    const std::vector<int64_t> & expected_shape);

}  // namespace engine::models::chatterbox::components
