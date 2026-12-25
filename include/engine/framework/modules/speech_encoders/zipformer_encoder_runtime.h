#pragma once

#include "engine/framework/modules/zipformer_modules.h"
#include "engine/framework/modules/conv_modules.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::runtime { struct AudioBuffer; }
namespace engine::io::json { class Value; }
namespace engine::assets { class TensorSource; }
namespace engine::core { class ExecutionContext; }

namespace engine::modules {

struct ZipformerStackConfig {
    int64_t channels;
    int64_t query_head_dim;
    int64_t value_head_dim;
    int64_t heads;
    int64_t layers;
    int64_t kernel;
    int64_t left_context;
    int64_t downsampling;
};

// Chunk sizes count 80-bin filterbank frames before subsampling.
struct ZipformerEncoderConfig {
    bool streaming = true;
    int64_t chunk_size = 269;
    int64_t chunk_shift = 256;
    int64_t position_dim = 48;
    int64_t position_head_dim = 4;
    ZipformerAttentionImpl attention = ZipformerAttentionImpl::Batched;
    Conv2dLayout subsampling_layout = Conv2dLayout::ChannelsLast;
    std::vector<ZipformerStackConfig> stacks;

    static ZipformerEncoderConfig from_json(const io::json::Value & root, bool streaming);
};

struct ZipformerChunk {
    std::vector<float> values;
    int64_t frames = 0;
    int64_t channels = 0;
};

// Kaldi-compatible 16 kHz features with reflected edges (snip_edges=false).
ZipformerChunk zipformer_fbank(const runtime::AudioBuffer & audio);

// One instance per session. Streaming graphs retain convolution and attention
// history until reset. Offline graphs are reused for an exact frame count.
class ZipformerEncoderRuntime {
public:
    ZipformerEncoderRuntime(core::ExecutionContext & execution, const assets::TensorSource & source,
                            const ZipformerEncoderConfig & config, std::string name);
    ~ZipformerEncoderRuntime();

    // Reads one window, padding the final chunk and returning valid frames only.
    ZipformerChunk encode(const ZipformerChunk & features, int64_t offset = 0);
    void reset();
    void release_graphs();
    size_t cached_graph_count() const;

    // Separate entry points for precomputed embeddings and stage parity checks.
    ZipformerChunk subsample(const std::vector<float> & features);
    ZipformerChunk encode_embeddings(const std::vector<float> & embeddings);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::modules
