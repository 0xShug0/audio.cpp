#pragma once

#include "engine/framework/codecs/semantic_dac_vae_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session.h"
#include "engine/models/irodori_tts/assets.h"

#include <ggml-backend.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace engine::models::irodori_tts {

class IrodoriCodec {
public:
  IrodoriCodec(std::shared_ptr<const IrodoriTTSAssets> assets,
               core::ExecutionContext &execution_context,
               size_t graph_arena_bytes, size_t weight_context_bytes,
               assets::TensorStorageType weight_storage_type);
  ~IrodoriCodec();

  runtime::AudioBuffer decode(const std::vector<float> &latent,
                              int64_t latent_steps, int64_t target_samples,
                              const std::function<void(const runtime::AudioBuffer &)> &on_audio = {},
                              int64_t stream_frames = 0);
  std::vector<float> encode_reference(const runtime::AudioBuffer &audio,
                                      int64_t &latent_steps_out);
  // Decode in fixed-size windows of chunk_steps latent frames plus
  // overlap_steps of context on each side, so the decode graph (and its
  // activation buffer) no longer grows with the output length. 0 disables.
  void set_decode_chunking(int64_t chunk_steps, int64_t overlap_steps);
  // The same for encoding reference audio: windows of chunk_steps latent
  // frames (hop_length samples each) plus overlap_steps on each side.
  void set_encode_chunking(int64_t chunk_steps, int64_t overlap_steps);
  void release_graphs();

private:
  int sample_rate_;
  codecs::SemanticDacVaeRuntime runtime_;
};

} // namespace engine::models::irodori_tts
