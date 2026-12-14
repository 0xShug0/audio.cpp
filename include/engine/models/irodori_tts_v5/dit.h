#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/execution_context.h"
#include "engine/models/irodori_tts_v5/assets.h"
#include "engine/models/irodori_tts_v5/condition_encoder.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::irodori_tts_v5 {

// Encoded conditions of one v5 request. A condition with no tokens is absent.
struct IrodoriV5Conditions {
  IrodoriV5States text;
  // The transcript without its annotation tags, for the tag guidance branch;
  // no tokens when the transcript has no tags to guide.
  IrodoriV5States untagged_text;
  IrodoriV5States speaker;
  IrodoriV5States voice;
  IrodoriV5States style;
  // The audio preceding the target, as encoded patches.
  IrodoriV5States prefix;
  // Frame position of the first target frame: the length of the preceding audio.
  int64_t target_start = 0;
};

// Classifier-free guidance of v5 (Python's CfgGuidance): a condition is guided
// where min_t <= t <= max_t of its own interval; voice, style and tags start
// later. Tags take scale_tag on their interval through the difference to the
// transcript without tags.
struct IrodoriV5Guidance {
  double text_scale = 3.0;
  double speaker_scale = 5.0;
  double voice_scale = 3.0;
  double style_scale = 5.0;
  double tag_scale = 5.0;
  double min_t = 0.5;
  double max_t = 1.0;
  double min_t_voice = 0.7;
  double min_t_style = 0.7;
  double min_t_tag = 0.7;
  // One guided condition per step, in turn, instead of all of them.
  bool alternating = false;

  // Tags need their own branch when their scale or interval differs from the text's.
  bool needs_tag_branch() const noexcept;
};

// The branches a velocity evaluation can add to the conditional one, each the
// conditions with one of them dropped (Tag: the transcript without its tags).
enum class IrodoriV5Branch { Text, Speaker, Voice, Style, Tag };

// One guidance term: velocity += coefficient * (conditional - branch).
using IrodoriV5Term = std::pair<IrodoriV5Branch, float>;

// The guidance terms of each RF step at flow times `times`, as the Python
// sampler plans them: the guided branches active on their intervals with their
// scales, the tag branch with coefficient (tag - text scale) where nonzero, and
// in alternating mode one turn per step. Reads only the condition token counts.
std::vector<std::vector<IrodoriV5Term>> plan_irodori_v5_guidance(const IrodoriV5Conditions &conditions,
                                                                 const IrodoriV5Guidance &guidance,
                                                                 const std::vector<float> &times);

struct IrodoriV5SampleRequest {
  const IrodoriV5Conditions *conditions = nullptr;
  IrodoriV5Guidance guidance;
  int64_t frames = 0;
  int64_t num_steps = 40;
  std::string t_schedule_mode = "linear";
  float sway_coeff = -1.0F;
  // (frames, latent_dim)
  std::vector<float> initial_noise;
};

struct IrodoriV5SampleTiming {
  double context_ms = 0.0;
  double steps_ms = 0.0;
  int64_t context_packs = 0;
  int64_t step_graph_builds = 0;
};

// The v5 diffusion Transformer and its samplers: RF Euler with guidance, or
// the MeanFlow sampler of a MeanFlow checkpoint.
class IrodoriV5Sampler {
public:
  IrodoriV5Sampler(std::shared_ptr<const IrodoriV5Assets> assets, core::ExecutionContext &execution_context,
                   size_t graph_arena_bytes, size_t weight_context_bytes,
                   assets::TensorStorageType weight_storage_type, bool mem_saver);
  ~IrodoriV5Sampler();

  // Latent (frames, latent_dim) from the initial noise to flow time 0.
  std::vector<float> sample(const IrodoriV5SampleRequest &request, IrodoriV5SampleTiming *timing = nullptr);

  // One velocity evaluation at flow time t (and interval length `interval`
  // for a MeanFlow checkpoint) with the given guidance terms.
  std::vector<float> velocity(const IrodoriV5Conditions &conditions, const std::vector<float> &x_t, int64_t frames,
                              float t, float interval, const std::vector<IrodoriV5Term> &terms);

  void release_graphs();

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::irodori_tts_v5
