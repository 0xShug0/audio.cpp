#pragma once

#include "engine/community_models/zonos3_small/assets.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/moe_engine/moe_engine.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace engine::models::zonos3::small {

// Which head a feed evaluates on its last row.
enum class Head { None, Audio, Text };

struct BackboneOptions {
    moe::EngineConfig moe = [] {
        moe::EngineConfig config;
        config.cache_slots = 16;  // staged expert slots per layer: twice top-8
        return config;
    }();
    // Keep quantized expert banks in the CPU backend's repacked buffers when it has kernels for them.
    bool repack_experts = true;
    // Keep one in-memory CPU prefill for repeated voice-cloning prompts.
    bool reuse_prefill = false;
};

// The ZONOS3-Small backbone: 48 GDN / global-attention layers with Block AttnRes, a dense layer 0 and a 256-expert
// top-8 latent MoE, an audio head (10 x 4098) and a text head (41088). One sequence; fixed-capacity KV caches and GDN
// states sized by begin().
class Backbone {
public:
    Backbone(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution, BackboneOptions options = {});
    ~Backbone();
    Backbone(const Backbone &) = delete;
    Backbone & operator=(const Backbone &) = delete;

    // Starts a sequence: (re)allocates state for `capacity_rows` positions (1..n_ctx_train) when it grows, then zeroes
    // every KV cache and GDN state. position() becomes 0.
    void begin(int capacity_rows);

    // Feeds `n` rows at positions position() .. position()+n-1 (prefill in chunks when n > 1).
    // rows: row-major [n][n_codebooks + 1] ids (10 audio columns, then the text column).
    // overrides: null, or row-major [n][n_embd] F32; a row whose override_mask entry is non-zero takes its summed input
    //   embedding (before the embedding norm) from `overrides` instead of the token embeddings (refcomp rows).
    // head: evaluated on the last fed row into `logits`, soft-capped F32: Audio = [n_codebooks][audio_vocab],
    //   Text = [text_vocab]; None leaves `logits` untouched.
    void feed(const int32_t * rows, int n, const float * overrides, const uint8_t * override_mask, Head head,
              std::vector<float> & logits);

    int position() const;
    int capacity() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::zonos3::small
