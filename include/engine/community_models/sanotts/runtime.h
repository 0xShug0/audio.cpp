#pragma once

#include "engine/community_models/sanotts/assets.h"
#include "engine/framework/runtime/session.h"

#include <cstdint>
#include <string>
#include <memory>
#include <vector>

namespace engine::models::sanotts {

struct SanoTtsGenerationOptions {
    /** Duration multiplier applied before rounding; larger is slower. */
    float speaking_rate = 1.0F;
    /** Decoder noise seed; the session resolves the derive-from-text default
     *  before calling the runtime, so this is always the final seed. */
    uint64_t seed = 0;
};

/** Which code runs the frame stage + decoder on a CPU backend
 *  (selected through sanotts.exec_plan). */
enum class SanoTtsCpuDecoder {
    Auto,   // the native kernels on supported CPU sessions, otherwise GGML
    Ggml,   // the GGML graph (every platform and backend)
    Native, // hand-written SIMD kernels: ARM NEON or x86-64 AVX (CPU backend only)
    Neon,   // as Native, but only on AArch64 (kept for backward compatibility)
};

/** Which code runs the host iSTFT after the decoder (selected through
 *  sanotts.exec_plan, component "istft"). */
enum class SanoTtsIstft {
    Auto,   // the native iSTFT where available (n_fft 1024, hop 256), otherwise host
    Host,   // the framework HostLogMagnitudePhaseISTFT (every platform)
    Native, // SIMD iSTFT: ARM NEON or x86-64 SSE4.1; an error where it is not available
    Neon,   // as Native, but only on AArch64 (kept for backward compatibility)
};

class SanoTtsNativeRuntime {
public:
    SanoTtsNativeRuntime(
        std::shared_ptr<const SanoTtsAssets> assets,
        core::BackendConfig backend_config,
        SanoTtsCpuDecoder cpu_decoder = SanoTtsCpuDecoder::Auto,
        SanoTtsIstft istft = SanoTtsIstft::Auto);
    ~SanoTtsNativeRuntime();

    /** token_frames_out, when given, receives each token's rounded duration
     *  in decoder frames (hop_length samples each), for word timestamps. */
    runtime::AudioBuffer synthesize(
        const std::vector<int32_t> & token_ids,
        const SanoTtsGenerationOptions & options,
        std::vector<int64_t> * token_frames_out = nullptr);

private:
    struct State;
    std::unique_ptr<State> state_;
};

/** int.from_bytes(sha256(text).digest()[:8], "big") -- the seed the reference
 *  implementations derive when the caller does not pass one. */
uint64_t sanotts_text_seed(const std::string & text);

}  // namespace engine::models::sanotts
