#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>

namespace engine::community_models::earshot_vad {

// Shared by the two Earshot ports (https://github.com/pykeio/earshot, MIT OR Apache-2.0):
// earshot_vad is Earshot 1.2.2 (runtime.h) and earshot2_vad is Earshot 2.0.0 (earshot2.h, in
// namespace v2). The networks, weights and segmenters differ and stay separate; routing.h
// registers both behind one loader and session.
inline constexpr int kSampleRate = 16000;
inline constexpr int64_t kFrameSize = 256;  // 16 ms
inline constexpr int64_t kContextFrames = 3;
inline constexpr int64_t kMels = 40;

/** Names one Earshot family to the shared code. */
struct EarshotFamily {
    const char * name;         // family name and option prefix, e.g. "<name>.threshold"
    const char * label;        // starts its error messages
    const char * weight_file;  // looked up in a model directory
};

struct EarshotAssetPaths {
    std::filesystem::path model_root;
    std::filesystem::path checkpoint_path;
};

/** `model_path` is the weight file or a directory that holds family.weight_file. */
EarshotAssetPaths resolve_earshot_assets(const EarshotFamily & family, const std::filesystem::path & model_path);

/** Segmenter settings in 16 ms frames. Defaults match upstream SegmenterOptions. */
struct EarshotSegmenterConfig {
    float threshold = 0.6f;          // attack threshold
    float neg_threshold = 0.5f;      // decay threshold; the Earshot 2 segmenter caps it at threshold
    float smoothing_factor = 0.4f;   // EMA factor on raw scores, [0, 1)
    int preroll_frames = 5;
    int min_duration_frames = 6;
    int start_delay_frames = 2;
    int end_delay_frames = 4;
    // Report a segment still open at the end of the audio. Upstream 1.2.2 drops it; 2.0.0 reports it.
    bool keep_trailing_segment = true;
};

/** Reads each setting from "<family.name>.<option>", then from "<option>". */
EarshotSegmenterConfig earshot_config_from_options(
    const EarshotFamily & family,
    const std::unordered_map<std::string, std::string> & options,
    const EarshotSegmenterConfig * fallback = nullptr);

/** Kernel set for the detector. Auto picks the widest one this build and CPU support. */
enum class EarshotIsa { Auto, Baseline, Avx2, Avx512 };

/**
 * Resolve Auto to the widest supported kernel set. An explicit set this build
 * or CPU cannot run throws, with `label` at the start of the message.
 */
EarshotIsa resolve_earshot_isa(EarshotIsa requested, const char * label = "Earshot VAD");

/** "auto", "baseline", "avx2" or "avx512". */
const char * earshot_isa_name(EarshotIsa isa);

/**
 * Parse <family.name>.exec_plan, e.g.
 * {"detector": {"impl": "native", "backend": "cpu", "params": {"isa": "avx2"}}},
 * and return the resolved kernel set.
 */
EarshotIsa earshot_isa_from_options(
    const EarshotFamily & family, const std::unordered_map<std::string, std::string> & options);

struct EarshotFrameSegment {
    int64_t start_frame = 0;
    int64_t end_frame = 0;
    float confidence = 0.0f;
};

}  // namespace engine::community_models::earshot_vad
