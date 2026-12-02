// Code the Earshot families share: model paths, session options and the
// choice of kernel set.

#include "engine/community_models/earshot_vad/common.h"

#include "internal.h"
#include "engine/framework/core/module.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/runtime/options.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace engine::community_models::earshot_vad {
namespace {

#if defined(EARSHOT_X86_DISPATCH)
struct CpuFeatures {
    bool avx2 = false;
    bool avx512 = false;  // F, BW and VNNI, with OS support for the ZMM state
};

CpuFeatures detect_cpu() {
    CpuFeatures cpu;
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return cpu;
    }
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0 && (info[2] & (1 << 28)) != 0;
    if (!osxsave) {
        return cpu;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    __cpuidex(info, 7, 0);
    cpu.avx2 = (info[1] & (1 << 5)) != 0 && (xcr0 & 0x6) == 0x6;
    const bool f = (info[1] & (1 << 16)) != 0;
    const bool bw = (info[1] & (1 << 30)) != 0;
    const bool vnni = (info[2] & (1 << 11)) != 0;
    cpu.avx512 = cpu.avx2 && f && bw && vnni && (xcr0 & 0xE6) == 0xE6;
#else
    __builtin_cpu_init();
    cpu.avx2 = __builtin_cpu_supports("avx2");
    cpu.avx512 = cpu.avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                 __builtin_cpu_supports("avx512vnni");
#endif
    return cpu;
}

// CPU support is fixed for the process; which set a session uses is not.
const CpuFeatures & cpu_features() {
    static const CpuFeatures cpu = detect_cpu();
    return cpu;
}
#endif  // EARSHOT_X86_DISPATCH

}  // namespace

// ---------------------------------------------------------------- assets

EarshotAssetPaths resolve_earshot_assets(const EarshotFamily & family, const std::filesystem::path & model_path) {
    const std::string label = family.label;
    EarshotAssetPaths paths;
    if (engine::io::is_existing_file(model_path)) {
        paths.checkpoint_path = std::filesystem::weakly_canonical(model_path);
        paths.model_root = paths.checkpoint_path.parent_path();
        return paths;
    }
    if (!engine::io::is_existing_directory(model_path)) {
        throw std::runtime_error(label + " model path does not exist: " + model_path.string());
    }
    const auto checkpoint = model_path / family.weight_file;
    if (!engine::io::is_existing_file(checkpoint)) {
        throw std::runtime_error(label + " weights not found: " + checkpoint.string());
    }
    paths.model_root = std::filesystem::weakly_canonical(model_path);
    paths.checkpoint_path = std::filesystem::weakly_canonical(checkpoint);
    return paths;
}

// ---------------------------------------------------------------- options

EarshotSegmenterConfig earshot_config_from_options(
    const EarshotFamily & family,
    const std::unordered_map<std::string, std::string> & options,
    const EarshotSegmenterConfig * fallback) {
    EarshotSegmenterConfig config = fallback != nullptr ? *fallback : EarshotSegmenterConfig{};
    const std::string label = family.label;
    const std::string prefix = std::string(family.name) + ".";
    const auto number = [&](const char * name) {
        return runtime::parse_finite_float_option(options, {prefix + name, name});
    };
    const auto frames = [&](const char * name) -> std::optional<int> {
        const auto ms = runtime::parse_int_option(options, {prefix + name, name});
        if (!ms) {
            return std::nullopt;
        }
        if (*ms < 0) {
            throw std::runtime_error(label + " " + name + " must be >= 0");
        }
        return static_cast<int>((static_cast<int64_t>(*ms) * kSampleRate / 1000 + kFrameSize - 1) / kFrameSize);
    };
    const auto probability = [&](float value, const char * name) {
        if (!(value >= 0.0f && value <= 1.0f)) {
            throw std::runtime_error(label + " " + name + " must be in [0, 1]");
        }
        return value;
    };
    if (const auto value = number("threshold")) {
        config.threshold = probability(*value, "threshold");
    }
    if (const auto value = number("neg_threshold")) {
        config.neg_threshold = probability(*value, "neg_threshold");
    }
    if (const auto value = number("smoothing_factor")) {
        if (!(*value >= 0.0f && *value < 1.0f)) {
            throw std::runtime_error(label + " smoothing_factor must be in [0, 1)");
        }
        config.smoothing_factor = *value;
    }
    if (const auto value = frames("speech_pad_ms")) {
        config.preroll_frames = *value;
    }
    if (const auto value = frames("min_speech_duration_ms")) {
        config.min_duration_frames = *value;
    }
    if (const auto value = frames("min_silence_duration_ms")) {
        config.end_delay_frames = std::max(1, *value);
    }
    if (const auto value = frames("start_delay_ms")) {
        config.start_delay_frames = std::max(1, *value);
    }
    if (const auto value = runtime::find_option(options, {prefix + "keep_trailing_segment", "keep_trailing_segment"})) {
        config.keep_trailing_segment = runtime::parse_bool_option(*value, "keep_trailing_segment");
    }
    return config;
}

// ---------------------------------------------------------------- kernel set

EarshotIsa resolve_earshot_isa(EarshotIsa requested, const char * label) {
    bool avx2 = false;
    bool avx512 = false;
#if defined(EARSHOT_X86_DISPATCH)
    avx2 = cpu_features().avx2;
    avx512 = cpu_features().avx512;
#endif
    switch (requested) {
    case EarshotIsa::Auto:
        return avx512 ? EarshotIsa::Avx512 : avx2 ? EarshotIsa::Avx2 : EarshotIsa::Baseline;
    case EarshotIsa::Baseline:
        return requested;
    case EarshotIsa::Avx2:
    case EarshotIsa::Avx512:
        if (requested == EarshotIsa::Avx2 ? avx2 : avx512) {
            return requested;
        }
        throw std::runtime_error(std::string(label) + ": isa '" + earshot_isa_name(requested) +
                                 "' is not supported by this build or CPU");
    }
    throw std::runtime_error(std::string(label) + ": unknown isa");
}

const char * earshot_isa_name(EarshotIsa isa) {
    switch (isa) {
    case EarshotIsa::Auto:
        return "auto";
    case EarshotIsa::Baseline:
        return "baseline";
    case EarshotIsa::Avx2:
        return "avx2";
    case EarshotIsa::Avx512:
        return "avx512";
    }
    return "unknown";
}

EarshotIsa earshot_isa_from_options(
    const EarshotFamily & family, const std::unordered_map<std::string, std::string> & options) {
    const std::string key = std::string(family.name) + ".exec_plan";
    const auto plan = runtime::parse_exec_plan(
        options, key, {{"detector", "native", {{"native", {core::BackendType::Cpu}, {}, {}, {"isa"}}}}});
    const auto & params = plan.at("detector").params;
    const auto isa = params.find("isa");
    if (isa == params.end()) {
        return resolve_earshot_isa(EarshotIsa::Auto, family.label);
    }
    const std::string error = key + ".detector.params.isa must be auto, baseline, avx2 or avx512";
    if (!isa->second.is_string()) {
        throw std::runtime_error(error);
    }
    for (const auto requested : {EarshotIsa::Auto, EarshotIsa::Baseline, EarshotIsa::Avx2, EarshotIsa::Avx512}) {
        if (isa->second.as_string() == earshot_isa_name(requested)) {
            return resolve_earshot_isa(requested, family.label);
        }
    }
    throw std::runtime_error(error);
}

}  // namespace engine::community_models::earshot_vad
