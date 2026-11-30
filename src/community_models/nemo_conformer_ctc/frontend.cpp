#include "engine/community_models/nemo_conformer_ctc/frontend.h"

#include "engine/framework/debug/profiler.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::community_models::nemo_conformer_ctc {
namespace {

using Clock = std::chrono::steady_clock;

engine::audio::NemoMelFrontendConfig build_nemo_mel_config(const NemoConformerCtcConfig & cfg) {
    engine::audio::NemoMelFrontendConfig mel_cfg;
    mel_cfg.sample_rate = cfg.sample_rate;
    mel_cfg.n_mels = cfg.n_mels;
    mel_cfg.stft = {
        cfg.n_fft,
        cfg.hop_length,
        cfg.win_length,
        true,
        engine::audio::STFTPadMode::Constant,
        engine::audio::STFTFamily::Default,
    };
    mel_cfg.input_rate = engine::audio::MelInputRate::Resample;
    mel_cfg.preemphasis = cfg.preemphasis;
    mel_cfg.window = engine::audio::MelWindow::SymmetricPrecise;
    mel_cfg.mel_bank = engine::audio::MelBank::Slaney;
    mel_cfg.mel_path = engine::audio::MelPath::SparsePowerLn;
    mel_cfg.log_zero_guard = cfg.log_zero_guard;
    mel_cfg.norm = engine::audio::MelNorm::PerBinF64;
    mel_cfg.layout = engine::audio::MelLayout::TimeMajor;
    return mel_cfg;
}

}  // namespace

NemoConformerCtcFrontend::NemoConformerCtcFrontend(const NemoConformerCtcConfig & config)
    : nemo_mel_(build_nemo_mel_config(config)) {}

NemoConformerCtcFeatures NemoConformerCtcFrontend::extract(
    const engine::runtime::AudioBuffer & audio) const {
    const auto wall_start = Clock::now();
    auto mel = nemo_mel_.extract_audio(
        audio.samples,
        audio.sample_rate,
        audio.channels,
        {true, engine::audio::ValidFrameRule::FloorHops});
    const int64_t kept_frames =
        mel.valid_frames > 0 && mel.valid_frames < mel.frames ? mel.valid_frames : mel.frames;
    if (kept_frames <= 0) {
        throw std::runtime_error("NeMo Conformer-CTC frontend produced zero frames");
    }
    NemoConformerCtcFeatures out;
    out.frames = kept_frames;
    out.feature_dim = mel.feature_size;
    out.values = std::move(mel.values);
    out.values.resize(static_cast<size_t>(kept_frames * mel.feature_size));
    engine::debug::timing_log_scalar(
        "nemo_conformer_ctc.frontend_ms",
        engine::debug::elapsed_ms(wall_start, Clock::now()));
    return out;
}

}  // namespace engine::community_models::nemo_conformer_ctc
