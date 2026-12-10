#include "engine/models/nemotron_3_diar/frontend.h"
#include "engine/models/nemotron_3_diar/streaming.h"

#include <algorithm>
#include <stdexcept>

namespace engine::models::nemotron_3_diar {

audio::NemoMelFrontend make_frontend(const Assets & assets, bool preemphasis) {
    const auto & source = assets.feature_config;
    audio::NemoMelFrontendConfig config;
    config.sample_rate = source.sample_rate;
    config.n_mels = source.num_mel_bins;
    config.stft = {source.n_fft, source.hop_length, source.win_length,
                   true, audio::STFTPadMode::Constant, audio::STFTFamily::Default};
    config.window = audio::MelWindow::SymmetricPrecise;
    config.input_rate = audio::MelInputRate::RequireMatch;
    config.preemphasis = preemphasis ? source.preemphasis : 0.0F;
    config.mel_path = audio::MelPath::LogMelSpectrogram;
    config.frame_multiple = 1;
    config.pad_basis = audio::PadBasis::ValidFrames;
    config.mel_bank = audio::MelBank::FromArgument;
    return audio::NemoMelFrontend(
        std::move(config), {},
        audio::AudioTensor{assets.mel_filterbank, {source.num_mel_bins, source.n_fft / 2 + 1}});
}

FeatureBatch compute_features(
    const std::vector<runtime::AudioBuffer> & audio,
    const Assets & assets,
    int64_t threads) {
    if (audio.empty()) {
        throw std::runtime_error("Nemotron 3 diarization batch must not be empty");
    }
    struct Row {
        int64_t frames = 0;
        std::vector<float> values;
    };
    std::vector<Row> rows;
    rows.reserve(audio.size());
    int64_t maximum_frames = 0;
    for (const auto & item : audio) {
        auto features = assets.frontend->extract_audio(
            item.samples, item.sample_rate, item.channels,
            // NeMo FilterbankFeatures.get_seq_len: floor(samples / hop) valid frames.
            {true, audio::ValidFrameRule::FloorHops},
            static_cast<size_t>(std::max<int64_t>(1, threads)));
        maximum_frames = std::max(maximum_frames, features.valid_frames);
        rows.push_back({features.valid_frames, std::move(features.values)});
    }
    const int64_t factor = assets.model_config.encoder.subsampling_factor;
    const int64_t mel_bins = assets.feature_config.num_mel_bins;
    FeatureBatch result;
    result.batch = static_cast<int64_t>(audio.size());
    result.encoder_frames = (maximum_frames + factor - 1) / factor;
    result.feature_frames = result.encoder_frames * factor;
    result.stacked.assign(static_cast<size_t>(
        result.batch * result.encoder_frames * factor * mel_bins), 0.0F);
    result.valid_feature_frames.reserve(rows.size());
    result.valid_encoder_frames.reserve(rows.size());
    for (size_t batch = 0; batch < rows.size(); ++batch) {
        const auto & row = rows[batch];
        result.valid_feature_frames.push_back(row.frames);
        result.valid_encoder_frames.push_back((row.frames + factor - 1) / factor);
        const size_t destination = batch * static_cast<size_t>(result.encoder_frames * factor * mel_bins);
        const size_t count = std::min(
            row.values.size(), static_cast<size_t>(row.frames * mel_bins));
        std::copy_n(row.values.begin(), count, result.stacked.begin() + static_cast<std::ptrdiff_t>(destination));
    }
    return result;
}

FeatureBatch offline_feature_layout(
    const std::vector<const std::vector<float> *> & mono,
    const Assets & assets) {
    const int64_t factor = assets.model_config.encoder.subsampling_factor;
    FeatureBatch layout;
    layout.batch = static_cast<int64_t>(mono.size());
    for (const auto * samples : mono) {
        // NeMo FilterbankFeatures.get_seq_len: floor(samples / hop) valid frames.
        const int64_t frames = static_cast<int64_t>(samples->size()) / assets.feature_config.hop_length;
        layout.valid_feature_frames.push_back(frames);
        layout.valid_encoder_frames.push_back((frames + factor - 1) / factor);
        layout.encoder_frames = std::max(layout.encoder_frames, layout.valid_encoder_frames.back());
    }
    if (layout.encoder_frames == 0) {
        throw std::runtime_error("Nemotron 3 diarization input is shorter than one feature frame");
    }
    layout.feature_frames = layout.encoder_frames * factor;
    return layout;
}

std::vector<float> compute_feature_block(
    const std::vector<float> & mono,
    const Assets & assets,
    int64_t first_frame,
    int64_t frame_count,
    int64_t threads) {
    const auto & config = assets.feature_config;
    const int64_t sample_count = static_cast<int64_t>(mono.size());
    const int64_t first_sample = first_frame * config.hop_length - config.n_fft / 2;
    std::vector<float> block_samples(
        static_cast<size_t>((frame_count - 1) * config.hop_length + config.n_fft), 0.0F);
    for (size_t i = 0; i < block_samples.size(); ++i) {
        const int64_t index = first_sample + static_cast<int64_t>(i);
        if (index < 0 || index >= sample_count) continue;
        block_samples[i] = mono[static_cast<size_t>(index)];
        if (index > 0) block_samples[i] -= config.preemphasis * mono[static_cast<size_t>(index - 1)];
    }
    auto features = make_frontend(assets, false).extract_mono(
        std::move(block_samples), {false, audio::ValidFrameRule::StftFrames, frame_count},
        static_cast<size_t>(std::max<int64_t>(1, threads)));
    return std::move(features.values);
}

FeatureBatch compute_stream_features(
    const std::vector<StreamWindow> & windows,
    const Assets & assets,
    int64_t threads) {
    if (windows.empty()) throw std::runtime_error("Nemotron 3 diarization stream window batch is empty");
    struct Row {
        int64_t frames = 0;
        std::vector<float> values;
    };
    std::vector<Row> rows;
    rows.reserve(windows.size());
    int64_t maximum_frames = 0;
    for (const auto & window : windows) {
        auto features = assets.frontend->extract_mono(
            window.mono_samples,
            {window.mel_start == 0,
             window.mel_start == 0 ? audio::ValidFrameRule::CeilHops : audio::ValidFrameRule::StftFrames,
             window.mel_frames},
            static_cast<size_t>(std::max<int64_t>(1, threads)));
        if (features.valid_frames != window.mel_frames) {
            throw std::runtime_error("Nemotron 3 diarization streaming frontend geometry mismatch");
        }
        maximum_frames = std::max(maximum_frames, features.valid_frames);
        rows.push_back({features.valid_frames, std::move(features.values)});
    }
    const int64_t factor = assets.model_config.encoder.subsampling_factor;
    const int64_t mel_bins = assets.feature_config.num_mel_bins;
    FeatureBatch result;
    result.batch = static_cast<int64_t>(windows.size());
    result.encoder_frames = (maximum_frames + factor - 1) / factor;
    result.feature_frames = result.encoder_frames * factor;
    result.stacked.assign(static_cast<size_t>(
        result.batch * result.encoder_frames * factor * mel_bins), 0.0F);
    result.valid_feature_frames.reserve(rows.size());
    result.valid_encoder_frames.reserve(rows.size());
    for (size_t batch = 0; batch < rows.size(); ++batch) {
        result.valid_feature_frames.push_back(rows[batch].frames);
        result.valid_encoder_frames.push_back((rows[batch].frames + factor - 1) / factor);
        const size_t destination = batch * static_cast<size_t>(result.encoder_frames * factor * mel_bins);
        std::copy_n(
            rows[batch].values.begin(),
            std::min(rows[batch].values.size(), static_cast<size_t>(rows[batch].frames * mel_bins)),
            result.stacked.begin() + static_cast<std::ptrdiff_t>(destination));
    }
    return result;
}

}  // namespace engine::models::nemotron_3_diar
