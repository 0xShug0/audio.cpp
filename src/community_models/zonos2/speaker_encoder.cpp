#include "engine/community_models/zonos2/speaker_encoder.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/modules/speaker_encoders/ecapa_tdnn_runtime.h"
#include "engine/framework/runtime/errors.h"

#include <ggml-backend.h>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::zonos2 {
namespace {

constexpr int64_t kMelBins = 128;
constexpr int64_t kNfft = 1024;
constexpr int64_t kHop = 256;
constexpr int64_t kScale = 8;
constexpr int64_t kSeChannels = 128;
constexpr int64_t kAttentionChannels = 128;

namespace ecapa = modules::ecapa_tdnn;

}  // namespace

class Zonos2SpeakerEncoder::Impl {
public:
    Impl(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & execution)
        : source_(std::move(source)), execution_(execution) {
        load_weights();
        audio::MelSpectrogramFrontendConfig mel;
        mel.sample_rate = kZonos2SpeakerSampleRate;
        mel.n_fft = kNfft;
        mel.hop_length = kHop;
        mel.win_length = kNfft;
        mel.n_mels = kMelBins;
        mel.mel_fmin = 0.0f;
        mel.mel_fmax = 12000.0f;
        frontend_ = audio::get_cached_mel_spectrogram_frontend(mel);
    }

    std::vector<float> embed(const std::vector<float> & mono) const {
        if (mono.size() < static_cast<size_t>(kNfft)) {
            throw runtime::InvalidRequestError("zonos2: reference audio is shorter than 1024 samples at 24 kHz");
        }
        const auto mel = frontend_->extract_mono(mono, static_cast<size_t>(std::max(1, execution_.config().threads)));
        if (mel.mel_bins != kMelBins || mel.frames <= 0) throw std::runtime_error("zonos2: speaker frontend produced no frames");
        return encoder_->embed_features(mel.values, mel.frames);
    }

private:
    void load_weights() {
        const assets::GgufMetadata meta(source_->source_path());
        const auto kernels = meta.require_int_array("ecapa-tdnn.enc_kernel_sizes");
        const auto dilations = meta.require_int_array("ecapa-tdnn.enc_dilations");
        if (kernels.size() != 5 || dilations.size() != 5 || kernels[0] <= 0 || kernels[0] % 2 == 0) {
            throw std::runtime_error("zonos2: speaker encoder GGUF: unexpected enc_kernel_sizes / enc_dilations");
        }
        if (meta.require_int("ecapa-tdnn.res2net_scale") != kScale || meta.require_int("ecapa-tdnn.se_channels") != kSeChannels ||
            meta.require_int("ecapa-tdnn.attention_channels") != kAttentionChannels) {
            throw std::runtime_error("zonos2: speaker encoder GGUF: unexpected ECAPA layout");
        }
        ecapa::EcapaConfig config;
        config.embedding_dim = meta.require_int("ecapa-tdnn.enc_dim", 1, 65536);
        config.input_kernel = kernels[0];
        std::copy_n(kernels.begin() + 1, 3, config.kernels.begin());
        std::copy_n(dilations.begin() + 1, 3, config.dilations.begin());
        config.variance_floor = ecapa::VarianceFloor::Clamp;
        ecapa::EcapaOptions options;
        options.label = "zonos2.speaker_encoder";
        options.kernel_first = true;
        options.graph_context_bytes = ggml_graph_overhead_custom(4096, false) + 4096 * ggml_tensor_overhead();
        std::set<std::string> consumed;
        encoder_ = std::make_unique<ecapa::EcapaRuntime>(*source_, execution_, config, options, &consumed);
        // The in-graph mel front end of Zyphra's encoder; audio::MelSpectrogramFrontend computes the same features.
        consumed.insert("mel_fb");
        consumed.insert("mel_window");
        for (const auto & tensor : source_->tensors()) {
            if (!consumed.count(tensor.name)) {
                throw std::runtime_error("zonos2: speaker encoder GGUF: unmapped tensor '" + tensor.name + "'");
            }
        }
        source_->release_storage();
    }

    std::shared_ptr<const assets::TensorSource> source_;
    core::ExecutionContext & execution_;
    std::unique_ptr<ecapa::EcapaRuntime> encoder_;
    std::shared_ptr<const audio::MelSpectrogramFrontend> frontend_;
};

Zonos2SpeakerEncoder::Zonos2SpeakerEncoder(std::shared_ptr<const assets::TensorSource> spk, core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(std::move(spk), execution)) {}

Zonos2SpeakerEncoder::~Zonos2SpeakerEncoder() = default;

std::vector<float> Zonos2SpeakerEncoder::embed(const std::vector<float> & mono_24k) const { return impl_->embed(mono_24k); }

}  // namespace engine::models::zonos2
