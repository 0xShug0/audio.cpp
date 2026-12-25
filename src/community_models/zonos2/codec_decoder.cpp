#include "engine/community_models/zonos2/codec_decoder.h"

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/codecs/dac_autoencoder_runtime.h"

#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::zonos2 {
namespace {

constexpr int kCodebooks = 9;
constexpr int kCodebookSize = 1024;
constexpr int kAudioPad = 1025;
constexpr int kGraphNodes = 4096;
// Each cached graph keeps its own scratch (about 1.8 MB per frame on the CPU, dominated by the im2col patches of the
// last block), so only the two most recent window sizes stay prepared.
constexpr size_t kGraphCache = 2;
using core::TensorValue;

struct DecodeGraph {
    int frames = 0;
    uint64_t last_use = 0;
    std::unique_ptr<core::PreparedGraph> prepared;
    std::array<ggml_tensor *, kCodebooks> ids{};
    ggml_tensor * audio = nullptr;
};

}  // namespace

class Zonos2CodecDecoder::Impl {
public:
    Impl(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & execution)
        : source_(std::move(source)), execution_(execution) {
        load_weights();
    }

    ~Impl() { graphs_.clear(); }

    int samples_per_frame() const { return samples_per_frame_; }

    std::vector<float> decode(const int32_t * frames, int n, int left, int right) {
        if (n <= 0 || left < 0 || right < 0 || left + right >= n) {
            throw std::runtime_error("zonos2: decoder window has no output frames");
        }
        auto & graph = graph_for(n);
        std::vector<int32_t> column(static_cast<size_t>(n));
        for (int c = 0; c < kCodebooks; ++c) {
            for (int t = 0; t < n; ++t) {
                const int32_t code = frames[static_cast<size_t>(t) * kCodebooks + static_cast<size_t>(c)];
                if (code < 0 || code >= kCodebookSize) throw std::runtime_error("zonos2: decoder code out of range");
                column[static_cast<size_t>(t)] = code;
            }
            ggml_backend_tensor_set(graph.ids[static_cast<size_t>(c)], column.data(), 0, column.size() * sizeof(int32_t));
        }
        graph.prepared->compute();
        const size_t first = static_cast<size_t>(left) * static_cast<size_t>(samples_per_frame_);
        const size_t count = static_cast<size_t>(n - left - right) * static_cast<size_t>(samples_per_frame_);
        std::vector<float> out(count);
        ggml_backend_tensor_get(graph.audio, out.data(), first * sizeof(float), count * sizeof(float));
        return out;
    }

private:
    void load_weights() {
        const auto & s = *source_;
        const assets::GgufMetadata meta(s.source_path());
        codecs::DacAutoencoderConfig config;
        std::set<std::string> consumed;
        for (const auto rate : meta.require_int_array("dac.decoder_rates")) {
            if (rate <= 0 || rate % 2 != 0 || rate > 64) throw std::runtime_error("zonos2: dac.decoder_rates must be even 2..64");
            config.decoder_rates.push_back(rate);
            samples_per_frame_ *= static_cast<int>(rate);
        }
        const auto latent = static_cast<int64_t>(meta.require_int("dac.latent_dim", 1, 65536));
        const int64_t width = static_cast<int64_t>(meta.require_int("dac.decoder_dim", 1, 65536));
        store_ = std::make_unique<core::BackendWeightStore>(execution_.backend(), execution_.backend_type(),
                                                            "zonos2.decoder.weights", 4 * 1024 * 1024);
        for (int c = 0; c < kCodebooks; ++c) {
            const std::string name = "quant." + std::to_string(c) + ".table";
            consumed.insert(name);
            tables_.push_back(store_->load_tensor(s, name, assets::TensorStorageType::F32, {kCodebookSize, latent}));
        }
        consumed.insert("quant.bias");
        quant_bias_ = store_->load_f32_tensor(s, "quant.bias", {latent});
        config.latent_dim = latent;
        config.decoder_dim = width;
        config.padding = codecs::DacPadding::SymmetricCrop;
        config.reciprocal_snake = true;
        // The official converter folds the weight norm and stores the vectors as [C,1].
        auto & keys = config.decoder_binding.emplace();
        keys.compact_vectors = true;
        const auto conv = [&](const std::string & name) {
            consumed.insert(name + ".weight");
            consumed.insert(name + ".bias");
            return name;
        };
        const auto snake = [&](const std::string & name) {
            consumed.insert(name + ".alpha");
            consumed.insert(name + ".inv_alpha");
            return name;
        };
        keys.input = conv("dec.conv_in");
        keys.output_activation = snake("dec.snake_out");
        keys.output = conv("dec.conv_out");
        for (size_t i = 0; i < config.decoder_rates.size(); ++i) {
            const auto prefix = "dec.b" + std::to_string(i);
            auto & stage = keys.stages.emplace_back();
            stage.activation = snake(prefix + ".snake");
            stage.upsample = conv(prefix + ".convt");
            for (size_t j = 0; j < stage.residuals.size(); ++j) {
                const auto unit = prefix + ".res" + std::to_string(j);
                stage.residuals[j] = {snake(unit + ".snake1"), conv(unit + ".conv1"),
                                      snake(unit + ".snake2"), conv(unit + ".conv2")};
            }
        }
        codecs::DacAutoencoderOptions options;
        options.trace_name = "zonos2.dac";
        options.weight_storage_type = assets::TensorStorageType::F32;
        decoder_ = std::make_unique<codecs::DacAutoencoderRuntime>(s, execution_, std::move(config), options);
        for (const auto & tensor : s.tensors()) {
            if (!consumed.count(tensor.name)) throw std::runtime_error("zonos2: decoder GGUF: unmapped tensor '" + tensor.name + "'");
        }
        store_->upload();
        source_->release_storage();
    }

    DecodeGraph & graph_for(int frames) {
        ++clock_;
        for (auto & graph : graphs_) {
            if (graph->frames == frames) {
                graph->last_use = clock_;
                return *graph;
            }
        }
        if (graphs_.size() >= kGraphCache) {
            graphs_.erase(std::min_element(graphs_.begin(), graphs_.end(),
                                           [](const auto & a, const auto & b) { return a->last_use < b->last_use; }));
        }
        graphs_.push_back(build_graph(frames));
        graphs_.back()->last_use = clock_;
        return *graphs_.back();
    }

    static TensorValue channels_first(ggml_tensor * x) {
        return core::wrap_tensor(x, core::TensorShape::from_dims({1, x->ne[1], x->ne[0]}));
    }

    std::unique_ptr<DecodeGraph> build_graph(int frames) {
        auto out = std::make_unique<DecodeGraph>();
        out->frames = frames;
        const size_t metadata = ggml_graph_overhead_custom(kGraphNodes, false) + kGraphNodes * ggml_tensor_overhead();
        out->prepared = std::make_unique<core::PreparedGraph>(execution_, core::PreparedGraphConfig{
            "zonos2.decoder", metadata, kGraphNodes, 16 * ggml_tensor_overhead()});
        auto * persistent = out->prepared->persistent_build_context().ggml;
        for (auto *& ids : out->ids) {
            ids = ggml_new_tensor_1d(persistent, GGML_TYPE_I32, frames);
            ggml_set_input(ids);
        }
        out->prepared->allocate_persistent();
        out->prepared->clear_persistent();
        auto & ctx = out->prepared->build_context();
        auto * g = ctx.ggml;
        // quantizer.from_codes: the sum of the folded per-codebook tables plus the summed output-projection bias.
        ggml_tensor * z = nullptr;
        for (int c = 0; c < kCodebooks; ++c) {
            auto * e = ggml_get_rows(g, tables_[static_cast<size_t>(c)].tensor, out->ids[static_cast<size_t>(c)]);
            z = z ? ggml_add(g, z, e) : e;
        }
        z = ggml_add(g, z, quant_bias_.tensor);  // [latent, T]
        auto x = channels_first(ggml_cont(g, ggml_transpose(g, z)));  // {1, latent, T}
        x = decoder_->build_decoder(ctx, x);
        if (x.shape.dims[2] != static_cast<int64_t>(frames) * samples_per_frame_) {
            throw std::runtime_error("zonos2: decoder graph produced an unexpected sample count");
        }
        out->audio = ggml_cont(g, ggml_reshape_1d(g, x.tensor, ggml_nelements(x.tensor)));
        ggml_set_output(out->audio);
        ggml_build_forward_expand(out->prepared->graph(), out->audio);
        out->prepared->allocate();
        return out;
    }

    std::shared_ptr<const assets::TensorSource> source_;
    core::ExecutionContext & execution_;
    std::unique_ptr<core::BackendWeightStore> store_;
    int samples_per_frame_ = 1;
    std::vector<TensorValue> tables_;
    TensorValue quant_bias_;
    std::unique_ptr<codecs::DacAutoencoderRuntime> decoder_;
    std::vector<std::unique_ptr<DecodeGraph>> graphs_;
    uint64_t clock_ = 0;
};

Zonos2CodecDecoder::Zonos2CodecDecoder(std::shared_ptr<const assets::TensorSource> dac, core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(std::move(dac), execution)) {}

Zonos2CodecDecoder::~Zonos2CodecDecoder() = default;

int Zonos2CodecDecoder::sample_rate() const { return 44100; }

int Zonos2CodecDecoder::samples_per_frame() const { return impl_->samples_per_frame(); }

std::vector<float> Zonos2CodecDecoder::decode(const int32_t * frames, int n, int left, int right) {
    return impl_->decode(frames, n, left, right);
}

std::vector<float> Zonos2CodecDecoder::decode_tiled(const int32_t * frames, int n, int block, int context) {
    if (n <= 0 || block <= 0 || context < 0) throw std::runtime_error("zonos2: invalid tiled decode");
    std::vector<float> out;
    out.reserve(static_cast<size_t>(n) * static_cast<size_t>(impl_->samples_per_frame()));
    for (int lo = 0; lo < n; lo += block) {
        const int hi = std::min(n, lo + block);
        const int a = std::max(0, lo - context);
        const int b = std::min(n, hi + context);
        const auto part = impl_->decode(frames + static_cast<size_t>(a) * kCodebooks, b - a, lo - a, b - hi);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

std::vector<int32_t> zonos2_undelay(const int32_t * rows, int row_count, int frame_begin, int frame_end) {
    if (frame_begin < 0 || frame_end < frame_begin) throw std::runtime_error("zonos2: invalid undelay range");
    std::vector<int32_t> out(static_cast<size_t>(frame_end - frame_begin) * kCodebooks);
    for (int t = frame_begin; t < frame_end; ++t) {
        for (int j = 0; j < kCodebooks; ++j) {
            const int row = t + j;
            const int code = row < row_count ? rows[static_cast<size_t>(row) * kCodebooks + static_cast<size_t>(j)] : kAudioPad;
            out[static_cast<size_t>(t - frame_begin) * kCodebooks + static_cast<size_t>(j)] = std::clamp(code, 0, kCodebookSize - 1);
        }
    }
    return out;
}

}  // namespace engine::models::zonos2
