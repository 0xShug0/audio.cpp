#include "engine/models/gigaam_asr/model.h"
#include "engine/framework/runtime/errors.h"

#include "engine/framework/io/text.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <sstream>
#include <stdexcept>

namespace engine::models::gigaam_asr {

void load_zapformer_config(GigaAMAssets & out, const io::json::Value & config);
void load_frontend(GigaAMAssets & assets, const io::json::Value & config, int64_t features);
void load_stream_contexts(GigaAMAssets & out, const io::json::Value & config);

size_t GigaAMAssets::head_index(const std::string & name) const {
    if (!zapformer) {
        return 0;
    }
    for (size_t i = 0; i < heads.size(); ++i) {
        if (heads[i].name == name) {
            return i;
        }
    }
    throw std::runtime_error("GigaAM checkpoint has no head named " + name);
}

const std::vector<tokenizers::SentencePiecePiece> & GigaAMAssets::pieces_for(size_t head) const {
    return heads.at(head).pieces;
}

std::vector<float> GigaAMAssets::language_embedding(std::string language) const {
    if (language_embeddings.empty()) {
        return {};
    }
    language = io::trim_ascii_whitespace(std::move(language));
    if (language.empty()) {
        language = default_language;
    }
    std::transform(language.begin(), language.end(), language.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    std::istringstream tags(language);
    std::set<std::string> unique_tags;
    std::vector<int> slot_counts(languages.size() + 1, 0);
    std::string tag;
    if (language.empty() || language.back() == '-') {
        throw engine::runtime::InvalidRequestError("Invalid GigaAM language hint: " + language);
    }
    while (std::getline(tags, tag, '-')) {
        // The reference deduplicates split tags before lookup strips whitespace and folds aliases.
        if (!unique_tags.insert(tag).second) {
            continue;
        }
        tag = io::trim_ascii_whitespace(std::move(tag));
        if (tag == "auto") {
            ++slot_counts[0];
            continue;
        }
        const auto found = std::find(languages.begin(), languages.end(), tag == "kz" ? "kk" : tag);
        if (found == languages.end()) {
            throw engine::runtime::InvalidRequestError("Unsupported GigaAM language hint: " + tag);
        }
        ++slot_counts[1 + static_cast<size_t>(found - languages.begin())];
    }
    std::vector<float> embedding(static_cast<size_t>(zapformer_encoder.language_dim), 0.0f);
    for (size_t slot = 0; slot < slot_counts.size(); ++slot) {
        if (slot_counts[slot] == 0) {
            continue;
        }
        const float scale = static_cast<float>(slot_counts[slot]) / static_cast<float>(unique_tags.size());
        for (size_t i = 0; i < embedding.size(); ++i) {
            embedding[i] += language_embeddings[slot * embedding.size() + i] * scale;
        }
    }
    return embedding;
}

const GigaAMAssets::StreamContext & GigaAMAssets::stream_context(int64_t future_context_ms) const {
    std::string supported;
    for (const auto & context : stream_contexts) {
        if (context.future_context_ms == future_context_ms) {
            return context;
        }
        supported += (supported.empty() ? "" : ", ") + std::to_string(context.future_context_ms);
    }
    if (stream_contexts.empty()) {
        throw std::runtime_error("This GigaAM checkpoint has no streaming contexts");
    }
    throw std::runtime_error("GigaAM future_context_ms must be one of: " + supported);
}

std::string GigaAMAssets::decode(const std::vector<int32_t> & ids, size_t head) const {
    const auto & head_tokens = pieces_for(head);
    if (!head_tokens.empty()) {
        return tokenizers::decode_sentencepiece(head_tokens, ids);
    }
    std::string text;
    for (const auto id : ids) {
        text += characters.at(static_cast<size_t>(id));
    }
    return text;
}

namespace {

// The v3/multilingual rotary Conformer settings, shared by the ASR checkpoints and GigaAM's VAD.
void load_conformer_config(GigaAMAssets & out, const io::json::Value & encoder) {
    namespace json = io::json;
    auto & c = out.encoder;
    c.features = json::require_i64(encoder, "feat_in");
    c.hidden_size = json::require_i64(encoder, "d_model");
    c.intermediate_size = c.hidden_size * json::require_i64(encoder, "ff_expansion_factor");
    c.heads = json::require_i64(encoder, "n_heads");
    c.conv_kernel = json::require_i64(encoder, "conv_kernel_size");
    c.subsampling_kernel = json::require_i64(encoder, "subs_kernel_size");
    c.rope_theta = static_cast<float>(json::require_i64(encoder, "pos_emb_max_len"));
    out.layers = json::require_i64(encoder, "n_layers");
    if (json::require_string(encoder, "self_attention_model") != "rotary" ||
        json::require_string(encoder, "conv_norm_type") != "layer_norm" ||
        json::require_string(encoder, "subsampling") != "conv1d" ||
        json::require_i64(encoder, "subsampling_factor") != 4) {
        throw std::runtime_error("GigaAM requires the v3/multilingual rotary Conformer architecture");
    }
}

}  // namespace

std::shared_ptr<const GigaAMAssets> load_gigaam_assets(const std::filesystem::path & path) {
    namespace json = io::json;
    auto out = std::make_shared<GigaAMAssets>();
    out->resources = model_spec::load_resource_bundle_for_family(path, "gigaam_asr");
    out->source = out->resources.open_tensor_source("weights");
    const auto config = out->resources.parse_json("config");
    const auto & encoder = config.require("encoder");
    if (json::optional_string(encoder, "_target_", "").find("ZapformerEncoder") != std::string::npos) {
        out->languages = {"ru", "en"};
        load_zapformer_config(*out, config);
        load_frontend(*out, config, out->zapformer_encoder.features);
        load_stream_contexts(*out, config);
        return out;
    }
    const auto model_name = json::optional_string(config, "model_name", "");
    if (model_name == "vad") {
        throw std::runtime_error("This is GigaAM's VAD checkpoint; load it with the gigaam_vad family");
    }
    out->languages = model_name.rfind("multilingual", 0) == 0
        ? std::vector<std::string>{"ru", "en", "kk", "ky", "uz"}
        : std::vector<std::string>{"ru"};
    load_conformer_config(*out, encoder);
    const auto & c = out->encoder;
    const auto & head = config.require("head");
    auto & head_config = out->heads.emplace_back();
    const auto & decoding = config.require("decoding");
    const auto decoder_type = json::require_string(decoding, "_target_");
    out->rnnt = decoder_type == "modeling_gigaam.RNNTGreedyDecoding";
    if (!out->rnnt && decoder_type != "modeling_gigaam.CTCGreedyDecoding") {
        throw std::runtime_error("Unsupported GigaAM decoding type: " + decoder_type);
    }
    if (out->rnnt) {
        const auto & predictor = head.require("decoder");
        const auto & joint = head.require("joint");
        if (json::require_i64(predictor, "pred_rnn_layers") != 1) {
            throw std::runtime_error("GigaAM RNN-T requires a single-layer LSTM predictor");
        }
        head_config.predictor_hidden = json::require_i64(predictor, "pred_hidden");
        head_config.joint_hidden = json::require_i64(joint, "joint_hidden");
        head_config.classes = json::require_i64(joint, "num_classes");
        head_config.max_symbols_per_step = json::optional_i64(decoding, "max_symbols_per_step", 10);
    } else {
        head_config.classes = json::require_i64(head, "num_classes");
    }
    const auto tokenizer = json::optional_nullable_string(decoding, "model_path", "");
    if (!tokenizer.empty()) {
        out->resources.add_model_file("tokenizer", tokenizer);
        head_config.pieces = tokenizers::load_sentencepiece_model(out->resources.require_file("tokenizer"));
    } else {
        out->characters = json::require_string_array(decoding, "vocabulary");
    }
    if (static_cast<int64_t>(head_config.pieces.size() + out->characters.size()) + 1 != head_config.classes) {
        throw std::runtime_error("GigaAM tokenizer size does not match the classifier");
    }

    load_frontend(*out, config, c.features);
    return out;
}

std::shared_ptr<const GigaAMAssets> load_gigaam_vad_assets(const std::filesystem::path & path) {
    namespace json = io::json;
    auto out = std::make_shared<GigaAMAssets>();
    out->resources = model_spec::load_resource_bundle_for_family(path, "gigaam_vad");
    out->source = out->resources.open_tensor_source("weights");
    const auto config = out->resources.parse_json("config");
    if (json::optional_string(config, "model_name", "") != "vad") {
        throw std::runtime_error("GigaAM VAD expects GigaAM's vad_config.json (model_name vad)");
    }
    out->vad = true;
    load_conformer_config(*out, config.require("encoder"));
    // One sigmoid output per encoder frame, no decoding or tokenizer.
    const auto & head = config.require("head");
    auto & head_config = out->heads.emplace_back();
    head_config.classes = json::require_i64(head, "num_classes");
    if (head_config.classes != 1 || json::require_i64(head, "feat_in") != out->encoder.hidden_size) {
        throw std::runtime_error("GigaAM VAD expects a one-class head on the encoder output");
    }
    if (const auto * vad = config.find("vad")) {
        out->vad_window_sec = json::optional_f32(*vad, "window_sec", 10.0f);
    }
    if (!(out->vad_window_sec > 0.0)) {
        throw std::runtime_error("GigaAM VAD window_sec must be positive");
    }
    load_frontend(*out, config, out->encoder.features);
    return out;
}

namespace {

// Encoder list settings (frontend channels and per-stack values), stored by the converter as integer arrays.
std::vector<int64_t> encoder_array(const io::json::Value & encoder, const std::string & key, size_t count) {
    const auto & value = encoder.require(key);
    // GGUFs converted before this normalization embed the checkpoint's "a,b,c" strings and must be re-converted.
    if (!value.is_array() || value.as_array().empty() || (count != 0 && value.as_array().size() != count)) {
        throw std::runtime_error("GigaAM Zapformer encoder option " + key +
            " must be an integer array of the expected length; re-convert with tools/gguf/gigaam_asr_convert.py");
    }
    return io::json::number_array_as<int64_t>(value);
}

void load_language_conditioning(GigaAMAssets & out, const io::json::Value & config) {
    namespace json = io::json;
    const auto * language = config.find("language_conditioning");
    if (language == nullptr || language->is_null()) {
        return;
    }
    auto & z = out.zapformer_encoder;
    if (const auto * film = language->find("film"); film && json::optional_bool(*film, "enabled", false)) {
        z.film_every = json::optional_i64(*film, "every_n", 4);
        if (json::optional_string(*film, "placement", "every_n") != "every_n" || z.film_every < 1) {
            throw std::runtime_error("Unsupported GigaAM language FiLM placement");
        }
    }
    if (const auto * fusion = language->find("late_fusion"); fusion && json::optional_bool(*fusion, "enabled", false)) {
        z.fusion_hidden = json::optional_i64(*fusion, "hidden", 2048);
        if (json::optional_string(*fusion, "fusion", "mlp") != "mlp" ||
            json::optional_string(*fusion, "activation", "relu") != "relu" || z.fusion_hidden < 1) {
            throw std::runtime_error("Unsupported GigaAM language fusion configuration");
        }
    }
    if (z.film_every == 0 && z.fusion_hidden == 0) {
        return;
    }
    z.language_dim = json::require_i64(*language, "embedding_dim");
    out.languages = json::require_string_array(*language, "languages");
    const auto slots = json::require_i64(*language, "num_slots");
    // Slot 0 stores the automatic language prior.
    if (z.language_dim < 1 || slots <= static_cast<int64_t>(out.languages.size())) {
        throw std::runtime_error("Invalid GigaAM language embedding dimensions");
    }
    out.default_language = json::optional_nullable_string(*language, "default_tag", "");
    if (out.default_language.empty()) {
        out.default_language = "auto";
    }
    out.language_embeddings = out.source->require_f32("language_embedding.weight", {slots, z.language_dim});
}

}  // namespace

void load_zapformer_config(GigaAMAssets & out, const io::json::Value & config) {
    namespace json = io::json;
    const auto & encoder = config.require("encoder");
    const auto activation = json::optional_string(encoder, "activation", "swish");
    if (activation != "SiLU" && activation != "swish") {
        throw std::runtime_error("Unsupported GigaAM Zapformer activation: " + activation);
    }
    if (json::optional_bool(encoder, "causal", false)) {
        throw std::runtime_error("GigaAM Zapformer supports the full-context (non-causal) encoder only");
    }
    if (!json::optional_bool(encoder, "causal_frontend", false)) {
        throw std::runtime_error("GigaAM Zapformer supports the causal frontend only");
    }
    if (encoder.find("embed_dim") != nullptr && !encoder.require("embed_dim").is_null()) {
        throw std::runtime_error("GigaAM Zapformer requires embed_dim = encoder_dim[0]");
    }
    auto & z = out.zapformer_encoder;
    out.zapformer = true;
    z.shifted_swish = activation == "swish";
    z.features = json::optional_i64(encoder, "in_channels", 64);
    const auto frontend = encoder_array(encoder, "frontend_channels", 3);
    std::copy(frontend.begin(), frontend.end(), z.frontend_channels);
    const auto ds = encoder_array(encoder, "downsampling_factor", 0);
    const auto n = ds.size();
    const auto dims = encoder_array(encoder, "encoder_dim", n);
    const auto layers = encoder_array(encoder, "num_encoder_layers", n);
    const auto heads = encoder_array(encoder, "num_heads", n);
    const auto qdims = encoder_array(encoder, "query_head_dim", n);
    const auto vdims = encoder_array(encoder, "value_head_dim", n);
    const auto multiples = encoder_array(encoder, "feedforward_multiple", n);
    const auto kernels = encoder_array(encoder, "conv_params", n);
    z.embed_dim = dims[0];
    for (size_t i = 0; i < n; ++i) {
        if (qdims[i] % 2 != 0 || (kernels[i] != 0 && kernels[i] % 2 == 0)) {
            throw std::runtime_error("GigaAM Zapformer stack has an unsupported head or kernel width");
        }
        z.stacks.push_back({dims[i], layers[i], heads[i], qdims[i], vdims[i], multiples[i], kernels[i], ds[i]});
    }

    const auto & heads_config = config.require("heads");
    const auto & decodings = config.require("decodings");
    for (const auto * name : {"e2e", "raw"}) {
        const auto * head = heads_config.find(name);
        if (head == nullptr) {
            continue;
        }
        if (json::require_string(*head, "_target_").find("RNNTHead") == std::string::npos) {
            throw std::runtime_error("GigaAM Zapformer supports RNN-T heads only");
        }
        const auto & predictor = head->require("decoder");
        const auto & joint = head->require("joint");
        if (json::require_i64(predictor, "pred_rnn_layers") != 1) {
            throw std::runtime_error("GigaAM RNN-T requires a single-layer LSTM predictor");
        }
        GigaAMHead loaded;
        loaded.name = name;
        loaded.predictor_hidden = json::require_i64(predictor, "pred_hidden");
        loaded.joint_hidden = json::require_i64(joint, "joint_hidden");
        loaded.classes = json::require_i64(joint, "num_classes");
        if (json::require_i64(joint, "enc_hidden") != z.embed_dim ||
            json::require_i64(predictor, "num_classes") != loaded.classes ||
            json::require_i64(joint, "pred_hidden") != loaded.predictor_hidden) {
            throw std::runtime_error("GigaAM RNN-T head " + loaded.name + " has inconsistent dimensions");
        }
        const auto & decoding = decodings.require(name);
        loaded.max_symbols_per_step = json::optional_i64(decoding, "max_symbols_per_step", 10);
        const auto file = json::require_string(decoding, "model_path");
        const std::string id = std::string("tokenizer_") + name;
        out.resources.add_model_file(id, file);
        loaded.pieces = tokenizers::load_sentencepiece_model(out.resources.require_file(id));
        if (static_cast<int64_t>(loaded.pieces.size()) + 1 != loaded.classes) {
            throw std::runtime_error("GigaAM tokenizer size does not match the classifier");
        }
        out.heads.push_back(std::move(loaded));
    }
    if (out.heads.empty()) {
        throw std::runtime_error("GigaAM Zapformer checkpoint has no e2e or raw head");
    }
    load_language_conditioning(out, config);
    out.rnnt = true;
}

// Dual-mode Zapformer checkpoints list their chunk sizes (encoder frames, -1 = full context) with an attention window
// each, and "streaming.contexts" names the usable ones in milliseconds of future context.
void load_stream_contexts(GigaAMAssets & out, const io::json::Value & config) {
    namespace json = io::json;
    const auto * streaming = config.find("streaming");
    const auto & encoder = config.require("encoder");
    if (streaming == nullptr || streaming->find("contexts") == nullptr || !json::optional_bool(encoder, "dual_mode", false)) {
        return;
    }
    if (encoder.find("chunk_window") != nullptr && !encoder.require("chunk_window").is_null()) {
        throw std::runtime_error("GigaAM Zapformer streaming does not support chunk_window");
    }
    const auto & pre = config.require("preprocessor");
    const int64_t frame_ms = 1000 * json::require_i64(pre, "hop_length") * 4 / json::require_i64(pre, "sample_rate");
    const auto chunks = json::require_i64_array_or_scalar(encoder, "chunk_size");
    const auto & windows = encoder.require("window_size").as_array();
    if (windows.size() != chunks.size()) {
        throw std::runtime_error("GigaAM Zapformer encoder chunk_size and window_size lists differ in length");
    }
    for (const auto & context : streaming->require("contexts").as_array()) {
        GigaAMAssets::StreamContext c;
        c.future_context_ms = json::require_i64(context, "future_context_ms");
        c.encoder.chunk = c.future_context_ms / frame_ms;
        c.encoder.left_context = json::require_i64(context, "left_context");
        const auto found = std::find(chunks.begin(), chunks.end(), c.encoder.chunk);
        if (c.future_context_ms % frame_ms != 0 || found == chunks.end() || c.encoder.left_context < 0 ||
            c.encoder.chunk % out.zapformer_encoder.max_downsampling() != 0 ||
            c.encoder.left_context % out.zapformer_encoder.max_downsampling() != 0) {
            throw std::runtime_error("GigaAM Zapformer streaming context " + std::to_string(c.future_context_ms) +
                " ms does not match the encoder chunk sizes");
        }
        const auto window = json::number_array_as<int64_t>(windows[static_cast<size_t>(found - chunks.begin())]);
        if (window.size() != 2) {
            throw std::runtime_error("GigaAM Zapformer encoder window_size entries must be [left, right]");
        }
        c.encoder.window_left = window[0];
        c.encoder.window_right = window[1];
        out.stream_contexts.push_back(c);
    }
}

void load_frontend(GigaAMAssets & assets, const io::json::Value & config, int64_t features) {
    namespace json = io::json;
    auto * out = &assets;
    const auto & pre = config.require("preprocessor");
    if (json::require_i64(pre, "sample_rate") != 16000 ||
        json::require_i64(pre, "features") != features) {
        throw std::runtime_error("GigaAM frontend configuration does not match the encoder");
    }
    audio::STFTConfig stft;
    stft.n_fft = json::require_i64(pre, "n_fft");
    stft.win_length = json::require_i64(pre, "win_length");
    stft.hop_length = json::require_i64(pre, "hop_length");
    stft.center = json::require_bool(pre, "center");
    const auto window = out->source->require_f32("preprocessor.featurizer.0.spectrogram.window", {stft.win_length});
    const int64_t bins = stft.n_fft / 2 + 1;
    const auto bank = out->source->require_f32("preprocessor.featurizer.0.mel_scale.fb", {bins, features});
    audio::AudioTensor filterbank;
    filterbank.shape = {features, bins};
    filterbank.values.resize(bank.size());
    for (int64_t m = 0; m < features; ++m) {
        for (int64_t f = 0; f < bins; ++f) {
            filterbank.values[static_cast<size_t>(m * bins + f)] = bank[static_cast<size_t>(f * features + m)];
        }
    }
    out->frontend = std::make_unique<GigaAMFrontend>(stft, window, std::move(filterbank));
}

}  // namespace engine::models::gigaam_asr
