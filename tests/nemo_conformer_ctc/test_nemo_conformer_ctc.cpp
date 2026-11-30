#include "engine/community_models/nemo_conformer_ctc/assets.h"
#include "engine/community_models/nemo_conformer_ctc/frontend.h"
#include "engine/community_models/nemo_conformer_ctc/runtime.h"
#include "engine/community_models/nemo_conformer_ctc/session.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/safetensors.h"
#include "engine/framework/model_spec/package.h"
#include "test_assert.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace engine::community_models::nemo_conformer_ctc;

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(const std::string & prefix) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir &) = delete;
    ScopedTempDir & operator=(const ScopedTempDir &) = delete;
};

engine::io::SafeTensorWriteEntry make_f32_entry(
    std::string name,
    std::vector<int64_t> shape,
    const std::vector<float> & values) {
    int64_t expected = 1;
    for (const int64_t dim : shape) {
        expected *= dim;
    }
    engine::test::require_eq(static_cast<int64_t>(values.size()), expected, "tensor element count: " + name);
    std::vector<unsigned char> bytes(values.size() * sizeof(float));
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return {std::move(name), "F32", std::move(shape), std::move(bytes)};
}

std::vector<float> make_patterned(size_t count, float scale, float offset = 0.0f) {
    std::vector<float> values(count, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        values[i] = offset + scale * std::sin(static_cast<float>(i + 1) * 0.37f);
    }
    return values;
}

std::vector<float> make_sine_wave(int sample_rate, int num_samples, float freq_hz) {
    constexpr double kTwoPi = 6.28318530717958647692;
    std::vector<float> samples(static_cast<size_t>(num_samples), 0.0f);
    for (int i = 0; i < num_samples; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(sample_rate);
        samples[static_cast<size_t>(i)] = static_cast<float>(0.25 * std::sin(kTwoPi * freq_hz * t));
    }
    return samples;
}

void write_text_file(const std::filesystem::path & path, const std::string & content) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open file for writing: " + path.string());
    }
    out << content;
}

void test_subsampled_length() {
    // Reference shape from the ONNX export: (1, 80, 663) -> (1, 166, 1025).
    engine::test::require_eq(compute_subsampled_length(663), int64_t(166), "subsampled 663 frames");
    // Frequency axis: 80 -> 40 -> 20 (20 * 176 = 3520).
    engine::test::require_eq(compute_subsampled_length(80), int64_t(20), "subsampled 80 mels");
    engine::test::require_eq(compute_subsampled_length(16), int64_t(4), "subsampled 16 mels");
    engine::test::require_eq(compute_subsampled_length(1), int64_t(1), "subsampled 1 frame");
    engine::test::require_eq(compute_subsampled_length(4), int64_t(1), "subsampled 4 frames");
    engine::test::require_eq(compute_subsampled_length(5), int64_t(2), "subsampled 5 frames");
    engine::test::require_eq(compute_subsampled_length(0), int64_t(0), "subsampled 0 frames");
}

void test_tokens_parse_and_decode() {
    const std::string text =
        "<unk> 0\n"
        "\xE2\x96\x81hello 1\n"
        "\xE2\x96\x81world 2\n"
        "s 3\n"
        "<blk> 4\n";
    const auto tokens = parse_nemo_tokens_text(text);
    engine::test::require_eq(tokens.size(), size_t(5), "parsed token count");
    engine::test::require_eq(tokens[0], std::string("<unk>"), "token 0");
    engine::test::require_eq(tokens[4], std::string("<blk>"), "token 4");

    const std::string decoded = decode_nemo_tokens(tokens, {4, 1, 0, 2, 3, 4}, 4, 0);
    engine::test::require_eq(decoded, std::string("hello worlds"), "decoded text");

    bool rejected_gap = false;
    try {
        (void) parse_nemo_tokens_text("<unk> 0\n<blk> 2\n");
    } catch (const std::runtime_error &) {
        rejected_gap = true;
    }
    engine::test::require(rejected_gap, "non-contiguous token IDs must be rejected");
}

void test_relative_positional_encoding() {
    const int64_t hidden = 8;
    const int64_t frames = 5;
    const auto pe = make_relative_positional_encoding(hidden, frames, 32);
    const int64_t rows = 2 * frames - 1;
    engine::test::require_eq(pe.size(), static_cast<size_t>(rows * hidden), "pos_enc size");

    // Center row (index frames - 1) corresponds to relative offset 0: sin(0)=0, cos(0)=1.
    const size_t center_row = static_cast<size_t>((frames - 1) * hidden);
    for (int64_t i = 0; i < hidden / 2; ++i) {
        engine::test::require_close(pe[center_row + static_cast<size_t>(2 * i)], 0.0f, 1.0e-6f, "center sin");
        engine::test::require_close(pe[center_row + static_cast<size_t>(2 * i + 1)], 1.0f, 1.0e-6f, "center cos");
    }

    // Symmetry: pos(-d) has sin(-x) = -sin(x) and cos(-x) = cos(x).
    for (int64_t d = 1; d < frames; ++d) {
        const size_t pos_row = static_cast<size_t>((frames - 1 - d) * hidden);
        const size_t neg_row = static_cast<size_t>((frames - 1 + d) * hidden);
        for (int64_t i = 0; i < hidden / 2; ++i) {
            engine::test::require_close(
                pe[neg_row + static_cast<size_t>(2 * i)],
                -pe[pos_row + static_cast<size_t>(2 * i)],
                1.0e-5f,
                "sin antisymmetry");
            engine::test::require_close(
                pe[neg_row + static_cast<size_t>(2 * i + 1)],
                pe[pos_row + static_cast<size_t>(2 * i + 1)],
                1.0e-5f,
                "cos symmetry");
        }
    }
}

void test_frontend_extraction() {
    engine::runtime::AudioBuffer audio;
    audio.sample_rate = 16000;
    audio.channels = 1;
    audio.samples = make_sine_wave(16000, 4000, 440.0f);

    const NemoConformerCtcConfig cfg;
    const NemoConformerCtcFrontend frontend(cfg);
    const auto features = frontend.extract(audio);
    engine::test::require(features.frames > 0, "frontend produced frames");
    engine::test::require_eq(features.feature_dim, int64_t(80), "frontend feature_dim");
    engine::test::require_eq(
        features.values.size(),
        static_cast<size_t>(features.frames * features.feature_dim),
        "frontend value count");
    for (const float v : features.values) {
        engine::test::require(std::isfinite(v), "frontend finite feature");
    }
}

void test_chunk_planning() {
    engine::runtime::AudioBuffer audio;
    audio.sample_rate = 16000;
    audio.channels = 2;
    const int64_t frames = 16000 * 5 + 1600;  // 5.1 s, so fixed 1 s chunks leave a short tail
    audio.samples = make_sine_wave(16000, static_cast<int>(frames * 2), 440.0f);

    for (const std::string & mode : {std::string("auto"), std::string("quiet_energy"),
             std::string("silence"), std::string("fixed"), std::string("none")}) {
        const auto spans = plan_nemo_conformer_ctc_chunks(
            audio, {{"audio_chunk_mode", mode}, {"audio_chunk_duration_sec", "1"}});
        engine::test::require(!spans.empty(), mode + " produced chunks");
        engine::test::require_eq(spans.front().start_sample, int64_t(0), mode + " first start");
        engine::test::require_eq(spans.back().end_sample, frames, mode + " last end");
        engine::test::require(mode == "none" ? spans.size() == 1 : spans.size() > 1, mode + " chunk count");
        for (size_t i = 0; i < spans.size(); ++i) {
            const int64_t length = spans[i].end_sample - spans[i].start_sample;
            engine::test::require(length >= 8000, mode + " no short chunk");
            engine::test::require(mode == "none" || length < 16000 + 8000, mode + " chunk bound");
            if (i > 0) {
                engine::test::require_eq(
                    spans[i].start_sample, spans[i - 1].end_sample, mode + " contiguous");
            }
        }
    }
    engine::test::require_eq(
        plan_nemo_conformer_ctc_chunks(audio, {}).size(), size_t(1), "short audio stays whole");
}

void test_synthetic_end_to_end_runtime_and_session() {
    ScopedTempDir tmp("audiocpp_nemo_conformer_ctc_test");
    const int64_t n_mels = 16;
    const int64_t sub_ch = 8;
    const int64_t h = 8;
    const int64_t heads = 2;
    const int64_t head_dim = h / heads;
    const int64_t d_ff = 16;
    const int64_t conv_k = 3;
    const int64_t vocab = 5;
    const int64_t sub_mels = compute_subsampled_length(n_mels);  // 4

    std::vector<engine::io::SafeTensorWriteEntry> entries;
    entries.push_back(make_f32_entry(
        "encoder.pre_encode.conv.0.weight", {sub_ch, 1, 3, 3},
        make_patterned(static_cast<size_t>(sub_ch * 1 * 3 * 3), 0.05f)));
    entries.push_back(make_f32_entry(
        "encoder.pre_encode.conv.0.bias", {sub_ch}, std::vector<float>(static_cast<size_t>(sub_ch), 0.0f)));
    entries.push_back(make_f32_entry(
        "encoder.pre_encode.conv.2.weight", {sub_ch, sub_ch, 3, 3},
        make_patterned(static_cast<size_t>(sub_ch * sub_ch * 3 * 3), 0.03f)));
    entries.push_back(make_f32_entry(
        "encoder.pre_encode.conv.2.bias", {sub_ch}, std::vector<float>(static_cast<size_t>(sub_ch), 0.0f)));
    entries.push_back(make_f32_entry(
        "encoder.pre_encode.out.weight", {h, sub_ch * sub_mels},
        make_patterned(static_cast<size_t>(h * sub_ch * sub_mels), 0.04f)));
    entries.push_back(make_f32_entry(
        "encoder.pre_encode.out.bias", {h}, std::vector<float>(static_cast<size_t>(h), 0.0f)));

    const std::string p = "encoder.layers.0";
    const std::vector<float> ones_h(static_cast<size_t>(h), 1.0f);
    const std::vector<float> zeros_h(static_cast<size_t>(h), 0.0f);
    const std::vector<float> zeros_ff(static_cast<size_t>(d_ff), 0.0f);

    entries.push_back(make_f32_entry(p + ".norm_feed_forward1.weight", {h}, ones_h));
    entries.push_back(make_f32_entry(p + ".norm_feed_forward1.bias", {h}, zeros_h));
    entries.push_back(make_f32_entry(
        p + ".feed_forward1.linear1.weight", {d_ff, h}, make_patterned(static_cast<size_t>(d_ff * h), 0.05f)));
    entries.push_back(make_f32_entry(p + ".feed_forward1.linear1.bias", {d_ff}, zeros_ff));
    entries.push_back(make_f32_entry(
        p + ".feed_forward1.linear2.weight", {h, d_ff}, make_patterned(static_cast<size_t>(h * d_ff), 0.05f)));
    entries.push_back(make_f32_entry(p + ".feed_forward1.linear2.bias", {h}, zeros_h));

    entries.push_back(make_f32_entry(p + ".norm_self_att.weight", {h}, ones_h));
    entries.push_back(make_f32_entry(p + ".norm_self_att.bias", {h}, zeros_h));
    for (const char * proj : {"linear_q", "linear_k", "linear_v", "linear_out"}) {
        entries.push_back(make_f32_entry(
            p + ".self_attn." + proj + ".weight", {h, h}, make_patterned(static_cast<size_t>(h * h), 0.05f)));
        entries.push_back(make_f32_entry(p + ".self_attn." + proj + ".bias", {h}, zeros_h));
    }
    entries.push_back(make_f32_entry(
        p + ".self_attn.linear_pos.weight", {h, h}, make_patterned(static_cast<size_t>(h * h), 0.05f)));
    entries.push_back(make_f32_entry(
        p + ".self_attn.pos_bias_u", {heads, head_dim}, make_patterned(static_cast<size_t>(heads * head_dim), 0.02f)));
    entries.push_back(make_f32_entry(
        p + ".self_attn.pos_bias_v", {heads, head_dim}, make_patterned(static_cast<size_t>(heads * head_dim), -0.02f)));

    entries.push_back(make_f32_entry(p + ".norm_conv.weight", {h}, ones_h));
    entries.push_back(make_f32_entry(p + ".norm_conv.bias", {h}, zeros_h));
    entries.push_back(make_f32_entry(
        p + ".conv.pointwise_conv1.weight", {2 * h, h, 1}, make_patterned(static_cast<size_t>(2 * h * h), 0.05f)));
    entries.push_back(make_f32_entry(
        p + ".conv.pointwise_conv1.bias", {2 * h}, std::vector<float>(static_cast<size_t>(2 * h), 0.0f)));
    entries.push_back(make_f32_entry(
        p + ".conv.depthwise_conv.weight", {h, 1, conv_k}, make_patterned(static_cast<size_t>(h * conv_k), 0.05f)));
    entries.push_back(make_f32_entry(p + ".conv.depthwise_conv.bias", {h}, zeros_h));
    entries.push_back(make_f32_entry(p + ".conv.batch_norm.weight", {h}, ones_h));
    entries.push_back(make_f32_entry(p + ".conv.batch_norm.bias", {h}, zeros_h));
    entries.push_back(make_f32_entry(p + ".conv.batch_norm.running_mean", {h}, zeros_h));
    entries.push_back(make_f32_entry(p + ".conv.batch_norm.running_var", {h}, ones_h));
    entries.push_back(make_f32_entry(
        p + ".conv.pointwise_conv2.weight", {h, h, 1}, make_patterned(static_cast<size_t>(h * h), 0.05f)));
    entries.push_back(make_f32_entry(p + ".conv.pointwise_conv2.bias", {h}, zeros_h));

    entries.push_back(make_f32_entry(p + ".norm_feed_forward2.weight", {h}, ones_h));
    entries.push_back(make_f32_entry(p + ".norm_feed_forward2.bias", {h}, zeros_h));
    entries.push_back(make_f32_entry(
        p + ".feed_forward2.linear1.weight", {d_ff, h}, make_patterned(static_cast<size_t>(d_ff * h), 0.05f)));
    entries.push_back(make_f32_entry(p + ".feed_forward2.linear1.bias", {d_ff}, zeros_ff));
    entries.push_back(make_f32_entry(
        p + ".feed_forward2.linear2.weight", {h, d_ff}, make_patterned(static_cast<size_t>(h * d_ff), 0.05f)));
    entries.push_back(make_f32_entry(p + ".feed_forward2.linear2.bias", {h}, zeros_h));

    entries.push_back(make_f32_entry(p + ".norm_out.weight", {h}, ones_h));
    entries.push_back(make_f32_entry(p + ".norm_out.bias", {h}, zeros_h));

    // Deterministic CTC head: zero weight, bias strongly selects token 1 ("▁hello").
    entries.push_back(make_f32_entry(
        "decoder.decoder_layers.0.weight", {vocab, h, 1}, std::vector<float>(static_cast<size_t>(vocab * h), 0.0f)));
    entries.push_back(make_f32_entry(
        "decoder.decoder_layers.0.bias", {vocab}, {0.0f, 10.0f, 0.0f, 0.0f, -5.0f}));

    engine::io::write_safetensors_file(tmp.path / "model.safetensors", entries);
    write_text_file(
        tmp.path / "tokens.txt",
        "<unk> 0\n\xE2\x96\x81hello 1\n\xE2\x96\x81world 2\ns 3\n<blk> 4\n");
    write_text_file(
        tmp.path / "config.json",
        "{\n"
        "  \"model_type\": \"EncDecCTCModelBPE\",\n"
        "  \"sample_rate\": 16000,\n"
        "  \"n_mels\": 16,\n"
        "  \"n_fft\": 512,\n"
        "  \"win_length\": 400,\n"
        "  \"hop_length\": 160,\n"
        "  \"subsampling_factor\": 4,\n"
        "  \"subsampling_channels\": 8,\n"
        "  \"subsampling_kernel\": 3,\n"
        "  \"subsampling_stride\": 2,\n"
        "  \"subsampling_padding\": 1,\n"
        "  \"hidden_size\": 8,\n"
        "  \"num_layers\": 1,\n"
        "  \"num_heads\": 2,\n"
        "  \"intermediate_size\": 16,\n"
        "  \"conv_kernel_size\": 3,\n"
        "  \"vocab_size\": 5,\n"
        "  \"blank_id\": 4,\n"
        "  \"unk_id\": 0,\n"
        "  \"language\": \"en\"\n"
        "}\n");

    const auto spec_path = std::filesystem::path(ENGINE_REPO_ROOT) / "model_specs/nemo_conformer_ctc.json";
    engine::model_spec::ScopedSpecOverride spec_override(spec_path, tmp.path);

    // 1. Direct runtime feature inference check.
    auto assets = load_nemo_conformer_ctc_assets(tmp.path);
    engine::core::BackendConfig backend_cfg;
    backend_cfg.type = engine::core::BackendType::Cpu;
    backend_cfg.threads = 1;
    engine::core::ExecutionContext exec_ctx(backend_cfg);
    NemoConformerCtcRuntime runtime(assets, exec_ctx);

    const int64_t input_frames = 17;
    const auto input_features = make_patterned(static_cast<size_t>(input_frames * n_mels), 0.25f);
    const auto inference = runtime.infer_features(input_features, input_frames);
    engine::test::require_eq(inference.input_frames, input_frames, "inference input_frames");
    engine::test::require_eq(
        inference.output_frames, compute_subsampled_length(input_frames), "inference output_frames");
    engine::test::require_eq(inference.vocab_size, vocab, "inference vocab_size");
    engine::test::require_eq(
        inference.logits.size(),
        static_cast<size_t>(inference.output_frames * vocab),
        "inference logits count");
    for (int64_t t = 0; t < inference.output_frames; ++t) {
        engine::test::require_close(
            inference.logits[static_cast<size_t>(t * vocab + 1)], 10.0f, 1.0e-4f, "logit[1]");
        engine::test::require_close(
            inference.logits[static_cast<size_t>(t * vocab + 4)], -5.0f, 1.0e-4f, "logit[blank]");
    }

    const auto feature_tx = runtime.transcribe_features(input_features, input_frames);
    engine::test::require_eq(feature_tx.text, std::string("hello"), "transcribe_features text");
    engine::test::require_eq(feature_tx.token_ids.size(), size_t(1), "collapsed token count");
    engine::test::require_eq(feature_tx.token_ids[0], int32_t(1), "collapsed token id");

    // 2. Spec-backed loader and offline ASR session check.
    const auto loader = make_nemo_conformer_ctc_loader();
    engine::runtime::ModelLoadRequest load_req;
    load_req.model_path = tmp.path;
    load_req.family_hint = "nemo_conformer_ctc";
    engine::test::require(loader->can_load(load_req), "loader can_load synthetic safetensors");

    auto loaded_model = loader->load(load_req);
    engine::runtime::SessionOptions session_opts;
    session_opts.backend = backend_cfg;

    bool rejected_streaming = false;
    try {
        (void) loaded_model->create_task_session(
            {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Streaming},
            session_opts);
    } catch (const std::invalid_argument &) {
        rejected_streaming = true;
    }
    engine::test::require(rejected_streaming, "streaming mode must be rejected");

    auto base_session = loaded_model->create_task_session(
        {engine::runtime::VoiceTaskKind::Asr, engine::runtime::RunMode::Offline},
        session_opts);
    auto * offline = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(base_session.get());
    engine::test::require(offline != nullptr, "offline session interface");

    engine::runtime::SessionPreparationRequest prep;
    offline->prepare(prep);

    engine::runtime::TaskRequest req;
    req.audio_input = engine::runtime::AudioBuffer{16000, 1, make_sine_wave(16000, 3200, 300.0f)};
    const auto result = offline->run(req);
    engine::test::require(result.text_output.has_value(), "session text_output");
    engine::test::require_eq(result.text_output->text, std::string("hello"), "session decoded text");
    engine::test::require_eq(result.text_output->language, std::string("en"), "session language");

    // 2.6 s in fixed 1 s chunks: three pieces, each decoded on its own and joined with a space.
    req.audio_input = engine::runtime::AudioBuffer{16000, 1, make_sine_wave(16000, 41600, 300.0f)};
    req.options = {{"audio_chunk_mode", "fixed"}, {"audio_chunk_duration_sec", "1"}};
    const auto chunked = offline->run(req);
    engine::test::require_eq(
        chunked.text_output->text, std::string("hello hello hello"), "chunked session text");
}

}  // namespace

int main() {
    try {
        test_subsampled_length();
        test_tokens_parse_and_decode();
        test_relative_positional_encoding();
        test_frontend_extraction();
        test_chunk_planning();
        test_synthetic_end_to_end_runtime_and_session();
        std::cout << "nemo_conformer_ctc_test: PASS\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "nemo_conformer_ctc_test: FAIL: " << ex.what() << "\n";
        return 1;
    }
}
