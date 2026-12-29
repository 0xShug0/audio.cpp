#include "engine/framework/text/preparation.h"
#include <set>
#include "engine/community_models/voxtream3/codec.h"
#include "engine/community_models/voxtream3/heads.h"
#include "engine/community_models/voxtream3/llama3_decoder.h"
#include "engine/community_models/voxtream3/phonemes.h"
#include "engine/community_models/voxtream3/session.h"
#include "engine/community_models/voxtream3/speaker.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/codecs/mimi_codec_runtime.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/session.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string_view>

namespace {
using namespace engine;

core::BackendConfig test_backend(std::string_view name) {
    core::BackendConfig backend;
    if (name == "cpu") backend.type = core::BackendType::Cpu;
    else if (name == "cuda") backend.type = core::BackendType::Cuda;
    else if (name == "vulkan") backend.type = core::BackendType::Vulkan;
    else throw std::runtime_error("unsupported test backend");
    backend.threads = 8;
    return backend;
}

int test_codec(int argc, char ** argv) {
    if (argc != 5 || std::string(argv[4]) != "--log") {
        std::cerr << "usage: voxtream3_test codec <gguf> <fixtures> <cpu|cuda|vulkan> --log\n";
        return 2;
    }
    const auto begin = std::chrono::steady_clock::now();
    core::ExecutionContext execution(test_backend(argv[3]));
    auto source = assets::open_tensor_source(argv[1]);
    community_models::voxtream3::CodecRuntime codec(execution, source, assets::TensorStorageType::F32);
    std::vector<int32_t> codes(12);
    std::vector<float> latents(12 * 256), expected(12 * 1920);
    std::ifstream code_file(std::filesystem::path(argv[2]) / "semantic.i32", std::ios::binary);
    std::ifstream latent_file(std::filesystem::path(argv[2]) / "acoustic.f32", std::ios::binary);
    std::ifstream reference(std::filesystem::path(argv[2]) / "expected.f32", std::ios::binary);
    if (!code_file.read(reinterpret_cast<char *>(codes.data()), codes.size() * sizeof(int32_t)) ||
        !latent_file.read(reinterpret_cast<char *>(latents.data()), latents.size() * sizeof(float)) ||
        !reference.read(reinterpret_cast<char *>(expected.data()), expected.size() * sizeof(float))) {
        throw std::runtime_error("missing or truncated Mimi reference");
    }
    for (int repeat = 0; repeat < 2; ++repeat) {
        codec.reset();
        std::vector<float> output;
        for (size_t frame = 0; frame < codes.size(); ++frame) {
            const auto audio = codec.decode_frame(codes[frame],
                std::vector<float>(latents.begin() + frame * 256, latents.begin() + (frame + 1) * 256));
            output.insert(output.end(), audio.begin(), audio.end());
        }
        if (output.size() != expected.size()) throw std::runtime_error("Mimi sample count mismatch");
        double error = 0, dot = 0, actual_energy = 0, expected_energy = 0;
        for (size_t i = 0; i < output.size(); ++i) {
            if (!std::isfinite(output[i])) throw std::runtime_error("nonfinite Mimi PCM");
            const double a = output[i], e = expected[i];
            error += (a - e) * (a - e);
            dot += a * e;
            actual_energy += a * a;
            expected_energy += e * e;
        }
        const auto similarity = dot / std::sqrt(actual_energy * expected_energy);
        const auto relative = std::sqrt(error / expected_energy);
        std::cout << "replay=" << repeat << " samples=" << output.size() << " similarity=" << similarity
                  << " relative_l2=" << relative << '\n';
        if (similarity < 0.999 || relative > 0.05) return 1;
    }
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
    return 0;
}

int test_frontend(int argc, char ** argv) {
    if (argc != 4 || std::string(argv[3]) != "--log") {
        std::cerr << "usage: voxtream3_test frontend <gguf> <reference.json> --log\n";
        return 2;
    }
    const auto begin = std::chrono::steady_clock::now();
    auto resources = model_spec::load_resource_bundle_for_family(argv[1], "voxtream3");
    const auto config = resources.parse_json("config");
    const auto languages = io::json::require_string_array(config, "languages");
    community_models::voxtream3::TextFrontend frontend(resources.parse_json("phoneme_vocab"), languages,
        resources);
    for (size_t i = 0; i < languages.size(); ++i) {
        const auto encoded = frontend.encode("a", languages[i], true);
        if (encoded.languages != std::vector<int32_t>{static_cast<int32_t>(i + 1)})
            throw std::runtime_error("checkpoint language inventory was not retained");
    }
    if (frontend.language_id("zh") != frontend.language_id("cmn") ||
        frontend.language_id("no") != frontend.language_id("nb"))
        throw std::runtime_error("checkpoint language alias mapping differs");
    const std::set<std::string> supported{"en", "es", "it", "tr", "de", "nl", "hu", "hi", "cs", "fr", "cmn", "ja"};
    for (const auto & language : languages) {
        if (supported.count(language)) continue;
        try {
            frontend.encode("Hello world.", language);
            throw std::runtime_error("unsupported language was accepted without IPA mode");
        } catch (const runtime::InvalidRequestError &) {}
    }
    for (bool streaming : {false, true}) {
        const auto mandarin = [&](const char * input) { return frontend.encode(input, "cmn", false, streaming).phones; };
        for (const auto & [input, reference] : std::initializer_list<std::pair<const char *, const char *>>{
                 {"温度是-3度", "温度是 -3度"}, {"最低−12.5度", "最低 -12.5度"},
                 {"还有1-2天就到。", "还有1 2天就到。"}, {"3-5%", "3 5%"}, {"GPT-5", "GPT 5"}})
            if (mandarin(input) != mandarin(reference))
                throw std::runtime_error(std::string("Mandarin numeric boundary mismatch: ") + input);
        // Compare complete rows, including word boundaries, tones and pause marks.
        for (const auto & [input, reference] : std::initializer_list<std::pair<const char *, const char *>>{
                 {"比分为12:18", "比分为十二比十八"}, {"配比为4:15", "配比为四比十五"},
                 {"按照1:10稀释", "按照一比十稀释"}, {"以3:20的比例混合", "以三比二十的比例混合"},
                 {"按20:45配送", "按二十点四十五分配送"}, {"比分为3:20:15", "比分为三点二十分十五秒"},
                 {"明天早上8:30见。", "明天早上八点三十分见。"},
                 {"2024/10/01早上8:30见。", "二零二四年十月一日早上八点三十分见。"},
                 {"会议定于2024-10-01。", "会议定于二零二四年十月一日。"},
                 {"版本2.1.3", "版本2.1 3"}, {"今天12:30出发", "今天十二点三十分出发"}, {"3/4的人", "3 4的人"},
                 {"(-3)", "-3"}, {"3 -5米", "3 5米"}, {"1 234人", "1234人"}, {"X100Pro", "X 100 Pro"},
                 {"请访问www.example.com", "请访问www example com"},
                 {"你好？！世界", "你好？世界"}, {"你好！？世界", "你好！世界"},
                 {"他说：明天见", "他说，明天见"}, {"等一下……好了", "等一下，好了"}})
            if (mandarin(input) != mandarin(reference))
                throw std::runtime_error(std::string("Mandarin clause boundary mismatch: ") + input);
        // Upstream phone sequences, independent of our normalization and segmentation.
        for (const auto & [input, ipa] : std::initializer_list<std::pair<const char *, const char *>>{
                 {"3.14", "s|a˥|n|t|j|ɛ˨˩˦|n|i˥|s|ɹ̩˥˩"},
                 {"-3%", "f|u˥˩|p|ai˨˩˦|f|ə˥|n|ʈʂ|ɻ̩˥|s|a˥|n"},
                 {"2个", "l|j|ɑ˨˩˦|ŋ k|ɤ˥˩"},
                 {"2024年", "ɚ˥˩|l|i˧˥|ŋ|ɚ˥˩|s|ɹ̩˥˩ n|j|ɛ˧˥|n"},
                 {"版本2.1.3", "p|a˧˥|n|p|ə˨˩˦|n ɚ˥˩|t|j|ɛ˨˩˦|n|i˥ s|a˥|n"}})
            if (mandarin(input) != frontend.encode(ipa, "cmn", true).phones)
                throw std::runtime_error(std::string("Mandarin pronunciation mismatch: ") + input);
        if (mandarin("温度是-3度") == mandarin("温度是3度"))
            throw std::runtime_error("Mandarin dropped the negative sign");
    }
    if (frontend.encode("还有1-2天就到。", "cmn", false, true).last_word != "还有1-2天就到.")
        throw std::runtime_error("Mandarin range changed streaming history");
    if (frontend.encode("还剩 3/4", "cmn", false, true).last_word != "3/4")
        throw std::runtime_error("Mandarin normalization changed the previous streaming word");
    // Open JTalk dictionary pronunciations distinguish long vowels from hiatus.
    for (const auto & [word, ipa] : std::initializer_list<std::pair<const char *, const char *>>{
             {"映画", "eː|ɡ|a"}, {"時計", "t|o|k|eː"}, {"先生", "s|e|ɴ|s|eː"},
             {"エイ", "e|i"}, {"メイン", "m|e|i|ɴ"}, {"追う", "o|ɯ"}}) {
        const auto expected = frontend.encode(ipa, "ja", true).phones;
        for (bool streaming : {false, true})
            if (frontend.encode(word, "ja", false, streaming).phones != expected)
                throw std::runtime_error(std::string("Japanese vowel length mismatch: ") + word);
    }
    // Compare complete phone rows after upstream TN and Open JTalk, including
    // symbols folded to ASCII before IPAdic lookup.
    for (const auto & [expression, reading] : std::initializer_list<std::pair<const char *, const char *>>{
             {"3+5", "3タス5"}, {"3＋5", "3タス5"}, {"3×5", "3カケル5"}, {"3÷5", "3ワル5"},
             {"3&5", "3アンド5"}, {"3@5", "3 5"}}) {
        const auto actual = frontend.encode(expression, "ja");
        if (actual.phones != frontend.encode(reading, "ja").phones)
            throw std::runtime_error(std::string("Japanese symbol reading mismatch: ") + expression);
    }
    const auto percentage = frontend.encode("20%", "ja").phones;
    auto spoken = frontend.encode("20パーセント", "ja").phones;
    if (spoken.empty()) throw std::runtime_error("missing spoken percentage");
    for (auto & phone : spoken) phone[4] = 0;
    spoken.back()[4] = 1;
    if (percentage != spoken) throw std::runtime_error("Japanese percentage must be one word");
    const auto fixtures = io::json::parse_file(argv[2]);
    size_t failed = 0;
    for (const auto & item : fixtures.as_array()) {
        const auto language = item.require("language").as_string();
        const auto * stream = item.find("streaming");
        const auto * ipa = item.find("ipa");
        const auto * history = item.find("history");
        const auto before = history ? engine::text::normalization::prepare_text(history->as_string()) : std::string{};
        const auto actual = frontend.encode(item.require("text").as_string(), language, ipa && ipa->as_bool(),
                                            stream && stream->as_bool(), before.substr(before.find_last_of(' ') + 1));
        const auto & expected = item.require("rows").as_array();
        size_t different = actual.phones.size() > expected.size() ? actual.phones.size() - expected.size() : expected.size() - actual.phones.size();
        for (size_t i = 0; i < std::min(actual.phones.size(), expected.size()); ++i) {
            bool mismatch = false;
            for (size_t j = 0; j < 7; ++j) mismatch |= actual.phones[i][j] != expected[i].as_array()[j].as_i64();
            if (mismatch) {
                if (different < 3) {
                    std::cerr << language << " row=" << i << " upstream=";
                    for (const auto & value : expected[i].as_array()) std::cerr << value.as_i64() << ',';
                    std::cerr << " native=";
                    for (auto value : actual.phones[i]) std::cerr << value << ',';
                    std::cerr << '\n';
                }
                ++different;
            }
            if (actual.languages[i] != frontend.language_id(language)) throw std::runtime_error("frontend language ID mismatch");
        }
        std::cout << "language=" << language << " expected_rows=" << expected.size()
                  << " actual_rows=" << actual.phones.size() << " different_rows=" << different << '\n';
        failed += different != 0;
    }
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
    return failed ? 1 : 0;
}

int test_mimi_encoder(int argc, char ** argv) {
    if (argc != 7 || std::string(argv[6]) != "--log") {
        std::cerr << "usage: voxtream3_test mimi_encoder <gguf> <reference.wav> <8|32> <cpu|cuda|vulkan> <codes.bin> --log\n";
        return 2;
    }
    const auto begin = std::chrono::steady_clock::now();
    core::ExecutionContext execution(test_backend(argv[4]));
    const auto source = assets::make_prefixed_tensor_source(assets::open_tensor_source(argv[1]), "mimi");
    codecs::MimiCodecConfig config;
    config.codebooks = std::stoll(argv[3]);
    auto codec = codecs::MimiCodecComponent::load_from_tensor_source(source, config, {},
        execution.backend(), execution.backend_type(), 8 << 20, assets::TensorStorageType::F32);
    codecs::MimiEncoderRuntime encoder(execution, codec.weights(), config, 32 << 20);
    const auto wave = audio::read_wav_f32(std::filesystem::path(argv[2]));
    runtime::AudioBuffer input{24000, 1, audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
        wave.samples, wave.sample_rate, wave.channels, 24000)};
    const auto codes = encoder.encode(input);
    if (codes.empty() || codes.size() % config.codebooks) throw std::runtime_error("invalid encoded frame geometry");
    for (auto code : codes) if (code < 0 || code >= 2048) throw std::runtime_error("encoded code outside vocabulary");
    encoder.reset_streaming();
    if (codes != encoder.encode(input)) throw std::runtime_error("encoder replay differs after reset");
    const auto partitioned = [&] {
        std::vector<int32_t> result;
        for (size_t i = 0; i < input.samples.size(); i += 1919) {
            const auto end = std::min(input.samples.size(), i + 1919);
            auto part = encoder.encode_streaming({24000, 1, {input.samples.begin() + i, input.samples.begin() + end}},
                                                 end == input.samples.size());
            result.insert(result.end(), part.begin(), part.end());
            if (i == 1919 && encoder.encode(input) != codes) throw std::runtime_error("offline encoder changed during stream");
        }
        return result;
    };
    if (partitioned() != codes) throw std::runtime_error("partitioned encoder differs");
    encoder.clear_runtime_cache();
    if (partitioned() != codes) throw std::runtime_error("encoder changed after release");
    if (config.codebooks == 8 && codes.size() >= 24) {
        codecs::MimiDecoderRuntime decoder(execution, codec.weights(), config, 32 << 20);
        const std::vector<int32_t> first(codes.begin(), codes.begin() + 8);
        const std::vector<int32_t> next(codes.begin() + 8, codes.begin() + 24);
        const auto start = decoder.decode_codes(first, 1, true).samples;
        const auto continuation = decoder.decode_codes(next, 2, true).samples;
        decoder.reset_streaming();
        if (decoder.decode_codes(first, 1, true).samples != start)
            throw std::runtime_error("decoder reset changed the first frame");
        if (decoder.decode_codes(first, 1, false).samples != start ||
            decoder.decode_codes(next, 2, true).samples != continuation)
            throw std::runtime_error("offline decode corrupted the stream");
        decoder.clear_runtime_cache();
        if (decoder.decode_codes(first, 1, true).samples != start)
            throw std::runtime_error("decoder changed after release");
    }
    std::ofstream output(argv[5], std::ios::binary);
    output.write(reinterpret_cast<const char *>(codes.data()), codes.size() * sizeof(int32_t));
    if (!output) throw std::runtime_error("could not write encoded reference");
    std::cout << "codebooks=" << config.codebooks << " frames=" << codes.size() / config.codebooks << '\n';
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
    return 0;
}

int test_mog(int argc, char ** argv) {
    if (argc != 5 || std::string(argv[4]) != "--log") {
        std::cerr << "usage: voxtream3_test mog <original.safetensors> <fixtures> <cpu|cuda|vulkan> --log\n";
        return 2;
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto backend = test_backend(argv[3]);
    core::ExecutionContext execution(backend);
    auto source = assets::open_tensor_source(argv[1]);
    core::BackendWeightStore store(execution.backend(), execution.backend_type(), "voxtream3.mog.weights", 1 << 20);
    community_models::voxtream3::MogWeights weights;
    for (int i = 0; i < 3; ++i) {
        const auto prefix = "mog_head.mlp." + std::to_string(i);
        community_models::voxtream3::MogLayerWeights layer;
        layer.pre_norm.weight = store.load_tensor(*source, prefix + ".pre_norm.weight", assets::TensorStorageType::F32, {1024});
        layer.post_norm.weight = store.load_tensor(*source, prefix + ".post_norm.weight", assets::TensorStorageType::F32, {1024});
        layer.mlp.gate_proj = modules::binding::linear_from_source(store, *source, prefix + ".gate_proj", assets::TensorStorageType::F32, 4096, 1024, false);
        layer.mlp.up_proj = modules::binding::linear_from_source(store, *source, prefix + ".up_proj", assets::TensorStorageType::F32, 4096, 1024, false);
        layer.mlp.down_proj = modules::binding::linear_from_source(store, *source, prefix + ".down_proj", assets::TensorStorageType::F32, 1024, 4096, false);
        weights.layers.push_back(std::move(layer));
    }
    weights.final_norm.weight = store.load_tensor(*source, "mog_head.mlp.3.weight", assets::TensorStorageType::F32, {1024});
    weights.logits = modules::binding::linear_from_source(store, *source, "mog_head.proj_logits", assets::TensorStorageType::F32, 1024, 1024, false);
    weights.residual = modules::binding::linear_from_source(store, *source, "mog_head.proj_mu_res", assets::TensorStorageType::F32, 256, 1024, false);
    weights.log_std = modules::binding::linear_from_source(store, *source, "mog_head.proj_log_std", assets::TensorStorageType::F32, 1, 1024, false);
    weights.coordinates = store.load_tensor_as_shape(*source, "mog_head.proj_mus.weight", assets::TensorStorageType::F32,
        {65536, 1024}, core::TensorShape::from_dims({1024, 64, 1024}));
    weights.bases = store.load_tensor(*source, "mog_head.low_mat", assets::TensorStorageType::F32, {1024, 256, 64});
    store.upload();
    for (bool cfg : {false, true}) {
        const std::string name = cfg ? "cfg" : "plain";
        core::PreparedGraph graph(execution, {"voxtream3.mog.test", 4 << 20, 4096});
        auto & ctx = graph.build_context();
        auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({cfg ? 2 : 1, 1024}));
        ggml_set_input(input.tensor);
        auto scale = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({1}));
        ggml_set_input(scale.tensor);
        auto result = community_models::voxtream3::MogHead({}).build(ctx, input, weights, scale, cfg);
        ggml_set_output(result.tensor);
        ggml_build_forward_expand(graph.graph(), result.tensor);
        graph.allocate();
        std::vector<float> values(cfg ? 2048 : 1024), expected(256);
        std::ifstream in(std::filesystem::path(argv[2]) / (name + ".input.f32"), std::ios::binary);
        std::ifstream reference(std::filesystem::path(argv[2]) / (name + ".expected.f32"), std::ios::binary);
        if (!in.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float)) ||
            !reference.read(reinterpret_cast<char *>(expected.data()), expected.size() * sizeof(float))) {
            throw std::runtime_error("missing or truncated upstream MoG fixture");
        }
        // Reuse one prepared graph to check both first execution and replay.
        for (int repeat = 0; repeat < 2; ++repeat) {
            ggml_backend_tensor_set(input.tensor, values.data(), 0, values.size() * sizeof(float));
            const float guidance = 2.0F;
            if (cfg) ggml_backend_tensor_set(scale.tensor, &guidance, 0, sizeof(guidance));
            graph.compute();
            const auto actual = core::read_tensor_f32(result.tensor);
            double error = 0, squared_error = 0, reference_energy = 0;
            for (size_t i = 0; i < expected.size(); ++i) {
                if (!std::isfinite(actual[i])) throw std::runtime_error("nonfinite MoG output");
                error = std::max(error, std::abs(static_cast<double>(actual[i]) - expected[i]));
                squared_error += std::pow(static_cast<double>(actual[i]) - expected[i], 2);
                reference_energy += static_cast<double>(expected[i]) * expected[i];
            }
            const auto relative_l2 = std::sqrt(squared_error / reference_energy);
            std::cout << name << " replay=" << repeat << " max_abs=" << error
                      << " relative_l2=" << relative_l2 << '\n';
            // CPU GGML GELU uses an FP16 lookup table; test the latent's relative
            // error rather than demanding CUDA's tighter F32 agreement there.
            const auto tolerance = backend.type == core::BackendType::Cpu ? 0.002 : 0.0001;
            if (relative_l2 > tolerance) return 1;
        }
    }
    debug::timing_log_scalar("session.wall_ms", std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - begin).count());
    return 0;
}

int test_cfg(int argc, char ** argv) {
    if (argc != 4) return 2;
    using namespace community_models::voxtream3;
    core::ExecutionContext execution(test_backend(argv[2]));
    auto source = assets::open_tensor_source(argv[1]);
    HeadRuntime heads(execution, *source, assets::TensorStorageType::Native);
    std::vector<PhoneRow> rows(64);
    rows[0] = {1}; // BOS
    rows[1] = {4}; // reference
    rows[2] = {15, 2, 1, 3, 1, 4, 5};
    rows[3] = {2}; // EOS
    rows[4] = {3}; // UNK without attributes
    std::vector<int32_t> languages(64);
    const auto reference = heads.embed_phones(rows, languages);
    std::fill(languages.begin(), languages.end(), 7);
    const auto actual = heads.embed_phones(rows, languages);
    // Compare against ordinary embeddings with unknown language and upstream's
    // explicit unconditional rows: BOS, prompt, UNK, UNK.
    constexpr size_t expected[] = {0, 1, 4, 4};
    for (size_t i = 0; i < 4; ++i) {
        const auto first = actual.begin() + (64 + i) * 1024;
        if (!std::equal(first, first + 1024, reference.begin() + expected[i] * 1024)) {
            std::cerr << "Unexpected unconditional phone embedding at row " << i << '\n';
            return 1;
        }
    }
    return 0;
}

int test_phonemes(int argc, char ** argv) {
    if (argc != 4 || std::string(argv[3]) != "--log") {
        std::cerr << "usage: voxtream3_test phonemes <vocabulary.json> <reference.json> --log\n";
        return 2;
    }
    const auto begin = std::chrono::steady_clock::now();
    engine::community_models::voxtream3::PhoneVocabulary vocab(engine::io::json::parse_file(argv[1]));
    const auto reference = engine::io::json::parse_file(argv[2]);
    size_t failed = 0;
    for (const auto & item : reference.as_array()) {
        const auto & phone = item.require("phone").as_string();
        const auto actual = vocab.row(phone);
        const auto & expected = item.require("row").as_array();
        for (size_t i = 0; i < actual.size(); ++i) {
            if (actual[i] != expected[i].as_i64()) {
                std::cerr << "phoneme=" << phone << " stream=" << i << " actual=" << actual[i]
                          << " expected=" << expected[i].as_i64() << '\n';
                ++failed;
            }
        }
    }
    std::cout << "rows=" << reference.as_array().size() << " mismatched_streams=" << failed << '\n';
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(begin));
    return failed ? 1 : 0;
}

int test_speaker(int argc, char ** argv) {
    if (argc != 5 || std::string(argv[4]) != "--log") {
        std::cerr << "usage: voxtream3_test speaker <gguf> <fixtures> <cpu|cuda|vulkan> --log\n";
        return 2;
    }
    const auto begin = std::chrono::steady_clock::now();
    core::ExecutionContext execution(test_backend(argv[3]));
    auto source = assets::open_tensor_source(argv[1]);
    community_models::voxtream3::SpeakerRuntime speaker(execution, source);
    const auto wave = audio::read_wav_f32(std::filesystem::path(argv[2]) / "reference.wav");
    const runtime::AudioBuffer reference{wave.sample_rate, wave.channels, wave.samples};
    std::vector<float> expected(192);
    std::ifstream expected_file(std::filesystem::path(argv[2]) / "expected.f32", std::ios::binary);
    if (!expected_file.read(reinterpret_cast<char *>(expected.data()), expected.size() * sizeof(float))) {
        throw std::runtime_error("missing or truncated speaker reference");
    }
    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto actual = speaker.encode(reference);
        double squared = 0, dot = 0, energy = 0, expected_energy = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (!std::isfinite(actual[i])) throw std::runtime_error("nonfinite speaker embedding");
            const double a = actual[i], e = expected[i];
            squared += (a - e) * (a - e); dot += a * e; energy += a * a; expected_energy += e * e;
        }
        const auto similarity = dot / std::sqrt(energy * expected_energy);
        const auto relative = std::sqrt(squared / expected_energy);
        std::cout << "replay=" << repeat << " similarity=" << similarity << " relative_l2=" << relative << '\n';
        if (similarity < 0.999 || relative > 0.03) return 1;
    }
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
    return 0;
}

int test_text_stream(int argc, char ** argv) {
    if ((argc != 8 && argc != 10) || std::string(argv[7]) != "--log") {
        std::cerr << "usage: voxtream3_test text_stream <gguf> <reference.wav> <output.wav> <cpu|cuda|vulkan> <spec.json|-> <plain|passage|queued|rate|switch|voices> --log [second-reference.wav cache-slots]\n";
        return 2;
    }
    runtime::ModelLoadRequest load;
    load.model_path = argv[1];
    if (std::string(argv[5]) != "-") load.model_spec_override = argv[5];
    auto model = community_models::voxtream3::make_voxtream3_loader()->load(load);
    runtime::SessionOptions session_options;
    session_options.backend = test_backend(argv[4]);
    if (argc == 10) session_options.options["voxtream3.voice_cache_slots"] = argv[9];
    auto session = model->create_task_session({runtime::VoiceTaskKind::VoiceCloning, runtime::RunMode::Streaming}, session_options);
    auto * streaming = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(session.get());
    if (!streaming || streaming->streaming_policy().input != runtime::StreamingInputKind::TextChunks ||
        streaming->streaming_policy().output != runtime::StreamingOutputKind::PullEvents)
        throw std::runtime_error("VoXtream3 did not expose its incremental text interface");
    session->prepare({});
    const auto wav = audio::read_wav_f32(std::filesystem::path(argv[2]));
    runtime::TaskRequest request;
    request.voice.emplace(); request.voice->speaker.emplace();
    request.voice->speaker->audio = runtime::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};
    request.options = {{"seed", "294731"}, {"duration_sec", "60"}};
    const std::string test_case = argv[6];
    if (test_case != "plain" && test_case != "passage" && test_case != "queued" && test_case != "rate" &&
        test_case != "switch" && test_case != "voices") {
        throw std::runtime_error("unknown text-stream case");
    }
    const std::string text = test_case == "passage"
        ? "Before the train arrived, we bought two tickets at the station. A young musician played the violin near "
          "the entrance. We carried our bags across the platform and found a seat by the window."
        : test_case == "switch"
        ? "ð|ɪ ˈoʊ|l|d l|ˈaɪ|b|ɹ|ɛ|ɹ|i s|t|ˈʊ|d b|ᵻ|s|ˌaɪ|d ð|ə ɹ|ˈɪ|v|ɚ. b|ɔ̃|ʒ|ˈu|ʁ, n|u|z a|l|ˈɔ̃ v|i|z|i|t|ˈe l|a b|i|b|l|i|o|t|ˈɛ|k p|ʁ|ɛ d|ə l|a ʁ|i|v|j|ˈɛ|ʁ."
        : "The afternoon was quiet and warm. We walked through the garden and stopped beside a small wooden bridge. "
          "My friend pointed to the birds in the trees, then opened her notebook and began to describe the scene.";
    std::istringstream input(text);
    std::vector<std::string> words;
    std::string word;
    while (input >> word) words.push_back(word + " ");
    if (test_case == "plain") {
        streaming->start_stream(request);
        streaming->process_text_chunk({"This sentence will be interrupted", "en"});
        (void)streaming->next_stream_event();
        bool rejected = false;
        try { streaming->finish_stream(); } catch (const std::runtime_error &) { rejected = true; }
        if (!rejected) throw std::runtime_error("unfinished input accepted as complete");
        streaming->reset();
        if (streaming->next_stream_event()) throw std::runtime_error("stale event after reset");
    }
    std::vector<float> baseline, other_voice;
    const auto second = argc == 10 ? audio::read_wav_f32(std::filesystem::path(argv[8])) : wav;
    if (test_case == "voices" && argc != 10) throw std::runtime_error("voices requires a second reference and cache size");
    for (int repeat = 0; repeat < (test_case == "voices" ? 3 : 2); ++repeat) {
        const auto &reference = test_case == "voices" && repeat == 1 ? second : wav;
        request.voice->speaker->audio = runtime::AudioBuffer{reference.sample_rate, reference.channels, reference.samples};
        // Compare native initial phonemes against the same word sent via live JSON.
        const bool initial = test_case == "switch" && repeat == 1;
        if (initial) request.option_arrays["phonemes"] = {words.front()};
        streaming->start_stream(request);
        std::vector<float> samples;
        size_t first_word = words.size(), events = 0;
        const auto drain = [&](size_t index) {
            while (auto event = streaming->next_stream_event()) {
                if (!event->audio_output || event->audio_output->samples.size() != 1920 ||
                    event->audio_output->sample_rate != 24000) throw std::runtime_error("invalid streaming audio packet");
                if (first_word == words.size()) first_word = index;
                samples.insert(samples.end(), event->audio_output->samples.begin(), event->audio_output->samples.end());
                ++events;
                // Offer queued text between audio packets. After final input always drain to completion.
                if (test_case == "queued" && index < words.size()) break;
            }
        };
        if (initial) drain(0);
        for (size_t i = initial ? 1 : 0; i < words.size(); ++i) {
            std::unordered_map<std::string, std::string> controls;
            if (test_case == "rate" && (i == 0 || i == 20)) controls["speaking_rate"] = i == 0 ? "3" : "5";
            const auto language = test_case == "switch" && i >= 7 ? "fr" : "en";
            if (test_case == "switch")
                controls["phonemes"] = "[" + io::json::stringify_string(words[i]) + "]";
            streaming->process_text_chunk({test_case == "switch" ? "" : words[i], language}, controls, false);
            // Punctuation-only and whitespace chunks must not create a new word.
            if (i == 10 && test_case != "switch") {
                streaming->process_text_chunk({" ", language}, {}, false);
                streaming->process_text_chunk({",", language}, {}, false);
            }
            drain(i);
        }
        streaming->process_text_chunk({"", "en"}, {}, true);
        drain(words.size());
        auto result = streaming->finish_stream();
        if (first_word >= words.size() || events < 25) throw std::runtime_error("text input was buffered until the end instead of streaming");
        if (!result.audio_output || result.audio_output->samples != samples) throw std::runtime_error("stream packets and final PCM disagree");
        for (float sample : samples) if (!std::isfinite(sample)) throw std::runtime_error("nonfinite streaming PCM");
        if (repeat == 0) baseline = samples;
        else if (test_case == "voices" && repeat == 1) {
            if (baseline == samples) throw std::runtime_error("changing reference voice did not change output");
            other_voice = samples;
        }
        else if (baseline != samples) throw std::runtime_error("same-seed text-stream replay changed after reset");
        std::cout << "case=" << test_case << " repeat=" << repeat << " first_audio_word=" << first_word
                  << " events=" << events << " duration_sec=" << samples.size() / 24000.0 << '\n';
        auto output = std::filesystem::path(argv[3]);
        if (test_case == "voices") output = output.parent_path() / (output.stem().string() + "-" + std::to_string(repeat) + ".wav");
        audio::write_wav(output, 24000, 1, samples);
    }
    return 0;
}

int test_transformer(int argc, char ** argv) {
    if (argc != 5 || std::string(argv[4]) != "--log") {
        std::cerr << "usage: voxtream3_test transformer <checkpoint> <fixtures> <cpu|cuda|vulkan> --log\n";
        return 2;
    }
    const auto begin = std::chrono::steady_clock::now();
    core::ExecutionContext execution(test_backend(argv[3]));
    auto source = assets::open_tensor_source(argv[1]);
    community_models::voxtream3::Llama3DecoderRuntime runtime(execution, *source, assets::TensorStorageType::F32,
        {"dep_former", 2, 8, 2, 8, 2, 2});
    std::vector<float> input(2 * 4 * 1024), expected(input.size());
    std::ifstream in(std::filesystem::path(argv[2]) / "input.f32", std::ios::binary);
    std::ifstream reference(std::filesystem::path(argv[2]) / "expected.f32", std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(input.data()), input.size() * sizeof(float)) ||
        !reference.read(reinterpret_cast<char *>(expected.data()), expected.size() * sizeof(float))) {
        throw std::runtime_error("missing or truncated transformer reference");
    }
    for (int replay = 0; replay < 2; ++replay) {
        runtime.reset();
        for (int start = 0; start < 4;) {
            const int steps = start == 0 ? 2 : 1;
            std::vector<float> block(2 * steps * 1024), mask(steps * 8, -std::numeric_limits<float>::infinity());
            std::vector<int32_t> positions(steps);
            for (int t = 0; t < steps; ++t) {
                positions[t] = start + t;
                for (int k = 0; k <= start + t; ++k) mask[t * 8 + k] = 0;
                for (int batch = 0; batch < 2; ++batch) {
                    std::copy_n(input.begin() + (batch * 4 + start + t) * 1024, 1024,
                                block.begin() + (batch * steps + t) * 1024);
                }
            }
            const auto actual = runtime.run(block, positions, positions, mask);
            double error = 0, energy = 0, maximum = 0;
            for (int batch = 0; batch < 2; ++batch) for (int t = 0; t < steps; ++t) for (int h = 0; h < 1024; ++h) {
                const auto e = expected[(batch * 4 + start + t) * 1024 + h];
                const auto a = actual[(batch * steps + t) * 1024 + h];
                if (!std::isfinite(a)) throw std::runtime_error("nonfinite transformer output");
                const auto delta = static_cast<double>(a) - e;
                error += delta * delta;
                energy += static_cast<double>(e) * e;
                maximum = std::max(maximum, std::abs(delta));
            }
            const auto relative = std::sqrt(error / energy);
            std::cout << "replay=" << replay << " start=" << start << " max_abs=" << maximum << " relative_l2=" << relative << '\n';
            if (relative > 0.001) return 1;
            start += steps;
        }
    }
    debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    engine::debug::configure_logging({true});
    const std::string_view test = argc > 1 ? argv[1] : "";
    if (test == "cfg") return test_cfg(argc - 1, argv + 1);
    if (test == "codec") return test_codec(argc - 1, argv + 1);
    if (test == "frontend") return test_frontend(argc - 1, argv + 1);
    if (test == "mimi_encoder") return test_mimi_encoder(argc - 1, argv + 1);
    if (test == "mog") return test_mog(argc - 1, argv + 1);
    if (test == "phonemes") return test_phonemes(argc - 1, argv + 1);
    if (test == "speaker") return test_speaker(argc - 1, argv + 1);
    if (test == "text_stream") return test_text_stream(argc - 1, argv + 1);
    if (test == "transformer") return test_transformer(argc - 1, argv + 1);
    std::cerr << "usage: voxtream3_test <cfg|codec|frontend|mimi_encoder|mog|phonemes|speaker|text_stream|transformer> ... --log\n";
    return 2;
}
