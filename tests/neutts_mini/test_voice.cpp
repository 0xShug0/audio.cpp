#include "engine/models/neutts_mini/generator.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/io/json.h"
#include <ggml-cpp.h>
#include <numeric>
#include <sstream>

#include <cmath>
#include <fstream>
#include <iostream>
#include <set>

double cosine(const float * a, const float * b, size_t n) {
    return std::inner_product(a, a + n, b, 0.) /
           std::sqrt(std::inner_product(a, a + n, a, 0.) * std::inner_product(b, b + n, b, 0.));
}

int main(int argc, char ** argv) {
    if (argc != 4 || std::string_view(argv[3]) != "--log")
        return 2;
    const std::filesystem::path dir = argv[1];
    const auto path = dir.parent_path() / "neutts-backbone-q8_0.gguf";
    gguf_context_ptr metadata(gguf_init_from_file(path.string().c_str(), {true, nullptr}));
    if (!metadata)
        return 1;
    const auto source = engine::assets::open_tensor_source(path);
    engine::models::neutts_mini::FrameSpace space(*source, metadata.get());
    engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 4});
    {
        const auto source = engine::assets::open_tensor_source(dir.parent_path() / "neutts-voice-encoder-q8_0.gguf");
        engine::models::neutts_mini::VoiceEncoder encoder(execution, *source);
        const std::filesystem::path fixtures = argv[2];
        auto read = [&](const char * file) {
            const auto path = fixtures / file;
            std::vector<float> data(std::filesystem::file_size(path) / sizeof(float));
            if (!std::ifstream(path, std::ios::binary)
                     .read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(float)))
                throw std::runtime_error(file);
            return data;
        };
        const auto samples = read("reference.pcm");
        const auto expected = read("encoder.f32");
        const std::vector<float> shorter(samples.begin(), samples.begin() + samples.size() / 2);
        const auto short_result = encoder.encode(shorter);
        const auto actual = encoder.encode(samples);
        const auto reused = encoder.encode(shorter);
        if (reused.size() != short_result.size() ||
            !(cosine(reused.data(), short_result.data(), reused.size()) > .99999))
            return 1;
        if (encoder.encode(samples) != actual)
            return 1;
        const auto decoder_source = engine::assets::open_tensor_source(dir.parent_path() / "neutts-decoder-q8_0.gguf");
        engine::models::neutts_mini::Decoder decoder(execution, *decoder_source, space);
        std::vector<float> wav(actual.size() / 512 * 1920);
        for (size_t i = 0; i < actual.size() / 512; ++i)
            decoder.decode(actual.data() + i * 512, wav.data() + i * 1920);
        // Real reference frames exercise every cached decoder shape and the
        // final partial block. Reset between schedules: no utterance may inherit
        // the preceding schedule's recurrent or convolution history.
        for (int chunk : {2, 4, 8, 16, 32}) {
            decoder.reset();
            std::vector<float> batched(wav.size());
            const int frames = actual.size() / 512;
            for (int i = 0; i < frames; i += chunk)
                decoder.decode(actual.data() + i * 512, batched.data() + i * 1920, std::min(chunk, frames - i));
            const auto similarity = cosine(wav.data(), batched.data(), wav.size());
            std::cout << "decoder_chunk=" << chunk << " serial_cosine=" << similarity << std::endl;
            if (!std::all_of(batched.begin(), batched.end(), [](float value) { return std::isfinite(value); })) return 1;
            decoder.reset();
            std::vector<float> repeated(wav.size());
            for (int i = 0; i < frames; i += chunk)
                decoder.decode(actual.data() + i * 512, repeated.data() + i * 1920, std::min(chunk, frames - i));
            if (repeated != batched) return 1;
        }
        const auto reference = read("reconstructed.pcm");
        if (reference.size() != wav.size())
            return 1;
        const auto wav_similarity = cosine(reference.data(), wav.data(), wav.size());
        std::cout << "reconstructed_wav_cosine=" << wav_similarity << std::endl;
        if (!(wav_similarity > .995))
            return 1;
        if (actual.size() != expected.size())
            return 1;
        auto similarity = cosine(actual.data(), expected.data(), expected.size());
        std::cout << "encoder_cosine=" << similarity << std::endl;
        if (!(similarity > .995))
            return 1;
    }
    {
        using namespace engine::models::neutts_mini;
        const std::filesystem::path path = argv[2];
        BackboneWeights weights(execution, *source);
        Backbone ar(execution, weights, 256);
        std::vector<InputToken> prompt = {{4001}, {4011}};
        std::string line;
        std::ifstream input(path / "prompt.txt");
        std::getline(input, line);
        std::istringstream ids(line);
        for (int id; ids >> id;)
            prompt.push_back({id});
        prompt.push_back({InputToken::bos});
        auto text_size = prompt.size();
        const auto voice = VoicePrompt::load(dir / "amelia.mtv");
        auto encoded = space.encode(voice.frames);
        size_t end = voice.events.size();
        while (end && !(voice.events[end - 1] >= 6 && voice.events[end - 1] < 10))
            --end;
        int frame = 0;
        for (size_t i = 0; i < end; ++i) {
            int id = voice.events[i];
            if (id == -1)
                prompt.push_back({-1, encoded.data() + frame++ * 96});
            else
                prompt.push_back({4012 + id});
        }
        std::ifstream expected(path / "gap.f32", std::ios::binary);
        for (auto size : {prompt.size(), text_size}) {
            ar.reset();
            float z[128], ref[128];
            ar.prefill(size == text_size ? 1 : 0, prompt.data(), size, z);
            if (!expected.read(reinterpret_cast<char *>(ref), sizeof(ref)))
                return 1;
            double similarity = cosine(z, ref, 128);
            std::cout << "prefill=" << size << " cosine=" << similarity << std::endl;
            if (!(similarity > .995))
                return 1;
        }

        // Compare a shared text prefix plus voice suffix with full prompt prefill.
        // The two CFG lanes have different positions when the forced boundary arrives.
        Backbone shared(execution, weights, 2048);
        float text[128], conditioned[128], reference[128];
        shared.prefill(1, prompt.data(), text_size, text);
        shared.prefill(0, prompt.data() + text_size, prompt.size() - text_size, conditioned);
        ar.reset();
        ar.prefill(0, prompt.data(), prompt.size(), reference);
        if (!(cosine(conditioned, reference, 128) > .995))
            return 1;

        // Test both attention views and a two-token append crossing their boundary.
        for (int end_pos : {static_cast<int>(prompt.size()), 255, 257}) {
            auto padded = prompt;
            padded.resize(end_pos, InputToken{4012});
            float merged[256], serial[256];
            for (bool combine : {false, true}) {
                shared.reset();
                shared.prefill(1, padded.data(), text_size, text);
                shared.prefill(0, padded.data() + text_size, padded.size() - text_size, conditioned);
                if (combine) {
                    shared.decode({-1, encoded.data()}, 4014, merged);
                } else {
                    shared.decode({-1, encoded.data()}, -1, serial);
                    shared.decode({4014}, -1, serial);
                }
            }
            for (int offset : {0, 128}) {
                const double score = cosine(merged + offset, serial + offset, 128);
                std::cout << "boundary_position=" << end_pos << " lane=" << offset / 128
                          << " cosine=" << score << std::endl;
                if (!(score > .995))
                    return 1;
            }
        }
    }
    engine::models::neutts_mini::FlowHead flow(execution, *source);
    std::ifstream flow_reference(std::filesystem::path(argv[2]) / "flow.f32", std::ios::binary);
    double minimum = 1.;
    int flow_count = 0;
    std::array<float, 224> first_flow_input;
    std::array<float, 96> first_flow_output;
    while (flow_reference.peek() != std::ifstream::traits_type::eof()) {
        float inputs[128 + 96 + 96], actual[96];
        if (!flow_reference.read(reinterpret_cast<char *>(inputs), sizeof(inputs)))
            return 1;
        flow.sample(inputs, inputs + 128, actual);
        if (flow_count == 0) {
            std::copy_n(inputs, first_flow_input.size(), first_flow_input.begin());
            std::copy_n(actual, first_flow_output.size(), first_flow_output.begin());
        }
        ++flow_count;
        const double similarity = cosine(inputs + 224, actual, 96);
        if (!(similarity > .995))
            return 1;
        minimum = std::min(minimum, similarity);
    }
    std::cout << "flow_frames=" << flow_count << " min_cosine=" << minimum << std::endl;
    if (flow_count != 32)
        return 1;
    std::array<float, 96> repeated_flow;
    flow.sample(first_flow_input.data(), first_flow_input.data() + 128, repeated_flow.data());
    if (repeated_flow != first_flow_output) return 1;
    std::cout << "flow_return_to_first=exact" << std::endl;
    engine::core::BackendWeightStore store(execution.backend(), execution.backend_type(), "decoder", 1 << 20);
    const auto decoder = engine::assets::open_tensor_source(dir.parent_path() / "neutts-decoder-q8_0.gguf");
    engine::models::neutts_mini::DecoderInput projection(store, *decoder);
    store.upload();
    engine::models::neutts_mini::Decoder codec(execution, *decoder, space);
    engine::core::PreparedGraph graph(execution, {"mini.latent", 1 << 20, 64});
    auto & ctx = graph.build_context();
    const auto input = engine::core::make_tensor(ctx, GGML_TYPE_F32, engine::core::TensorShape::from_dims({1, 512}));
    ggml_set_input(input.tensor);
    const auto output = projection.build(ctx, input);
    ggml_set_output(output.tensor);
    ggml_build_forward_expand(graph.graph(), output.tensor);
    graph.allocate();
    {
        using namespace engine::models::neutts_mini;
        const std::filesystem::path fixtures = argv[2];
        Generator generator(execution, *source, space);
        auto vocabulary = Vocabulary::load(path, metadata.get());
        auto request = vocabulary.encode("en", "It is part of the National Underground Railroad Network",
                                         "The morning train arrived beside the river.");
        std::vector<int32_t> golden{4001, 4011};
        std::string line;
        std::ifstream tokens(fixtures / "prompt.txt");
        std::getline(tokens, line);
        std::istringstream ids(line);
        for (int id; ids >> id;)
            golden.push_back(id);
        if (request.ids != golden)
            throw std::runtime_error("Mini token IDs differ");
        const auto voice = VoicePrompt::load(dir / "amelia.mtv");
        for (size_t i = 0; i < voice.frames.size(); i += 512)
            codec.decode(voice.frames.data() + i, nullptr);
        std::vector<float> speech;
        auto timings = generator.generate(request, voice.events, space.encode(voice.frames), 42, [&](const float * frame, int) {
            auto y = space.decode(std::vector<float>(frame, frame + 96));
            speech.resize(speech.size() + 1920);
            codec.decode(y.data(), speech.data() + speech.size() - 1920);
        });
        engine::audio::write_wav(fixtures / "free.wav", 24000, 1, speech);
        std::cout << "free_frames=" << speech.size() / 1920 << " words=" << timings.size() << std::endl;
        if (timings.size() != 7)
            return 1;
    }
    double max_error = 0, native_error = 0, reference_error = 0;
    const auto catalog = engine::io::json::parse_file(dir / "voices.json");
    std::set<std::string> languages;
    for (const auto & [id, entry] : catalog.as_object()) {
        const auto voice = engine::models::neutts_mini::VoicePrompt::load(dir / (id + ".mtv"));
        languages.insert(entry.require("language").as_string());
        const auto x = space.encode(voice.frames);
        const auto y = space.decode(x);
        if (y.size() != voice.frames.size())
            return 1;
        std::ifstream reference(std::filesystem::path(argv[2]) / (id + ".f32"), std::ios::binary);
        for (const auto * values : {&x, &y}) {
            std::vector<float> expected(values->size());
            if (!reference.read(reinterpret_cast<char *>(expected.data()), expected.size() * sizeof(float)))
                return 1;
            for (size_t i = 0; i < expected.size(); ++i) {
                if ((*values)[i] != expected[i]) {
                    std::cerr << id << (values == &x ? " encode" : " decode") << " mismatch at " << i << ": "
                              << (*values)[i] << " vs " << expected[i] << '\n';
                    return 1;
                }
            }
        }
        std::vector<float> expected(y.size());
        if (!reference.read(reinterpret_cast<char *>(expected.data()), expected.size() * sizeof(float)))
            return 1;
        std::vector<double> exact(y.size());
        if (!reference.read(reinterpret_cast<char *>(exact.data()), exact.size() * sizeof(double)))
            return 1;
        for (size_t offset = 0; offset < y.size(); offset += 512) {
            engine::core::write_tensor_f32(input, y.data() + offset, 512);
            graph.compute();
            const auto latent = engine::core::read_tensor_f32(output.tensor);
            for (size_t i = 0; i < 512; ++i) {
                const double error = std::abs(latent[i] - expected[offset + i]);
                if (!std::isfinite(error))
                    return 1;
                max_error = std::max(max_error, error);
                native_error = std::max(native_error, std::abs(latent[i] - exact[offset + i]));
                reference_error = std::max(reference_error, std::abs(expected[offset + i] - exact[offset + i]));
            }
        }
        codec.reset();
        std::vector<float> pcm(y.size() / 512 * 1920), target(pcm.size());
        std::ifstream wav(std::filesystem::path(argv[2]) / (id + ".pcm"), std::ios::binary);
        if (!wav.read(reinterpret_cast<char *>(target.data()), target.size() * sizeof(float)))
            return 1;
        for (size_t f = 0; f < y.size() / 512; ++f)
            codec.decode(y.data() + f * 512, pcm.data() + f * 1920);
        const auto similarity = cosine(pcm.data(), target.data(), pcm.size());
        std::cout << id << " cosine=" << similarity << std::endl;
        if (!(similarity > .995))
            return 1;
        if (reference.peek() != std::ifstream::traits_type::eof())
            return 1;
        for (float sample : voice.frames)
            if (!std::isfinite(sample))
                return 1;
        std::cout << id << ' ' << voice.frames.size() / 512 << ' ' << voice.events.size() << '\n';
        if (id == "amelia" && (voice.frames.size() != 43 * 512 || voice.events.size() != 74 ||
                               std::abs(voice.frames.front() - 12.62655F) > 0.0001F || voice.events.at(6) != 4))
            return 1;
    }
    const std::filesystem::path fixtures = argv[2];
    const auto amelia = engine::models::neutts_mini::VoicePrompt::load(dir / "amelia.mtv");
    std::vector<float> generated(std::filesystem::file_size(fixtures / "generated.f32") / sizeof(float));
    if (!std::ifstream(fixtures / "generated.f32", std::ios::binary)
             .read(reinterpret_cast<char *>(generated.data()), generated.size() * sizeof(float)))
        return 1;
    auto frames = space.decode(generated);
    std::vector<float> speech(frames.size() / 512 * 1920), reference_pcm(speech.size());
    if (!std::ifstream(fixtures / "generated.pcm", std::ios::binary)
             .read(reinterpret_cast<char *>(reference_pcm.data()), reference_pcm.size() * sizeof(float)))
        return 1;
    codec.reset();
    for (size_t i = 0; i < amelia.frames.size(); i += 512)
        codec.decode(amelia.frames.data() + i, nullptr);
    for (size_t f = 0; f < frames.size() / 512; ++f)
        codec.decode(frames.data() + f * 512, speech.data() + f * 1920);
    engine::audio::write_wav(fixtures / "native.wav", 24000, 1, speech);
    const auto similarity = cosine(speech.data(), reference_pcm.data(), speech.size());
    std::cout << "forced_waveform_cosine=" << similarity << std::endl;
    if (!(similarity > .995))
        return 1;
    std::cout << "native_vs_exact=" << native_error << " upstream_vs_exact=" << reference_error << "\n";
    std::cout << "latent_max_abs_error=" << max_error << '\n';
    return max_error < 1e-4 && catalog.as_object().size() == 22 && languages.size() == 9 ? 0 : 1;
}
