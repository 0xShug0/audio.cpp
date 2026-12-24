// Build against neuphonic/neutts runtime 4041ce56, independently of audio.cpp.
#include "minitts/minidec.h"
#include "minitts/minitts.h"
#include "minitts/voice_encoder.h"
#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char ** argv) {
    if (argc != 4 || std::string(argv[3]) != "--log")
        return 2;
    const std::filesystem::path weights = argv[1], output = argv[2];
    std::filesystem::create_directories(output);
    minitts::Model model(neurun::GgufFile::from_file((weights / "neutts-backbone-q8_0.gguf").string()));
    minitts::Generator gen(model, 1);
    minitts::Decoder decoder(neurun::GgufFile::from_file((weights / "neutts-decoder-q8_0.gguf").string()));
    neurun::Compute compute(4);
    {
        minitts::VoiceEncoder encoder(
            neurun::GgufFile::from_file((weights / "neutts-voice-encoder-q8_0.gguf").string()));
        const auto path = output / "reference.pcm";
        std::vector<float> samples(std::filesystem::file_size(path) / sizeof(float));
        if (!std::ifstream(path, std::ios::binary)
                 .read(reinterpret_cast<char *>(samples.data()), samples.size() * sizeof(float)))
            return 1;
        const auto encoded = encoder.encode(compute, samples.data(), samples.size());
        const int count = encoded.size() / 512;
        minitts::Decoder::State state;
        decoder.reset(state);
        std::vector<float> latent(encoded.size()), wav(count * decoder.samples_per_frame());
        decoder.latent_in(compute, encoded.data(), count, nullptr, latent.data());
        decoder.decode_cpu(compute, state, latent.data(), count, wav.data(), 4);
        std::ofstream(output / "reconstructed.pcm", std::ios::binary)
            .write(reinterpret_cast<const char *>(wav.data()), wav.size() * sizeof(float));
        std::ofstream(output / "encoder.f32", std::ios::binary)
            .write(reinterpret_cast<const char *>(encoded.data()), encoded.size() * sizeof(float));
    }
    for (const auto & file : std::filesystem::directory_iterator(weights / "voices")) {
        if (file.path().extension() != ".mtv")
            continue;
        const auto voice = minitts::load_voice(file.path().string());
        std::vector<float> x(voice.frames * model.hp.xdim), y(voice.y.size());
        gen.x_of_y(voice.y.data(), voice.frames, x.data());
        gen.output_y(x.data(), voice.frames, y.data());
        std::vector<float> latent(y.size());
        decoder.latent_in(compute, y.data(), voice.frames, nullptr, latent.data());
        std::vector<double> z, exact;
        decoder.latent_in_exact(y.data(), voice.frames, z, exact);
        std::ofstream out(output / (file.path().stem().string() + ".f32"), std::ios::binary);
        for (const auto * values : {&x, &y, &latent})
            out.write(reinterpret_cast<const char *>(values->data()), values->size() * sizeof(float));
        out.write(reinterpret_cast<const char *>(exact.data()), exact.size() * sizeof(double));
        minitts::Decoder::State state;
        decoder.reset(state);
        decoder.warm_up(compute, state, latent.data(), voice.frames, 4);
        std::ofstream cache(output / (file.path().stem().string() + ".kv"), std::ios::binary);
        for (size_t i = 0; i < state.k.size(); ++i)
            for (const auto * data : {&state.k[i], &state.v[i]})
                cache.write(reinterpret_cast<const char *>(data->data()), data->size() * sizeof(float));
        if (file.path().stem() == "amelia") {
            auto speaker = voice;
            speaker.x = x;
            gen.prepare(speaker);
            const std::string text = "The morning train arrived beside the river.";
            auto prompt = minitts::make_prompt(
                model, "en", minitts::whitespace_units("It is part of the National Underground Railroad Network"), text,
                minitts::whitespace_units(text));
            minitts::NativeDraws draws(42);
            const auto result = gen.generate(prompt, speaker, draws, true);
            std::ofstream gap(output / "gap.f32", std::ios::binary);
            for (const auto * zvec : {&result.ref_gap.zc, &result.ref_gap.zv})
                gap.write(reinterpret_cast<const char *>(zvec->data()), zvec->size() * sizeof(float));
            minitts::NativeDraws replay(42);
            std::ofstream flow(output / "flow.f32", std::ios::binary);
            std::vector<float> noise(96);
            for (int i = 0; i < result.pause_frames; ++i)
                replay.eps(i, noise.data(), 96);
            for (const auto & event : result.trace) {
                replay.eps(0, noise.data(), 96);
                if (event.cls != minitts::FRAME)
                    continue;
                for (float & e : noise)
                    e *= static_cast<float>(std::sqrt(model.settings.temp));
                for (const auto * data : {&event.zg, static_cast<const std::vector<float> *>(&noise), &event.x})
                    flow.write(reinterpret_cast<const char *>(data->data()), data->size() * sizeof(float));
            }
            std::ofstream tokens(output / "prompt.txt");
            for (auto t : prompt.text)
                tokens << t << ' ';
            tokens << "\n";
            for (auto t : result.stream)
                tokens << t << ' ';
            tokens << "\n";
            std::ofstream ar(output / "generated.f32", std::ios::binary);
            ar.write(reinterpret_cast<const char *>(result.x.data()), result.x.size() * sizeof(float));
            std::vector<float> generated(result.frames * 512), normalized(generated.size());
            gen.output_y(result.x.data(), result.frames, generated.data());
            decoder.latent_in(compute, voice.y.data(), voice.frames, nullptr, latent.data());
            decoder.reset(state);
            decoder.warm_up(compute, state, latent.data(), voice.frames, 4);
            decoder.latent_in(compute, generated.data(), result.frames, nullptr, normalized.data());
            std::vector<float> samples(result.frames * decoder.samples_per_frame());
            decoder.decode_frames(compute, state, normalized.data(), result.frames, samples.data(), 4);
            std::ofstream audio(output / "generated.pcm", std::ios::binary);
            audio.write(reinterpret_cast<const char *>(samples.data()), samples.size() * sizeof(float));
            std::cout << "generated_frames=" << result.frames << " eos=" << result.eos << std::endl;
            decoder.latent_in(compute, y.data(), voice.frames, nullptr, latent.data());
        }
        decoder.reset(state);
        std::vector<float> pcm(voice.frames * decoder.samples_per_frame());
        decoder.decode_cpu(compute, state, latent.data(), voice.frames, pcm.data(), 4);
        std::ofstream wav(output / (file.path().stem().string() + ".pcm"), std::ios::binary);
        wav.write(reinterpret_cast<const char *>(pcm.data()), pcm.size() * sizeof(float));
        out.close();
        if (!out)
            return 1;
        std::cout << file.path().stem() << " frames=" << voice.frames << '\n';
    }
}
