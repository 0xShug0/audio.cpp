// Native component test for the mesm-tts Phonon vocoder. Fixtures come from
// tests/mesm_tts/voice_voc_reference.py (onnxruntime, noise-patched graph): the
// decoder boundary tensors (head_out, head.scalar_proj, energy, trunk_out), the
// four Gaussian noise streams the reference run consumed, and the waveform.
// The native run replays the identical boundary + noise, so the only difference
// is the ggml kernels' fp arithmetic; this isolates the vocoder from the
// decoder (whose traces voice_decoder_parity validates).
#include "engine/community_models/mesm_tts/vocoder.h"

#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"

#include "engine/framework/debug/trace.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>

namespace fs = std::filesystem;
namespace json = engine::io::json;
using json::Value;
using namespace engine::community_models::mesm_tts;

namespace {

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<float> read(const fs::path & path, size_t count) {
    require(fs::file_size(path) == count * sizeof(float), "invalid fixture size: " + path.string());
    std::vector<float> values(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
    require(bool(in), "cannot read fixture");
    return values;
}

int64_t integer(const Value & value) {
    const double n = value.as_number();
    require(std::isfinite(n) && n == std::floor(n) && n >= 0 && n <= 100000, "invalid integer");
    return static_cast<int64_t>(n);
}

Value number(double v) { return Value::make_number(v); }
Value string(const std::string & v) { return Value::make_string(v); }

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " WEIGHTS.gguf FIXTURE_DIRECTORY OUTPUT_DIRECTORY\n";
        return 2;
    }
    try {
        engine::debug::configure_logging({true, std::nullopt});
        const fs::path fixtures = fs::u8path(argv[2]), output = fs::u8path(argv[3]);
        require(!fs::exists(output), "choose a fresh native output directory");
        fs::create_directories(output);
        auto model = load_assets(fs::u8path(argv[1]));
        // MESM_VOC_BACKEND selects the execution backend (cpu by default), so
        // the same parity run can validate any accelerated backend.
        std::string cpu_impl;
        auto backend = engine::core::BackendType::Cpu;
        if (const char * env = std::getenv("MESM_VOC_BACKEND")) {
            const std::string name(env);
            if (name == "vulkan") backend = engine::core::BackendType::Vulkan;
            else if (name == "cuda") backend = engine::core::BackendType::Cuda;
            else if (name == "metal") backend = engine::core::BackendType::Metal;
            else if (name == "optimized_v1") cpu_impl = name;
            else if (name != "cpu") throw std::runtime_error("unknown MESM_VOC_BACKEND: " + name);
        }
        engine::core::ExecutionContext execution({backend, 0, 6, cpu_impl});
        Vocoder vocoder(*model, execution);
        const auto manifest = json::parse_file(fixtures / "cases.json");
        const auto & cases = manifest.require("cases").as_array();
        require(!cases.empty(), "empty fixture manifest");
        Value::Array reports;
        std::set<std::string> seen;
        for (const auto & item : cases) {
            const auto id = item.require("id").as_string();
            require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos &&
                seen.insert(id).second, "unsafe or duplicate case ID");
            const auto frames = integer(item.require("frames"));
            const auto & voc = item.require("tensors").as_object();
            auto fixture = [&](const std::string & key) {
                const auto & meta = voc.at(key).as_object();
                return read(fixtures / meta.at("file").as_string(),
                            static_cast<size_t>(meta.at("count").as_number()));
            };
            const auto head = fixture("head");
            const auto head_scalar = fixture("head_scalar");
            const auto energy = fixture("energy");
            const auto trunk = fixture("trunk");
            const auto noise_content = fixture("noise_content");
            const auto noise_sample = fixture("noise_sample");
            const auto noise_band76 = fixture("noise_band76");
            const auto noise_band75 = fixture("noise_band75");
            const auto expected = fixture("waveform");
            const int64_t stft = 4 * frames + 1;
            require(head.size() == static_cast<size_t>(2 * frames) * 962 &&
                    head_scalar.size() == static_cast<size_t>(2 * frames) * 96 &&
                    energy.size() == static_cast<size_t>(2 * frames) &&
                    trunk.size() == static_cast<size_t>(128) * 2 * frames &&
                    noise_content.size() == static_cast<size_t>(2) * 2 * 38 * (8 * frames + 1) &&
                    noise_sample.size() == static_cast<size_t>(600) * frames &&
                    noise_band76.size() == static_cast<size_t>(2) * 76 * stft &&
                    noise_band75.size() == static_cast<size_t>(2) * 75 * stft &&
                    expected.size() == static_cast<size_t>(600) * frames,
                    "fixture size mismatch for " + id);
            VocoderInput input;
            input.frames = frames;
            input.head = std::move(head);
            input.head_scalar = std::move(head_scalar);
            input.energy = std::move(energy);
            input.trunk = std::move(trunk);
            input.noise_content = std::move(noise_content);
            input.noise_sample = std::move(noise_sample);
            input.noise_band76 = std::move(noise_band76);
            input.noise_band75 = std::move(noise_band75);

            const auto result = vocoder.run(input);
            require(result.frames == frames, "frame mismatch");
            require(result.waveform.size() == expected.size(), "waveform size mismatch");
            double max_error = 0.0, sum_error = 0.0;
            for (size_t i = 0; i < expected.size(); ++i) {
                if (!std::isfinite(result.waveform[i]) || !std::isfinite(expected[i]))
                    throw std::runtime_error("nonfinite waveform in " + id);
                const double error = std::fabs(static_cast<double>(expected[i]) - result.waveform[i]);
                max_error = std::max(max_error, error);
                sum_error += error;
            }
            require(std::isfinite(max_error), "nonfinite native waveform");
            // Accelerated backends reassociate the f32 reductions, so their
            // kernels land a different (still ~1e-6 relative) distance from
            // the ORT fixtures than the CPU kernels do.
            const double tolerance = backend == engine::core::BackendType::Cpu ? 2.0e-5 : 2.0e-3;
            require(max_error <= tolerance, "vocoder parity lost: " + id + " max error " +
                std::to_string(max_error));
            auto changed = input;
            for (auto & sample : changed.noise_content) sample = -sample;
            const auto reused = vocoder.run(changed);
            require(reused.waveform != result.waveform, "changed noise was ignored");
            {
                Vocoder fresh(*model, execution);
                require(reused.waveform == fresh.run(changed).waveform, "same-shape B differs from fresh B");
            }
            require(vocoder.run(input).waveform == result.waveform, "return to A after B changed output");
            reports.push_back(Value::make_object({
                {"id", string(id)},
                {"frames", number(static_cast<double>(result.frames))},
                {"max_abs_error", number(max_error)},
                {"mean_abs_error", number(sum_error / expected.size())}}));
            std::cerr << id << ": frames=" << result.frames << " max_err=" << max_error << " ok\n";
        }
        const auto text = json::stringify(Value::make_object({{"cases", Value::make_array(std::move(reports))}}));
        std::ofstream report(output / "report.json");
        report << text;
        require(bool(report), "cannot write report");
        std::cout << "mesm_tts Phonon vocoder parity: " << cases.size() << " cases passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
}