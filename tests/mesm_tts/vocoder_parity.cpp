// Checkpoint-dependent native component test for the mesm-tts vocoder.
// Fixtures come from tests/mesm_tts/text_side_reference.py (onnxruntime),
// including the exact uniform-noise stream the reference run consumed.
#include "engine/community_models/mesm_tts/vocoder.h"

#include "engine/framework/core/execution_context.h"

#include "engine/framework/io/json.h"

#include <algorithm>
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
        VocoderInput first_case;
        for (size_t case_index = 0; case_index < cases.size(); ++case_index) {
            const auto & item = cases[case_index];
            const auto id = item.require("id").as_string();
            require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos &&
                seen.insert(id).second, "unsafe or duplicate case ID");
            const auto frames = integer(item.require("frames"));
            const auto & voc = item.require("vocoder").as_object();
            auto fixture = [&](const std::string & key) {
                const auto & meta = voc.at(key).as_object();
                return read(fixtures / meta.at("file").as_string(),
                            static_cast<size_t>(meta.at("count").as_number()));
            };
            const auto head = fixture("sr");     // the head_out flat buffer, [2*frames, 642].
            const auto f0 = fixture("q5");       // 100x scalar1 projection, [2*frames].
            const auto noise = fixture("noise"); // the reference run's uniforms.
            const auto expected = fixture("waveform");
            require(head.size() == static_cast<size_t>(4 * frames) * 321 &&
                    f0.size() == static_cast<size_t>(2 * frames) &&
                    noise.size() == static_cast<size_t>(2) * 75 * (4 * frames + 1) &&
                    expected.size() == static_cast<size_t>(600) * frames,
                    "fixture size mismatch for " + id);
            VocoderInput input;
            input.frames = frames;
            if (case_index == 0) {
                first_case.frames = frames;
                first_case.head = head;
                first_case.f0 = f0;
                first_case.noise = noise;
            }
            input.head = std::move(head);
            input.f0 = std::move(f0);
            input.noise = std::move(noise);

            auto result = vocoder.run(input);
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
            const double tolerance = backend == engine::core::BackendType::Cpu ? 2.0e-4 : 2.0e-3;
            require(max_error <= tolerance, "vocoder parity lost: " + id + " max error " +
                std::to_string(max_error));
            auto changed = input;
            for (auto & sample : changed.noise) sample = 1.0F - sample;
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
        // Regression (vocoder graph reuse): ggml frees an input's buffer for
        // reuse after its last use, so consecutive runs at the same frame
        // count must restage every folded constant. A repeated run must be
        // bit-identical to the first; before the fix the second run read
        // gather indices clobbered by the first compute.
        {
            VocoderInput first = first_case;
            VocoderInput second = first_case;
            const VocoderResult a = vocoder.run(std::move(first));
            const VocoderResult b = vocoder.run(std::move(second));
            require(a.waveform == b.waveform, "reused-graph rerun diverged: staged constants were not refreshed");
            std::cerr << "reuse: frames=" << a.frames << " bit-identical ok\n";
        }
        const auto text = json::stringify(Value::make_object({{"cases", Value::make_array(std::move(reports))}}));
        std::ofstream report(output / "report.json");
        report << text;
        require(bool(report), "cannot write report");
        std::cout << "mesm_tts vocoder parity: " << cases.size() << " cases passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
}