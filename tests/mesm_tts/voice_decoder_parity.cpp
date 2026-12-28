// Parity test for the mesm-tts Phonon decoder (front scalars, position
// encoding, content path, decoder WaveNet stack, trunk and head). Fixtures
// come from tests/mesm_tts/voice_reference.py (onnxruntime, clean graph).
#include "engine/community_models/mesm_tts/decoder.h"

#include "engine/framework/io/json.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace json = engine::io::json;
using json::Value;
using namespace engine::community_models::mesm_tts;

namespace {

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<float> read(const fs::path & path, size_t count) {
    const auto size = fs::file_size(path);
    require(size == count * sizeof(float), "fixture size does not match its count");
    std::vector<float> values(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(size));
    require(bool(in), "cannot read fixture");
    return values;
}

int64_t integer(const Value & value) {
    const double n = value.as_number();
    require(std::isfinite(n) && n == std::floor(n) && n >= -1000000 && n <= 1000000, "invalid integer");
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
        const fs::path fixtures = fs::u8path(argv[2]), output = fs::u8path(argv[3]);
        require(!fs::exists(output), "choose a fresh native output directory");
        fs::create_directories(output);
        auto model = load_assets(fs::u8path(argv[1]));
        engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 1});
        Decoder decoder(*model, execution);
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
            const auto & traces = item.require("traces").as_object();
            DecoderInput input;
            input.frames = frames;
            // Phonon features are the token-level pre-projection norm output.
            const auto & features = traces.at("proj_ln");
            input.features = read(fixtures / features.require("file").as_string(),
                                  static_cast<size_t>(features.require("count").as_number()));
            const auto & hidden = traces.at("hidden");
            input.hidden = read(fixtures / hidden.require("file").as_string(),
                                static_cast<size_t>(hidden.require("count").as_number()));
            const auto & hidden_pre = traces.at("hidden_pre");
            input.hidden_pre = read(fixtures / hidden_pre.require("file").as_string(),
                                    static_cast<size_t>(hidden_pre.require("count").as_number()));
            const auto & timing = traces.at("timing");
            input.timing = read(fixtures / timing.require("file").as_string(),
                                static_cast<size_t>(timing.require("count").as_number()));
            for (const auto & index : item.require("frame_index").as_array())
                input.frame_index.push_back(static_cast<int32_t>(integer(index)));
            const auto result = decoder.run(input);
            Value::Array outputs;
            const auto check = [&](const Value & meta, const std::string & name, const std::vector<float> & actual,
                                   double tolerance) {
                const auto count = actual.size();
                require(count && meta.require("count").as_i64() == static_cast<int64_t>(count),
                        "size mismatch: " + name);
                const auto expected = read(fixtures / meta.require("file").as_string(), count);
                require(expected.size() == count, "fixture size mismatch: " + name);
                double max_error = 0.0;
                for (size_t i = 0; i < count; ++i) {
                    const double error = std::fabs(static_cast<double>(expected[i]) - actual[i]);
                    require(std::isfinite(error), "nonfinite output: " + name);
                    max_error = std::max(max_error, error);
                }
                require(max_error <= tolerance, name + " max error " + std::to_string(max_error));
                outputs.push_back(Value::make_object({{"name", string(name)}, {"max_abs_error", number(max_error)}}));
            };
            require(result.frames == frames, "frame mismatch");
            check(traces.at("head_out"), "head", result.head, 2.0e-3);
            check(traces.at("head_scalar"), "head_scalar", result.head_scalar, 2.0e-3);
            check(traces.at("trunk_out"), "trunk", result.trunk, 2.0e-4);
            check(traces.at("energy"), "energy", result.energy, 2.0e-4);
            const auto builds = decoder.graph_builds();
            const auto replay = decoder.run(input);
            require(decoder.graph_builds() == builds, "identical decoder input rebuilt its graph");
            require(replay.frames == result.frames && replay.head == result.head && replay.f0 == result.f0 &&
                    replay.head_scalar == result.head_scalar && replay.energy == result.energy && replay.trunk == result.trunk, "replay changed output");
            reports.push_back(Value::make_object({{"id", string(id)},
                {"frames", number(static_cast<double>(result.frames))},
                {"graph_builds", number(static_cast<double>(decoder.graph_builds()))},
                {"outputs", Value::make_array(std::move(outputs))}}));
            std::cerr << id << ": frames=" << result.frames << " ok\n";
        }
        const auto text = json::stringify(Value::make_object({
            {"cases", Value::make_array(std::move(reports))},
            {"graph_builds", number(static_cast<double>(decoder.graph_builds()))}}));
        std::ofstream report(output / "report.json");
        report << text;
        require(bool(report), "cannot write report");
        std::cout << "mesm_tts Phonon decoder front parity: " << cases.size() << " cases passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
}