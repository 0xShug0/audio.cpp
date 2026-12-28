// Checkpoint-dependent native component test for the mesm-tts text side.
// Fixtures come from tests/mesm_tts/text_side_reference.py (onnxruntime).
#include "engine/community_models/mesm_tts/text_side.h"

#include "engine/framework/io/json.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>

namespace fs = std::filesystem;
namespace json = engine::io::json;
using json::Value;
using namespace engine::community_models::mesm_tts;

namespace {

void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

std::vector<float> read(const fs::path & path) {
    const auto size = fs::file_size(path);
    require(size % sizeof(float) == 0, "fixture is not a whole number of floats");
    std::vector<float> values(size / sizeof(float));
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
        TextSide text_side(*model, execution);
        const auto manifest = json::parse_file(fixtures / "cases.json");
        const auto & cases = manifest.require("cases").as_array();
        require(!cases.empty(), "empty fixture manifest");
        Value::Array reports;
        std::set<std::string> seen;
        int rejected_inputs = 0;
        for (const auto & item : cases) {
            const auto id = item.require("id").as_string();
            require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos &&
                seen.insert(id).second, "unsafe or duplicate case ID");
            TextSideInput input;
            for (const auto & n : item.require("ids").as_array()) input.ids.push_back(static_cast<int32_t>(integer(n)));
            if (reports.empty()) {
                // Malformed requests must be rejected before any compute.
                std::vector<TextSideInput> invalid(4, input);
                invalid[0].ids.clear();
                invalid[1].ids[0] = 178;
                invalid[2].speed = 0.0F;
                invalid[3].speed = -1.0F;
                for (const auto & bad : invalid) {
                    bool rejected = false;
                    try { (void)text_side.run(bad); }
                    catch (const std::invalid_argument &) { rejected = true; }
                    require(rejected, "native text side accepted malformed input");
                }
                rejected_inputs = 4;
            }
            auto result = text_side.run(input);
            Value::Array outputs;
            const auto check = [&](const Value & meta, const std::string & name, const std::vector<float> & actual,
                                   double tolerance) {
                const auto count = actual.size();
                require(count && meta.require("count").as_i64() == static_cast<int64_t>(count),
                        "size mismatch: " + name);
                const auto expected = read(fixtures / meta.require("file").as_string());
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
            const auto & traces = item.require("traces").as_object();
            const bool phonon = model->architecture == Architecture::Phonon;
            check(traces.at(phonon ? "proj_ln" : "features"), "features", result.features, phonon ? 1.0e-3 : 4.0e-3);
            check(traces.at("hidden"), "hidden", result.hidden, 4.0e-3);
            if (phonon) {
                check(traces.at("hidden_pre"), "hidden_pre", result.hidden_pre, 4.0e-3);
                check(traces.at("timing"), "timing", result.timing, 1.0e-5);
                const auto & indices = item.require("frame_index").as_array();
                require(indices.size() == result.frame_index.size(), "frame index count mismatch");
                for (size_t i = 0; i < indices.size(); ++i)
                    require(integer(indices[i]) == result.frame_index[i], "frame index mismatch");
            }
            require(result.frames == integer(item.require("frames")), "frame count mismatch");
            const auto & durations = item.require("durations").as_array();
            require(durations.size() == result.durations.size(), "duration count mismatch");
            for (size_t i = 0; i < durations.size(); ++i)
                require(integer(durations[i]) == result.durations[i], "duration mismatch");
            // The same inputs on the same prepared graphs must be deterministic.
            const auto builds = text_side.graph_builds();
            const auto replay = text_side.run(input);
            require(builds == text_side.graph_builds(), "identical text rebuilt its graphs");
            require(replay.frames == result.frames && replay.durations == result.durations &&
                replay.features == result.features && replay.hidden == result.hidden, "replay changed output");
            text_side.reset();
            const auto restored = text_side.run(input);
            require(restored.durations == result.durations && restored.features == result.features &&
                    restored.hidden == result.hidden, "reset changed text output");
            reports.push_back(Value::make_object({{"id", string(id)},
                {"tokens", number(static_cast<double>(input.ids.size()))},
                {"frames", number(static_cast<double>(result.frames))},
                {"graph_builds", number(static_cast<double>(text_side.graph_builds()))},
                {"outputs", Value::make_array(std::move(outputs))}}));
            std::cerr << id << ": tokens=" << input.ids.size() << " frames=" << result.frames << " ok\n";
        }
        const auto text = json::stringify(Value::make_object({
            {"cases", Value::make_array(std::move(reports))},
            {"graph_builds", number(static_cast<double>(text_side.graph_builds()))},
            {"rejected_inputs", number(rejected_inputs)}}));
        std::ofstream report(output / "report.json");
        report << text;
        require(bool(report), "cannot write report");
        std::cout << "mesm_tts text side parity: " << cases.size() << " cases passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
}