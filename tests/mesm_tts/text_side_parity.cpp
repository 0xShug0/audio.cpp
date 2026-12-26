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

// Per-stage max-abs-error ceilings. The native graph reorders fp32 reductions
// (LN, matmul accumulation, tap-summed depthwise convolution) relative to
// onnxruntime, so parity is bounded rather than bit-exact.
double tolerance(const std::string & trace) {
    if (trace == "emb_ln" || trace == "in_proj") return 2.0e-4;
    if (trace.rfind("layer", 0) == 0 || trace == "mlp_ln" || trace == "proj_ln") return 1.0e-3;
    if (trace == "mlp_out" || trace == "proj_out" || trace == "dur_proj") return 1.0e-3;
    if (trace.rfind("wnet", 0) == 0 || trace == "lstm_norm" || trace == "dur_sums") return 2.0e-3;
    if (trace == "features" || trace == "hidden") return 4.0e-3;
    throw std::runtime_error("unknown trace " + trace);
}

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
        auto source = engine::assets::open_tensor_source(fs::u8path(argv[1]));
        engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 1});
        TextSide text_side(*source, execution);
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
            for (const auto & trace : result.traces) {
                std::ofstream dump(output / (id + ".native_" + trace.first + ".f32"), std::ios::binary);
                dump.write(reinterpret_cast<const char *>(trace.second.data()),
                           static_cast<std::streamsize>(trace.second.size() * sizeof(float)));
            }
            {
                std::ofstream ddump(output / (id + ".native_durations.i64"), std::ios::binary);
                ddump.write(reinterpret_cast<const char *>(result.durations.data()),
                            static_cast<std::streamsize>(result.durations.size() * sizeof(int64_t)));
            }
            Value::Array trace_reports;
            const auto & traces = item.require("traces").as_object();
            for (const auto & entry : traces) {
                const auto & trace = entry.first;
                // The shared manifest also carries decoder traces this port does not produce.
                static const std::set<std::string> kTextSideTraces{
                    "emb_ln", "in_proj", "layer1_attn", "layer1_out", "layer2_attn", "layer2_out",
                    "layer3_attn", "layer3_out", "mlp_ln", "proj_ln", "mlp_out", "proj_out",
                    "wnet1_out", "wnet2_out", "wnet3_out", "wnet4_out", "lstm_norm", "dur_sums",
                    "dur_proj", "features", "hidden"};
                if (kTextSideTraces.find(trace) == kTextSideTraces.end()) continue;
                const auto & meta = entry.second;
                const auto expected = read(fixtures / meta.require("file").as_string());
                require(expected.size() == static_cast<size_t>(meta.require("count").as_number()), "bad fixture count");
                const auto found = result.traces.find(trace);
                require(found != result.traces.end(), "missing native trace " + trace);
                require(found->second.size() == expected.size(), "trace size mismatch: " + trace);
                double max_error = 0.0, sum_error = 0.0;
                for (size_t i = 0; i < expected.size(); ++i) {
                    const double error = std::fabs(static_cast<double>(expected[i]) - found->second[i]);
                    max_error = std::max(max_error, error);
                    sum_error += error;
                }
                require(std::isfinite(max_error), "nonfinite native trace " + trace);
                require(max_error <= tolerance(trace), "trace parity lost: " + trace + " max error " +
                    std::to_string(max_error));
                trace_reports.push_back(Value::make_object({{"trace", string(trace)},
                    {"max_abs_error", number(max_error)},
                    {"mean_abs_error", number(sum_error / expected.size())}}));
            }
            require(result.frames == integer(item.require("frames")), "frame count mismatch: native " +
                std::to_string(result.frames) + " expected " + std::to_string(integer(item.require("frames"))));
            // Phonon fixtures carry the regulator timing channels as a trace;
            // the native result exposes them as a field.
            if (const auto timing = traces.find("timing"); timing != traces.end() && !result.timing.empty()) {
                const auto & meta = timing->second;
                const auto expected_timing = read(fixtures / meta.require("file").as_string());
                require(expected_timing.size() == result.timing.size(), "timing size mismatch");
                double timing_error = 0.0;
                for (size_t i = 0; i < expected_timing.size(); ++i)
                    timing_error = std::max(timing_error,
                        static_cast<double>(std::fabs(expected_timing[i] - result.timing[i])));
                require(timing_error <= 1.0e-5, "timing parity lost: max error " + std::to_string(timing_error));
            }
            const auto & durations = item.require("durations").as_array();
            require(durations.size() == result.durations.size(), "duration count mismatch");
            for (size_t i = 0; i < durations.size(); ++i)
                require(integer(durations[i]) == result.durations[i], "duration mismatch");
            // The same inputs on the same prepared graphs must be deterministic.
            const auto replay = text_side.run(input);
            require(replay.frames == result.frames && replay.durations == result.durations &&
                replay.features == result.features && replay.hidden == result.hidden, "replay changed output");
            reports.push_back(Value::make_object({{"id", string(id)},
                {"tokens", number(static_cast<double>(input.ids.size()))},
                {"frames", number(static_cast<double>(result.frames))},
                {"graph_builds", number(static_cast<double>(text_side.graph_builds()))},
                {"traces", Value::make_array(std::move(trace_reports))}}));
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