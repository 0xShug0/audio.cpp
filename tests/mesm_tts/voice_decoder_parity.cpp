// Parity test for the mesm-tts Phonon decoder front (scalars, position
// encoding, content path, decoder WaveNet stack). Fixtures come from
// tests/mesm_tts/voice_reference.py (onnxruntime, clean graph). The trunk and
// head land with the next increment; this test validates the front's traces.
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

// Per-stage max-abs-error ceilings; the native graphs reorder fp32 reductions
// relative to onnxruntime, so parity is bounded rather than bit-exact.
double tolerance(const std::string & trace) {
    if (trace == "pos_enc") return 1.0e-3;  // closed-form; sin/cos argument reduction differs
    if (trace == "head_out" || trace == "head_scalar") return 2.0e-3;
    if (trace == "trunk_out" || trace == "energy") return 2.0e-4;
    return 2.0e-4; // front/content/wnet stages: measured <= 4e-5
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
        Decoder decoder(*source, execution);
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
            require(result.frames == frames, "frame mismatch");
            for (const auto & [name, values] : result.traces) {
                const auto dump = output / (id + ".all_" + name + ".native.f32");
                std::ofstream stream(dump, std::ios::binary);
                stream.write(reinterpret_cast<const char *>(values.data()),
                             static_cast<std::streamsize>(values.size() * sizeof(float)));
            }
            Value::Array trace_reports;
            // Fixed pipeline order keeps the reported failure at the earliest diverging stage.
            static const std::vector<std::string> kFrontTraces{
                "front_scalars", "front_folded", "pos_enc", "content_proj",
                "content_concat", "content_lstm", "dec_wnet", "trunk_out",
                "head_out", "head_scalar", "energy"};
            for (const auto & trace : kFrontTraces) {
                const auto entry = traces.find(trace);
                require(entry != traces.end(), "fixture missing trace " + trace);
                const auto & meta = entry->second;
                const auto expected = read(fixtures / meta.require("file").as_string(),
                                           static_cast<size_t>(meta.require("count").as_number()));
                const auto found = result.traces.find(trace);
                require(found != result.traces.end(), "missing native trace " + trace);
                {
                    const auto dump = output / (id + "_" + trace + ".native.f32");
                    std::ofstream stream(dump, std::ios::binary);
                    stream.write(reinterpret_cast<const char *>(found->second.data()),
                                 static_cast<std::streamsize>(found->second.size() * sizeof(float)));
                }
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
            const auto replay = decoder.run(input);
            require(replay.frames == result.frames && replay.head == result.head, "replay changed output");
            reports.push_back(Value::make_object({{"id", string(id)},
                {"frames", number(static_cast<double>(result.frames))},
                {"graph_builds", number(static_cast<double>(decoder.graph_builds()))},
                {"traces", Value::make_array(std::move(trace_reports))}}));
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