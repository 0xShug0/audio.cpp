// Checkpoint-dependent native component test for the mesm-tts decoder trunk + head.
// Fixtures come from tests/mesm_tts/text_side_reference.py (onnxruntime).
#include "engine/community_models/mesm_tts/decoder.h"

#include "engine/framework/io/json.h"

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

double tolerance(const std::string & trace) {
    if (trace == "front" || trace == "scalar0" || trace == "scalar1") return 2.0e-4;
    if (trace == "up") return 1.0e-3;
    if (trace == "init" || trace == "up64") return 2.0e-3;
    if (trace.rfind("block", 0) == 0) return 4.0e-3;
    return 8.0e-3;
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
            DecoderInput input;
            input.frames = frames;
            // v2g: the decoder builds the frame expansion from per-token durations.
            if (const auto * durations = item.find("durations")) {
                for (const auto & duration : durations->as_array())
                    input.durations.push_back(integer(duration));
            }
            const auto & traces = item.require("traces").as_object();
            // Sizes come from the manifest: the hidden width varies with the variant.
            input.features = read(fixtures / traces.at("features").require("file").as_string(),
                                  static_cast<size_t>(traces.at("features").require("count").as_number()));
            input.hidden = read(fixtures / traces.at("hidden").require("file").as_string(),
                                static_cast<size_t>(traces.at("hidden").require("count").as_number()));
            const auto result = decoder.run(input);
            require(result.frames == frames, "frame mismatch");
            Value::Array trace_reports;
            // Fixed pipeline order keeps the reported failure at the earliest diverging stage.
            static const std::vector<std::string> kDecoderTraces{
                "front", "up", "scalar0", "scalar1", "init", "block0", "block1", "block2",
                "up64", "head_in", "head0", "head1", "head2", "head3", "head_out"};
            for (const auto & trace : kDecoderTraces) {
                const auto entry = traces.find(trace);
                if (entry == traces.end()) continue;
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
        std::cout << "mesm_tts decoder parity: " << cases.size() << " cases passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "FAILED: " << error.what() << "\n";
        return 1;
    }
}