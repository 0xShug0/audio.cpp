// Checkpoint-dependent native component runner. ONNX/Python are not linked.
#include "engine/community_models/chotu_tts/encoder.h"
#include "engine/framework/io/json.h"
#include "engine/framework/io/sha256.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>

namespace fs = std::filesystem;
namespace json = engine::io::json;
using json::Value;
using namespace engine::community_models::chotu_tts;

namespace {
Value number(double v) { return Value::make_number(v); }
Value string(const std::string & v) { return Value::make_string(v); }
void require(bool ok, const char * message) { if (!ok) throw std::runtime_error(message); }
void write(const fs::path & path, const void * bytes, size_t count) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(bytes), static_cast<std::streamsize>(count));
    require(bool(out), "cannot write native artifact");
}
void write_json(const fs::path & path, const Value & value) {
    const auto text = json::stringify(value);
    write(path, text.data(), text.size());
}
std::vector<float> read(const fs::path & path, size_t count) {
    require(fs::file_size(path) == count * sizeof(float), "invalid native input byte count");
    std::vector<float> result(count);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char *>(result.data()), static_cast<std::streamsize>(count * sizeof(float)));
    require(bool(in), "cannot read native input");
    return result;
}
int64_t integer(const Value & value) {
    const double n = value.as_number();
    require(std::isfinite(n) && n == std::floor(n) && n >= -10000000 && n <= 10000000, "invalid integer");
    return static_cast<int64_t>(n);
}
void inventory(const engine::assets::TensorSource & source, const fs::path & output) {
    Value::Array tensors;
    for (const auto & meta : source.tensors()) {
        const auto tensor = source.require_tensor_data(meta.name);
        engine::io::Sha256 hash;
        hash.update(std::string_view(reinterpret_cast<const char *>(tensor.bytes.data()), tensor.bytes.size()));
        Value::Array shape;
        for (auto dim : meta.shape) shape.push_back(number(static_cast<double>(dim)));
        tensors.push_back(Value::make_object({{"name", string(meta.name)}, {"dtype", string(meta.dtype)},
            {"shape", Value::make_array(std::move(shape))}, {"sha256", string(hash.hex())}}));
    }
    write_json(output / "inventory.json", Value::make_array(std::move(tensors)));
}
int reject_invalid_inputs(Encoder & encoder, const EncoderInput & good) {
    std::vector<EncoderInput> invalid(9, good);
    invalid[0].ids.clear();
    invalid[1].ids[0] = 179;
    invalid[2].voice.pop_back();
    invalid[3].kv.pop_back();
    invalid[4].position = -1;
    invalid[5].commit = 0;
    invalid[6].commit = static_cast<int64_t>(good.ids.size()) + 1;
    invalid[7].voice[0] = std::numeric_limits<float>::quiet_NaN();
    invalid[8].kv[0] = std::numeric_limits<float>::infinity();
    for (const auto & input : invalid) {
        bool rejected = false;
        try { (void)encoder.run(input); }
        catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "native encoder accepted malformed input");
    }
    return static_cast<int>(invalid.size());
}
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "Usage: chotu_encoder_parity WEIGHTS.gguf FIXTURE_DIRECTORY OUTPUT_DIRECTORY\n";
        return 2;
    }
    try {
        const fs::path fixtures = fs::u8path(argv[2]), output = fs::u8path(argv[3]);
        require(!fs::exists(output), "choose a fresh native output directory");
        fs::create_directories(output);
        auto source = engine::assets::open_tensor_source(fs::u8path(argv[1]));
        inventory(*source, output);
        engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 1});
        Encoder encoder(*source, execution);
        const auto manifest = json::parse_file(fixtures / "cases.json");
        const auto & cases = manifest.require("cases").as_array();
        require(!cases.empty(), "empty fixture manifest");
        Value::Array reports;
        std::set<std::string> seen;
        EncoderResult previous;
        int rejected_inputs = 0;
        for (const auto & item : cases) {
            const auto id = item.require("id").as_string();
            require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos &&
                seen.insert(id).second, "unsafe or duplicate case ID");
            EncoderInput input;
            for (const auto & n : item.require("ids").as_array()) input.ids.push_back(static_cast<int32_t>(integer(n)));
            input.position = integer(item.require("position"));
            input.commit = integer(item.require("commit"));
            input.voice = read(fixtures / (id + ".voice.f32"), 224);
            input.kv = read(fixtures / (id + ".kv.f32"), 4 * 2 * 4 * 60 * 24);
            if (item.require("continuation").as_bool()) {
                require(!previous.tensors.empty() && previous.position == input.position, "invalid streaming continuation");
                input.kv = previous.tensors.at("new_kv"); // Exercise native state propagation.
            }
            if (item.require("reset_graph").as_bool()) encoder.reset();
            const auto result = encoder.run(input);
            if (reports.empty()) rejected_inputs = reject_invalid_inputs(encoder, input);
            // Same inputs on the same prepared graph must be deterministic.
            const auto replay = encoder.run(input);
            require(result.tensors == replay.tensors && result.position == replay.position &&
                result.durations == replay.durations && result.committed_frames == replay.committed_frames,
                "graph replay changed output");
            for (const auto & tensor : result.tensors)
                write(output / (id + "." + tensor.first + ".f32"), tensor.second.data(), tensor.second.size() * sizeof(float));
            write(output / (id + ".durations.i64"), result.durations.data(), result.durations.size() * sizeof(int64_t));
            reports.push_back(Value::make_object({{"id", string(id)}, {"position", number(result.position)},
                {"committed_frames", number(result.committed_frames)},
                {"graph_builds", number(static_cast<double>(encoder.graph_builds()))}}));
            previous = result;
        }
        write_json(output / "native.json", Value::make_object({{"cases", Value::make_array(std::move(reports))},
            {"rejected_inputs", number(rejected_inputs)}}));
        std::cout << "Native encoder cases: " << cases.size() << "; prepared graphs: " << encoder.graph_builds() << '\n';
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
