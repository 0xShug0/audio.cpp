// Checkpoint-dependent native component runner. ONNX/Python are not linked.
#include "engine/community_models/chotu_tts/encoder.h"
#ifdef CHOTU_DECODER_PROBE
#include "engine/community_models/chotu_tts/decoder.h"
#endif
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
#ifdef CHOTU_DECODER_PROBE
int reject_decoder_inputs(Decoder & decoder, const DecoderInput & good) {
    std::vector<DecoderInput> invalid(11, good);
    invalid[0].durations.clear();
    invalid[1].durations[0] = 0;
    invalid[2].durations[0] = 91;
    invalid[3].hidden.pop_back();
    invalid[4].voice.pop_back();
    invalid[5].kv.pop_back();
    invalid[6].position = -1;
    invalid[7].commit = 0;
    invalid[8].commit = static_cast<int64_t>(good.durations.size()) + 1;
    invalid[9].hidden[0] = std::numeric_limits<float>::quiet_NaN();
    invalid[10].durations.assign(24, 90);
    invalid[10].hidden.assign(24 * 96, 0.0F); // Valid shapes, excessive expanded frame count.
    for (const auto & input : invalid) {
        bool rejected = false;
        try { (void)decoder.run(input); }
        catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "native decoder accepted malformed input");
    }
    return static_cast<int>(invalid.size());
}
void decoder_cases(const engine::assets::TensorSource & source, const fs::path & fixtures, const fs::path & output) {
    engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 1});
    Encoder encoder(source, execution);
    Decoder decoder(source, execution);
    const auto manifest = json::parse_file(fixtures / "cases.json");
    const auto & cases = manifest.require("cases").as_array();
    require(!cases.empty(), "empty decoder fixture manifest");
    Value::Array reports;
    std::set<std::string> seen;
    EncoderResult previous_encoder;
    DecoderResult previous_decoder;
    int rejected_inputs = 0;
    for (const auto & item : cases) {
        const auto id = item.require("id").as_string();
        require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos &&
            seen.insert(id).second, "unsafe or duplicate case ID");
        DecoderInput input;
        for (const auto & n : item.require("durations").as_array()) input.durations.push_back(integer(n));
        input.position = integer(item.require("position"));
        input.commit = integer(item.require("commit"));
        input.voice = read(fixtures / (id + ".voice.f32"), 224);
        input.hidden = read(fixtures / (id + ".hidden.f32"), input.durations.size() * 96);
        input.kv = read(fixtures / (id + ".kv.f32"), 4 * 2 * 4 * 122 * 40);
        const bool continuation = item.require("continuation").as_bool();
        const bool chain = item.require("chain").as_bool();
        if (continuation) {
            require(!previous_decoder.tensors.empty() && previous_decoder.position == input.position, "invalid decoder continuation");
            input.kv = previous_decoder.tensors.at("new_kv");
        }
        const bool reset = item.require("reset_graph").as_bool();
        if (reset) { encoder.reset(); decoder.reset(); }
        if (chain) {
            EncoderInput encoded;
            for (const auto & n : item.require("ids").as_array()) encoded.ids.push_back(static_cast<int32_t>(integer(n)));
            encoded.voice = input.voice;
            encoded.commit = input.commit;
            encoded.position = integer(item.require("encoder_position"));
            encoded.kv = read(fixtures / (id + ".encoder_input_kv.f32"), 4 * 2 * 4 * 60 * 24);
            if (continuation) {
                require(!previous_encoder.tensors.empty() && previous_encoder.position == encoded.position, "invalid encoder continuation");
                encoded.kv = previous_encoder.tensors.at("new_kv");
            }
            previous_encoder = encoder.run(encoded);
            input.hidden = previous_encoder.tensors.at("output");
            input.durations = previous_encoder.durations;
        }
        auto result = decoder.run(input);
        if (reports.empty()) rejected_inputs = reject_decoder_inputs(decoder, input);
        const auto replay = decoder.run(input);
        require(result.tensors == replay.tensors && result.frames == replay.frames &&
            result.position == replay.position && result.committed_frames == replay.committed_frames, "decoder replay changed output");
        if (chain) {
            result.tensors["encoder_output"] = input.hidden;
            result.tensors["encoder_kv"] = previous_encoder.tensors.at("new_kv");
        }
        for (const auto & tensor : result.tensors)
            write(output / (id + "." + tensor.first + ".f32"), tensor.second.data(), tensor.second.size() * sizeof(float));
        write(output / (id + ".durations.i64"), input.durations.data(), input.durations.size() * sizeof(int64_t));
        reports.push_back(Value::make_object({{"id", string(id)}, {"position", number(result.position)},
            {"frames", number(result.frames)}, {"committed_frames", number(result.committed_frames)},
            {"graph_builds", number(static_cast<double>(decoder.graph_builds()))}}));
        previous_decoder = std::move(result);
    }
    write_json(output / "native.json", Value::make_object({{"cases", Value::make_array(std::move(reports))},
        {"rejected_inputs", number(rejected_inputs)}}));
    std::cout << "Native decoder/predictor cases: " << cases.size() << "; prepared graphs: " << decoder.graph_builds() << '\n';
}
#endif
}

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
        inventory(*source, output);
#ifdef CHOTU_DECODER_PROBE
        decoder_cases(*source, fixtures, output);
#else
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
#endif
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
