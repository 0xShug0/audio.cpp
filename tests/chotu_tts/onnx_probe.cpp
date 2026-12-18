// Experimental C++ ONNX reference, not a GGML port or registered model family.
// Shares the repository JSON, WAV, Unicode and English eSpeak frontend helpers.
#include "engine/framework/io/json.h"
#include "engine/framework/io/sha256.h"
#include "engine/framework/audio/wav_writer.h"
#include "engine/framework/text/codepoints.h"
#include "engine/models/kokoro_tts/g2p_multilingual.h"
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

namespace json = engine::io::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
json::Value number(double x) { return json::Value::make_number(x); }
json::Value string(const std::string & x) { return json::Value::make_string(x); }
void require(bool ok, const std::string & msg) { if (!ok) throw std::runtime_error(msg); }

void write_bytes(const fs::path & path, const void * data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
    require(bool(out), "Cannot write " + path.u8string());
}
void write_json(const fs::path & path, const json::Value & value) {
    const auto text = json::stringify(value);
    write_bytes(path, text.data(), text.size());
}
std::string file_hash(const fs::path & path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "Cannot read " + path.u8string());
    engine::io::Sha256 hash;
    char buffer[65536];
    while (input.read(buffer, sizeof(buffer)) || input.gcount()) {
        hash.update(std::string_view(buffer, static_cast<size_t>(input.gcount())));
    }
    require(input.eof(), "Failed reading " + path.u8string());
    return hash.hex();
}
std::string ids_hash(const std::vector<int64_t> & ids) {
    // Decimal ID lines avoid host endianness and JSON formatting differences.
    engine::io::Sha256 hash;
    for (auto id : ids) hash.update(std::to_string(id) + "\n");
    return hash.hex();
}
double peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS memory{};
    require(GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)), "Cannot read process memory");
    return memory.PeakWorkingSetSize / 1e6;
#else
    return 0; // Not measured on this platform; do not interpret as zero usage.
#endif
}

struct StateInfo {
    std::string name;
    std::vector<int64_t> shape;
    ONNXTensorElementDataType type;
    size_t output_index;
};
size_t element_size(ONNXTensorElementDataType type) {
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return sizeof(float);
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) return sizeof(int64_t);
    throw std::runtime_error("Unsupported state dtype");
}
struct Result {
    std::vector<float> audio;
    std::vector<Ort::Value> states;
    std::vector<size_t> chunk_samples;
    double inference_ms = 0, request_ms = 0, ttfa_ms = 0;
};

class Chotu {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "chotu-reference"};
    Ort::Session session{nullptr};
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<std::string> input_names, output_names;
    std::vector<const char *> inputs, outputs;
public:
    std::vector<StateInfo> state_info;
    double load_ms;
    Chotu(const fs::path & path, int threads) {
        auto start = Clock::now();
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, path.c_str(), options);
        for (size_t i = 0; i < session.GetInputCount(); ++i)
            input_names.emplace_back(session.GetInputNameAllocated(i, allocator).get());
        for (size_t i = 0; i < session.GetOutputCount(); ++i)
            output_names.emplace_back(session.GetOutputNameAllocated(i, allocator).get());
        require(input_names.size() == 12 && output_names.size() == 10, "Unexpected Chotu IO count");
        require(input_names[0] == "phoneme_chunk" && input_names[1] == "voice_vec" && input_names[2] == "commit_len" && output_names[0] == "audio_chunk", "Unexpected Chotu fixed IO schema");
        for (size_t i = 3; i < input_names.size(); ++i) {
            const auto type_info = session.GetInputTypeInfo(i);
            const auto info = type_info.GetTensorTypeAndShapeInfo();
            auto shape = info.GetShape();
            require(std::all_of(shape.begin(), shape.end(), [](int64_t d) { return d > 0; }), "State dimensions must be static");
            const auto found = std::find(output_names.begin(), output_names.end(), "new_" + input_names[i]);
            require(found != output_names.end(), "Missing state output for " + input_names[i]);
            const auto type = info.GetElementType();
            element_size(type);
            state_info.push_back({input_names[i], shape, type, static_cast<size_t>(found - output_names.begin())});
        }
        for (auto & n : input_names) inputs.push_back(n.c_str());
        for (auto & n : output_names) outputs.push_back(n.c_str());
        load_ms = ms(start);
    }
    Result generate(const std::vector<int64_t> & ids, const std::vector<float> & voice, int chunk, int halo) {
        require(ids.size() >= 2 && ids.front() == 0 && ids.back() == 0, "IDs must include BOS/EOS=0");
        require(std::all_of(ids.begin(), ids.end(), [](int64_t id) { return id >= 0 && id < 179; }), "Invalid phoneme id");
        require(voice.size() == 224, "Voice must contain exactly 224 floats");
        Result result;
        const auto start = Clock::now();
        for (const auto & spec : state_info) {
            auto value = Ort::Value::CreateTensor(allocator, spec.shape.data(), spec.shape.size(), spec.type);
            const auto count = value.GetTensorTypeAndShapeInfo().GetElementCount();
            std::memset(value.GetTensorMutableRawData(), 0, count * element_size(spec.type));
            result.states.push_back(std::move(value));
        }
        for (size_t pos = 0; pos < ids.size(); pos += chunk) {
            int64_t commit = std::min<size_t>(chunk, ids.size() - pos);
            const int64_t len = std::min<size_t>(commit + halo, ids.size() - pos);
            const int64_t id_shape[] = {1, len}, voice_shape[] = {1, 224}, commit_shape[] = {1};
            std::vector<Ort::Value> feed;
            feed.reserve(input_names.size());
            feed.push_back(Ort::Value::CreateTensor<int64_t>(memory, const_cast<int64_t *>(ids.data() + pos), len, id_shape, 2));
            feed.push_back(Ort::Value::CreateTensor<float>(memory, const_cast<float *>(voice.data()), voice.size(), voice_shape, 2));
            feed.push_back(Ort::Value::CreateTensor<int64_t>(memory, &commit, 1, commit_shape, 1));
            for (auto & state : result.states) feed.push_back(std::move(state));
            const auto tick = Clock::now();
            auto out = session.Run(Ort::RunOptions{nullptr}, inputs.data(), feed.data(), feed.size(), outputs.data(), outputs.size());
            result.inference_ms += ms(tick);
            const auto info = out[0].GetTensorTypeAndShapeInfo();
            require(info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "Audio must be float32");
            const auto count = info.GetElementCount();
            if (count && result.audio.empty()) result.ttfa_ms = ms(start);
            const auto * samples = out[0].GetTensorData<float>();
            if (count) result.audio.insert(result.audio.end(), samples, samples + count);
            result.chunk_samples.push_back(count);
            for (size_t i = 0; i < state_info.size(); ++i) {
                auto & value = out[state_info[i].output_index];
                const auto state_meta = value.GetTensorTypeAndShapeInfo();
                require(state_meta.GetShape() == state_info[i].shape && state_meta.GetElementType() == state_info[i].type, "State shape/type changed: " + state_info[i].name);
                result.states[i] = std::move(value);
            }
        }
        result.request_ms = ms(start);
        require(!result.audio.empty(), "Empty audio");
        require(std::all_of(result.audio.begin(), result.audio.end(), [](float v) { return std::isfinite(v); }), "Non-finite audio");
        return result;
    }
};

std::vector<float> read_voice(const fs::path & path) {
    require(fs::file_size(path) == 224 * sizeof(float), "Invalid voice file size");
    std::vector<float> voice(224);
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char *>(voice.data()), voice.size() * sizeof(float));
    require(bool(input) && std::all_of(voice.begin(), voice.end(), [](float v) { return std::isfinite(v); }), "Invalid voice file");
    return voice;
}
json::Value stats(const Result & r) {
    return json::Value::make_object({{"inference_ms", number(r.inference_ms)}, {"request_ms", number(r.request_ms)}, {"ttfa_ms", number(r.ttfa_ms)}, {"audio_s", number(r.audio.size()/24000.0)}});
}

int main(int argc, char ** argv) try {
    std::map<std::string, std::string> args;
    const std::vector<std::string> keys{"--model", "--voice", "--cases", "--text", "--vocab", "--out-dir", "--repeats", "--threads", "--chunk-size", "--lookahead", "--british"};
    for (int i = 1; i < argc; i += 2) {
        require(i + 1 < argc && std::find(keys.begin(), keys.end(), argv[i]) != keys.end(), "Usage: chotu_ort_probe --model FILE --voice FILE --out-dir DIR [--cases JSON | --text TEXT --vocab JSON] [--repeats 5] [--threads 1] [--chunk-size 8] [--lookahead 8] [--british 0|1]");
        require(args.emplace(argv[i], argv[i+1]).second, "Duplicate argument");
    }
    for (const auto * key : {"--model", "--voice", "--out-dir"}) require(args.count(key), std::string("Missing ") + key);
    require(args.count("--cases") != args.count("--text"), "Choose exactly one of --cases and --text");
    auto integer = [&](const char * name, int fallback) {
        if (!args.count(name)) return fallback;
        size_t used = 0;
        const auto value = std::stoi(args.at(name), &used);
        require(used == args.at(name).size(), std::string("Invalid integer: ") + name);
        return value;
    };
    const int repeats = integer("--repeats", 5), threads = integer("--threads", 1), chunk = integer("--chunk-size", 8), halo = integer("--lookahead", 8);
    require(repeats > 0 && repeats <= 100 && threads > 0 && threads <= 128 && chunk > 0 && chunk <= 64 && halo >= 0 && halo <= 64, "Invalid benchmark settings");
    const int british = integer("--british", 0);
    require(british == 0 || british == 1, "--british must be 0 or 1");
    const fs::path model = fs::u8path(args.at("--model")), voice_path = fs::u8path(args.at("--voice")), out_dir = fs::u8path(args.at("--out-dir"));
    fs::create_directories(out_dir);
    // A failed new run must not leave a previous successful report reusable.
    fs::remove(out_dir / "cpp.json");
    const auto model_hash = file_hash(model), voice_hash = file_hash(voice_path);
    Chotu chotu(model, threads);
    const auto voice = read_voice(voice_path);
    json::Value::Array cases;
    double frontend_ms = 0;
    if (args.count("--cases")) cases = json::parse_file(fs::u8path(args.at("--cases"))).require("cases").as_array();
    else {
        require(args.count("--vocab"), "--text needs --vocab");
        const auto vocab = json::parse_file(fs::u8path(args.at("--vocab")));
        const auto start = Clock::now();
        engine::models::kokoro_tts::MultilingualG2P g2p(model.parent_path());
        const auto phones = g2p.phonemize(args.at("--text"), british ? "b" : "a");
        json::Value::Array ids{number(0)};
        for (char32_t cp : engine::text::utf8_to_utf32(phones)) {
            const auto key = engine::text::utf32_to_utf8(std::u32string(1, cp));
            const auto * id = vocab.find(key);
            require(id != nullptr, "Frontend produced unknown phoneme: " + key);
            ids.push_back(number(id->as_i64()));
        }
        require(ids.size() > 1, "Text produced no phonemes");
        ids.push_back(number(0));
        frontend_ms = ms(start);
        cases.push_back(json::Value::make_object({{"id", string("native_text")}, {"text", string(args.at("--text"))}, {"phonemes", string(phones)}, {"ids", json::Value::make_array(ids)}}));
        write_json(out_dir / "native_cases.json", json::Value::make_object({{"cases", json::Value::make_array(cases)}}));
    }
    require(!cases.empty(), "Empty case list");
    json::Value::Array reports;
    bool warmed = false;
    json::Value cold;
    std::set<std::string> seen;
    for (const auto & item : cases) {
        const auto name = item.require("id").as_string();
        require(!name.empty() && name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos, "Unsafe case id");
        require(seen.insert(name).second, "Duplicate case id: " + name);
        std::vector<int64_t> ids;
        for (const auto & value : item.require("ids").as_array()) {
            const auto v = value.as_number();
            require(std::isfinite(v) && v >= 0 && v < 179 && std::floor(v) == v, "Invalid phoneme id");
            ids.push_back(static_cast<int64_t>(v));
        }
        if (!warmed) { cold = stats(chotu.generate(ids, voice, chunk, halo)); warmed = true; }
        json::Value::Array runs, chunks, state_manifest;
        std::vector<float> first_audio;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            auto result = chotu.generate(ids, voice, chunk, halo);
            runs.push_back(stats(result));
            if (repeat != 0) {
                require(result.audio == first_audio, "Repeated request changed output after state reset: " + name);
                continue;
            }
            first_audio = result.audio;
            write_bytes(out_dir / (name + ".f32"), result.audio.data(), result.audio.size() * sizeof(float));
            engine::audio::write_pcm16_wav(out_dir / (name + ".wav"), 24000, 1, result.audio);
            for (auto count : result.chunk_samples) chunks.push_back(number(count));
            for (size_t i = 0; i < chotu.state_info.size(); ++i) {
                const auto & state = result.states[i];
                const auto & spec = chotu.state_info[i];
                const auto filename = name + "_" + spec.name + ".bin";
                const auto size = state.GetTensorTypeAndShapeInfo().GetElementCount() * element_size(spec.type);
                write_bytes(out_dir / filename, state.GetTensorRawData(), size);
                json::Value::Array shape;
                for (auto dim : spec.shape) shape.push_back(number(dim));
                state_manifest.push_back(json::Value::make_object({{"name", string(spec.name)}, {"file", string(filename)}, {"shape", json::Value::make_array(shape)}, {"dtype", string(spec.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? "float32" : "int64")}}));
            }
        }
        reports.push_back(json::Value::make_object({{"id", string(name)}, {"ids_sha256", string(ids_hash(ids))}, {"runs", json::Value::make_array(runs)}, {"chunk_samples", json::Value::make_array(chunks)}, {"states", json::Value::make_array(state_manifest)}}));
        std::cout << name << " done (" << ids.size() << " phonemes)\n";
    }
    const auto peak = peak_rss_mb();
    write_json(out_dir / "cpp.json", json::Value::make_object({{"runtime", string(OrtGetApiBase()->GetVersionString())}, {"sha256", string(model_hash)}, {"voice_sha256", string(voice_hash)}, {"model", string(model.u8string())}, {"voice", string(voice_path.u8string())}, {"threads", number(threads)}, {"chunk_size", number(chunk)}, {"lookahead", number(halo)}, {"load_ms", number(chotu.load_ms)}, {"frontend_ms", number(frontend_ms)}, {"peak_rss_mb", peak > 0 ? number(peak) : json::Value::make_null()}, {"cold_request", cold}, {"cases", json::Value::make_array(reports)}}));
    std::cout << "peak_rss_mb=" << peak_rss_mb() << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << "chotu_ort_probe: " << e.what() << '\n';
    return 1;
}
