#include "parallel_runtime.h"
#include "runtime.h"
#include "server_protocol.h"

#include "engine/framework/debug/trace.h"
#include "engine/framework/io/json.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace srv = minitts::server;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void touch_file(const fs::path & path) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    require(out.good(), "failed to create test file: " + path.string());
}

std::vector<std::string> parse_voices(const srv::HttpResponse & res, const std::string & context) {
    require(res.status == 200, context + ": expected 200, got " + std::to_string(res.status) + ": " + res.body);
    const auto json = engine::io::json::parse(res.body);
    const auto * arr = json.find("voices");
    require(arr != nullptr && arr->is_array(), context + ": missing voices array: " + res.body);
    std::vector<std::string> voices;
    for (const auto & item : arr->as_array()) {
        voices.push_back(item.as_string());
    }
    return voices;
}

srv::HttpRequest get_voices(const std::string & model_id) {
    srv::HttpRequest req;
    req.method = "GET";
    req.path = "/v1/audio/voices";
    if (!model_id.empty()) {
        req.query = "model=" + model_id;
    }
    return req;
}

}  // namespace

namespace minitts::server {

class ServerRuntimeTestAccess {
public:
    static void register_model(
        ServerState & state,
        const std::string & id,
        const fs::path & path,
        const std::vector<std::string> & preset_names = {}) {
        ServerModelConfig cfg;
        cfg.id = id;
        cfg.family = "pocket_tts";
        cfg.task = "tts";
        cfg.mode = "offline";
        cfg.path = path;
        auto model = state.make_model(std::move(cfg));
        for (const auto & name : preset_names) {
            model->voice_presets.emplace(name, RuntimeVoicePreset{});
        }
        state.model_index_.emplace(model->config.id, state.models_.size());
        state.models_.push_back(std::move(model));
    }

    static void register_model(
        ParallelServerState & state,
        const std::string & id,
        const fs::path & path,
        const std::vector<std::string> & preset_names = {}) {
        ServerModelConfig cfg;
        cfg.id = id;
        cfg.family = "pocket_tts";
        cfg.task = "tts";
        cfg.mode = "offline";
        cfg.path = path;
        auto model = state.make_model(std::move(cfg));
        for (const auto & name : preset_names) {
            model->voice_presets.emplace(name, RuntimeVoicePreset{});
        }
        state.model_index_.emplace(model->registered_id, state.models_.size());
        state.models_.push_back(std::move(model));
    }
};

}  // namespace minitts::server

namespace {

template <typename StateT>
void verify_runtime(const std::string & label, const fs::path & root) {
    const fs::path dir_model = root / "dir_model";
    touch_file(dir_model / "embeddings" / "alba.safetensors");
    touch_file(dir_model / "embeddings" / "cosette.safetensors");
    touch_file(dir_model / "embeddings" / "ignore.txt");

    const fs::path file_model = root / "file_model" / "weights.bin";
    touch_file(file_model);
    touch_file(root / "file_model" / "embeddings" / "nova.safetensors");
    touch_file(root / "file_model" / "embeddings" / "vera.safetensors");
    touch_file(root / "file_model" / "embeddings" / "readme.md");

    const fs::path empty_file_model = root / "no_voices" / "weights.bin";
    touch_file(empty_file_model);

    const fs::path voice_dir = root / "voice_dir";
    touch_file(voice_dir / "shared_wav.wav");
    touch_file(voice_dir / "nova.wav");

    srv::ServerConfig config;
    config.backend = engine::core::BackendType::Cpu;
    config.ui_enabled = false;
    config.voice_dir = voice_dir;

    StateT state(config, root);
    srv::ServerRuntimeTestAccess::register_model(state, "dir-model", dir_model);
    srv::ServerRuntimeTestAccess::register_model(state, "file-model", file_model, {"preset_a", "vera"});
    srv::ServerRuntimeTestAccess::register_model(state, "empty-model", empty_file_model);

    // 1. Directory-path model discovers embeddings/*.safetensors + voice_dir/*.wav.
    {
        const auto voices = parse_voices(state.handle(get_voices("dir-model")), label + " dir-model");
        const std::vector<std::string> expected{"alba", "cosette", "nova", "shared_wav"};
        require(voices == expected, label + ": unexpected dir-model voices");
    }

    // 2. File-path model resolves embeddings/ from parent_path(), merges presets + voice_dir, deduplicates & sorts.
    {
        const auto voices = parse_voices(state.handle(get_voices("file-model")), label + " file-model");
        const std::vector<std::string> expected{"nova", "preset_a", "shared_wav", "vera"};
        require(voices == expected, label + ": unexpected file-model voices");
    }

    // 3. File-path model without embeddings/ returns only voice_dir entries cleanly.
    {
        const auto voices = parse_voices(state.handle(get_voices("empty-model")), label + " empty-model");
        const std::vector<std::string> expected{"nova", "shared_wav"};
        require(voices == expected, label + ": unexpected empty-model voices");
    }
}

}  // namespace

int main() {
    engine::debug::configure_logging({false});
    const auto root = fs::temp_directory_path() /
        ("audiocpp-server-voices-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        fs::create_directories(root);

        // Direct unit tests for resolve_model_embeddings_dir.
        const fs::path dir_path = root / "helper_dir";
        fs::create_directories(dir_path);
        require(srv::resolve_model_embeddings_dir(dir_path) == dir_path / "embeddings",
                "directory path should join embeddings directly");

        const fs::path file_path = root / "helper_file" / "model.bin";
        touch_file(file_path);
        require(srv::resolve_model_embeddings_dir(file_path) == file_path.parent_path() / "embeddings",
                "regular file path should resolve embeddings from parent_path()");

        const fs::path missing_path = root / "does_not_exist";
        require(srv::resolve_model_embeddings_dir(missing_path) == missing_path / "embeddings",
                "non-existent path should fall back to path / embeddings");

        verify_runtime<srv::ServerState>("legacy", root / "legacy");
        verify_runtime<srv::ParallelServerState>("parallel", root / "parallel");

        std::error_code ec;
        fs::remove_all(root, ec);
        std::cout << "server_voices_test: all assertions passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::error_code ec;
        fs::remove_all(root, ec);
        std::cerr << "server_voices_test failed: " << ex.what() << "\n";
        return 1;
    }
}
