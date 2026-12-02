#include "engine/community_models/gigaedge_tts/sdk/shim.h"

#include <fstream>
#include <iterator>

namespace engine::models::gigaedge_tts::sdk {
namespace {

std::vector<char> read_file(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw ReaderException("cannot open " + path.string());
    }
    return std::vector<char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

}  // namespace

IMovableDataSpanPtr FileMapReader::ReadTransientData(const std::string & file_path) {
    const auto found = files_.find(file_path);
    if (found == files_.end()) {
        if (std::find(models_.begin(), models_.end(), file_path) != models_.end()) {
            return std::make_unique<OwnedSpan>(std::vector<char>{});
        }
        return nullptr;
    }
    return std::make_unique<OwnedSpan>(read_file(found->second));
}

IDataSpanPtr FileMapReader::ReadPersistentData(const std::string & file_path) {
    const auto cached = cache_.find(file_path);
    if (cached != cache_.end()) {
        return cached->second;
    }
    IDataSpanPtr span = ReadTransientData(file_path);
    if (span) {
        cache_[file_path] = span;
    }
    return span;
}

bool FileMapReader::Exists(const std::filesystem::path & path) {
    const auto name = path.generic_string();
    return files_.count(name) != 0 || std::find(models_.begin(), models_.end(), name) != models_.end();
}

InterpreterPtr FileMapReader::MakeModel(const std::string & file_path) {
    if (!factory_ || std::find(models_.begin(), models_.end(), file_path) == models_.end()) {
        return nullptr;
    }
    return factory_(file_path);
}

}  // namespace engine::models::gigaedge_tts::sdk
