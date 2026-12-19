#include "engine/framework/text/pronunciation/mecab_reader.h"

#include "engine/framework/io/dynamic_library.h"
#include "engine/framework/text/codepoints.h"

#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace engine::text {
namespace {

// Prefix of MeCab's C node ABI. The tagger owns the list until its next parse.
struct Node {
    Node * prev;
    Node * next;
    Node * enext;
    Node * bnext;
    void * rpath;
    void * lpath;
    const char * surface;
    const char * feature;
    unsigned int id;
    unsigned short length, rlength, rcAttr, lcAttr, posid;
    unsigned char char_type, stat;
};

std::string_view field(std::string_view features, size_t index) {
    for (size_t i = 0; i < index; ++i) {
        const auto comma = features.find(',');
        if (comma == std::string_view::npos) return {};
        features.remove_prefix(comma + 1);
    }
    return features.substr(0, features.find(','));
}

}  // namespace

struct MecabReader::Impl {
    template<class Emit> void parse_nodes(std::string_view input, Emit emit);
    using Library = std::unique_ptr<std::remove_pointer_t<io::DynamicLibraryHandle>, decltype(&io::close_dynamic_library)>;
    using Destroy = void (*)(void *);
    using Parse = const Node * (*)(void *, const char *, size_t);
    Library library{nullptr, io::close_dynamic_library};
    std::unique_ptr<void, Destroy> tagger{nullptr, nullptr};
    Parse parse = nullptr;
    Dictionary dictionary;
    std::mutex mutex;
};

MecabReader::MecabReader() : impl_(std::make_unique<Impl>()) {}
MecabReader::~MecabReader() = default;

std::unique_ptr<MecabReader> MecabReader::try_load(const std::filesystem::path & directory, Dictionary dictionary,
                                                   WindowsLibrarySearch search) {
    auto reader = std::unique_ptr<MecabReader>(new MecabReader);
    auto & state = *reader->impl_;
    state.dictionary = dictionary;
    const char * path = std::getenv("AUDIOCPP_MECAB_LIBRARY");
#ifdef _WIN32
    if (search == WindowsLibrarySearch::SystemDefault) {
        state.library.reset(io::open_dynamic_library(std::string(path && *path ? path : "libmecab.dll")));
    } else {
        std::filesystem::path dll;
        if (path && *path) {
            dll = std::filesystem::u8path(path);
        } else {
            std::wstring exe(32768, L'\0');
            const auto n = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
            if (!n || n >= exe.size()) throw std::runtime_error("Cannot locate the audio.cpp executable");
            exe.resize(n);
            dll = std::filesystem::path(exe).parent_path() / "libmecab.dll";
        }
        state.library.reset(LoadLibraryExW(dll.c_str(), nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
    }
#else
    (void) search;
    state.library.reset(path && *path ? io::open_dynamic_library(std::string(path))
                                     : io::open_dynamic_library({"libmecab.so.2", "libmecab.dylib"}));
#endif
    if (!state.library) return nullptr;
    const auto symbol = [&](const char * name) {
        auto * address = io::dynamic_library_symbol(state.library.get(), name);
        if (!address) throw std::runtime_error(std::string("Missing MeCab symbol: ") + name);
        return address;
    };
    auto create = reinterpret_cast<void * (*)(int, char **)>(symbol("mecab_new"));
    auto destroy = reinterpret_cast<Impl::Destroy>(symbol("mecab_destroy"));
    state.parse = reinterpret_cast<Impl::Parse>(symbol("mecab_sparse_tonode2"));
    std::vector<std::string> args{"mecab", "-r", (directory / "dicrc").u8string(), "-d", directory.u8string()};
    std::vector<char *> argv;
    for (auto & arg : args) argv.push_back(arg.data());
    state.tagger = decltype(state.tagger)(create(static_cast<int>(argv.size()), argv.data()), destroy);
    if (!state.tagger) throw std::runtime_error("Cannot load MeCab dictionary: " + directory.u8string());
    return reader;
}

template<class Emit>
void MecabReader::Impl::parse_nodes(std::string_view input, Emit emit) {
    if (input.empty()) return;
    std::lock_guard<std::mutex> lock(mutex);
    auto * node = parse(tagger.get(), input.data(), input.size());
    if (!node) throw std::runtime_error("MeCab tokenization failed");
    size_t pos = 0;
    for (; node; node = node->next) {
        if (node->stat >= 2) continue;
        const std::string_view surface(node->surface, node->length);
        const auto offset = input.find(surface, pos);
        if (offset == std::string_view::npos) throw std::runtime_error("MeCab returned a word outside its input");
        pos = offset + surface.size();
        emit(node, surface, offset);
    }
}

std::vector<JapaneseToken> MecabReader::analyze(std::string_view input, bool unknown_base_form) const {
    if (impl_->dictionary != Dictionary::Ipadic) throw std::logic_error("Japanese analysis requires IPADIC");
    std::vector<JapaneseToken> tokens;
    impl_->parse_nodes(input, [&](const Node * node, std::string_view surface, size_t offset) {
        std::string_view fields(node->feature);
        if (node->stat == 1) {
            size_t pos = 0;
            for (int i = 0; i < 4; ++i) {
                pos = fields.find(',', pos);
                if (pos == fields.npos) break;
                ++pos;
            }
            if (pos != fields.npos) fields = fields.substr(0, pos - 1);
        }
        tokens.push_back(JapaneseToken::from_ipadic(surface, offset, fields, node->stat == 1, false, unknown_base_form));
    });
    return tokens;
}

std::vector<MecabReader::Token> MecabReader::read(std::string_view input) const {
    std::vector<Token> tokens;
    impl_->parse_nodes(input, [&](const Node * node, std::string_view surface, size_t offset) {
        std::string_view pronunciation;
        if (impl_->dictionary == Dictionary::Unidic) {
            pronunciation = field(node->feature, 9);
            if (pronunciation.empty()) pronunciation = field(node->feature, 17);
            if (pronunciation.empty()) pronunciation = surface;
        } else if (node->stat == 0) {
            pronunciation = field(node->feature, 7);
        }
        if (pronunciation == "*") pronunciation = {};
        auto reading = utf8_to_utf32(pronunciation);
        for (auto & cp : reading) if (katakana_with_hiragana_offset.contains(cp)) cp -= 0x60;
        tokens.push_back({std::string(surface), std::move(reading), offset, node->char_type, node->stat == 1});
    });
    return tokens;
}

}  // namespace engine::text
