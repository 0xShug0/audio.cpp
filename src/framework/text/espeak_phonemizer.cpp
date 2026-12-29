#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/espeak_data.h"
#include "engine/framework/io/dynamic_library.h"

#include "engine/framework/text/codepoints.h"

#include "pronunciation/contextual_phones.h"
#include "engine/framework/runtime/errors.h"

#include <algorithm>
#include <iterator>
#include <sstream>
#include <unordered_map>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef AUDIOCPP_STATIC_ESPEAK
#include <espeak-ng/speak_lib.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif !defined(_WIN32)
#include <unistd.h>
#endif
#endif

namespace engine::audio {
namespace {
#ifdef AUDIOCPP_STATIC_ESPEAK
std::filesystem::path executable_directory() {
#ifdef _WIN32
    std::vector<wchar_t> buffer(32768);
    const auto length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length && length < buffer.size()) return std::filesystem::path(std::wstring(buffer.data(), length)).parent_path();
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> buffer(size);
    if (_NSGetExecutablePath(buffer.data(), &size) == 0)
        return std::filesystem::weakly_canonical(buffer.data()).parent_path();
#else
    std::vector<char> buffer(4096);
    for (;;) {
        const auto size = readlink("/proc/self/exe", buffer.data(), buffer.size());
        if (size < 0) break;
        if (static_cast<size_t>(size) < buffer.size())
            return std::filesystem::path(std::string(buffer.data(), size)).parent_path();
        buffer.resize(buffer.size() * 2);
    }
#endif
    throw std::runtime_error("Cannot locate executable for eSpeak-ng data; specify the model's espeak_data_path option");
}
#endif
struct Runtime {
    io::DynamicLibraryHandle library = nullptr;
    int (*initialize)(int, int, const char *, int) = nullptr;
    int (*voice)(const char *) = nullptr;
    const char * (*phonemes)(const void **, int, int) = nullptr;
    int (*terminate)() = nullptr;
    bool initialized = false;
    std::filesystem::path library_path, data_path;
    // Candidate list the active voice was selected from; empty when none is.
    std::vector<std::string> selected_voices;

    ~Runtime() {
        if (initialized) terminate();
        io::close_dynamic_library(library);
    }
    void open(const std::filesystem::path & path, const std::filesystem::path & data) {
        library_path = path;
        data_path = data;
#ifdef AUDIOCPP_STATIC_ESPEAK
        if (path.empty()) {
            initialize = [](int output, int size, const char * root, int options) {
                return espeak_Initialize(static_cast<espeak_AUDIO_OUTPUT>(output), size, root, options);
            };
            voice = [](const char * name) { return static_cast<int>(espeak_SetVoiceByName(name)); };
            phonemes = espeak_TextToPhonemes;
            terminate = [] { return static_cast<int>(espeak_Terminate()); };
        } else {
#endif
        if (!path.empty()) {
#ifdef _WIN32
            library = LoadLibraryW(path.c_str());
#else
            library = io::open_dynamic_library(path.string());
#endif
        } else {
            library = io::open_dynamic_library({
#ifdef _WIN32
                "espeak-ng.dll", "libespeak-ng.dll",
#elif defined(__APPLE__)
                "/opt/homebrew/lib/libespeak-ng.dylib",
                "/usr/local/lib/libespeak-ng.dylib",
                "libespeak-ng.dylib", "libespeak-ng.1.dylib",
#else
                "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
                "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1",
                "/usr/lib/libespeak-ng.so.1",
                "libespeak-ng.so.1", "libespeak-ng.so",
#endif
            });
        }
        if (!library) throw std::runtime_error("Could not load eSpeak-ng; install the shared library or provide its path");
        initialize = reinterpret_cast<decltype(initialize)>(io::dynamic_library_symbol(library, "espeak_Initialize"));
        voice = reinterpret_cast<decltype(voice)>(io::dynamic_library_symbol(library, "espeak_SetVoiceByName"));
        phonemes = reinterpret_cast<decltype(phonemes)>(io::dynamic_library_symbol(library, "espeak_TextToPhonemes"));
        terminate = reinterpret_cast<decltype(terminate)>(io::dynamic_library_symbol(library, "espeak_Terminate"));
        if (!initialize || !voice || !phonemes || !terminate)
            throw std::runtime_error("eSpeak-ng is missing required symbols");
#ifdef AUDIOCPP_STATIC_ESPEAK
        }
#endif
        // eSpeak appends espeak-ng-data to this path. DONT_EXIT (0x8000)
        // prevents a missing data installation from exiting the host process.
        const auto parent = data.empty() ? std::string() : data.parent_path().u8string();
        initialized = true; // Also clean up a partially initialized library on failure.
        if (initialize(2, 0, parent.empty() ? nullptr : parent.c_str(), 0x8000) <= 0)
            throw std::runtime_error("eSpeak-ng failed to initialize; check its data directory");
    }
};

// eSpeak's translator and output buffer are process-global, not per frontend.
// All configuration changes and copying of output must share the same lock.
struct Service {
    std::mutex mutex;
    std::unique_ptr<Runtime> runtime;
};
Service & service() { static Service instance; return instance; }
}

EspeakPhonemizer::EspeakPhonemizer(std::filesystem::path library,
                                 std::filesystem::path data,
                                 std::vector<std::string> voices)
    : library_(library.empty() ? library : std::filesystem::absolute(library).lexically_normal()),
      data_(data.empty() ? data : std::filesystem::absolute(data).lexically_normal()),
      voices_(std::move(voices)) {
#ifdef AUDIOCPP_STATIC_ESPEAK
    if (library_.empty() && data_.empty()) {
        const auto root = executable_directory();
        data_ = std::filesystem::is_regular_file(root / "espeak-ng-data.bin")
            ? root / "espeak-ng-data.bin"
            : std::filesystem::is_regular_file(root / "espeak-ng-data.gguf")
                ? root / "espeak-ng-data.gguf" : root / "espeak-ng-data";
    }
#endif
    if (data_.extension() == ".bin" || data_.extension() == ".gguf")
        data_ = materialize_espeak_data(data_);
#if !defined(AUDIOCPP_STATIC_ESPEAK) && !defined(_WIN32)
    // Dynamic eSpeak-ng with no explicit data path: probe common install
    // locations (library-relative first, then system share directories) so a
    // stock install works without session options.
    if (data_.empty()) {
        std::vector<std::filesystem::path> data_candidates;
        if (!library_.empty()) {
            const auto lib_dir = library_.parent_path();
            data_candidates.push_back(lib_dir / ".." / "share" / "espeak-ng-data");
            data_candidates.push_back(lib_dir / "espeak-ng-data");
        }
        data_candidates.push_back("/opt/homebrew/share/espeak-ng-data");
        data_candidates.push_back("/usr/local/share/espeak-ng-data");
        data_candidates.push_back("/usr/share/espeak-ng-data");
        for (const auto & candidate : data_candidates)
            if (std::filesystem::is_regular_file(candidate / "phontab")) {
                data_ = candidate.lexically_normal();
                break;
            }
    }
#endif
    if (!data_.empty() && data_.filename().empty()) data_ = data_.parent_path();
    if (!library_.empty() && !std::filesystem::is_regular_file(library_))
        throw std::runtime_error("eSpeak-ng library does not exist: " + library_.string());
    if (!data_.empty() && (data_.filename() != "espeak-ng-data" ||
                          !std::filesystem::is_regular_file(data_ / "phontab")))
        throw std::runtime_error("Expected an espeak-ng-data directory containing phontab: " + data_.string());
    if (voices_.empty()) throw std::invalid_argument("eSpeak-ng requires at least one voice candidate");
    for (const auto & voice : voices_)
        if (voice.empty()) throw std::invalid_argument("eSpeak-ng voice candidates must not be empty");
    phonemize("", 2); // Validate the library, data and voice eagerly.
}

std::string EspeakPhonemizer::phonemize(const std::string & text, int mode,
                                       const std::string & separator) const {
    auto & state = service();
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.runtime || state.runtime->library_path != library_ || state.runtime->data_path != data_) {
        state.runtime.reset();
        auto runtime = std::make_unique<Runtime>();
        runtime->open(library_, data_);
        state.runtime = std::move(runtime);
    }
    auto & runtime = *state.runtime;
    // Selecting a voice reloads it, which costs far more than phonemizing a
    // short clause, so only select when the last caller wanted another one.
    if (runtime.selected_voices != voices_) {
        runtime.selected_voices.clear();
        for (const auto & voice : voices_) {
            if (runtime.voice(voice.c_str()) == 0) { runtime.selected_voices = voices_; break; }
        }
        if (runtime.selected_voices.empty())
            throw std::runtime_error("eSpeak-ng has no voice matching '" + voices_.front() + "'");
    }
    std::string out;
    const void * cursor = text.c_str();
    while (cursor && *static_cast<const char *>(cursor)) {
        const void * previous = cursor;
        const char * clause = runtime.phonemes(&cursor, 1, mode);
        if (!clause) break;
        if (!out.empty()) out += separator;
        out += clause;
        if (cursor == previous) throw std::runtime_error("eSpeak-ng did not advance the input cursor");
    }
    return out;
}

std::string EspeakPhonemizer::phonemize(const std::string & text, const EspeakOptions & options) const {
    // Byte scanning must never classify a UTF-8 continuation byte as whitespace.
    constexpr auto ascii_space = [](unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    std::array<bool, 256> marks{};
    const bool restore_clause_terminators = options.punctuation_mode == EspeakPunctuation::RestoreClauseTerminators;
    constexpr std::string_view ellipsis = u8"\u2026";
    std::vector<engine::text::CodepointSpan> punctuation;
    if (restore_clause_terminators) {
        for (unsigned char c : std::string_view(".,!?;:")) marks[c] = true;
        marks[static_cast<unsigned char>(ellipsis.front())] = true;
    } else {
        punctuation = engine::text::codepoint_spans(options.punctuation);
        for (const auto & mark : punctuation) marks[static_cast<unsigned char>(mark.text.front())] = true;
    }
    const auto mark_width = [&](size_t i) -> size_t {
        const auto c = static_cast<unsigned char>(text[i]);
        if (!marks[c]) return 0;
        if (c < 128) return 1;
        if (restore_clause_terminators) return text.compare(i, ellipsis.size(), ellipsis) == 0 ? ellipsis.size() : 0;
        for (const auto & mark : punctuation)
            if (text.compare(i, mark.text.size(), mark.text) == 0) return mark.text.size();
        return 0;
    };
    if (options.ipa == EspeakIpa::Tied && options.tie > 0xffff)
        throw std::invalid_argument("eSpeak tie must fit in 16 bits");
    const int mode = options.ipa == EspeakIpa::Tied
        ? 2 | (1 << 7) | (static_cast<int>(options.tie) << 8) : 2 | ('_' << 8);
    std::string out;
    out.reserve(text.size());
    bool attach_initial = false;
    const auto append_ipa = [&](const std::string & chunk) {
        const auto raw = phonemize(chunk, mode);
        if (options.spacing == EspeakSpacing::SeparateFollowing && !out.empty() && out.back() != ' ' &&
            !attach_initial) out += ' ';
        const auto start = out.size();
        bool space = false;
        bool boundary = !out.empty();
        for (size_t i = 0; i < raw.size(); ++i) {
            const auto c = static_cast<unsigned char>(raw[i]);
            if (c == '_') {
                boundary = !out.empty();
                continue;
            }
            if (!options.keep_stress && c == 0xcb &&
                (raw.compare(i, 2, u8"\u02c8") == 0 || raw.compare(i, 2, u8"\u02cc") == 0)) {
                ++i; // IPA primary and secondary stress.
                continue;
            }
            if (options.remove_language_flags && c == '(') {
                const auto end = raw.find(')', i + 1);
                if (end != std::string::npos && end > i + 1) {
                    i = end;
                    continue;
                }
            }
            if (ascii_space(c)) {
                space = out.size() > start;
                continue;
            }
            if (space) out += options.word_separator;
            else if (boundary) out += options.phone_separator;
            boundary = false;
            space = false;
            out += raw[i];
        }
    };

    // Emit marked runs in place. Keep ordinary inter-word spaces inside the
    // same eSpeak call so pronunciation retains its sentence context.
    std::string clause;
    size_t begin = 0;
    for (size_t i = 0; i < text.size();) {
        const auto width = mark_width(i);
        if (!width) {
            ++i;
            continue;
        }
        if (restore_clause_terminators) {
            // Treat a mark run as a boundary only before whitespace or at the end of the input.
            size_t end = i + width;
            while (end < text.size()) {
                const auto next = mark_width(end);
                if (!next) break;
                end += next;
            }
            if (end < text.size()) {
                const auto byte = static_cast<unsigned char>(text[end]);
                const auto cp = byte < 128 ? byte : engine::text::first_codepoint(std::string_view(text).substr(end));
                if (!engine::text::is_unicode_whitespace(cp) || cp == 0xa0 || cp == 0x202f) {
                    i = end;
                    continue;
                }
            }
            if (i > begin) append_ipa(clause.assign(text, begin, i - begin));
            const char mark = text[i];
            if (width == 1 && (mark != '.' || end == i + 1)) out += mark;
            if (mark == ',' || mark == ':' || mark == ';') out += ' ';
            begin = i = end;
            continue;
        }
        size_t first = i;
        while (first > begin && ascii_space(text[first - 1])) --first;
        if (first > begin) append_ipa(text.substr(begin, first - begin));
        if (!options.phone_separator.empty()) {
            if (!out.empty()) out += options.phone_separator;
            out.append(text, i, width);
            i += width;
            while (i < text.size() && ascii_space(text[i])) ++i;
            begin = i;
            continue;
        }
        attach_initial = i == 0 && options.attached_initial_marks.find(std::string_view(text).substr(i, width))
            != std::string_view::npos;
        i += width;
        while (i < text.size()) {
            if (ascii_space(text[i])) ++i;
            else if (const auto next = mark_width(i)) {
                attach_initial = false;
                i += next;
            }
            else break;
        }
        out.append(text, first, i - first);
        begin = i;
    }
    if (begin == 0) append_ipa(text);
    else if (begin < text.size()) append_ipa(text.substr(begin));
    if (!restore_clause_terminators) {
        while (!out.empty() && ascii_space(out.back())) out.pop_back();
    }
    return out;
}

std::string syllabic_to_schwa(std::string ipa) {
    if (ipa.find(u8"\u0329") == std::string::npos) return ipa;
    auto symbols = text::utf8_to_utf32(ipa);
    size_t written = 0;
    for (const auto cp : symbols) {
        if (cp != U'\u0329') {
            symbols[written++] = cp;
        } else if (written && !text::is_extended_whitespace(symbols[written - 1])) {
            const auto consonant = symbols[written - 1];
            symbols[written - 1] = U'\u1d4a';
            symbols[written++] = consonant;
        }
    }
    symbols.resize(written);
    return text::utf32_to_utf8(symbols);
}

namespace {
using Phones = std::vector<std::string>;
using Groups = std::vector<Phones>;
constexpr std::u32string_view vowels = U"aeiouyɑɐɒæəɘɚɛɜɝɞɨɪɔøœɶʉʊʌɯɤʏ";

// eSpeak's language voices sometimes emit mnemonic spellings rather than IPA.
std::string clean_espeak_phone(std::string phone) {
    std::string stress;
    while (phone.rfind("ˈ", 0) == 0 || phone.rfind("ˌ", 0) == 0) {
        stress = phone.substr(0, 2);
        phone.erase(0, 2);
    }
    static const std::unordered_map<std::string, std::string> mnemonics{
        {"S", "ʃ"}, {"Z", "ʒ"}, {"N", "ŋ"}, {"X", "χ"}, {"A", "ɑ"},
        {"tS", "tʃ"}, {"dZ", "dʒ"}, {"oe", "ø"}, {"r.", "ɽ"},
        {"u\"", "ʉ"}, {"u\"ː", "ʉː"}, {"ʦ", "ts"}};
    if (const auto found = mnemonics.find(phone); found != mnemonics.end()) return stress + found->second;
    if (!phone.empty() && std::all_of(phone.begin(), phone.end(), text::is_ascii_digit)) return {};
    auto symbols = text::decode_codepoints(phone);
    if (!symbols.empty() && symbols.back() == '-') symbols.pop_back();
    const bool vowel = !symbols.empty() && vowels.find(symbols.front()) != vowels.npos;
    std::vector<uint32_t> ipa;
    for (auto c : symbols) {
        if (c == '`') { if (!vowel) ipa.push_back(U'ʼ'); }
        else ipa.push_back(c == '#' ? 0x0325 : c == '^' ? U'ʲ' : c == '[' ? 0x032A :
                           c == ':' ? U'ː' : c == '?' ? U'ʔ' : c == '+' ? U'˦' : c);
    }
    return ipa.empty() ? std::string{} : stress + text::encode_codepoints(ipa);
}

Groups read_groups(const EspeakPhonemizer & reader, const std::string & value) {
    EspeakOptions options{};
    options.phone_separator = "|";
    std::istringstream input(reader.phonemize(value, options));
    Groups groups;
    for (std::string word; input >> word;) {
        Phones phones;
        std::istringstream parts(word);
        for (std::string phone; std::getline(parts, phone, '|');) {
            auto clean = clean_espeak_phone(std::move(phone));
            if (!clean.empty()) phones.push_back(std::move(clean));
        }
        if (!phones.empty()) groups.push_back(std::move(phones));
    }
    return groups;
}

Phones flatten(Groups groups) {
    Phones phones;
    for (auto & group : groups)
        phones.insert(phones.end(), std::make_move_iterator(group.begin()), std::make_move_iterator(group.end()));
    return phones;
}

Groups pronounce_clause(const EspeakPhonemizer & reader, const std::vector<std::string_view> & words,
                        size_t max_phones) {
    if (words.empty()) return {};
    std::string clause;
    bool plain = true;
    for (auto word : words) {
        if (!clause.empty()) clause += ' ';
        clause += word;
        for (auto c : text::decode_codepoints(word))
            if (!text::is_unicode_letter(c) && c != '\'' && c != '-') plain = false;
    }
    auto groups = read_groups(reader, clause);
    size_t count = 0;
    for (const auto & group : groups) count += group.size();
    if (count > max_phones)
        throw runtime::InvalidRequestError("Text exceeds " + std::to_string(max_phones) + " phoneme rows");
    if (groups.size() == words.size() && (plain || words.size() == 1)) return groups;
    if (words.size() == 1) {
        Groups result;
        result.push_back(flatten(std::move(groups)));
        return result;
    }
    Groups standalone;
    bool one_per_word = true;
    for (auto word : words) {
        auto spoken = read_groups(reader, std::string(word));
        one_per_word &= spoken.size() == 1;
        standalone.push_back(flatten(std::move(spoken)));
    }
    if (groups.size() == words.size() && one_per_word) return groups;
    return text::align_phone_words(flatten(std::move(groups)), std::move(standalone));
}

} // namespace

std::vector<text::SpeechWord> EspeakPhonemizer::phonemize_words(
    std::vector<text::SpeechWord> words, size_t max_phones, EspeakWordMode mode) const {
    std::vector<std::string_view> clause;
    for (size_t i = 0; i < words.size();) {
        if (!words[i].phones.empty()) {
            ++i;
            continue;
        }
        const auto start = i;
        clause.clear();
        do {
            clause.push_back(words[i++].form);
        } while (mode == EspeakWordMode::Contextual && !words[i - 1].mark &&
                 i < words.size() && words[i].phones.empty());
        auto groups = pronounce_clause(*this, clause, max_phones);
        for (size_t j = 0; j < groups.size(); ++j)
            words[start + j].phones = std::move(groups[j]);
    }
    // Silent words leave their punctuation on the preceding spoken word.
    size_t kept = 0;
    for (auto & word : words) {
        if (!word.phones.empty()) {
            if (&words[kept] != &word) words[kept] = std::move(word);
            ++kept;
        } else if (kept && word.mark && !words[kept - 1].mark) {
            words[kept - 1].mark = word.mark;
        }
    }
    words.resize(kept);
    return words;
}

} // namespace engine::audio
