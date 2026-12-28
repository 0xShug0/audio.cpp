#include "engine/framework/text/pronunciation/japanese_kanji.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/transliteration/japanese_kana.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace engine::text {

namespace {

constexpr uint32_t kNoReading = 0xFFFFFFFFU;
// char.def's second category: whitespace, skipped between words.
constexpr uint32_t kSpaceCategory = 1;
// MeCab's default for the longest run taken as one unknown word.
constexpr size_t kMaxGrouping = 24;
constexpr char kMagic[8] = {'C', 'B', 'J', 'A', 'D', 'I', 'C', '1'};

// Big-endian byte pairs preserve the dictionary's UTF-8 sort order.
uint32_t prefix_key(const char * s, size_t len) {
    return (static_cast<uint8_t>(s[0]) << 8) | (len > 1 ? static_cast<uint8_t>(s[1]) : 0);
}

// Decodes one UTF-8 character; a malformed byte counts as one character, so text
// the tokenizer would refuse later still gets through the reader unchanged.
size_t utf8_next(const std::string & s, size_t pos, uint32_t & cp) {
    const auto b0 = static_cast<uint8_t>(s[pos]);
    size_t extra = 0;
    if (b0 < 0x80U) {
        cp = b0;
        return 1;
    }
    if ((b0 & 0xE0U) == 0xC0U) {
        cp = b0 & 0x1FU;
        extra = 1;
    } else if ((b0 & 0xF0U) == 0xE0U) {
        cp = b0 & 0x0FU;
        extra = 2;
    } else if ((b0 & 0xF8U) == 0xF0U) {
        cp = b0 & 0x07U;
        extra = 3;
    } else {
        cp = 0xFFFDU;
        return 1;
    }
    if (pos + extra >= s.size()) {
        cp = 0xFFFDU;
        return 1;
    }
    for (size_t i = 1; i <= extra; ++i) {
        const auto b = static_cast<uint8_t>(s[pos + i]);
        if ((b & 0xC0U) != 0x80U) {
            cp = 0xFFFDU;
            return 1;
        }
        cp = (cp << 6U) | (b & 0x3FU);
    }
    return 1 + extra;
}

template <typename T>
bool take(const std::string & blob, size_t & pos, size_t count, std::vector<T> & out) {
    const size_t bytes = count * sizeof(T);
    if (bytes / sizeof(T) != count || pos > blob.size() || bytes > blob.size() - pos) {
        return false;
    }
    out.resize(count);
    if (bytes != 0) {
        std::memcpy(out.data(), blob.data() + pos, bytes);
    }
    pos += bytes;
    return true;
}

}  // namespace

JapaneseToken::WordClass JapaneseToken::word_class() const noexcept {
    const std::string_view pos = part_of_speech;
    if (pos == "名詞,数,*,*") return WordClass::Numeral;
    if (pos == "名詞,接尾,助数詞,*") return WordClass::Counter;
    const auto category = pos.substr(0, pos.find(','));
    if (category == "動詞") return WordClass::Verb;
    if (category == "助動詞") return WordClass::Auxiliary;
    if (category == "感動詞") return WordClass::Interjection;
    if (category == "フィラー") return WordClass::Filler;
    return WordClass::Other;
}

JapaneseToken JapaneseToken::from_ipadic(std::string_view surface, size_t offset, std::string_view features,
                                          bool unknown, bool user_dictionary, bool unknown_base_form, char separator) {
    JapaneseToken token{};
    token.surface = surface;
    token.offset = offset;
    token.unknown = unknown;
    token.user_dictionary = user_dictionary;
    if (unknown) {
        token.part_of_speech = features;
        token.inflection_type = token.inflection_form = token.reading = token.pronunciation = "*";
        token.base_form = unknown_base_form ? token.surface : "*";
    } else {
        // Parse from the right because the POS itself has four comma-separated fields.
        for (auto * field : {&token.pronunciation, &token.reading, &token.base_form,
                            &token.inflection_form, &token.inflection_type}) {
            const auto comma = features.rfind(separator);
            if (comma == features.npos) throw std::runtime_error("Missing IPADIC lexical fields");
            *field = features.substr(comma + 1);
            features = features.substr(0, comma);
        }
        token.part_of_speech = features;
    }
    return token;
}

// The file is little-endian and read as is: every platform audio.cpp builds for is
// little-endian.
IpadicKanjiReader::IpadicKanjiReader(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open the IPAdic Japanese dictionary: " + path.string());
    }
    const std::string blob((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto bad = [&](const char * why) {
        return std::runtime_error("invalid IPAdic Japanese dictionary " + path.string() + ": " + why);
    };
    full_ = blob.compare(0, sizeof(kMagic), "IPADIC02") == 0;
    if (blob.size() < sizeof(kMagic) + 8 * sizeof(uint32_t) ||
        (!full_ && std::memcmp(blob.data(), kMagic, sizeof(kMagic)) != 0)) {
        throw bad("not an IPAdic reading dictionary (CBJADIC1 or IPADIC02)");
    }
    size_t pos = sizeof(kMagic);
    std::vector<uint32_t> header;
    take(blob, pos, 8, header);
    const uint32_t n_ids = header[0];
    const uint32_t n_surfaces = header[1];
    const uint32_t n_entries = header[2];
    const uint32_t surface_bytes = header[3];
    const uint32_t reading_bytes = header[4];
    const uint32_t n_categories = header[5];
    const uint32_t n_ranges = header[6];
    const uint32_t n_unknown = header[7];
    if (n_ids == 0 || n_ids > 0xFFFFU || n_categories < 2 || n_categories > 32) {
        throw bad("bad header");
    }

    n_ids_ = n_ids;
    bool ok = take(blob, pos, static_cast<size_t>(n_ids) * n_ids, matrix_) &&
        take(blob, pos, static_cast<size_t>(n_surfaces) + 1, surface_offset_) &&
        take(blob, pos, static_cast<size_t>(n_surfaces) + 1, first_entry_) &&
        take(blob, pos, n_entries, left_id_) &&
        take(blob, pos, n_entries, right_id_) &&
        (full_ ? take(blob, pos, n_entries, analysis_cost_) : take(blob, pos, n_entries, cost_)) &&
        take(blob, pos, n_entries, reading_offset_);
    if (!ok || pos > blob.size() || static_cast<size_t>(surface_bytes) + reading_bytes > blob.size() - pos) {
        throw bad("truncated");
    }
    surfaces_.assign(blob, pos, surface_bytes);
    pos += surface_bytes;
    readings_.assign(blob, pos, reading_bytes);
    pos += reading_bytes;
    static_assert(sizeof(Category) == 4 && sizeof(Range) == 16 && sizeof(Unknown) == 8,
        "the dictionary's records are read by memcpy");
    ok = take(blob, pos, n_categories, categories_) &&
        take(blob, pos, n_ranges, ranges_) &&
        take(blob, pos, n_unknown, unknown_);
    if (ok && full_) {
        for (uint32_t i = 0; i < n_unknown; ++i) {
            const auto end = blob.find('\0', pos);
            if (end == std::string::npos) throw bad("missing unknown POS");
            unknown_pos_.emplace_back(blob, pos, end - pos);
            pos = end + 1;
        }
    }
    if (!ok || pos != blob.size()) {
        throw bad("truncated");
    }

    // Everything the search indexes with is checked once here.
    max_surface_bytes_ = 0;
    for (uint32_t i = 0; i < n_surfaces; ++i) {
        if (surface_offset_[i] > surface_offset_[i + 1] || first_entry_[i] > first_entry_[i + 1]) {
            throw bad("bad index");
        }
        max_surface_bytes_ = std::max(max_surface_bytes_, surface_offset_[i + 1] - surface_offset_[i]);
    }
    if (surface_offset_[n_surfaces] != surface_bytes || first_entry_[n_surfaces] != n_entries) {
        throw bad("bad index");
    }
    // Index sorted runs once, without building a trie or copying the surfaces.
    prefix_start_.resize(65537);
    size_t next = 0;
    for (uint32_t i = 0; i < n_surfaces; ++i) {
        const size_t len = surface_offset_[i + 1] - surface_offset_[i];
        if (!len) throw bad("empty dictionary surface");
        const auto key = prefix_key(surfaces_.data() + surface_offset_[i], len);
        while (next <= key) prefix_start_[next++] = i;
    }
    std::fill(prefix_start_.begin() + next, prefix_start_.end(), n_surfaces);
    if (!readings_.empty() && readings_.back() != '\0') {
        throw bad("bad readings");
    }
    for (uint32_t i = 0; i < n_entries; ++i) {
        if (left_id_[i] >= n_ids || right_id_[i] >= n_ids) {
            throw bad("bad connection id");
        }
        if (reading_offset_[i] != kNoReading && reading_offset_[i] >= reading_bytes) {
            throw bad("bad reading");
        }
    }
    for (const auto & range : ranges_) {
        if (range.def >= n_categories || range.lo > range.hi) {
            throw bad("bad character range");
        }
    }
    for (const auto & unknown : unknown_) {
        if (unknown.cat >= n_categories || unknown.left_id >= n_ids || unknown.right_id >= n_ids) {
            throw bad("bad unknown-word entry");
        }
    }
}

void IpadicKanjiReader::char_info(uint32_t cp, uint32_t & mask, uint32_t & def) const {
    size_t lo = 0;
    size_t hi = ranges_.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (ranges_[mid].hi < cp) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < ranges_.size() && ranges_[lo].lo <= cp) {
        mask = ranges_[lo].mask;
        def = ranges_[lo].def;
    } else {
        mask = 1;
        def = 0;
    }
}

int64_t IpadicKanjiReader::find_surface(const char * s, size_t len, bool & has_longer) const {
    const auto key = prefix_key(s, len);
    const size_t n = prefix_start_[key + (len == 1 ? 256 : 1)];
    // First surface that is not below [s, s + len) in byte order.
    size_t lo = prefix_start_[key];
    size_t hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const char * m = surfaces_.data() + surface_offset_[mid];
        const size_t mlen = surface_offset_[mid + 1] - surface_offset_[mid];
        const int c = std::memcmp(m, s, std::min(mlen, len));
        if (c < 0 || (c == 0 && mlen < len)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    const auto starts_with = [&](size_t i) {
        const size_t ilen = surface_offset_[i + 1] - surface_offset_[i];
        return ilen >= len && std::memcmp(surfaces_.data() + surface_offset_[i], s, len) == 0;
    };
    has_longer = false;
    if (lo >= n || !starts_with(lo)) {
        return -1;
    }
    const bool exact = surface_offset_[lo + 1] - surface_offset_[lo] == len;
    // Surfaces are unique, so when this one is the prefix itself a longer one with
    // the same prefix is the next one.
    has_longer = exact ? (lo + 1 < n && starts_with(lo + 1)) : true;
    return exact ? static_cast<int64_t>(lo) : -1;
}

const char * IpadicKanjiReader::single_kanji_reading(const char * s, size_t len) const {
    bool has_longer = false;
    const int64_t i = find_surface(s, len, has_longer);
    if (i < 0) {
        return nullptr;
    }
    // The entries of a surface are sorted by cost: the first reading is the most
    // common one.
    for (uint32_t e = first_entry_[i]; e < first_entry_[i + 1]; ++e) {
        if (reading_offset_[e] != kNoReading) {
            return readings_.data() + reading_offset_[e];
        }
    }
    return nullptr;
}

std::vector<IpadicKanjiReader::Segment> IpadicKanjiReader::resolve_readings(const std::string & text) const {
    return resolve(text, nullptr, true);
}

std::vector<JapaneseToken> IpadicKanjiReader::analyze(
    const std::string & text, bool unknown_base_form, Segmentation mode) const {
    if (!full_) throw std::logic_error("IPADIC analysis requires a dictionary prepared with --analysis");
    std::vector<JapaneseToken> tokens;
    resolve(text, &tokens, unknown_base_form, mode);
    return tokens;
}

std::vector<IpadicKanjiReader::Segment> IpadicKanjiReader::resolve(
    const std::string & text, std::vector<JapaneseToken> * tokens, bool unknown_base_form, Segmentation mode) const {
    if (n_ids_ == 0 || text.empty()) {
        return {{text, text}};
    }

    // Characters: codepoint, byte offset, categories.
    std::vector<uint32_t> cps;
    std::vector<uint32_t> off;
    std::vector<uint32_t> mask;
    std::vector<uint32_t> def;
    for (size_t pos = 0; pos < text.size();) {
        uint32_t cp = 0;
        const size_t len = utf8_next(text, pos, cp);
        uint32_t m = 0;
        uint32_t d = 0;
        char_info(cp, m, d);
        cps.push_back(cp);
        off.push_back(static_cast<uint32_t>(pos));
        mask.push_back(m);
        def.push_back(d);
        pos += len;
    }
    off.push_back(static_cast<uint32_t>(text.size()));

    // Trailing whitespace is outside the lattice.
    size_t n = cps.size();
    while (n > 0 && def[n - 1] == kSpaceCategory) {
        --n;
    }
    if (n == 0) {
        return {{text, text}};
    }

    struct Node {
        uint32_t from;   // where the whitespace before the word starts
        uint32_t begin;  // first character of the word
        uint32_t end;
        uint16_t right_id;
        uint32_t reading;
        uint32_t unknown_index;
        int64_t best;
        int32_t prev;
        int32_t next;
    };
    std::vector<Node> nodes;
    nodes.reserve(n * 3);
    // Link candidates by ending position, preserving insertion order for cost ties.
    struct Candidates { int32_t first = -1, last = -1; };
    std::vector<Candidates> ends_at(n + 1);
    nodes.push_back({0, 0, 0, 0, kNoReading, 0, 0, -1, -1});
    ends_at[0] = {0, 0};

    const auto connect = [&](uint32_t from, uint32_t begin, uint32_t end, uint16_t left_id,
                             uint16_t right_id, int32_t cost, uint32_t reading, uint32_t unknown_index = 0) {
        int64_t best = std::numeric_limits<int64_t>::max();
        int32_t prev = -1;
        for (int32_t p = ends_at[from].first; p >= 0; p = nodes[p].next) {
            const int64_t c = nodes[p].best + matrix_[static_cast<size_t>(nodes[p].right_id) * n_ids_ + left_id];
            if (c < best) {
                best = c;
                prev = p;
            }
        }
        auto & list = ends_at[end];
        const auto index = static_cast<int32_t>(nodes.size());
        if (list.last < 0) list.first = index;
        else nodes[list.last].next = index;
        list.last = index;
        nodes.push_back({from, begin, end, right_id, reading, unknown_index, best + cost, prev, -1});
    };

    for (uint32_t from = 0; from < n; ++from) {
        if (ends_at[from].first < 0) {
            continue;
        }
        uint32_t begin = from;
        while (def[begin] == kSpaceCategory) {
            ++begin;  // stops before n: there is no trailing whitespace
        }

        // Dictionary words that start here.
        bool found = false;
        for (uint32_t end = begin + 1; end <= n; ++end) {
            const size_t len = off[end] - off[begin];
            if (len > max_surface_bytes_) {
                break;
            }
            bool has_longer = false;
            int64_t s = find_surface(text.data() + off[begin], len, has_longer);
            // NFKC folds IPAdic symbols into ASCII. Look up their dictionary
            // spellings without changing source offsets or sentence marks.
            const auto cp = cps[begin];
            if (mode == Segmentation::Speech && len == 1 && cp >= '!' && cp <= '~' &&
                !is_ascii_alnum(cp) && std::string_view(".,?!").find(cp) == std::string_view::npos) {
                const char32_t wide = U'！' + (cp - '!');
                const auto symbol = utf32_to_utf8({&wide, 1});
                bool unused = false;
                const auto entry = find_surface(symbol.data(), symbol.size(), unused);
                if (entry >= 0) s = entry;
            }
            if (s >= 0) {
                for (uint32_t e = first_entry_[s]; e < first_entry_[s + 1]; ++e) {
                    // IPAdic bundles multiword case particles. Let the lattice
                    // choose their constituent readings for speech.
                    if (mode == Segmentation::Speech && reading_offset_[e] != kNoReading &&
                        std::strncmp(readings_.data() + reading_offset_[e], "S助詞,格助詞,連語,",
                                     sizeof("S助詞,格助詞,連語,") - 1) == 0)
                        continue;
                    found = true;
                    connect(from, begin, end, left_id_[e], right_id_[e],
                            full_ ? analysis_cost_[e] : cost_[e], reading_offset_[e]);
                }
            }
            if (!has_longer) {
                break;
            }
        }

        // Unknown words, by MeCab's rules for the character's category: always when
        // the category says so, else only without a dictionary word; the whole run
        // of like characters when it groups, and the first 1..length characters.
        const Category & cat = categories_[def[begin]];
        if (cat.invoke != 0 || !found) {
            bool added = false;
            const auto add_unknown = [&](uint32_t end) {
                for (const auto & u : unknown_) {
                    if (u.cat != def[begin]) {
                        continue;
                    }
                    connect(from, begin, end, u.left_id, u.right_id, u.cost, kNoReading, static_cast<uint32_t>(&u - unknown_.data()));
                    added = true;
                }
            };
            uint32_t run = begin + 1;
            const auto limit = cat.group ? 1024U : static_cast<unsigned>(cat.length);
            while (run < n && (!full_ || run - begin <= limit) && (mask[run] & mask[begin]) != 0) {
                ++run;
            }
            if (full_) {
                // Janome emits one longest compatible unknown per category.
                add_unknown(run);
                continue;
            }
            uint32_t grouped = 0;
            if (cat.group != 0) {
                if (run - begin <= kMaxGrouping) {
                    add_unknown(run);
                }
                grouped = run;
            }
            for (uint32_t i = 1; i <= cat.length && begin + i <= run; ++i) {
                if (begin + i != grouped) {
                    add_unknown(begin + i);
                }
            }
            if (!added && !found) {
                // Nothing fits (a category without template): one character as the
                // default category, so that the sentence stays connected.
                for (const auto & u : unknown_) {
                    if (u.cat == 0) {
                        connect(from, begin, begin + 1, u.left_id, u.right_id, u.cost, kNoReading, static_cast<uint32_t>(&u - unknown_.data()));
                    }
                }
            }
        }
    }

    // End of sentence, then the best path backwards.
    int32_t last = -1;
    {
        int64_t best = std::numeric_limits<int64_t>::max();
        for (int32_t p = ends_at[n].first; p >= 0; p = nodes[p].next) {
            const int64_t c = nodes[p].best + matrix_[static_cast<size_t>(nodes[p].right_id) * n_ids_];
            if (c < best) {
                best = c;
                last = p;
            }
        }
    }
    if (last < 0) {
        if (full_) throw std::runtime_error("No connected IPADIC path");
        return {{text, text}};  // a dictionary without a template for the default category
    }
    std::vector<int32_t> path;
    for (int32_t i = last; i > 0; i = nodes[i].prev) {
        path.push_back(i);
    }
    std::reverse(path.begin(), path.end());

    std::vector<Segment> out;
    if (tokens) tokens->reserve(path.size());
    else out.reserve(path.size());
    for (const int32_t i : path) {
        const Node & w = nodes[i];
        if (!tokens && w.from != w.begin) {
            auto gap = text.substr(off[w.from], off[w.begin] - off[w.from]);
            out.push_back({gap, gap});
        }
        if (full_) {
            const auto surface = std::string_view(text).substr(off[w.begin], off[w.end] - off[w.begin]);
            const bool unknown = w.reading == kNoReading;
            const std::string_view entry = unknown ? std::string_view(unknown_pos_.at(w.unknown_index))
                                                   : std::string_view(readings_.data() + w.reading);
            if (!unknown && (entry.empty() || (entry.front() != 'S' && entry.front() != 'U')))
                throw std::runtime_error("Invalid IPADIC entry");
            auto token = JapaneseToken::from_ipadic(surface, off[w.begin], unknown ? entry : entry.substr(1),
                                                     unknown, !unknown && entry.front() == 'U', unknown_base_form, '\x1f');
            if (tokens) {
                tokens->push_back(std::move(token));
                continue;
            }
            const bool kanji = std::any_of(cps.begin() + w.begin, cps.begin() + w.end, is_cjk_unified_ideograph);
            auto reading = kanji && token.reading != "*" ? to_hiragana(token.reading, {true, false, false}) : token.surface;
            out.push_back({std::move(token.surface), std::move(reading)});
            continue;
        }
        auto surface = text.substr(off[w.begin], off[w.end] - off[w.begin]);
        bool kanji = false;
        for (uint32_t c = w.begin; c < w.end; ++c) {
            kanji = kanji || is_cjk_unified_ideograph(cps[c]);
        }
        if (!kanji) {
            out.push_back({surface, surface});
            continue;
        }
        std::string reading;
        if (w.reading != kNoReading) {
            reading = readings_.data() + w.reading;
        } else {
            // A word the dictionary does not have: each kanji by its own most common
            // reading, when it has one.
            for (uint32_t c = w.begin; c < w.end; ++c) {
                const char * s = text.data() + off[c];
                const size_t len = off[c + 1] - off[c];
                const char * r = is_cjk_unified_ideograph(cps[c]) ? single_kanji_reading(s, len) : nullptr;
                if (r != nullptr) {
                    reading += r;
                } else {
                    reading.append(s, len);
                }
            }
        }
        out.push_back({std::move(surface), std::move(reading)});
    }
    if (!tokens && off[n] != text.size()) {
        auto trailing = text.substr(off[n]);
        out.push_back({trailing, trailing});
    }
    return out;
}

}  // namespace engine::text
