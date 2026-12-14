#include "engine/framework/text/transliteration/japanese_kanji.h"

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

bool is_kanji(uint32_t cp) {
    // The CJK Unified Ideographs block supported by this reading lookup.
    return cp >= 0x4E00U && cp <= 0x9FFFU;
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
    if (blob.size() < sizeof(kMagic) + 8 * sizeof(uint32_t) ||
        std::memcmp(blob.data(), kMagic, sizeof(kMagic)) != 0) {
        throw bad("not an IPAdic reading dictionary (CBJADIC1)");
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
        take(blob, pos, n_entries, cost_) &&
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
    const size_t n = surface_offset_.size() - 1;
    // First surface that is not below [s, s + len) in byte order.
    size_t lo = 0;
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
        uint16_t left_id;
        uint16_t right_id;
        uint32_t reading;
        int64_t best;
        int32_t prev;
    };
    std::vector<Node> nodes;
    std::vector<std::vector<int32_t>> ends_at(n + 1);
    nodes.push_back({0, 0, 0, 0, 0, kNoReading, 0, -1});  // beginning of sentence
    ends_at[0].push_back(0);

    const auto connect = [&](uint32_t from, uint32_t begin, uint32_t end, uint16_t left_id,
                             uint16_t right_id, int16_t cost, uint32_t reading) {
        int64_t best = std::numeric_limits<int64_t>::max();
        int32_t prev = -1;
        for (const int32_t p : ends_at[from]) {
            const int64_t c = nodes[p].best + matrix_[static_cast<size_t>(nodes[p].right_id) * n_ids_ + left_id];
            if (c < best) {
                best = c;
                prev = p;
            }
        }
        nodes.push_back({from, begin, end, left_id, right_id, reading, best + cost, prev});
        ends_at[end].push_back(static_cast<int32_t>(nodes.size()) - 1);
    };

    for (uint32_t from = 0; from < n; ++from) {
        if (ends_at[from].empty()) {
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
            const int64_t s = find_surface(text.data() + off[begin], len, has_longer);
            if (s >= 0) {
                for (uint32_t e = first_entry_[s]; e < first_entry_[s + 1]; ++e) {
                    connect(from, begin, end, left_id_[e], right_id_[e], cost_[e], reading_offset_[e]);
                }
                found = true;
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
                    connect(from, begin, end, u.left_id, u.right_id, u.cost, kNoReading);
                    added = true;
                }
            };
            uint32_t run = begin + 1;
            while (run < n && (mask[run] & mask[begin]) != 0) {
                ++run;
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
                        connect(from, begin, begin + 1, u.left_id, u.right_id, u.cost, kNoReading);
                    }
                }
            }
        }
    }

    // End of sentence, then the best path backwards.
    int32_t last = -1;
    {
        int64_t best = std::numeric_limits<int64_t>::max();
        for (const int32_t p : ends_at[n]) {
            const int64_t c = nodes[p].best + matrix_[static_cast<size_t>(nodes[p].right_id) * n_ids_];
            if (c < best) {
                best = c;
                last = p;
            }
        }
    }
    if (last < 0) {
        return {{text, text}};  // a dictionary without a template for the default category
    }
    std::vector<int32_t> path;
    for (int32_t i = last; i > 0; i = nodes[i].prev) {
        path.push_back(i);
    }
    std::reverse(path.begin(), path.end());

    std::vector<Segment> out;
    out.reserve(path.size());
    for (const int32_t i : path) {
        const Node & w = nodes[i];
        if (w.from != w.begin) {
            auto gap = text.substr(off[w.from], off[w.begin] - off[w.from]);
            out.push_back({gap, gap});
        }
        auto surface = text.substr(off[w.begin], off[w.end] - off[w.begin]);
        bool kanji = false;
        for (uint32_t c = w.begin; c < w.end; ++c) {
            kanji = kanji || is_kanji(cps[c]);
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
                const char * r = is_kanji(cps[c]) ? single_kanji_reading(s, len) : nullptr;
                if (r != nullptr) {
                    reading += r;
                } else {
                    reading.append(s, len);
                }
            }
        }
        out.push_back({std::move(surface), std::move(reading)});
    }
    if (off[n] != text.size()) {
        auto trailing = text.substr(off[n]);
        out.push_back({trailing, trailing});
    }
    return out;
}

}  // namespace engine::text
