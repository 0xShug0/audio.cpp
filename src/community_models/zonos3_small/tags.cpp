// Port of zonos3/tags.py normalize: non-speech tags respelled the way ZONOS3-Small was trained on them. The Python
// regular expressions are matched by hand on code points with Python's Unicode classes (\w, \d, str.isalnum,
// str.isspace), in the same order and with the same leftmost, non-overlapping substitution.
#include "engine/community_models/zonos3_small/prompt.h"

#include "engine/framework/text/codepoints.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace engine::models::zonos3::small {
namespace {

using U32 = std::u32string;
constexpr size_t kNone = U32::npos;

const std::unordered_map<std::string, std::string> & tag_vocab() {
    static const std::unordered_map<std::string, std::string> vocab = {
        // VibeVoice ASR (podindex, yodas3 / voxpopuli / workbook vibevoice_transcript)
        {"music", "Music"}, {"humansounds", "Human Sounds"}, {"environmentalsounds", "Environmental Sounds"},
        {"noise", "Noise"}, {"speech", "Speech"}, {"silence", "Silence"}, {"laughter", "Laughter"}, {"lyric", "Lyric"},
        {"lyrics", "Lyric"}, {"buzzer", "Buzzer"}, {"unintelligiblespeech", "Unintelligible Speech"},
        {"unintelligible", "Unintelligible Speech"}, {"inaudible", "Unintelligible Speech"},
        {"soundeffect", "Sound Effect"}, {"beep", "Beep"}, {"bleep", "Bleep"}, {"applause", "Applause"},
        {"clapping", "Applause"}, {"cheering", "Cheer"}, {"cheer", "Cheer"}, {"cheers", "Cheer"}, {"click", "Click"},
        {"clicking", "Click"}, {"hardspeech", "Unintelligible Speech"},
        // laughter family
        {"laugh", "Laughter"}, {"laughs", "Laughter"}, {"laughing", "Laughter"}, {"audiencelaughter", "Laughter"},
        {"chuckle", "Chuckle"}, {"chuckles", "Chuckle"}, {"chuckling", "Chuckle"}, {"giggle", "Giggle"},
        {"giggles", "Giggle"}, {"giggling", "Giggle"}, {"snicker", "Snicker"}, {"snickers", "Snicker"},
        {"cackle", "Cackle"}, {"cackles", "Cackle"},
        // breath / voice / body
        {"breath", "Breath"}, {"breathing", "Breath"}, {"breathes", "Breath"}, {"inhale", "Breath"},
        {"inhales", "Breath"}, {"deepbreath", "Breath"}, {"heavybreath", "Heavy Breath"},
        {"heavybreathing", "Heavy Breath"}, {"exhale", "Exhale"}, {"exhales", "Exhale"}, {"sigh", "Sigh"},
        {"sighs", "Sigh"}, {"sighing", "Sigh"}, {"gasp", "Gasp"}, {"gasps", "Gasp"}, {"gasping", "Gasp"},
        {"pant", "Pant"}, {"pants", "Pant"}, {"panting", "Pant"}, {"yawn", "Yawn"}, {"yawns", "Yawn"},
        {"yawning", "Yawn"}, {"cough", "Cough"}, {"coughs", "Cough"}, {"coughing", "Cough"}, {"sneeze", "Sneeze"},
        {"sneezes", "Sneeze"}, {"sniff", "Sniff"}, {"sniffs", "Sniff"}, {"sniffle", "Sniff"}, {"sniffles", "Sniff"},
        {"throatclearing", "Throat Clearing"}, {"clearsthroat", "Throat Clearing"},
        {"clearingthroat", "Throat Clearing"}, {"snort", "Snort"}, {"snorts", "Snort"}, {"hiss", "Hiss"},
        {"hisses", "Hiss"}, {"moan", "Moan"}, {"moans", "Moan"}, {"moaning", "Moan"}, {"groan", "Groan"},
        {"groans", "Groan"}, {"groaning", "Groan"}, {"grunt", "Grunt"}, {"grunts", "Grunt"}, {"grunting", "Grunt"},
        {"growl", "Growl"}, {"growls", "Growl"}, {"growling", "Growl"}, {"whimper", "Whimper"},
        {"whimpers", "Whimper"}, {"whimpering", "Whimper"}, {"sob", "Sob"}, {"sobs", "Sob"}, {"sobbing", "Sob"},
        {"cry", "Cry"}, {"cries", "Cry"}, {"crying", "Cry"}, {"scream", "Scream"}, {"screams", "Scream"},
        {"screaming", "Scream"}, {"shriek", "Shriek"}, {"shrieks", "Shriek"}, {"shout", "Shout"},
        {"shouts", "Shout"}, {"shouting", "Shout"}, {"whisper", "Whisper"}, {"whispers", "Whisper"},
        {"whispering", "Whisper"}, {"humming", "Humming"}, {"hum", "Humming"}, {"kiss", "Kiss"},
        {"kissing", "Kiss"}, {"gag", "Gag"}, {"gagging", "Gag"}, {"gulp", "Gulp"}, {"hiccup", "Hiccup"},
        {"snoring", "Snoring"}, {"mouthsound", "Mouth Sound"}, {"mouthsounds", "Mouth Sound"},
        {"lipsmack", "Mouth Sound"}, {"smack", "Mouth Sound"}, {"tongueclick", "Mouth Sound"},
        {"mouthclick", "Mouth Sound"}, {"shushing", "Shush"}, {"shush", "Shush"}, {"shh", "Shush"},
        // interjection tags (Gemini): kept as their own events
        {"pff", "Pff"}, {"pfft", "Pff"}, {"phew", "Phew"}, {"tsk", "Tsk"}, {"grr", "Grr"}, {"argh", "Argh"},
        {"psst", "Psst"}, {"hmph", "Hmph"}, {"scoff", "Scoff"},
        // pauses / hesitation / overlap
        {"shortpause", "Short Pause"}, {"longpause", "Long Pause"}, {"pause", "Pause"},
        {"hesitation", "Hesitation"}, {"fil", "Hesitation"}, {"crosstalk", "Crosstalk"},
        // MAGICDATA-style markers (voxbox)
        {"spk", "Human Sounds"}, {"nps", "Speech"}, {"ens", "Environmental Sounds"}, {"*", "Unintelligible Speech"},
        // localized names of the large events
        {"risas", "Laughter"}, {"risos", "Laughter"}, {"rires", "Laughter"}, {"rire", "Laughter"},
        {"lacht", "Laughter"}, {"lachen", "Laughter"}, {"gelächter", "Laughter"}, {"tertawa", "Laughter"},
        {"risata", "Laughter"}, {"risate", "Laughter"}, {"смех", "Laughter"}, {"смеётся", "Laughter"},
        {"смеется", "Laughter"}, {"сміх", "Laughter"}, {"gülüşmeler", "Laughter"}, {"笑", "Laughter"},
        {"笑い", "Laughter"}, {"笑声", "Laughter"}, {"웃음", "Laughter"}, {"ضحك", "Laughter"},
        {"aplausos", "Applause"}, {"applaus", "Applause"}, {"applaudissements", "Applause"},
        {"aplausi", "Applause"}, {"аплодисменты", "Applause"}, {"拍手", "Applause"}, {"música", "Music"},
        {"musica", "Music"}, {"musik", "Music"}, {"musique", "Music"}, {"музыка", "Music"}, {"音楽", "Music"},
        {"音乐", "Music"}, {"음악", "Music"}, {"موسيقى", "Music"}, {"تردد", "Hesitation"},
        {"hésitation", "Hesitation"}, {"検閲", "Bleep"},
        // omnilingualasr misspellings too short for the fuzzy match
        {"nosie", "Noise"}, {"noises", "Noise"}, {"niose", "Noise"}, {"laugther", "Laughter"},
        {"sound", "Sound Effect"}, {"soundeffects", "Sound Effect"},
    };
    return vocab;
}

// Misspellings seen in angle tags: fuzzy match against these keys only.
constexpr std::u32string_view kFuzzyKeys[] = {U"hesitation", U"unintelligible", U"unintelligiblespeech"};

// Filled pauses written inside an angle tag (<um>, <mhm>): the sound itself, so the word stays as plain text.
const std::unordered_set<std::string> & filled_pauses() {
    static const std::unordered_set<std::string> filled = {
        "um", "uh", "uhm", "umm", "er", "erm", "eh", "ah", "hm", "hmm", "mm", "mmm", "mhm", "uhhuh", "èè", "ɛɛ",
        "ee", "aa", "oo"};
    return filled;
}

// ------------------------------------------------------------------------------------------ Python character classes
utf8proc_category_t category(char32_t c) { return utf8proc_category(static_cast<utf8proc_int32_t>(c)); }

bool is_alpha(char32_t c) {  // str.isalpha
    const auto k = category(c);
    return k == UTF8PROC_CATEGORY_LU || k == UTF8PROC_CATEGORY_LL || k == UTF8PROC_CATEGORY_LT ||
        k == UTF8PROC_CATEGORY_LM || k == UTF8PROC_CATEGORY_LO;
}

bool is_decimal(char32_t c) { return category(c) == UTF8PROC_CATEGORY_ND; }  // re \d

bool is_alnum(char32_t c) {  // str.isalnum
    const auto k = category(c);
    return is_alpha(c) || k == UTF8PROC_CATEGORY_ND || k == UTF8PROC_CATEGORY_NL || k == UTF8PROC_CATEGORY_NO;
}

bool is_word_letter(char32_t c) { return is_alnum(c) && !is_decimal(c); }  // [^\W\d_]

bool is_space(char32_t c) { return text::is_extended_whitespace(c); }  // str.isspace, re \s

bool is_cjk_char(char32_t c) {  // _CJK_CHAR
    return (c >= 0x3000 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x9FFF) || (c >= 0xAC00 && c <= 0xD7AF) ||
        (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFF00 && c <= 0xFFEF) || (c >= 0x0E00 && c <= 0x0EFF) ||
        (c >= 0x1000 && c <= 0x109F) || (c >= 0x1780 && c <= 0x17FF);
}

bool is_dropped(char32_t c) {  // _DROP_CHARS without U+000D (which becomes a space)
    return (c < 0x20 && c != 0x09 && c != 0x0A && c != 0x0D) || (c >= 0x7F && c < 0xA0) || c == 0x00AD ||
        c == 0x200B || c == 0x200E || c == 0x200F || (c >= 0x202A && c <= 0x202E) || c == 0x2060 || c == 0x2061 ||
        (c >= 0x2066 && c <= 0x2069) || c == 0xFEFF || c == 0xFFFD || (c >= 0xE000 && c < 0xF900);
}

// Python str.casefold (full case folding).
U32 casefold(std::u32string_view s) {
    U32 out;
    out.reserve(s.size());
    utf8proc_int32_t buffer[8];
    for (const char32_t c : s) {
        int boundclass = 0;
        const auto n = utf8proc_decompose_char(static_cast<utf8proc_int32_t>(c), buffer, 8, UTF8PROC_CASEFOLD,
                                               &boundclass);
        for (utf8proc_ssize_t i = 0; i < n; ++i) out.push_back(static_cast<char32_t>(buffer[i]));
    }
    return out;
}

// Python str.upper of one character: utf8proc's simple mapping plus the multi-character mappings of ß, ŉ and the Latin
// ligatures ﬀ-ﬆ. Other SpecialCasing expansions (such as ǰ, ΐ or ᾳ) keep their simple mapping.
U32 upper(char32_t c) {
    switch (c) {
    case 0x00DF: return U"SS";
    case 0x0149: return U"\u02BCN";
    case 0xFB00: return U"FF";
    case 0xFB01: return U"FI";
    case 0xFB02: return U"FL";
    case 0xFB03: return U"FFI";
    case 0xFB04: return U"FFL";
    case 0xFB05:
    case 0xFB06: return U"ST";
    default: return U32(1, static_cast<char32_t>(utf8proc_toupper(static_cast<utf8proc_int32_t>(c))));
    }
}

// re.IGNORECASE comparison of a text character with an ASCII lowercase pattern letter.
bool equal_ignore_case(char32_t c, char32_t letter) {
    if ((letter == U's' && c == 0x017F) || (letter == U'i' && c == 0x0131)) return true;
    return static_cast<char32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(c))) == letter;
}

U32 strip(std::u32string_view s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && is_space(s[a])) ++a;
    while (b > a && is_space(s[b - 1])) --b;
    return U32(s.substr(a, b - a));
}

std::vector<U32> split_words(std::u32string_view s) {  // str.split()
    std::vector<U32> words;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_space(s[i])) ++i;
        const size_t a = i;
        while (i < s.size() && !is_space(s[i])) ++i;
        if (i > a) words.emplace_back(s.substr(a, i - a));
    }
    return words;
}

bool has(const U32 & s, std::u32string_view needle) { return s.find(needle) != kNone; }

bool starts_at(const U32 & s, size_t i, std::u32string_view literal) {
    return s.size() >= i + literal.size() && std::u32string_view(s).substr(i, literal.size()) == literal;
}

char32_t at(const U32 & s, size_t i) { return i < s.size() ? s[i] : 0; }

// Length of the run of characters satisfying `in` from i (at most `limit + 1`, so callers can reject over-long runs).
template <class In>
size_t run(const U32 & s, size_t i, size_t limit, In in) {
    size_t n = 0;
    while (i + n < s.size() && n <= limit && in(s[i + n])) ++n;
    return n;
}

size_t digits(const U32 & s, size_t i, size_t limit) { return run(s, i, limit, is_decimal); }

// re.sub(pattern, replace, s) with `match(s, i)` returning the end of a match at i or kNone. Matches are never empty.
template <class Match, class Replace>
U32 substitute(const U32 & s, Match match, Replace replace) {
    U32 out;
    size_t copied = 0;
    for (size_t i = 0; i < s.size();) {
        const size_t end = match(s, i);
        if (end == kNone) {
            ++i;
            continue;
        }
        out.append(s, copied, i - copied);
        out += replace(s, i, end);
        i = copied = end;
    }
    if (copied == 0) return s;
    out.append(s, copied);
    return out;
}

// _gap: a space only between two letters/digits of a spaced script.
U32 gap(const U32 & s, size_t begin, size_t end) {
    const char32_t left = begin > 0 ? s[begin - 1] : U' ';
    const char32_t right = end < s.size() ? s[end] : U' ';
    return is_alnum(left) && is_alnum(right) && !is_cjk_char(left) && !is_cjk_char(right) ? U" " : U"";
}

std::string utf8(std::u32string_view s) { return text::utf32_to_utf8(s); }

// ------------------------------------------------------------------------------------------ difflib
// difflib.SequenceMatcher(None, a, b).ratio() without junk (b is far shorter than the 200 of autojunk).
double sequence_ratio(std::u32string_view a, std::u32string_view b) {
    std::vector<size_t> prev(b.size() + 1);
    std::vector<size_t> cur(b.size() + 1);
    // find_longest_match: the longest block, earliest in a, then earliest in b.
    auto longest = [&](size_t alo, size_t ahi, size_t blo, size_t bhi) {
        size_t besti = alo;
        size_t bestj = blo;
        size_t best = 0;
        std::fill(prev.begin(), prev.end(), 0);
        for (size_t i = alo; i < ahi; ++i) {
            std::fill(cur.begin(), cur.end(), 0);
            for (size_t j = blo; j < bhi; ++j) {
                if (a[i] != b[j]) continue;
                const size_t k = cur[j + 1] = prev[j] + 1;
                if (k > best) {
                    besti = i + 1 - k;
                    bestj = j + 1 - k;
                    best = k;
                }
            }
            std::swap(prev, cur);
        }
        return std::array<size_t, 3>{besti, bestj, best};
    };
    size_t matches = 0;
    std::vector<std::array<size_t, 4>> queue{{0, a.size(), 0, b.size()}};
    while (!queue.empty()) {
        const auto [alo, ahi, blo, bhi] = queue.back();
        queue.pop_back();
        const auto [i, j, k] = longest(alo, ahi, blo, bhi);
        if (k == 0) continue;
        matches += k;
        if (alo < i && blo < j) queue.push_back({alo, i, blo, j});
        if (i + k < ahi && j + k < bhi) queue.push_back({i + k, ahi, j + k, bhi});
    }
    const size_t total = a.size() + b.size();
    return total ? 2.0 * static_cast<double>(matches) / static_cast<double>(total) : 1.0;
}

// ------------------------------------------------------------------------------------------ tags
U32 key(std::u32string_view content) {  // _key: casefold, then [\s_\-]+ removed
    U32 out;
    for (const char32_t c : casefold(content)) {
        if (!is_space(c) && c != U'_' && c != U'-') out.push_back(c);
    }
    return out;
}

// canonical_tag: "[Name]" of a known event, else empty.
U32 canonical_tag(std::u32string_view content, bool fuzzy) {
    const auto k = key(content);
    const auto & vocab = tag_vocab();
    auto hit = vocab.find(utf8(k));
    if (hit == vocab.end() && fuzzy && k.size() >= 8) {
        // difflib.get_close_matches(k, _FUZZY_KEYS, n=1, cutoff=0.8): the best (ratio, key) pair.
        double best_score = -1.0;
        std::u32string_view best;
        for (const auto candidate : kFuzzyKeys) {
            const double score = sequence_ratio(candidate, k);
            if (score >= 0.8 && (score > best_score || (score == best_score && candidate > best))) {
                best_score = score;
                best = candidate;
            }
        }
        if (!best.empty()) hit = vocab.find(utf8(best));
    }
    if (hit == vocab.end()) return {};
    return U"[" + text::utf8_to_utf32(hit->second) + U"]";
}

U32 title(std::u32string_view content) {  // _title
    U32 out;
    for (const auto & word : split_words(content)) {
        if (!out.empty()) out.push_back(U' ');
        out += upper(word[0]);
        out.append(word, 1);
    }
    return out;
}

// _EVENT_LIKE.fullmatch: 1-4 words of letters (', - inside) separated by single spaces, each 1..31 characters.
bool event_like(std::u32string_view s) {
    size_t words = 0;
    size_t i = 0;
    while (true) {
        if (i >= s.size() || !is_word_letter(s[i])) return false;
        size_t n = 1;
        while (i + n < s.size() && (is_word_letter(s[i + n]) || s[i + n] == U'\'' || s[i + n] == U'-')) ++n;
        if (n > 31 || ++words > 4) return false;
        i += n;
        if (i == s.size()) return true;
        if (s[i] != U' ') return false;
        ++i;
    }
}

bool has_cjk_char(std::u32string_view s) {
    for (const char32_t c : s) {
        if (is_cjk_char(c)) return true;
    }
    return false;
}

// _SPEAKER_VARIANT: \[(?:Speaker|SPEAKER)[ _:]?(\d{1,2})\]|\[speaker_?(\d{1,2})\]  ->  "[speaker N]".
U32 speaker_variants(const U32 & s) {
    auto number_at = [&](size_t p) -> size_t {
        const size_t n = digits(s, p, 2);
        return n >= 1 && n <= 2 && at(s, p + n) == U']' ? n : 0;
    };
    size_t number = 0;
    size_t number_begin = 0;
    auto match = [&](const U32 & t, size_t i) -> size_t {
        if (t[i] != U'[') return kNone;
        if (starts_at(t, i + 1, U"Speaker") || starts_at(t, i + 1, U"SPEAKER")) {
            size_t p = i + 8;
            const char32_t sep = at(t, p);
            if (sep == U' ' || sep == U'_' || sep == U':') ++p;
            if ((number = number_at(p)) != 0) {
                number_begin = p;
                return p + number + 1;
            }
        }
        if (starts_at(t, i + 1, U"speaker")) {
            size_t p = i + 8;
            if (at(t, p) == U'_') ++p;
            if ((number = number_at(p)) != 0) {
                number_begin = p;
                return p + number + 1;
            }
        }
        return kNone;
    };
    return substitute(s, match, [&](const U32 & t, size_t, size_t) {
        return U"[speaker " + t.substr(number_begin, number) + U"]";
    });
}

// _FOREIGN_SPEAKER: <spk:\s?\d+> | \[(?:SPEAKER|Speaker)[ _]?(?:\d{1,2}|[A-Z])\] | \[speaker_\d{1,2}\] |
// (?m:^[ \t]*\*\*[^*\n]{1,40}:\*\*[ \t]*)  ->  _gap.
size_t foreign_speaker(const U32 & s, size_t i) {
    if (starts_at(s, i, U"<spk:")) {
        size_t p = i + 5;
        if (is_space(at(s, p))) ++p;
        const size_t n = run(s, p, s.size(), is_decimal);
        if (n >= 1 && at(s, p + n) == U'>') return p + n + 1;
    }
    if (starts_at(s, i, U"[SPEAKER") || starts_at(s, i, U"[Speaker")) {
        size_t p = i + 8;
        if (at(s, p) == U' ' || at(s, p) == U'_') ++p;
        const size_t n = digits(s, p, 2);
        if (n >= 1 && n <= 2 && at(s, p + n) == U']') return p + n + 1;
        if (at(s, p) >= U'A' && at(s, p) <= U'Z' && at(s, p + 1) == U']') return p + 2;
    }
    if (starts_at(s, i, U"[speaker_")) {
        const size_t n = digits(s, i + 9, 2);
        if (n >= 1 && n <= 2 && at(s, i + 9 + n) == U']') return i + 10 + n;
    }
    if (i == 0 || s[i - 1] == U'\n') {
        size_t p = i;
        while (at(s, p) == U' ' || at(s, p) == U'\t') ++p;
        if (starts_at(s, p, U"**")) {
            const size_t q = p + 2;
            const size_t r = run(s, q, s.size(), [](char32_t c) { return c != U'*' && c != U'\n'; });
            if (r >= 2 && r <= 41 && s[q + r - 1] == U':' && starts_at(s, q + r, U"**")) {
                size_t e = q + r + 2;
                while (at(s, e) == U' ' || at(s, e) == U'\t') ++e;
                return e;
            }
        }
    }
    return kNone;
}

// _WHISPER_SPECIAL: <\|[^<>|\n]{0,40}\|>
size_t whisper_special(const U32 & s, size_t i) {
    if (!starts_at(s, i, U"<|")) return kNone;
    const size_t r = run(s, i + 2, 40, [](char32_t c) { return c != U'<' && c != U'>' && c != U'|' && c != U'\n'; });
    return r <= 40 && starts_at(s, i + 2 + r, U"|>") ? i + 4 + r : kNone;
}

// _RUBY_RT: <rt>.*?</rt>|<rp>.*?</rp>
size_t ruby_annotation(const U32 & s, size_t i) {
    for (const auto & [open, close] : {std::pair{U"<rt>", U"</rt>"}, std::pair{U"<rp>", U"</rp>"}}) {
        if (!starts_at(s, i, open)) continue;
        const size_t e = s.find(close, i + 4);
        if (e != kNone) return e + 5;
    }
    return kNone;
}

// _RUBY: <r[^<>]*>(.*?)</r>; the group starts after the first '>'.
size_t ruby(const U32 & s, size_t i) {
    if (!starts_at(s, i, U"<r")) return kNone;
    const size_t r = run(s, i + 2, s.size(), [](char32_t c) { return c != U'<' && c != U'>'; });
    if (at(s, i + 2 + r) != U'>') return kNone;
    const size_t e = s.find(U"</r>", i + 3 + r);
    return e == kNone ? kNone : e + 4;
}

bool is_kana(char32_t c) { return c >= 0x3040 && c <= 0x30FF; }

// _FURIGANA: (?<=[\u3400-\u9fff\uf900-\ufaff\u3005\u3006])<[\u3040-\u30ff]{1,12}>
size_t furigana(const U32 & s, size_t i) {
    if (s[i] != U'<' || i == 0) return kNone;
    const char32_t left = s[i - 1];
    if (!((left >= 0x3400 && left <= 0x9FFF) || (left >= 0xF900 && left <= 0xFAFF) || left == 0x3005 ||
          left == 0x3006)) {
        return kNone;
    }
    const size_t r = run(s, i + 1, 12, is_kana);
    return r >= 1 && r <= 12 && at(s, i + 1 + r) == U'>' ? i + 2 + r : kNone;
}

// _MARKUP (re.I): </?(?:b|i|u|s\d*|d|em|...|ix|@[\w.]+)(?:[\s=#][^<>]*)?/?>|</>
size_t markup(const U32 & s, size_t i) {
    if (s[i] != U'<') return kNone;
    if (starts_at(s, i, U"</>")) return i + 3;
    const size_t p = i + 1 + (at(s, i + 1) == U'/' ? 1 : 0);
    auto tail = [&](size_t q) -> size_t {
        const char32_t c = at(s, q);
        if (c != 0 && (is_space(c) || c == U'=' || c == U'#')) {
            const size_t r = run(s, q + 1, s.size(), [](char32_t x) { return x != U'<' && x != U'>'; });
            return at(s, q + 1 + r) == U'>' ? q + 2 + r : kNone;
        }
        if (c == U'/' && at(s, q + 1) == U'>') return q + 2;
        return c == U'>' ? q + 1 : kNone;
    };
    auto name_at = [&](std::u32string_view name) -> size_t {
        for (size_t k = 0; k < name.size(); ++k) {
            if (p + k >= s.size() || !equal_ignore_case(s[p + k], name[k])) return kNone;
        }
        return p + name.size();
    };
    static constexpr std::u32string_view names[] = {
        U"b", U"i", U"u", U"s", U"d", U"em", U"strong", U"br", U"p", U"span", U"font", U"color", U"size", U"ruby",
        U"rb", U"sup", U"sub", U"center", U"div", U"title", U"ix"};
    for (const auto name : names) {
        size_t q = name_at(name);
        if (q == kNone) continue;
        if (name == U"s") q += run(s, q, s.size(), is_decimal);
        const size_t e = tail(q);
        if (e != kNone) return e;
    }
    if (at(s, p) == U'@') {
        const size_t r = run(s, p + 1, s.size(), [](char32_t c) { return is_alnum(c) || c == U'_' || c == U'.'; });
        if (r >= 1) return tail(p + 1 + r);
    }
    return kNone;
}

// _ANGLE: <([^<>\n]{1,60})>
size_t angle(const U32 & s, size_t i) {
    if (s[i] != U'<') return kNone;
    const size_t r = run(s, i + 1, 60, [](char32_t c) { return c != U'<' && c != U'>' && c != U'\n'; });
    return r >= 1 && r <= 60 && at(s, i + 1 + r) == U'>' ? i + 2 + r : kNone;
}

U32 angle_replacement(const U32 & s, size_t begin, size_t end) {
    const U32 inner = strip(std::u32string_view(s).substr(begin + 1, end - begin - 2));
    if (auto canon = canonical_tag(inner, true); !canon.empty()) return canon;
    if (filled_pauses().count(utf8(key(inner)))) return inner;
    if (inner.size() > 1 && event_like(inner) && !has_cjk_char(inner)) return U"[" + title(inner) + U"]";
    return gap(s, begin, end);
}

// _FW_SQUARE: ［([^［］\n]{1,60})］|【([^【】\n]{1,60})】
size_t fullwidth_square(const U32 & s, size_t i) {
    for (const auto & brackets : {std::pair{U'\uFF3B', U'\uFF3D'}, std::pair{U'\u3010', U'\u3011'}}) {
        const char32_t open = brackets.first;
        const char32_t close = brackets.second;
        if (s[i] != open) continue;
        const size_t r = run(s, i + 1, 60, [&](char32_t c) { return c != open && c != close && c != U'\n'; });
        if (r >= 1 && r <= 60 && at(s, i + 1 + r) == close) return i + 2 + r;
    }
    return kNone;
}

// _STAR_TAG: \*+(\[[^\[\]\n]{1,60}\])\*+
size_t star_tag(const U32 & s, size_t i) {
    const size_t stars = run(s, i, s.size(), [](char32_t c) { return c == U'*'; });
    if (stars == 0 || at(s, i + stars) != U'[') return kNone;
    const size_t q = i + stars + 1;
    const size_t r = run(s, q, 60, [](char32_t c) { return c != U'[' && c != U']' && c != U'\n'; });
    if (r < 1 || r > 60 || at(s, q + r) != U']') return kNone;
    const size_t trailing = run(s, q + r + 1, s.size(), [](char32_t c) { return c == U'*'; });
    return trailing ? q + r + 1 + trailing : kNone;
}

// _BOLD: \*\*([^*\n]{1,200})\*\*
size_t bold(const U32 & s, size_t i) {
    if (!starts_at(s, i, U"**")) return kNone;
    const size_t r = run(s, i + 2, 200, [](char32_t c) { return c != U'*' && c != U'\n'; });
    return r >= 1 && r <= 200 && starts_at(s, i + 2 + r, U"**") ? i + 4 + r : kNone;
}

// _HEX_COLOR: \[[0-9A-Fa-f]{6,8}\]
size_t hex_color(const U32 & s, size_t i) {
    if (s[i] != U'[') return kNone;
    const size_t r = run(s, i + 1, 8, [](char32_t c) {
        return (c >= U'0' && c <= U'9') || (c >= U'A' && c <= U'F') || (c >= U'a' && c <= U'f');
    });
    return r >= 6 && r <= 8 && at(s, i + 1 + r) == U']' ? i + 2 + r : kNone;
}

// _SQUARE: \[([^\[\]\n]{0,80})\]
size_t square(const U32 & s, size_t i) {
    if (s[i] != U'[') return kNone;
    const size_t r = run(s, i + 1, 80, [](char32_t c) { return c != U'[' && c != U']' && c != U'\n'; });
    return r <= 80 && at(s, i + 1 + r) == U']' ? i + 2 + r : kNone;
}

bool is_speaker_tag(std::u32string_view whole) {  // _SPEAKER.fullmatch: \[speaker \d{1,2}\]
    if (whole.size() < 11 || whole.size() > 12 || whole.substr(0, 9) != U"[speaker " || whole.back() != U']') {
        return false;
    }
    for (size_t k = 9; k + 1 < whole.size(); ++k) {
        if (!is_decimal(whole[k])) return false;
    }
    return true;
}

U32 square_replacement(const U32 & s, size_t begin, size_t end) {
    const std::u32string_view whole = std::u32string_view(s).substr(begin, end - begin);
    const std::u32string_view inner = whole.substr(1, whole.size() - 2);
    if (is_speaker_tag(whole)) return U32(whole);
    const U32 core = strip(inner);
    if (core.empty()) return gap(s, begin, end);
    if (auto canon = canonical_tag(inner, false); !canon.empty()) return canon;
    const bool glued = begin > 0 && is_alnum(s[begin - 1]);
    // core[:1].islower() as category Ll: Other_Lowercase letters such as ª or ʰ do not start an event here.
    if (!glued && core.size() >= 3 && event_like(core) && category(core[0]) == UTF8PROC_CATEGORY_LL) {
        return U"[" + title(core) + U"]";
    }
    return U32(whole);
}

}  // namespace

std::string normalize_tags(const std::string & text) {
    if (text.empty()) return text;
    U32 s;
    for (const char32_t c : text::utf8_to_utf32(text)) {
        if (c == U'\r') {
            s.push_back(U' ');
        } else if (!is_dropped(c)) {
            s.push_back(c);
        }
    }
    auto gap_of = [](const U32 & t, size_t b, size_t e) { return gap(t, b, e); };
    if (has(s, U"[")) s = speaker_variants(s);
    if (has(s, U"<") || has(s, U"[") || has(s, U"**")) s = substitute(s, foreign_speaker, gap_of);
    if (has(s, U"<")) {
        s = substitute(s, whisper_special, gap_of);
        s = substitute(s, ruby_annotation, [](const U32 &, size_t, size_t) { return U32(); });
        s = substitute(s, ruby, [](const U32 & t, size_t b, size_t e) {
            const size_t open = t.find(U'>', b);
            return t.substr(open + 1, e - 4 - open - 1);
        });
        s = substitute(s, furigana, [](const U32 &, size_t, size_t) { return U32(); });
        s = substitute(s, markup, gap_of);
        s = substitute(s, angle, angle_replacement);
    }
    if (has(s, U"\uFF3B") || has(s, U"\u3010")) {
        s = substitute(s, fullwidth_square, [](const U32 & t, size_t b, size_t e) {
            const U32 inner = t.substr(b + 1, e - b - 2);
            const U32 canon = canonical_tag(inner, false);
            return canon.empty() ? inner : canon;
        });
    }
    if (has(s, U"*")) {
        s = substitute(s, star_tag, [](const U32 & t, size_t b, size_t) {
            const size_t open = t.find(U'[', b);
            return t.substr(open, t.find(U']', open) + 1 - open);
        });
        s = substitute(s, bold, [](const U32 & t, size_t b, size_t e) { return t.substr(b + 2, e - b - 4); });
    }
    if (has(s, U"[")) {
        s = substitute(s, hex_color, gap_of);
        s = substitute(s, square, square_replacement);
    }
    const auto spaces = [](char32_t c) { return c == U' ' || c == U'\t' || c == 0x3000; };
    s = substitute(s, [&](const U32 & t, size_t i) {
        const size_t r = run(t, i, t.size(), spaces);
        return r >= 2 ? i + r : kNone;
    }, [](const U32 &, size_t, size_t) { return U32(U" "); });
    return utf8(strip(s));
}

}  // namespace engine::models::zonos3::small
