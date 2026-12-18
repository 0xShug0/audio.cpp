// ZONOS3-Small chat format v1: ports of zonos3/prompt.py, zonos3/program.py, the chat helpers of zonos3/tokenizer.py
// and the pause helpers of zonos3/config.py. Text positions and lengths are code points, as Python's str.
#include "engine/community_models/zonos3_small/prompt.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"

#include <utf8proc.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace engine::models::zonos3::small {
namespace {

using U32 = std::u32string;

constexpr double kPauseEdges[10] = {0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0};
constexpr const char * kEarlierInstruction = "Earlier in this recording: \u201c";
constexpr const char * kEarlierInstructionEnd = "\u201d";

bool is_space(char32_t c) { return text::is_extended_whitespace(c); }  // str.isspace
bool is_decimal(char32_t c) { return utf8proc_category(static_cast<utf8proc_int32_t>(c)) == UTF8PROC_CATEGORY_ND; }

// Value of a decimal digit: Unicode digits come in runs of ten starting at zero.
int digit_value(char32_t c) {
    if (c >= U'0' && c <= U'9') return static_cast<int>(c - U'0');
    char32_t zero = c;
    while (zero > 0 && is_decimal(zero - 1)) --zero;
    return static_cast<int>((c - zero) % 10);
}

size_t digits(const U32 & s, size_t i, size_t limit) {
    size_t n = 0;
    while (i + n < s.size() && n <= limit && is_decimal(s[i + n])) ++n;
    return n;
}

bool starts_at(const U32 & s, size_t i, std::u32string_view literal) {
    return s.size() >= i + literal.size() && std::u32string_view(s).substr(i, literal.size()) == literal;
}

char32_t at(const U32 & s, size_t i) { return i < s.size() ? s[i] : 0; }

std::string utf8(std::u32string_view s) { return text::utf32_to_utf8(s); }

U32 strip(std::u32string_view s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && is_space(s[a])) ++a;
    while (b > a && is_space(s[b - 1])) --b;
    return U32(s.substr(a, b - a));
}

// A match of SPECIAL_SURFACE:
// \[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]
struct Surface {
    size_t begin = 0;
    size_t end = 0;
    bool pause = false;
    bool backchannel = false;
    int k = 0;         // speaker / backchannel
    double p = 0.0;    // pause seconds
};

bool surface_at(const U32 & s, size_t i, Surface & m) {
    if (s[i] != U'[') return false;
    const bool bc = starts_at(s, i + 1, U"backchannel:");
    const size_t p = i + 1 + (bc ? 12 : 0);
    if (starts_at(s, p, U"speaker") && (at(s, p + 7) == U':' || at(s, p + 7) == U' ')) {
        const size_t n = digits(s, p + 8, 2);
        if (n >= 1 && n <= 2 && at(s, p + 8 + n) == U']') {
            m = Surface{i, p + 9 + n, false, bc, 0, 0.0};
            for (size_t d = 0; d < n; ++d) m.k = 10 * m.k + digit_value(s[p + 8 + d]);
            return true;
        }
    }
    if (starts_at(s, i + 1, U"pause:")) {
        size_t q = i + 7;
        const size_t n = digits(s, q, s.size());
        if (n == 0) return false;
        q += n;
        if (at(s, q) == U'.' && is_decimal(at(s, q + 1))) q += 1 + digits(s, q + 1, s.size());
        const size_t number_end = q;
        if (at(s, q) == U's') ++q;
        if (at(s, q) != U']') return false;
        // Python float(): the digits as one integer over a power of ten (correctly rounded for typed pause lengths).
        double mantissa = 0.0;
        double scale = 1.0;
        bool fraction = false;
        for (size_t d = i + 7; d < number_end; ++d) {
            if (s[d] == U'.') {
                fraction = true;
                continue;
            }
            mantissa = 10.0 * mantissa + digit_value(s[d]);
            if (fraction) scale *= 10.0;
        }
        m = Surface{i, q + 1, true, false, 0, mantissa / scale};
        return true;
    }
    return false;
}

std::vector<Surface> surfaces(const U32 & s) {  // SPECIAL_SURFACE.finditer
    std::vector<Surface> out;
    Surface m;
    for (size_t i = 0; i < s.size();) {
        if (surface_at(s, i, m)) {
            out.push_back(m);
            i = m.end;
        } else {
            ++i;
        }
    }
    return out;
}

void check_speaker(int k) {
    if (k < 1 || k > 16) {
        throw runtime::InvalidRequestError("speaker " + std::to_string(k) + " is out of range: speakers are 1..16");
    }
}

Row text_row(int32_t id) {
    Row row;
    row.fill(kAudioPad);
    row[kCodebooks] = id;
    return row;
}

Row audio_row(const int32_t * codes) {
    Row row;
    std::copy(codes, codes + kCodebooks, row.begin());
    row[kCodebooks] = kTextPad;
    return row;
}

void push_text(std::vector<Op> & ops, std::vector<int32_t> ids) {  // _text
    if (!ids.empty()) ops.push_back(text_op(std::move(ids)));
}

// _by_appearance: speakers renumbered by first appearance (history turns, then tags of the text); voices listed in
// that order.
struct Appearance {
    std::string text;
    std::vector<size_t> voices;                       // indices into the request's voices
    std::vector<std::pair<int, std::string>> history; // (speaker, text) of each history turn
};

Appearance by_appearance(const std::string & text, size_t n_voices, const std::vector<HistoryTurn> & history) {
    Appearance out{text, {}, {}};
    for (size_t v = 0; v < n_voices; ++v) out.voices.push_back(v);
    for (const auto & h : history) out.history.emplace_back(h.speaker, h.text);
    const U32 body = text::utf8_to_utf32(text);
    std::vector<U32> history_bodies;
    std::vector<int> order;
    auto note = [&](int k) {
        if (std::find(order.begin(), order.end(), k) == order.end()) order.push_back(k);
    };
    auto note_tags = [&](const U32 & s) {
        for (const auto & m : surfaces(s)) {
            if (!m.pause) note(m.k);
        }
    };
    for (const auto & h : history) {
        history_bodies.push_back(text::utf8_to_utf32(h.text));
        note(h.speaker);
        note_tags(history_bodies.back());
    }
    note_tags(body);
    const int n = static_cast<int>(n_voices);
    if (n < 2 || std::any_of(order.begin(), order.end(), [&](int k) { return k < 1 || k > n; })) return out;
    std::vector<int> perm = order;
    for (int k = 1; k <= n; ++k) {
        if (std::find(order.begin(), order.end(), k) == order.end()) perm.push_back(k);
    }
    std::vector<int> renumbered(static_cast<size_t>(n) + 1);
    bool identity = true;
    for (int i = 0; i < n; ++i) {
        renumbered[static_cast<size_t>(perm[static_cast<size_t>(i)])] = i + 1;
        identity = identity && perm[static_cast<size_t>(i)] == i + 1;
    }
    if (identity) return out;
    auto renumber = [&](const U32 & s) {
        std::string result;
        size_t pos = 0;
        for (const auto & m : surfaces(s)) {
            if (m.pause) continue;
            result += utf8(std::u32string_view(s).substr(pos, m.begin - pos));
            result += std::string("[") + (m.backchannel ? "backchannel:" : "") + "speaker:" +
                std::to_string(renumbered[static_cast<size_t>(m.k)]) + "]";
            pos = m.end;
        }
        return result + utf8(std::u32string_view(s).substr(pos));
    };
    out.text = renumber(body);
    for (size_t v = 0; v < n_voices; ++v) out.voices[v] = static_cast<size_t>(perm[v] - 1);
    for (size_t i = 0; i < history.size(); ++i) {
        out.history[i] = {renumbered[static_cast<size_t>(history[i].speaker)], renumber(history_bodies[i])};
    }
    return out;
}

// _speaker_turns: [(k, turn text)] when the text opens with a [speaker:k] tag and every turn has text.
std::optional<std::vector<std::pair<int, std::string>>> speaker_turns(const U32 & s, const std::vector<Surface> & marks) {
    std::vector<const Surface *> tags;
    for (const auto & m : marks) {
        if (!m.pause && !m.backchannel) tags.push_back(&m);
    }
    if (tags.empty() || !strip(std::u32string_view(s).substr(0, tags[0]->begin)).empty()) return std::nullopt;
    std::vector<std::pair<int, std::string>> turns;
    for (size_t t = 0; t < tags.size(); ++t) {
        const size_t end = t + 1 < tags.size() ? tags[t + 1]->begin : s.size();
        const U32 turn = strip(std::u32string_view(s).substr(tags[t]->end, end - tags[t]->end));
        if (turn.empty()) return std::nullopt;
        turns.emplace_back(tags[t]->k, utf8(turn));
    }
    return turns;
}

bool is_cjk(char32_t c) {  // prompt._CJK
    return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x9FFF) || (c >= 0xAC00 && c <= 0xD7AF) ||
        (c >= 0xF900 && c <= 0xFAFF);
}

// _recent_words: the longest tail of `text` starting at a word (in CJK text at any character) whose tokens fit.
std::string recent_words(const Zonos3Tokenizer & tokenizer, const std::string & text, int limit) {
    U32 s;
    for (const char32_t c : text::utf8_to_utf32(text)) {  // " ".join(text.split())
        if (is_space(c)) {
            if (!s.empty() && s.back() != U' ') s.push_back(U' ');
        } else {
            s.push_back(c);
        }
    }
    if (!s.empty() && s.back() == U' ') s.pop_back();
    if (limit < 1 || s.empty()) return {};
    const size_t span = 32 * static_cast<size_t>(limit);  // no token spans more than 32 characters
    const size_t lo = s.size() > span ? s.size() - span : 0;
    std::vector<size_t> cuts;
    for (size_t i = lo; i < s.size(); ++i) {
        if (s[i] != U' ' && (i == 0 || s[i - 1] == U' ' || is_cjk(s[i]) || is_cjk(s[i - 1]))) cuts.push_back(i);
    }
    size_t a = 0;
    size_t b = cuts.size();
    while (a < b) {  // binary search: a later cut never gives more tokens
        const size_t mid = (a + b) / 2;
        const auto ids = chat_text_ids(tokenizer, " " + utf8(std::u32string_view(s).substr(cuts[mid])));
        if (static_cast<int>(ids.size()) <= limit) {
            b = mid;
        } else {
            a = mid + 1;
        }
    }
    return a < cuts.size() ? utf8(std::u32string_view(s).substr(cuts[a])) : std::string();
}

}  // namespace

// ---------------------------------------------------------------------------------------------- text preparation
int pause_bucket(double seconds) {  // bisect_right(PAUSE_EDGES, seconds + 1e-9)
    const double x = seconds + 1e-9;
    return static_cast<int>(std::upper_bound(std::begin(kPauseEdges), std::end(kPauseEdges), x) - std::begin(kPauseEdges));
}

std::string pause_surface(int k) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "[pause:%g]", kPauseEdges[k - 1]);
    return buffer;
}

std::string drop_short_pauses(const std::string & text) {
    const U32 s = text::utf8_to_utf32(text);
    U32 out;
    size_t pos = 0;
    bool removed = false;
    for (const auto & m : surfaces(s)) {
        if (!m.pause || pause_bucket(m.p) != 0) continue;
        out.append(s, pos, m.begin - pos);
        pos = m.end;
        removed = true;
    }
    if (!removed) return text;
    out.append(s, pos);
    U32 collapsed;  // re.sub(r"[ \t]{2,}", " ", out)
    for (size_t i = 0; i < out.size();) {
        size_t n = 0;
        while (i + n < out.size() && (out[i + n] == U' ' || out[i + n] == U'\t')) ++n;
        if (n >= 2) {
            collapsed.push_back(U' ');
            i += n;
        } else {
            collapsed.push_back(out[i++]);
        }
    }
    return utf8(strip(collapsed));
}

std::string drop_enclosing_quote(const std::string & text) {
    static constexpr std::pair<char32_t, char32_t> pairs[] = {
        {U'\u201C', U'\u201D'}, {U'\u201E', U'\u201C'}, {U'\u00AB', U'\u00BB'}, {U'\u2039', U'\u203A'},
        {U'\u300C', U'\u300D'}, {U'\u300E', U'\u300F'}, {U'\u2018', U'\u2019'}, {U'"', U'"'}};
    const U32 s = strip(text::utf8_to_utf32(text));
    if (s.empty()) return {};
    for (const auto & [open, close] : pairs) {
        if (s[0] != open) continue;
        const bool closed = s.size() > 1 && s.back() == close;
        return utf8(strip(std::u32string_view(s).substr(1, s.size() - (closed ? 2 : 1))));
    }
    return utf8(s);
}

int chunk_max_frames(const std::string & text) {
    const double n = static_cast<double>(text::count_codepoints(text));
    return std::min(600 * 15, static_cast<int>(std::ceil(15 * (5 + 0.3 * n))));
}

std::vector<int32_t> text_ids(const Zonos3Tokenizer & tokenizer, const std::string & text) {
    auto ids = tokenizer.bpe_ids(text);
    for (auto & id : ids) id += kBpeOffset;
    return ids;
}

std::vector<int32_t> chat_text_ids(const Zonos3Tokenizer & tokenizer, const std::string & text) {
    const U32 s = text::utf8_to_utf32(text);
    std::vector<int32_t> out;
    size_t pos = 0;
    auto append = [&](size_t end) {
        const auto ids = text_ids(tokenizer, utf8(std::u32string_view(s).substr(pos, end - pos)));
        out.insert(out.end(), ids.begin(), ids.end());
    };
    for (const auto & m : surfaces(s)) {
        int32_t special = 0;
        if (m.pause) {
            const int k = pause_bucket(m.p);
            if (k == 0) continue;
            special = pause_id(k);
        } else {
            if (m.k < 1 || m.k > 16) continue;
            special = m.backchannel ? backchannel_id(m.k) : speaker_id(m.k);
        }
        if (m.begin > pos) append(m.begin);
        out.push_back(special);
        pos = m.end;
    }
    if (pos < s.size()) append(s.size());
    return out;
}

std::string map_outside_special_surfaces(const std::string & text,
                                         const std::function<std::string(const std::string &)> & transform) {
    const U32 s = text::utf8_to_utf32(text);
    std::string out;
    size_t pos = 0;
    for (const auto & m : surfaces(s)) {
        if (m.begin > pos) out += transform(utf8(std::u32string_view(s).substr(pos, m.begin - pos)));
        out += utf8(std::u32string_view(s).substr(m.begin, m.end - m.begin));
        pos = m.end;
    }
    if (pos < s.size()) out += transform(utf8(std::u32string_view(s).substr(pos)));
    return out;
}

bool has_speaker_tags(const std::string & text) {
    const auto found = surfaces(text::utf8_to_utf32(text));
    return std::any_of(found.begin(), found.end(), [](const Surface & m) { return !m.pause; });
}

namespace {

// tokenizer.special_surface: the typed form of a chat special that may appear in generated text.
std::optional<std::string> special_surface(int32_t id) {
    if (id >= speaker_id(1) && id <= speaker_id(16)) return "[speaker:" + std::to_string(id - speaker_id(0)) + "]";
    if (id >= backchannel_id(1) && id <= backchannel_id(16)) {
        return "[backchannel:speaker:" + std::to_string(id - backchannel_id(0)) + "]";
    }
    if (id >= pause_id(1) && id <= pause_id(10)) return pause_surface(id - pause_id(0));
    return std::nullopt;
}

}  // namespace

StreamDecoder::StreamDecoder(const Zonos3Tokenizer & tokenizer) : tokenizer_(tokenizer) {}

std::string StreamDecoder::push(int32_t model_id) {
    if (model_id >= kBpeOffset && model_id < kBpeOffset + tokenizer_.vocab_size()) {
        pending_ += tokenizer_.token_bytes(model_id - kBpeOffset);
        return text::consume_utf8_prefix(pending_);  // an incomplete trailing character waits for the next push
    }
    const auto surface = special_surface(model_id);
    if (!surface) return {};
    return flush() + *surface;
}

std::string StreamDecoder::flush() {
    std::string out = text::repair_utf8(pending_);
    pending_.clear();
    return out;
}

// ---------------------------------------------------------------------------------------------- prompt rows
Op text_op(std::vector<int32_t> ids) {
    Op op;
    op.kind = Op::Kind::Text;
    op.ids = std::move(ids);
    return op;
}

Op ctx_op(ContextAudio audio, int x) {
    Op op;
    op.kind = Op::Kind::Ctx;
    op.frames = audio.frames;
    op.latents = std::move(audio.latents);
    op.x = x;
    return op;
}

Op span_op(std::vector<int32_t> codes, bool closed) {
    Op op;
    op.kind = Op::Kind::Span;
    op.frames = static_cast<int>(codes.size() / kCodebooks);
    op.codes = std::move(codes);
    op.closed = closed;
    return op;
}

namespace {

int op_rows(const Op & op) {
    switch (op.kind) {
    case Op::Kind::Text: return static_cast<int>(op.ids.size());
    case Op::Kind::Ctx: return (op.frames + op.x - 1) / op.x;
    case Op::Kind::Span: return op.frames + (op.closed ? kCodebooks : 0);
    }
    return 0;
}

void check_codes(const Op & op) {
    if (op.frames < 1 || op.codes.size() != static_cast<size_t>(op.frames) * kCodebooks) {
        throw runtime::InvalidRequestError("zonos3_small: expected non-empty audio codes [frames, 10]");
    }
}

}  // namespace

int count_rows(const std::vector<Op> & ops) {
    int n = 0;
    for (const auto & op : ops) n += op_rows(op);
    return n;
}

std::vector<int32_t> shear(const int32_t * codes, int frames, bool closed) {
    const int n = frames + (closed ? kCodebooks : 0);
    std::vector<int32_t> out(static_cast<size_t>(n) * kCodebooks, kAudioPad);
    for (int j = 0; j < n; ++j) {
        for (int c = 0; c < kCodebooks; ++c) {
            const int f = j - c;
            if (f >= 0 && f < frames) {
                out[static_cast<size_t>(j) * kCodebooks + c] = codes[static_cast<size_t>(f) * kCodebooks + c];
            } else if (f == frames) {
                out[static_cast<size_t>(j) * kCodebooks + c] = kEoa;
            }
        }
    }
    return out;
}

Rows build_rows(const std::vector<Op> & ops, int max_rows) {
    const int n = count_rows(ops);
    if (n > max_rows) {
        throw runtime::InvalidRequestError("zonos3_small: the prompt has " + std::to_string(n) +
                                           " rows, more than " + std::to_string(max_rows));
    }
    Rows rows;
    rows.n = n;
    rows.tokens.assign(static_cast<size_t>(n) * kRowWidth, kAudioPad);
    for (int r = 0; r < n; ++r) rows.tokens[static_cast<size_t>(r) * kRowWidth + kCodebooks] = kTextPad;
    int r = 0;
    for (const auto & op : ops) {
        const int k = op_rows(op);
        if (op.kind == Op::Kind::Text) {
            for (int t = 0; t < k; ++t) {
                rows.tokens[static_cast<size_t>(r + t) * kRowWidth + kCodebooks] = op.ids[static_cast<size_t>(t)];
            }
        } else if (op.kind == Op::Kind::Ctx) {
            if (op.frames < 1 || op.latents.empty() || op.latents.size() % static_cast<size_t>(op.frames) != 0) {
                throw runtime::InvalidRequestError("zonos3_small: expected non-empty latents [frames, latent_dim]");
            }
            rows.ctx.push_back(CtxSegment{r, k, op.x, op.latents, op.frames});
        } else {
            check_codes(op);
            const auto sheared = shear(op.codes.data(), op.frames, op.closed);
            for (int t = 0; t < k; ++t) {
                std::copy_n(sheared.begin() + static_cast<std::ptrdiff_t>(t) * kCodebooks, kCodebooks,
                            rows.tokens.begin() + static_cast<std::ptrdiff_t>(r + t) * kRowWidth);
            }
        }
        r += k;
    }
    return rows;
}

// ---------------------------------------------------------------------------------------------- programs
AudioControls Program::audio_controls() const { throw std::logic_error("zonos3_small: program is not sampling audio"); }
TextControls Program::text_controls() const { throw std::logic_error("zonos3_small: program is not sampling text"); }
void Program::on_audio(const int32_t *, ProgramEvents &) {
    throw std::logic_error("zonos3_small: program is not sampling audio");
}
void Program::on_text(int32_t, ProgramEvents &) { throw std::logic_error("zonos3_small: program is not sampling text"); }

AudioSpan::AudioSpan(int max_frames, std::vector<int32_t> prefix)
    : prefix_(std::move(prefix)), f0_(static_cast<int>(prefix_.size() / kCodebooks)) {
    if (max_frames < 1) throw runtime::InvalidRequestError("zonos3_small: max_frames must be >= 1");
    max_frames_ = f0_ + max_frames;
    j_ = f0_;
    emitted_ = f0_;
}

bool AudioSpan::complete() const { return end_ >= 0 && j_ > end_ + kCodebooks - 1; }

AudioControls AudioSpan::controls() const {
    AudioControls out;
    out.force.fill(-1);
    for (int c = 0; c < kCodebooks; ++c) {
        const int f = j_ - c;
        if (f >= 0 && f < f0_) {
            out.force[static_cast<size_t>(c)] = prefix_[static_cast<size_t>(f) * kCodebooks + c];
        } else {
            out.allow_eoa[static_cast<size_t>(c)] = f >= std::max(f0_, 1);
        }
    }
    if (end_ < 0 && j_ == max_frames_) out.force[0] = kEoa;
    return out;
}

void AudioSpan::push(const int32_t * codes, std::vector<int32_t> & frames) {
    const int j = j_;
    rows_.insert(rows_.end(), codes, codes + kCodebooks);
    if (end_ < 0) {
        for (int c = kCodebooks - 1; c >= 0; --c) {
            if (codes[c] != kEoa) continue;
            end_ = std::max(j - c, 0);
            length_stop_ = j == max_frames_ && c == 0;
            break;
        }
    }
    ++j_;
    const int last = j - (kCodebooks - 1);  // the frame whose codebook 9 this row holds
    const int stop = end_ < 0 ? last + 1 : std::min(last + 1, end_);
    for (int f = emitted_; f < stop; ++f) {
        for (int c = 0; c < kCodebooks; ++c) {
            const int32_t code = rows_[static_cast<size_t>(f + c - f0_) * kCodebooks + c];
            frames.push_back(std::min(code, kCodebookSize - 1));
        }
    }
    emitted_ = std::max(emitted_, stop);
}

AudioOnce::AudioOnce(int max_frames, std::vector<int32_t> prefix) : span_(max_frames, std::move(prefix)) {
    max_rows = max_frames + kCodebooks;
}

Mode AudioOnce::mode() { return span_.complete() ? Mode::Done : Mode::Audio; }

AudioControls AudioOnce::audio_controls() const { return span_.controls(); }

void AudioOnce::on_audio(const int32_t * codes, ProgramEvents & events) {
    span_.push(codes, events.frames);
    if (span_.complete()) {
        events.finished = span_.length_stop() ? "length" : "stop";
    } else {
        pending.push_back(audio_row(codes));
    }
}

TextOnce::TextOnce(const Zonos3Tokenizer & tokenizer, TextMask mask, int32_t stop_id, int max_tokens)
    : mask_(mask), stop_id_(stop_id), max_tokens_(max_tokens), decoder_(tokenizer) {
    max_rows = max_tokens;
}

Mode TextOnce::mode() { return done_ ? Mode::Done : Mode::Text; }

TextControls TextOnce::text_controls() const { return TextControls{mask_, -1}; }

void TextOnce::on_text(int32_t id, ProgramEvents & events) {
    ++sampled_;
    if (id == stop_id_) {
        events.text += decoder_.flush();
        done_ = true;
        events.finished = "stop";
        return;
    }
    events.text += decoder_.push(id);
    if (sampled_ >= max_tokens_) {
        events.text += decoder_.flush();
        done_ = true;
        events.finished = "length";
        return;
    }
    pending.push_back(text_row(id));
}

namespace {

std::vector<std::pair<int, std::string>> checked_turns(std::vector<std::pair<int, std::string>> turns) {
    if (turns.empty()) throw runtime::InvalidRequestError("zonos3_small: no speaker turns");
    for (const auto & turn : turns) check_speaker(turn.first);
    return turns;
}

}  // namespace

TurnsTts::TurnsTts(const Zonos3Tokenizer & tokenizer, std::vector<std::pair<int, std::string>> turns,
                   std::optional<int> max_frames)
    : tokenizer_(tokenizer), turns_(checked_turns(std::move(turns))), left_(max_frames),
      span_(next_span(turns_[0].second)) {
    // every turn's span, plus the rows written for the turns after the first
    for (const auto & turn : turns_) {
        max_rows += chunk_max_frames(turn.second) + kCodebooks +
            static_cast<int>(chat_text_ids(tokenizer_, turn.second).size()) + 5;
    }
}

AudioSpan TurnsTts::next_span(const std::string & text) const {
    const int budget = chunk_max_frames(text);
    return AudioSpan(left_ ? std::min(budget, *left_) : budget);
}

Mode TurnsTts::mode() { return done_ ? Mode::Done : Mode::Audio; }

AudioControls TurnsTts::audio_controls() const { return span_.controls(); }

void TurnsTts::on_audio(const int32_t * codes, ProgramEvents & events) {
    span_.push(codes, events.frames);
    if (!span_.complete()) {
        pending.push_back(audio_row(codes));
        return;
    }
    if (left_) *left_ -= span_.end();
    ++index_;
    const bool last = index_ == turns_.size();
    if (last || (left_ && *left_ < 1)) {
        done_ = true;
        events.finished = span_.length_stop() || !last ? "length" : "stop";
        return;
    }
    const auto & [k, text] = turns_[index_];
    pending.push_back(audio_row(codes));  // the span's last row, before the next turn's rows
    pending.push_back(text_row(kEnd));
    pending.push_back(text_row(kUser));
    pending.push_back(text_row(speaker_id(k)));
    for (const auto id : chat_text_ids(tokenizer_, text)) pending.push_back(text_row(id));
    pending.push_back(text_row(kAssistant));
    pending.push_back(text_row(kAudio));
    span_ = next_span(text);
}

bool text_allowed(TextMask mask, int32_t id) {
    if (id < 0 || id >= kTextVocab) return false;
    const bool bpe = id >= kBpeOffset + 2 && id < kSystem;  // BPE block without <|endoftext|> / <|pad|>
    switch (mask) {
    case TextMask::None: return true;
    case TextMask::Raw: return bpe || id == kEos;
    case TextMask::Plain: return bpe || id == kEnd;
    case TextMask::Transcript:
        return bpe || id == kEnd || (id >= speaker_id(1) && id <= speaker_id(16)) ||
            (id >= backchannel_id(1) && id <= backchannel_id(16)) || (id >= pause_id(1) && id <= pause_id(10));
    }
    return false;
}

// ---------------------------------------------------------------------------------------------- task prompts
Prompt tts_prompt(const Zonos3Tokenizer & tokenizer, const std::string & text, const std::vector<Reference> & voices,
                  const std::vector<std::string> & instructions, bool pauses, const std::vector<HistoryTurn> & history,
                  std::optional<int> max_frames, int x_tts) {
    const Appearance order = by_appearance(text, voices.size(), history);
    const U32 body = text::utf8_to_utf32(order.text);
    const auto marks = surfaces(body);
    pauses = pauses || std::any_of(marks.begin(), marks.end(), [](const Surface & m) {
        return m.pause && pause_bucket(m.p) != 0;
    });
    std::optional<std::vector<std::pair<int, std::string>>> turns;
    if (pauses && std::any_of(marks.begin(), marks.end(), [](const Surface & m) { return !m.pause && !m.backchannel; })) {
        turns = speaker_turns(body, marks);
        if (!turns) {
            throw runtime::InvalidRequestError(
                "with pause tags or pauses on, text with speaker tags must open with a speaker tag and give every "
                "turn some text");
        }
    }
    Prompt prompt;
    auto & ops = prompt.ops;
    ops.push_back(text_op({kSystem, kTaskTts}));
    if (pauses) ops.push_back(text_op({kPauses}));
    for (size_t k = 1; k <= order.voices.size(); ++k) {  // _references
        const auto & voice = voices[order.voices[k - 1]];
        check_speaker(static_cast<int>(k));
        ops.push_back(text_op({speaker_id(static_cast<int>(k))}));
        if (!voice.transcript.empty()) push_text(ops, chat_text_ids(tokenizer, " " + voice.transcript));
        ops.push_back(text_op({kAudio}));
        ops.push_back(ctx_op(voice, x_tts));
    }
    prompt.cut = voices.empty() ? 0 : static_cast<int>(ops.size());
    for (const auto & instruction : instructions) push_text(ops, chat_text_ids(tokenizer, " " + instruction));
    for (size_t i = 0; i < history.size(); ++i) {
        const auto & [speaker, turn_text] = order.history[i];
        check_speaker(speaker);
        ops.push_back(text_op({kUser, speaker_id(speaker)}));
        push_text(ops, chat_text_ids(tokenizer, turn_text));
        if (history[i].frames > 0) {
            ops.push_back(text_op({kAssistant, kAudio}));
            ops.push_back(span_op(history[i].codes, true));
            ops.push_back(text_op({kEnd}));
        }
    }
    if (turns) {
        const auto & [k, first] = turns->front();
        check_speaker(k);
        ops.push_back(text_op({kUser, speaker_id(k)}));
        push_text(ops, chat_text_ids(tokenizer, first));
        ops.push_back(text_op({kAssistant, kAudio}));
        prompt.program = std::make_unique<TurnsTts>(tokenizer, std::move(*turns), max_frames);
        return prompt;
    }
    ops.push_back(text_op({kUser}));
    push_text(ops, chat_text_ids(tokenizer, order.text));
    ops.push_back(text_op({kAssistant, kAudio}));
    prompt.program = std::make_unique<AudioOnce>(max_frames && *max_frames ? *max_frames : chunk_max_frames(order.text));
    return prompt;
}

std::vector<std::string> asr_instructions(const Zonos3Tokenizer & tokenizer, const std::vector<std::string> & instructions,
                                          bool speaker_labels, const std::string & context, bool pauses) {
    if (pauses && speaker_labels) {
        throw runtime::InvalidRequestError(
            "pauses and speaker_labels cannot be combined: the model learned pause marking only on transcripts "
            "without speaker labels");
    }
    std::vector<std::string> out;
    if (speaker_labels) out.emplace_back(kSpeakerLabelInstruction);
    out.insert(out.end(), instructions.begin(), instructions.end());
    int used = 0;
    for (const auto & t : out) used += static_cast<int>(chat_text_ids(tokenizer, " " + t).size());
    if (used > kInstructionTokens) {
        throw runtime::InvalidRequestError("the instructions take " + std::to_string(used) +
                                           " tokens; a transcription takes at most " +
                                           std::to_string(kInstructionTokens));
    }
    if (!context.empty()) {
        const std::string wrapper_text = std::string(" ") + kEarlierInstruction + kEarlierInstructionEnd;
        const int wrapper = static_cast<int>(chat_text_ids(tokenizer, wrapper_text).size());
        const auto recent = recent_words(tokenizer, context, kInstructionTokens - used - wrapper - 2);
        if (!recent.empty()) out.push_back(kEarlierInstruction + recent + kEarlierInstructionEnd);
    }
    return out;
}

Prompt asr_prompt(const Zonos3Tokenizer & tokenizer, const ContextAudio & audio, int x_user,
                  const std::vector<std::string> & instructions, bool pauses, int max_tokens) {
    Prompt prompt;
    auto & ops = prompt.ops;
    ops.push_back(text_op({kSystem, kTaskAsr}));
    if (pauses) ops.push_back(text_op({kPauses}));
    for (const auto & instruction : instructions) push_text(ops, chat_text_ids(tokenizer, " " + instruction));
    ops.push_back(text_op({kUser, kAudio}));
    ops.push_back(ctx_op(audio, x_user));
    ops.push_back(text_op({kAssistant}));
    prompt.program = std::make_unique<TextOnce>(tokenizer, TextMask::Transcript, kEnd, max_tokens);
    return prompt;
}

std::string translate_instruction(const std::string & language) {
    return "Translate the speech into " + language + ".";
}

}  // namespace engine::models::zonos3::small
