#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/decoders/ctc_host_decoder.h"
#include "engine/framework/io/binary.h"
#include "engine/framework/io/text.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/tokenizers/llama_bpe.h"
#include "normalizer.h"
#include <utf8proc.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace engine::models::cohere_asr2 {
namespace {
namespace prep = engine::text::normalization;
bool cjk(int32_t cp) {
    return text::cjk_unified_ideographs_block.contains(cp) || text::cjk_extension_a_block.contains(cp) ||
        text::cjk_extension_b_block.contains(cp) || text::cjk_extension_c_block.contains(cp) ||
        text::cjk_extension_d_block.contains(cp) || text::cjk_extension_e_block.contains(cp) ||
        text::cjk_compatibility_ideographs_block.contains(cp) || text::cjk_compatibility_ideographs_supplement_block.contains(cp) ||
        text::kana.contains(cp) || text::katakana_phonetic_extensions_block.contains(cp) || (cp >= 0xff66 && cp <= 0xff9f);
}
std::string case_fold(const std::string & text) {
    constexpr auto options = static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_CASEFOLD);
    uint8_t * raw = nullptr;
    const auto n = utf8proc_map(reinterpret_cast<const uint8_t *>(text.data()), text.size(), &raw, options);
    const std::unique_ptr<uint8_t, decltype(&std::free)> owned(raw, &std::free);
    if (n < 0) throw std::runtime_error(std::string("Cohere alignment normalization: ") + utf8proc_errmsg(n));
    return std::string(reinterpret_cast<const char *>(raw), static_cast<size_t>(n));
}

// Runs body(first, last) over [0, frames) on up to max_threads threads; a short range stays on the caller's thread.
template <typename Body> void parallel_frames(int64_t frames, int max_threads, Body && body) {
    const int64_t threads = std::min<int64_t>(max_threads, frames / 32);
    if (threads <= 1) { body(int64_t{0}, frames); return; }
    const int64_t step = (frames + threads - 1) / threads;
    std::vector<std::thread> pool;
    for (int64_t first = step; first < frames; first += step)
        pool.emplace_back([&body, first, last = std::min(frames, first + step)] { body(first, last); });
    body(int64_t{0}, std::min(frames, step));
    for (auto & thread : pool) thread.join();
}

// The reference maximizes log-sigmoid boundary scores near CTC anchors,
// requiring each word to last at least min_duration spectrogram frames.
bool refine_boundaries(std::vector<runtime::WordTimestamp> & words, const std::vector<float> & logits,
    int window, double penalty, int min_duration) {
    if (words.empty()) return true;
    std::vector<double> previous;
    std::vector<std::vector<int>> pointers;
    std::vector<int> starts;
    int previous_low = 0;
    const int frames = static_cast<int>(logits.size() / 2);
    for (size_t b = 0; b < words.size() * 2; ++b) {
        const int anchor = static_cast<int>((b % 2 ? words[b / 2].span.end_sample : words[b / 2].span.start_sample) / 160);
        const int low = std::max(0, anchor - window), high = std::min(frames, anchor + window);
        if (low > high) return false;
        std::vector<double> running(previous.size());
        std::vector<int> best_index(previous.size());
        for (size_t i = 0; i < previous.size(); ++i) {
            if (i == 0 || previous[i] >= running[i - 1]) { running[i] = previous[i]; best_index[i] = static_cast<int>(i); }
            else { running[i] = running[i - 1]; best_index[i] = best_index[i - 1]; }
        }
        std::vector<double> values(static_cast<size_t>(high - low + 1), -1e18);
        std::vector<int> back(values.size(), 0);
        for (int pos = low; pos <= high; ++pos) {
            const float v = logits[static_cast<size_t>(std::min(pos, frames - 1) * 2 + b % 2)];
            // Match torch's F32 logsigmoid before the reference's F64 DP.
            const double score = static_cast<float>(-std::max(-v, 0.0f) - std::log1p(std::exp(-std::abs(v)))) - penalty * std::abs(pos - anchor);
            const size_t index = static_cast<size_t>(pos - low);
            if (b == 0) values[index] = score;
            else {
                const int latest = std::min(pos - (b % 2 ? min_duration : 0) - previous_low, static_cast<int>(previous.size()) - 1);
                if (latest >= 0 && running[static_cast<size_t>(latest)] > -5e17) {
                    values[index] = score + running[static_cast<size_t>(latest)];
                    back[index] = previous_low + best_index[static_cast<size_t>(latest)];
                }
            }
        }
        if (*std::max_element(values.begin(), values.end()) < -5e17) return false;
        starts.push_back(low);
        pointers.push_back(std::move(back));
        previous = std::move(values);
        previous_low = low;
    }
    int position = previous_low + static_cast<int>(std::max_element(previous.begin(), previous.end()) - previous.begin());
    for (size_t b = words.size() * 2; b-- > 0;) {
        auto & span = words[b / 2].span;
        if (b % 2) span.end_sample = int64_t(position) * 160;
        else span.start_sample = int64_t(position) * 160;
        if (b) position = pointers[b][static_cast<size_t>(position - starts[b])];
    }
    return true;
}
}  // namespace

struct AlignmentProcessor::Impl {
    struct Word { std::string text; std::vector<int32_t> labels; };
    const Assets & assets;
    const int threads;
    sentencepiece::NormalizerSpec normalizer_spec;
    std::unique_ptr<sentencepiece::normalizer::Normalizer> normalizer;
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> main_tokenizer, alignment_tokenizer;
    decoders::CtcHostDecoder ctc{0};   // align_path hands it compacted scores: blank is column 0
    int blank, classes, window, min_duration;
    double penalty;

    Impl(const Assets & a, int threads) : assets(a), threads(threads) {
        const auto charsmap = io::read_binary_file(a.resources.require_file("normalizer"));
        normalizer_spec.set_precompiled_charsmap(reinterpret_cast<const char *>(charsmap.data()), charsmap.size());
        normalizer_spec.set_add_dummy_prefix(false);
        normalizer_spec.set_escape_whitespaces(false);
        normalizer_spec.set_remove_extra_whitespaces(false);
        normalizer = std::make_unique<sentencepiece::normalizer::Normalizer>(normalizer_spec);
        if (!normalizer->status().ok()) throw std::runtime_error(normalizer->status().ToString());
        tokenizers::LlamaBpeTokenizerSpec spec;
        // Both use raw UTF-8 BPE with byte fallback, as does the existing
        // Gemma tokenizer lowering. The model has no pre-tokenizer.
        spec.pre_type = tokenizers::LlamaBpePreTokenizer::Gemma4;
        spec.pre_tokenize = [](const std::string & text) { return std::vector<std::string>{text}; };
        spec.tokenizer_json_path = a.resources.require_file("tokenizer");
        main_tokenizer = tokenizers::load_llama_bpe_tokenizer(spec);
        spec.tokenizer_json_path = a.resources.require_file("alignment_tokenizer");
        alignment_tokenizer = tokenizers::load_llama_bpe_tokenizer(spec);
        const auto id = alignment_tokenizer->find_token_id("▁");
        classes = static_cast<int>(a.config.alignment_vocab_size);
        if (!id || *id != classes - 1) throw std::runtime_error("Cohere alignment tokenizer must have the last CTC class as blank");
        blank = *id;
        const auto config = a.resources.parse_json("processor_config");
        window = static_cast<int>(io::json::require_i64(config, "word_boundary_window_frames"));
        min_duration = static_cast<int>(io::json::require_i64(config, "word_boundary_min_duration_frames"));
        penalty = config.require("word_boundary_penalty").as_number();
    }

    std::string prepare(const std::string & text) const {
        std::string normalized;
        std::vector<size_t> offsets;
        const auto status = normalizer->Normalize(text, &normalized, &offsets);
        if (!status.ok()) throw std::runtime_error(status.ToString());
        std::string result = "▁";
        for (char c : normalized) {
            if (c == ' ') result += "▁";
            else result.push_back(c);
        }
        return result;
    }

    std::vector<std::string> split_transcript(const std::string & text, const std::string & language) const {
        int letters = 0, cjk_letters = 0;
        if (language.empty() || language == "auto") {
            for (const auto & c : text::codepoint_spans(text)) {
                if (!text::is_unicode_letter(c.codepoint)) continue;
                ++letters;
                if (cjk(c.codepoint)) ++cjk_letters;
            }
        } else {
            text::count_codepoints(text);  // Validate before SentencePiece can repair malformed input.
        }
        const bool no_space = language == "zh" || language == "ja" || 2 * cjk_letters > letters;
        std::vector<std::string> pieces;
        const auto prepared = prepare(text);
        if (no_space) {
            for (int32_t id : main_tokenizer->encode(prepared, false)) pieces.push_back(assets.tokenizer->decode_ids({id}));
        } else {
            // Metaspace(prepend_scheme="never", split=true), followed by
            // the checkpoint's piece-to-string decoder.
            for (size_t begin = 0; begin < prepared.size();) {
                if (prepared.compare(begin, 3, "▁") == 0) begin += 3;
                const auto next = prepared.find("▁", begin);
                pieces.push_back(prepared.substr(begin, next == std::string::npos ? next : next - begin));
                begin = next == std::string::npos ? prepared.size() : next;
            }
        }
        return pieces;
    }

    static std::string label_text(const std::string & piece) {
        // Full case folding can expand a single letter, unlike simple lowercase.
        const auto folded = case_fold(prep::normalize_unicode(piece, prep::UnicodeForm::NFKC));
        const auto chars = text::codepoint_spans(folded);
        std::string cleaned;
        cleaned.reserve(folded.size());
        const auto digit = [](const text::CodepointSpan & c) {
            const auto category = utf8proc_category(c.codepoint);
            return category == UTF8PROC_CATEGORY_ND || category == UTF8PROC_CATEGORY_NO;
        };
        bool space = false;
        for (size_t i = 0; i < chars.size(); ++i) {
            const auto & c = chars[i];
            if (text::is_extended_whitespace(c.codepoint)) {
                if (!space) cleaned += ' ';
                space = true;
                continue;
            }
            space = false;
            const bool decimal = (c.codepoint == '.' || c.codepoint == 0x66b) && i && i + 1 < chars.size() &&
                digit(chars[i - 1]) && digit(chars[i + 1]);
            const auto category = utf8proc_category(c.codepoint);
            if (decimal) cleaned += '.';
            else if (category < UTF8PROC_CATEGORY_PC && category != UTF8PROC_CATEGORY_CN) cleaned += c.text;
        }
        return io::trim_ascii_whitespace(std::move(cleaned));
    }

    std::vector<Word> targets(const std::string & text, const std::string & language) const {
        auto pieces = split_transcript(text, language);
        std::vector<Word> words;
        words.reserve(pieces.size());
        for (auto & piece : pieces) {
            const auto cleaned = label_text(piece);
            std::vector<int32_t> labels;
            if (!cleaned.empty()) {
                labels = alignment_tokenizer->encode(prepare(cleaned), false);
                labels.erase(std::remove(labels.begin(), labels.end(), blank), labels.end());
            }
            words.push_back({std::move(piece), std::move(labels)});
        }
        return words;
    }

    std::vector<int> align_path(const std::vector<float> & scores, const std::vector<int32_t> & labels) {
        // The full search reads only the transcript's classes and blank, and ignores the greedy frame IDs:
        // hand it those columns (blank first) instead of the whole alignment vocabulary. Same values, same path.
        std::vector<int32_t> columns{blank};
        std::vector<int> column_of(static_cast<size_t>(classes), -1);
        column_of[static_cast<size_t>(blank)] = 0;
        std::vector<int> states{0};
        for (int32_t id : labels) {
            if (id < 0 || id >= classes) throw std::runtime_error("Cohere CTC alignment label outside the alignment vocabulary");
            int & column = column_of[static_cast<size_t>(id)];
            if (column < 0) { column = static_cast<int>(columns.size()); columns.push_back(id); }
            states.push_back(column); states.push_back(0);
        }
        const int frames = static_cast<int>(scores.size() / classes);
        const int kept = static_cast<int>(columns.size());
        std::vector<float> compact(static_cast<size_t>(frames) * kept);
        for (int f = 0; f < frames; ++f) {
            const float * row = scores.data() + static_cast<size_t>(f) * classes;
            float * out = compact.data() + static_cast<size_t>(f) * kept;
            for (int k = 0; k < kept; ++k) out[k] = row[columns[static_cast<size_t>(k)]];
        }
        std::vector<int> positions(static_cast<size_t>(frames));
        std::iota(positions.begin(), positions.end(), 0);
        const std::vector<int> greedy(static_cast<size_t>(frames), 0);
        const auto aligned = ctc.align(compact.data(), kept, states, positions, nullptr, greedy, decoders::CtcAlignmentSearch::Full);
        if (!std::isfinite(aligned.score)) throw std::runtime_error("Cohere CTC alignment has no valid path for the supplied transcript");
        return aligned.path;
    }
};

AlignmentProcessor::AlignmentProcessor(const Assets & a, int threads) : impl_(std::make_unique<Impl>(a, threads)) {}
AlignmentProcessor::~AlignmentProcessor() = default;

AlignedWords AlignmentProcessor::align(const std::string & text, const std::string & language, const std::vector<AlignmentLogits> & chunks) {
    auto & p = *impl_;
    const auto words = p.targets(text, language);
    std::vector<int32_t> labels;
    for (const auto & word : words) labels.insert(labels.end(), word.labels.begin(), word.labels.end());
    AlignedWords result;
    if (labels.empty()) return result;
    const auto repeats = [](const std::vector<int32_t> & ids) {
        int64_t n = 0; for (size_t i = 1; i < ids.size(); ++i) n += ids[i] == ids[i - 1]; return n;
    };
    std::vector<std::vector<float>> log_probs;
    std::vector<int64_t> frame_starts, frame_ends;
    std::vector<float> boundary_logits;
    int64_t mel_offset = 0;
    for (const auto & chunk : chunks) {
        auto scores = chunk.ctc;
        if (scores.size() != static_cast<size_t>((chunk.mel_frames + 7) / 8 * p.classes) || chunk.boundaries.size() != static_cast<size_t>(chunk.mel_frames * 2))
            throw std::runtime_error("Cohere alignment head output shape mismatch");
        const int64_t frames = static_cast<int64_t>(scores.size()) / p.classes;
        // Frames are independent: normalize them on several threads, with the same arithmetic per frame.
        parallel_frames(frames, p.threads, [&](int64_t first, int64_t last) {
            for (int64_t f = first; f < last; ++f) {
                auto * row = scores.data() + f * p.classes;
                const float maximum = *std::max_element(row, row + p.classes);
                float sum = 0; for (int c = 0; c < p.classes; ++c) sum += std::exp(row[c] - maximum);
                const float normalizer = maximum + std::log(sum);
                for (int c = 0; c < p.classes; ++c) row[c] -= normalizer;
            }
        });
        for (int64_t f = 0; f < frames; ++f) {
            frame_starts.push_back(mel_offset + f * 8);
            frame_ends.push_back(mel_offset + std::min((f + 1) * 8, chunk.mel_frames));
        }
        log_probs.push_back(std::move(scores));
        boundary_logits.insert(boundary_logits.end(), chunk.boundaries.begin(), chunk.boundaries.end());
        mel_offset += chunk.mel_frames;
    }
    std::vector<std::pair<int64_t, int64_t>> spans;
    if (chunks.size() == 1) {
        const int64_t frames = static_cast<int64_t>(frame_starts.size());
        const int split = frames >= static_cast<int64_t>(labels.size()) + repeats(labels) ? 1 : 2;
        if (frames * split < static_cast<int64_t>(labels.size()) + repeats(labels)) {
            for (const auto & word : words) if (!word.labels.empty()) result.unaligned.push_back(word.text);
            result.error = "Too few CTC frames for the supplied transcript, even with each frame split in two";
            return result;
        }
        auto scores = std::move(log_probs.front());
        if (split == 2) {
            std::vector<float> doubled; doubled.reserve(scores.size() * 2);
            for (int64_t f = 0; f < frames; ++f) for (int j = 0; j < 2; ++j)
                doubled.insert(doubled.end(), scores.begin() + f * p.classes, scores.begin() + (f + 1) * p.classes);
            scores = std::move(doubled);
        }
        const auto path = p.align_path(scores, labels);
        spans.resize(labels.size(), {-1, -1});
        for (size_t f = 0; f < path.size(); ++f) if (path[f] % 2 == 1) {
            auto & span = spans[static_cast<size_t>(path[f] / 2)];
            if (span.first < 0) span.first = static_cast<int64_t>(f) * (8 / split);
            span.second = std::min(static_cast<int64_t>(f + 1) * (8 / split), mel_offset);
        }
    } else {
        // The official long-form aligner grows its look-ahead until a cut is
        // blank on both sides. Labels that run past the audio use free frames.
        size_t first_chunk = 0, first_label = 0;
        for (size_t cut = 1; cut <= chunks.size() && first_label < labels.size(); ++cut) {
            const size_t last = std::min(cut + 2, chunks.size());
            std::vector<float> scores;
            int64_t kept_frames = 0, offset = 0;
            for (size_t i = 0; i < first_chunk; ++i) offset += static_cast<int64_t>(log_probs[i].size()) / p.classes;
            for (size_t i = first_chunk; i < last; ++i) {
                scores.insert(scores.end(), log_probs[i].begin(), log_probs[i].end());
                if (i < cut) kept_frames += static_cast<int64_t>(log_probs[i].size()) / p.classes;
            }
            const size_t frames = scores.size() / p.classes;
            const size_t end_label = last == chunks.size() ? labels.size() : std::min(labels.size(), first_label + frames);
            const std::vector<int32_t> piece(labels.begin() + first_label, labels.begin() + end_label);
            if (last != chunks.size() || frames < piece.size() + repeats(piece))
                scores.resize(scores.size() + static_cast<size_t>(piece.size() + repeats(piece)) * p.classes, 0.0f);
            const auto path = p.align_path(scores, piece);
            if (cut < chunks.size() && (path[static_cast<size_t>(kept_frames - 1)] % 2 || path[static_cast<size_t>(kept_frames)] % 2)) continue;
            std::vector<std::pair<int64_t, int64_t>> kept(piece.size(), {-1, -1});
            for (int64_t f = 0; f < kept_frames; ++f) if (path[static_cast<size_t>(f)] % 2) {
                auto & span = kept[static_cast<size_t>(path[static_cast<size_t>(f)] / 2)];
                if (span.first < 0) span.first = frame_starts[static_cast<size_t>(offset + f)];
                span.second = frame_ends[static_cast<size_t>(offset + f)];
            }
            for (const auto & span : kept) { if (span.first < 0) break; spans.push_back(span); ++first_label; }
            first_chunk = cut;
        }
    }
    size_t label = 0;
    for (const auto & word : words) {
        if (word.labels.empty()) continue;
        if (label + word.labels.size() > spans.size()) {
            result.unaligned.push_back(word.text);
            label += word.labels.size();
            continue;
        }
        const auto begin = spans[label].first, end = spans[label + word.labels.size() - 1].second;
        result.words.push_back({{begin * 160, end * 160}, word.text, 0.0f});
        label += word.labels.size();
    }
    if (!result.unaligned.empty()) result.error = "The last " + std::to_string(result.unaligned.size()) + " words could not be aligned; the transcript may not match the audio";
    if (!refine_boundaries(result.words, boundary_logits, p.window, p.penalty, p.min_duration)) {
        if (!result.error.empty()) result.error += "; ";
        result.error += "Infeasible word boundary placement; retaining the CTC head's timestamps";
    }
    return result;
}
}  // namespace engine::models::cohere_asr2
