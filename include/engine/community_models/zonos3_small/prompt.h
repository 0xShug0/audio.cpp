#pragma once

#include "engine/community_models/zonos3/shared/tokenizer.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// ZONOS3-Small chat format v1: prompt rows, task prompts and per-request generation programs (ports of
// zonos3/prompt.py, zonos3/program.py, zonos3/tokenizer.py chat helpers and zonos3/tags.py).
namespace engine::models::zonos3::small {

inline constexpr int32_t kBos = 2;
inline constexpr int32_t kEos = 3;
inline constexpr int32_t kBpeOffset = 4;
inline constexpr int32_t kSystem = 40964;
inline constexpr int32_t kUser = 40965;
inline constexpr int32_t kAssistant = 40966;
inline constexpr int32_t kEnd = 40967;
inline constexpr int32_t kAudio = 40968;
inline constexpr int32_t kTaskTts = 40969;
inline constexpr int32_t kTaskAsr = 40970;
inline constexpr int32_t kPauses = 41022;
constexpr int32_t speaker_id(int k) { return 40974 + k; }      // k = 1..16
constexpr int32_t backchannel_id(int k) { return 40995 + k; }  // k = 1..16
constexpr int32_t pause_id(int k) { return 41011 + k; }        // k = 1..10

inline constexpr int kCodebooks = 10;
inline constexpr int kCodebookSize = 4096;
inline constexpr int32_t kEoa = 4096;
inline constexpr int32_t kAudioPad = 4097;
inline constexpr int kAudioVocab = 4098;
inline constexpr int32_t kTextPad = 41088;
inline constexpr int kTextVocab = 41088;
inline constexpr int kRowWidth = kCodebooks + 1;
inline constexpr int kMaxRows = 16384;
inline constexpr int kInstructionTokens = 256;

using Row = std::array<int32_t, kRowWidth>;

// ---------------------------------------------------------------------------------------------- text preparation
// Pause bucket 1..10 of a gap in seconds (PAUSE_EDGES), 0 under the smallest edge (0.35 s).
int pause_bucket(double seconds);
// The typed form of pause bucket k: "[pause:<lower edge>]" (Python "%g").
std::string pause_surface(int k);
// zonos3/tags.py normalize: non-speech tags respelled as trained ([laughs] -> [Laughter]), markup removed.
std::string normalize_tags(const std::string & text);
// prompt.drop_short_pauses: [pause:x] tags under 0.35 s removed (spaces collapsed when anything was removed).
std::string drop_short_pauses(const std::string & text);
// prompt.drop_enclosing_quote: an opening quotation mark (and its closing mark at the end) removed; text stripped.
std::string drop_enclosing_quote(const std::string & text);
// program.chunk_max_frames: min(9000, ceil(15 * (5 + 0.3 * code points))).
int chunk_max_frames(const std::string & text);

// Model ids of free text: BPE ids + 4, no BOS/EOS (tokenizer.text_ids).
std::vector<int32_t> text_ids(const Zonos3Tokenizer & tokenizer, const std::string & text);
// tokenizer.chat_text_ids: [speaker:k], [backchannel:speaker:k] and [pause:x] surfaces mapped to their single ids.
std::vector<int32_t> chat_text_ids(const Zonos3Tokenizer & tokenizer, const std::string & text);
// `transform` applied to the text between [speaker:k], [backchannel:speaker:k] and [pause:x] surfaces, which are kept
// as written (textnorm.normalize protects them the same way).
std::string map_outside_special_surfaces(const std::string & text,
                                         const std::function<std::string(const std::string &)> & transform);
// Whether the text has a [speaker:k] or [backchannel:speaker:k] surface.
bool has_speaker_tags(const std::string & text);

// Incremental UTF-8 decoding of sampled model ids (tokenizer.StreamDecoder).
class StreamDecoder {
public:
    explicit StreamDecoder(const Zonos3Tokenizer & tokenizer);
    // Newly complete text for one model id: BPE ids decode to bytes, chat specials to their typed surface.
    std::string push(int32_t model_id);
    std::string flush();

private:
    const Zonos3Tokenizer & tokenizer_;
    std::string pending_;
};

// ---------------------------------------------------------------------------------------------- prompt rows
// Context audio (a voice reference or user audio): wave-encoder latents, row-major [frames][latent_dim].
struct ContextAudio {
    std::vector<float> latents;
    int frames = 0;
};

struct Op {
    enum class Kind { Text, Ctx, Span };
    Kind kind = Kind::Text;
    std::vector<int32_t> ids;     // Text: one row per id
    std::vector<float> latents;   // Ctx: [frames][latent_dim]
    std::vector<int32_t> codes;   // Span: undelayed row-major [frames][10]
    int frames = 0;
    int x = 0;                    // Ctx: frames per reference row
    bool closed = true;           // Span: with the EOA flush (frames + 10 rows), else frames rows
};
Op text_op(std::vector<int32_t> ids);
Op ctx_op(ContextAudio audio, int x);
Op span_op(std::vector<int32_t> codes, bool closed);

// A reference segment of the built rows: rows [row, row + rows) are replaced by refcomp rows of its latents.
struct CtxSegment {
    int row = 0;
    int rows = 0;
    int x = 0;
    std::vector<float> latents;  // [frames][latent_dim]
    int frames = 0;
};

struct Rows {
    std::vector<int32_t> tokens;  // row-major [n][11]
    int n = 0;
    std::vector<CtxSegment> ctx;
};

int count_rows(const std::vector<Op> & ops);
// prompt.build_rows; throws runtime::InvalidRequestError when the prompt has more than max_rows rows.
Rows build_rows(const std::vector<Op> & ops, int max_rows = kMaxRows);
// prompt.shear: span rows [F (+10)][10] of the delayed layout.
std::vector<int32_t> shear(const int32_t * codes, int frames, bool closed);

// ---------------------------------------------------------------------------------------------- programs
enum class Mode { Audio, Text, Done };
enum class TextMask { None, Plain, Transcript, Raw };

struct AudioControls {
    std::array<int32_t, kCodebooks> force{};    // -1 = sample
    std::array<uint8_t, kCodebooks> allow_eoa{};
};

struct TextControls {
    TextMask mask = TextMask::None;
    int32_t force = -1;
};

struct ProgramEvents {
    std::vector<int32_t> frames;           // undelayed [n][10] codes 0..4095 that became complete
    std::string text;                      // decoded text delta
    std::optional<std::string> finished;   // "stop" | "length"
};

// A per-request generation state machine (program.Program): the engine feeds `pending`, then samples the last fed
// row by `mode()` and reports the result with on_audio / on_text, which append events and may queue more rows.
class Program {
public:
    virtual ~Program() = default;
    virtual Mode mode() = 0;
    virtual AudioControls audio_controls() const;
    virtual TextControls text_controls() const;
    virtual void on_audio(const int32_t * codes, ProgramEvents & events);
    virtual void on_text(int32_t id, ProgramEvents & events);

    std::deque<Row> pending;
    int max_rows = 0;  // sampled rows the program may need
};

// program.AudioSpan.
class AudioSpan {
public:
    explicit AudioSpan(int max_frames, std::vector<int32_t> prefix = {});
    bool complete() const;
    AudioControls controls() const;
    // Records a sampled row; appends the frames that became complete to `frames`.
    void push(const int32_t * codes, std::vector<int32_t> & frames);
    int end() const { return end_; }
    bool length_stop() const { return length_stop_; }

private:
    std::vector<int32_t> prefix_;
    int f0_ = 0;
    int max_frames_ = 0;
    int j_ = 0;
    std::vector<int32_t> rows_;  // sampled rows [j - F0][10]
    int end_ = -1;
    bool length_stop_ = false;
    int emitted_ = 0;
};

class AudioOnce final : public Program {
public:
    explicit AudioOnce(int max_frames, std::vector<int32_t> prefix = {});
    Mode mode() override;
    AudioControls audio_controls() const override;
    void on_audio(const int32_t * codes, ProgramEvents & events) override;

private:
    AudioSpan span_;
};

class TextOnce final : public Program {
public:
    TextOnce(const Zonos3Tokenizer & tokenizer, TextMask mask, int32_t stop_id, int max_tokens);
    Mode mode() override;
    TextControls text_controls() const override;
    void on_text(int32_t id, ProgramEvents & events) override;

private:
    TextMask mask_;
    int32_t stop_id_;
    int max_tokens_;
    int sampled_ = 0;
    bool done_ = false;
    StreamDecoder decoder_;
};

// program.TurnsTTS: speaker turns of a paused dialogue, each its own exchange.
class TurnsTts final : public Program {
public:
    TurnsTts(const Zonos3Tokenizer & tokenizer, std::vector<std::pair<int, std::string>> turns,
             std::optional<int> max_frames);
    Mode mode() override;
    AudioControls audio_controls() const override;
    void on_audio(const int32_t * codes, ProgramEvents & events) override;

private:
    AudioSpan next_span(const std::string & text) const;
    const Zonos3Tokenizer & tokenizer_;
    std::vector<std::pair<int, std::string>> turns_;
    std::optional<int> left_;
    size_t index_ = 0;
    bool done_ = false;
    AudioSpan span_;
};

// True when `id` may be sampled under `mask` (program.text_mask).
bool text_allowed(TextMask mask, int32_t id);

// ---------------------------------------------------------------------------------------------- task prompts
struct Reference : ContextAudio {
    std::string transcript;  // optional
};

struct HistoryTurn {
    std::string text;
    int speaker = 1;
    std::vector<int32_t> codes;  // optional [frames][10] audio of the turn
    int frames = 0;
};

struct Prompt {
    std::vector<Op> ops;
    std::unique_ptr<Program> program;
    int cut = 0;  // leading ops forming the cacheable reference prefix
};

// prompt.tts (single or several voices, pause mode, history turns; speakers renumbered by first appearance).
// max_frames: frame budget of the span, or in pause mode with speaker turns the cap on all turns together (each turn
// also keeps its own chunk_max_frames); nullopt = chunk_max_frames(text) for a single span and no cap for turns.
// x_tts: frames per reference row (the refcomp's x_tts).
Prompt tts_prompt(const Zonos3Tokenizer & tokenizer, const std::string & text, const std::vector<Reference> & voices,
                  const std::vector<std::string> & instructions, bool pauses, const std::vector<HistoryTurn> & history,
                  std::optional<int> max_frames, int x_tts);
// prompt.asr_instructions; throws runtime::InvalidRequestError on pauses + speaker_labels or an over-long budget.
std::vector<std::string> asr_instructions(const Zonos3Tokenizer & tokenizer, const std::vector<std::string> & instructions,
                                          bool speaker_labels, const std::string & context, bool pauses);
// prompt.asr: user audio at x_user frames per row (the refcomp's x_user) -> TextOnce(TRANSCRIPT, END, max_tokens).
Prompt asr_prompt(const Zonos3Tokenizer & tokenizer, const ContextAudio & audio, int x_user,
                  const std::vector<std::string> & instructions, bool pauses, int max_tokens);
// "Translate the speech into {language}."
std::string translate_instruction(const std::string & language);
inline constexpr const char * kSpeakerLabelInstruction = "Label each speaker turn as [speaker:k].";

}  // namespace engine::models::zonos3::small
