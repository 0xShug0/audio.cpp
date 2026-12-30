#include "engine/community_models/gigaedge_tts/frontend.h"

#include "engine/community_models/gigaedge_tts/sdk/shim.h"
#include "engine/community_models/gigaedge_tts/sdk/text/english.h"
#include "engine/community_models/gigaedge_tts/sdk/text/latin.h"
#include "engine/community_models/gigaedge_tts/sdk/text/morph_dict.h"
#include "engine/community_models/gigaedge_tts/sdk/text/normalizer.h"
#include "engine/community_models/gigaedge_tts/sdk/text/sentence_splitter.h"
#include "engine/community_models/gigaedge_tts/sdk/text/stress.h"
#include "engine/community_models/gigaedge_tts/sdk/utf8.h"
#include "engine/framework/text/preparation.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::gigaedge_tts {
namespace {

namespace tn = engine::text::normalization;
namespace vits = sdk::vits;

constexpr const char * kTextPath = "text";
constexpr int kMaxCharsAtSpeedOne = 400;

// The text files of the package that the stage reads; the share-alike ones come from FrontendOptions.
constexpr const char * kTextFiles[] = {
    "abbreviations.tsv", "e_to_eh.tsv", "english.dict", "government.tsv", "homographs.dict", "homographs.tsv",
    "homographs2_vocab.txt", "homographs_priors.tsv", "homographs_variants.tsv", "homographs_vocab.txt", "hyphen.tsv",
    "no_pause_words.txt", "nouns.tsv", "readings.tsv", "stress.dict", "stress_overrides.tsv", "stress_vocab.txt",
    "units.tsv", "words.tsv", "yo_extra.tsv",
};
constexpr const char * kShareAlikeFiles[] = {"yo.dict", "morph.dict"};

}  // namespace

struct GigaEdgeFrontend::State {
    std::shared_ptr<sdk::FileMapReader> reader;
    vits::VoiceConfig voice;
    std::optional<vits::WordPiece> wordpiece;
    std::optional<vits::QuestionRules> question_rules;
    std::optional<vits::Stresser> stresser;
    std::unique_ptr<vits::EnglishReader> english;
    std::optional<vits::TextNormalizer> normalizer;
    bool share_alike = false;
};

GigaEdgeFrontend::GigaEdgeFrontend(const GigaEdgeTtsAssets & assets, const FrontendOptions & options)
    : state_(std::make_unique<State>()) {
    auto & s = *state_;
    s.reader = std::make_shared<sdk::FileMapReader>();
    for (const char * name : kTextFiles) {
        const auto id = std::string(kTextPath) + "/" + name;
        if (const auto * path = assets.resources.find_file(id)) {
            s.reader->add(id, *path);
        }
    }
    // The CC BY-SA dictionaries are never in the GGUF: only from a directory the user gives (text_data_path).
    for (const char * name : kShareAlikeFiles) {
        const auto id = std::string(kTextPath) + "/" + name;
        if (!options.text_data_path.empty() && std::filesystem::exists(options.text_data_path / name)) {
            s.reader->add(id, options.text_data_path / name);
            s.share_alike = true;
        }
    }
    if (options.make_model) {
        for (const auto & model : options.models) {
            s.reader->add_model(std::string(kTextPath) + "/" + model);
        }
        s.reader->set_model_factory([factory = options.make_model](const std::string & path) {
            return factory(path.substr(path.rfind('/') + 1));
        });
    }

    s.voice = vits::ParseVoiceConfig(assets.voice_json, "voice.json");
    s.wordpiece.emplace(assets.bert_vocab);
    if (s.voice.use_question_rules) {
        if (assets.question_rules.empty()) {
            throw std::runtime_error("GigaEdge TTS: the voice uses question rules, the package has none");
        }
        s.question_rules.emplace(assets.question_rules, "question_rules.json");
    }

    vits::StressParams stress;
    stress.homographs = options.homograph_models ? vits::HomographMode::RULES_THEN_MODEL : vits::HomographMode::RULES;
    s.stresser.emplace(stress, kTextPath, s.reader, nullptr);
    vits::LatinWordReading read_word;
    s.english = vits::EnglishReader::Open(*s.reader, std::string(kTextPath) + "/english.dict", false);
    if (s.english) {
        read_word = [english = s.english.get()](std::string_view word) {
            auto reading = english->Read(word);
            return reading.empty() ? vits::Transliterate(word) : reading;
        };
    }
    auto is_word = [stresser = &*s.stresser](std::string_view word) {
        return stresser->KnowsWord(word);
    };
    auto word_info = vits::LoadMorphWordInfo(*s.reader, kTextPath, false);
    vits::SentenceParams sentences;
    sentences.sentence_pause_ms = options.sentence_pause_ms;
    const auto pace = std::min(options.speed / std::max(s.voice.length_scale, 1.0F), 1.0F);
    sentences.max_sentence_chars = std::clamp(static_cast<int>(kMaxCharsAtSpeedOne * std::sqrt(pace)),
                                              vits::kMinSentenceChars, sentences.max_sentence_chars);
    vits::CheckSentenceParams(sentences);
    s.normalizer.emplace(*s.reader, kTextPath, sentences, std::move(read_word), std::move(is_word),
                         std::move(word_info));
}

GigaEdgeFrontend::~GigaEdgeFrontend() = default;

std::vector<vits::NormalizedSentence> GigaEdgeFrontend::normalize(const std::string & text) const {
    // The SDK leaves out a combining mark after a Cyrillic letter: "и\u0306" (й in NFD) would be read as "и".
    return state_->normalizer->Normalize(tn::normalize_unicode(text, tn::UnicodeForm::NFC));
}

GigaEdgeFrontend::Prepared GigaEdgeFrontend::prepare(const std::string & normalized) const {
    auto & s = *state_;
    Prepared out;
    const auto items = s.stresser->Stress(normalized);
    out.stressed = vits::StressedText(items);
    out.sentence = s.stresser->Prepare(items, s.voice.alphabet, &out.dropped);
    return out;
}

const vits::VoiceConfig & GigaEdgeFrontend::voice() const {
    return state_->voice;
}

const vits::WordPiece & GigaEdgeFrontend::wordpiece() const {
    return *state_->wordpiece;
}

const vits::QuestionRules * GigaEdgeFrontend::question_rules() const {
    return state_->question_rules ? &*state_->question_rules : nullptr;
}

void GigaEdgeFrontend::set_homograph_log(std::function<void(const std::string &)> log) const {
    state_->stresser->SetHomographLog(std::move(log));
}

bool GigaEdgeFrontend::has_share_alike_dictionaries() const {
    return state_->share_alike;
}

// As AcousticModel::AddPauses of the reference backend: a pause after a word whose last BERT token gets one with a
// probability above pause_threshold, when the next symbol after the spaces is a letter.
vits::PreparedSentence GigaEdgeFrontend::add_pauses(const vits::PreparedSentence & sentence,
                                                    const std::vector<vits::WordPieceToken> & tokens,
                                                    const std::vector<float> & logits) const {
    if (sentence.words.size() < 2) {
        return sentence;
    }
    vits::CheckWords(sentence);
    vits::PreparedSentence result;
    result.plain = sentence.plain;
    result.words = sentence.words;
    const auto & marked = sentence.marked;
    size_t copied = 0;
    size_t token = 0;
    for (size_t i = 0; i < sentence.words.size(); ++i) {
        const auto & word = sentence.words[i];
        result.words[i].marked.begin += result.marked.size() - copied;
        const size_t plain_end = word.plain.begin + word.plain.size;
        std::optional<size_t> last;
        for (; token < tokens.size() && tokens[token].range.begin < plain_end; ++token) {
            if (tokens[token].range.begin >= word.plain.begin) {
                last = token;
            }
        }
        if (!last ||
            !(1.0F / (1.0F + std::exp(logits[2 * *last] - logits[2 * *last + 1])) > state_->voice.pause_threshold)) {
            continue;
        }
        size_t next = word.marked.begin + word.marked.size;
        while (next < marked.size() && marked[next] == ' ') {
            ++next;
        }
        if (next == marked.size() || !vits::IsLetter(vits::DecodeUtf8(marked, next).value)) {
            continue;
        }
        const size_t end = word.marked.begin + word.marked.size;
        result.marked.append(marked, copied, end - copied);
        result.marked += '^';
        copied = end;
    }
    result.marked.append(marked, copied, std::string::npos);
    return result;
}

}  // namespace engine::models::gigaedge_tts
