#pragma once

#include "engine/community_models/gigaedge_tts/assets.h"
#include "engine/community_models/gigaedge_tts/sdk/acoustic/question_rules.h"
#include "engine/community_models/gigaedge_tts/sdk/acoustic/voice_config.h"
#include "engine/community_models/gigaedge_tts/sdk/acoustic/wordpiece.h"
#include "engine/community_models/gigaedge_tts/sdk/prepared_sentence.h"
#include "engine/community_models/gigaedge_tts/sdk/text/normalized_sentence.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::gigaedge_tts {

struct FrontendOptions {
    // The directory with the CC BY-SA dictionaries of the original model part (yo.dict, morph.dict); empty: none.
    std::filesystem::path text_data_path;
    bool homograph_models = true; // false: the rules and the prevailing readings only
    float speed = 1.0F;           // a slower speech gets shorter sentences, as in the reference backend
    int sentence_pause_ms = 500;
    // The ggml text models (stress, homographs) by package file name; empty or nullptr: that model is off.
    std::function<sdk::InterpreterPtr(const std::string &)> make_model;
    std::vector<std::string> models; // the package file names the factory serves
};

// The Russian text stage of GigaEdge TTS: normalization (numbers, dates, units, abbreviations, Latin words), stress,
// 'ё', homographs and the two spellings of a sentence (plain for BERT, marked for the acoustic model).
class GigaEdgeFrontend {
public:
    GigaEdgeFrontend(const GigaEdgeTtsAssets & assets, const FrontendOptions & options);
    ~GigaEdgeFrontend();

    std::vector<sdk::vits::NormalizedSentence> normalize(const std::string & text) const;

    struct Prepared {
        std::string stressed; // the words with '+' before the stressed vowels
        sdk::vits::PreparedSentence sentence;
        std::string dropped;
    };
    Prepared prepare(const std::string & normalized) const;

    const sdk::vits::VoiceConfig & voice() const;
    const sdk::vits::WordPiece & wordpiece() const;
    const sdk::vits::QuestionRules * question_rules() const;
    bool has_share_alike_dictionaries() const;

    // One line per homograph the models were asked of: their answers, probabilities and the reading taken.
    void set_homograph_log(std::function<void(const std::string &)> log) const;

    // '^' after a word whose last BERT token the pause model gives a pause (as AcousticModel::AddPauses).
    sdk::vits::PreparedSentence add_pauses(const sdk::vits::PreparedSentence & sentence,
                                           const std::vector<sdk::vits::WordPieceToken> & tokens,
                                           const std::vector<float> & pause_logits) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace engine::models::gigaedge_tts
