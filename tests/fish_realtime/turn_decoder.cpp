#include "turn_decoder.h"

#include <iostream>
#include <stdexcept>

namespace {

using namespace engine::community_models::fish_realtime;
using Token = TurnToken;

TurnDecision emit(TurnDecoder & decoder, Token token, double confidence = 1.0) {
    TurnDecoder::Probabilities probabilities{};
    probabilities[static_cast<size_t>(token)] = confidence;
    if (confidence < 1.0) {
        probabilities[0] = probabilities[1] = (1.0 - confidence) / 2;
    }
    return decoder.step(token, probabilities);
}

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_turn_events() {
    TurnDecoder decoder;
    require(emit(decoder, Token::End).decoded == Token::Silent, "orphan end");
    require(emit(decoder, Token::Taken, 0.4).decoded == Token::Speaking, "weak onset");
    require(emit(decoder, Token::Taken, 0.4).decoded == Token::Taken, "two-chunk onset");
    require(emit(decoder, Token::Taken).aggregated == Token::Speaking, "onset cooldown");
    require(emit(decoder, Token::EagerEnd).decoded == Token::EagerEnd, "early end");
    require(emit(decoder, Token::Speaking).decoded == Token::Resumed, "cancel pending end");
    require(emit(decoder, Token::EagerEnd).decoded == Token::EagerEnd, "rearm after voice");
    require(emit(decoder, Token::Silent).decoded == Token::Silent, "confirmation chunk 1");
    require(emit(decoder, Token::Silent).decoded == Token::Silent, "confirmation chunk 2");
    require(emit(decoder, Token::Silent).decoded == Token::End, "confirmed end");
}

void test_context_reset() {
    TurnDecoder decoder(0, 6, 8);
    emit(decoder, Token::Silent);
    emit(decoder, Token::Taken);
    for (int i = 0; i < 5; ++i) emit(decoder, Token::Speaking);
    const auto forced = emit(decoder, Token::Speaking);
    require(forced.reset == ContextReset::Hard && forced.reset_prefix == Token::Speaking, "hard reset prefix");
    require(emit(decoder, Token::Taken).decoded == Token::Speaking, "active turn survived reset");
    for (int i = 0; i < 5; ++i) emit(decoder, Token::Silent);
    require(emit(decoder, Token::Silent).decoded == Token::End, "silence timeout");
    emit(decoder, Token::Silent);
    for (int i = 0; i < 6; ++i) {
        require(emit(decoder, Token::ThirdParty).reset == ContextReset::None, "premature quiet reset");
    }
    const auto quiet = emit(decoder, Token::ThirdParty);
    require(quiet.reset == ContextReset::Quiet && quiet.reset_prefix == Token::ThirdParty, "quiet reset prefix");
}

}  // namespace

int main() {
    try {
        test_turn_events();
        test_context_reset();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
