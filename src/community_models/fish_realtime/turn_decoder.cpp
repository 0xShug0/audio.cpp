#include "turn_decoder.h"

#include <cmath>
#include <stdexcept>
#include <tuple>

namespace engine::community_models::fish_realtime {
namespace {

using Token = TurnToken;

bool is_voice(Token token) {
    return token == Token::Speaking || token == Token::Taken ||
        token == Token::Backchannel || token == Token::Resumed;
}

}  // namespace

TurnDecoder::TurnDecoder(int preroll_chunks, int soft_limit, int hard_limit)
    : context_chunks_(preroll_chunks), soft_limit_(soft_limit), hard_limit_(hard_limit) {
    if (preroll_chunks < 0 || preroll_chunks >= hard_limit || soft_limit < 0 ||
        soft_limit >= hard_limit || hard_limit > 2000) {
        throw std::invalid_argument("invalid Fish ATD context limits");
    }
}

TurnToken TurnDecoder::aggregate(TurnToken raw, const Probabilities & probabilities) {
    // An event that falls below threshold contributes its background state.
    Token result = raw;
    if (raw >= Token::Taken) result = is_voice(raw) ? Token::Speaking : Token::Silent;
    std::tuple<double, double, std::string_view> best{};
    for (size_t i = static_cast<size_t>(Token::Taken); i < probabilities.size(); ++i) {
        const double current = probabilities[i];
        if (cooldown_[i] > 0) {
            cooldown_[i] = current >= 0.2 ? 2 : cooldown_[i] - 1;
            continue;
        }
        const double score = previous_[i] + current;
        // Fish resolves ties by current probability, then by token name.
        const auto candidate = std::make_tuple(score, current, turn_names[i]);
        if (score >= 0.6 && candidate > best) {
            best = candidate;
            result = static_cast<Token>(i);
        }
    }
    if (result >= Token::Taken) cooldown_[static_cast<size_t>(result)] = 2;
    if (is_voice(result)) cooldown_[static_cast<size_t>(Token::EagerEnd)] = 0;
    previous_ = probabilities;
    return result;
}

TurnToken TurnDecoder::TurnState::advance(TurnToken token) {
    const bool voice = is_voice(token);
    if (voice) heard_voice = true;
    if (!active) {
        if (token == Token::Taken || token == Token::Resumed) {
            active = true;
            return token == Token::Taken ? token : Token::Speaking;
        }
        if (token != Token::EagerEnd && token != Token::End) return token;
        if (!heard_voice) return Token::Silent;
        active = true;
    }
    if (pending_age >= 0) {
        if (voice) {
            pending_age = -1;
            quiet = 0;
            return Token::Resumed;
        }
        // Two confirmation chunks and one extra chunk after an eager end.
        if (token == Token::End || ++pending_age >= 3) {
            *this = {};
            return Token::End;
        }
        return token == Token::EagerEnd ? Token::Silent : token;
    }
    if (token == Token::EagerEnd) {
        pending_age = 0;
    } else if (voice) {
        quiet = 0;
        return Token::Speaking;
    } else if (token == Token::End || ++quiet >= 6) {
        *this = {};
        return Token::End;
    }
    return token;
}

TurnDecision TurnDecoder::step(TurnToken raw, const Probabilities & probabilities) {
    if (static_cast<size_t>(raw) >= turn_names.size()) throw std::invalid_argument("invalid Fish ATD token");
    for (double probability : probabilities) {
        if (!std::isfinite(probability) || probability < 0 || probability > 1) {
            throw std::invalid_argument("invalid Fish ATD probability");
        }
    }
    const auto aggregated = aggregate(raw, probabilities);
    const auto decoded = turn_.advance(aggregated);
    if (raw < Token::Taken) background_ = raw;
    quiet_chunks_ = is_voice(decoded) || decoded == Token::End ? 0 : quiet_chunks_ + 1;
    ++context_chunks_;
    ContextReset reset = ContextReset::None;
    if (context_chunks_ >= hard_limit_) {
        reset = ContextReset::Hard;
    } else if (context_chunks_ > soft_limit_ && !turn_.active && quiet_chunks_ >= 6) {
        reset = ContextReset::Quiet;
    }
    if (reset != ContextReset::None) {
        context_chunks_ = 0;
        // A forced cache reset can occur in the middle of a turn.
        if (!turn_.active) {
            previous_ = {};
            cooldown_ = {};
            turn_ = {};
        }
    }
    return {aggregated, decoded, reset, background_};
}

}  // namespace engine::community_models::fish_realtime
