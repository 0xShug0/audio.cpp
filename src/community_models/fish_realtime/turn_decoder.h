#pragma once

#include <array>
#include <string_view>

namespace engine::community_models::fish_realtime {

// Column order of the constrained readout in Realtime1-Mini-ATD.
enum class TurnToken { Silent, Speaking, ThirdParty, Taken, Backchannel, EagerEnd, Resumed, End };
inline constexpr std::array<std::string_view, 8> turn_names = {
    "<|background_user_silent|>", "<|background_user_speak|>", "<|background_third_party|>",
    "<|user_turn_taken|>", "<|user_backchannel|>", "<|user_turn_end_eager|>",
    "<|user_turn_resumed|>", "<|user_turn_end|>"};

enum class ContextReset { None, Quiet, Hard };

struct TurnDecision {
    TurnToken aggregated;
    TurnToken decoded;
    ContextReset reset;
    TurnToken reset_prefix;
};

class TurnDecoder {
public:
    using Probabilities = std::array<double, turn_names.size()>;

    explicit TurnDecoder(int preroll_chunks = 4, int soft_limit = 906, int hard_limit = 2000);

    // The model supplies the raw argmax before rounding probabilities to five decimals.
    TurnDecision step(TurnToken raw, const Probabilities & probabilities);

private:
    struct TurnState {
        bool active = false;
        bool heard_voice = false;
        int quiet = 0;
        int pending_age = -1;

        TurnToken advance(TurnToken token);
    };

    TurnToken aggregate(TurnToken raw, const Probabilities & probabilities);

    int context_chunks_;
    int soft_limit_;
    int hard_limit_;
    int quiet_chunks_ = 0;
    TurnToken background_ = TurnToken::Silent;
    TurnState turn_;
    Probabilities previous_{};
    std::array<int, turn_names.size()> cooldown_{};
};

}  // namespace engine::community_models::fish_realtime
