#pragma once

#include <memory>
#include <string>
#include <string_view>

namespace engine::community_models::libra_tts {

class JapaneseReadings {
public:
    JapaneseReadings();
    ~JapaneseReadings();

    std::string apply(std::string_view text) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::libra_tts
