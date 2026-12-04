#pragma once

#include <string>
#include <string_view>

namespace engine::text {

// The lowercase name of a markup tag such as <whisper>, </emo> or <sub targ="x">: the letters, digits, '_' and '-'
// after '<' and an optional '/'. Empty when none follow, as in <|speaker:0|>.
std::string markup_tag_name(std::string_view tag);

// True for a closing tag such as </whisper>.
bool is_closing_markup_tag(std::string_view tag);

// True for a self-closing tag such as <pause/>.
bool is_self_closing_markup_tag(std::string_view tag);

}  // namespace engine::text
