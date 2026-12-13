#pragma once

#include "engine/framework/text/preparation.h"

namespace engine::text::normalization {

// Format a validated run. A protected neighbor is opaque, non-whitespace text.
void format_run(std::string & text, LetterCase letter_case, Whitespace whitespace,
                bool has_left_neighbor, bool has_right_neighbor, Quotes quotes = Quotes::Preserve);

}  // namespace engine::text::normalization
