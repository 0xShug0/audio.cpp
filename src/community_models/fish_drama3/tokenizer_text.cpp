#include "engine/community_models/fish_drama3/tokenizer_text.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/unicode_normalization.h"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace engine::models::fish_drama3 {

Drama3TextTokenizer::Drama3TextTokenizer(const assets::ResourceBundle & resources)
    : tokenizer_(tokenizers::LlamaBpeTokenizerSpec{
          {},
          {},
          resources.require_file("tokenizer_config"),
          resources.require_file("tokenizer_json"),
          tokenizers::LlamaBpePreTokenizer::Qwen35,
      }) {}

std::vector<int32_t> Drama3TextTokenizer::encode(const std::string & text) const {
    if (text.empty()) return tokenizer_.encode(text, true);
    if (text.size() > static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
        throw runtime::InvalidRequestError("Drama 3 text is too large to normalize");
    }
    // The official tokenizer applies NFC before Qwen3.5 token splitting.
    namespace tn = engine::text::normalization;
    std::string normalized;
    try {
        normalized = tn::normalize_unicode(text, tn::UnicodeForm::NFC);
    } catch (const std::invalid_argument & error) {
        throw runtime::InvalidRequestError(std::string("Drama 3 ") + error.what());
    }
    return tokenizer_.encode(normalized, true);
}

}  // namespace engine::models::fish_drama3
