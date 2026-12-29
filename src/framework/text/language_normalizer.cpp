#include "engine/framework/text/language_normalizer.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/language.h"

#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::text {
namespace {

namespace tn = normalization;

// The tag of the pack; empty when there is none to choose.
std::string pack_tag(const std::string & language) {
    const auto key = language_key(language);
    if (key.empty() || key == "auto") {
        return {};
    }
    try {
        auto tag = resolve_language(language, LanguageFormat::ISO2);
        return tn::has_language(tag) ? tag : std::string();
    } catch (const std::invalid_argument &) {
        return {};
    }
}

tn::Rule markup_rule(std::vector<std::string> tokens) {
    constexpr int kPriority = 1000;
    return tn::Rule("model.markup", kPriority, [tokens = std::move(tokens)](const tn::Context & context) -> std::optional<tn::Match> {
        const auto rest = context.text.substr(context.offset);
        size_t size = 0;
        for (const auto & token : tokens) {
            if (token.size() > size && rest.substr(0, token.size()) == token) {
                size = token.size();
            }
        }
        if (size == 0) {
            return std::nullopt;
        }
        return tn::Match{size, tn::Protected{std::string(rest.substr(0, size))}};
    }, tn::RulePhase::Protect);
}

}  // namespace

LanguageNormalizer::LanguageNormalizer(std::vector<std::string> markup) : markup_(std::move(markup)) {}

std::string LanguageNormalizer::normalize(const std::string & text, const std::string & language) {
    const auto tag = pack_tag(language);
    if (tag.empty()) {
        return text;
    }
    auto found = frontends_.find(tag);
    if (found == frontends_.end()) {
        auto pack = tn::make_language(tag);
        if (!markup_.empty()) {
            pack.add_rules({markup_rule(markup_)});
        }
        found = frontends_.try_emplace(tag, std::move(pack)).first;
    }
    try {
        return found->second.normalize(tn::normalize_unicode(text, tn::UnicodeForm::NFC));
    } catch (const std::invalid_argument & error) {
        throw runtime::InvalidRequestError(std::string("text_normalization: ") + error.what());
    } catch (const std::out_of_range & error) {
        throw runtime::InvalidRequestError(std::string("text_normalization: ") + error.what());
    }
}

}  // namespace engine::text
