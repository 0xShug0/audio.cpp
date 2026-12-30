#include "engine/framework/text/TN/languages.h"

#include <array>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
struct Builtin {
    std::string_view tag;
    Language (*build)();
};
const std::array<Builtin, 17> builtins = {{{"en", +[] { return english(); }}, {"zh", +[] { return chinese(); }},
    {"ja", +[] { return japanese(); }}, {"da", +[] { return danish(); }}, {"fr", +[] { return french(); }}, {"de", +[] { return german(); }}, {"es", +[] { return spanish(); }}, {"ko", +[] { return korean(); }}, {"ru", +[] { return russian(); }}, {"it", +[] { return italian(); }}, {"tr", +[] { return turkish(); }}, {"nl", +[] { return dutch(); }}, {"hu", +[] { return hungarian(); }}, {"cs", +[] { return czech(); }}, {"vi", +[] { return vietnamese(); }}, {"hi", +[] { return hindi(); }}, {"ar", +[] { return arabic(); }}}};
}

bool has_language(std::string_view tag) {
    for (const auto & entry : builtins) if (entry.tag == tag) return true;
    return false;
}

Language make_language(std::string_view tag) {
    for (const auto & entry : builtins) if (entry.tag == tag) return entry.build();
    std::string available;
    for (const auto & entry : builtins) { if (!available.empty()) available += ", "; available += entry.tag; }
    throw std::invalid_argument("unsupported text normalization language: " + std::string(tag) + "; available: " + available);
}

}  // namespace engine::text::normalization
