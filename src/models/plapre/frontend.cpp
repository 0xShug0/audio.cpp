#include "engine/models/plapre/frontend.h"

#include "engine/framework/text/preparation.h"

#include <array>
#include <regex>
#include <stdexcept>

namespace engine::models::plapre {
namespace prep = engine::text::normalization;
namespace {

std::string danish_integer(uint64_t value) {
    static const std::array<const char *, 20> units = {"nul", "et", "to", "tre", "fire", "fem", "seks", "syv",
        "otte", "ni", "ti", "elleve", "tolv", "tretten", "fjorten", "femten", "seksten", "sytten", "atten", "nitten"};
    static const std::array<const char *, 10> tens = {"", "", "tyve", "tredive", "fyrre", "halvtreds",
        "treds", "halvfjerds", "firs", "halvfems"};
    if (value < units.size()) return units[value];
    if (value < 100) {
        const auto rem = value % 10;
        return (rem ? std::string(rem == 1 ? "en" : units[rem]) + "og" : "") + tens[value / 10];
    }
    if (value < 1000) {
        return danish_integer(value / 100) + "hundrede" + (value % 100 ? " og " + danish_integer(value % 100) : "");
    }
    if (value < 1000000) {
        const auto head = danish_integer(value / 1000);
        if (value % 1000 == 0) return head + "tusind";
        return head + (head.find(' ') == std::string::npos ? "tusinde og " : "tusind") + danish_integer(value % 1000);
    }
    static const std::array<std::pair<uint64_t, const char *>, 5> scales = {{{1000000000000000000ULL, "trillioner"},
        {1000000000000000ULL, "billiarder"}, {1000000000000ULL, "billioner"}, {1000000000ULL, "milliarder"},
        {1000000ULL, "millioner"}}};
    for (const auto & [scale, name] : scales) {
        if (value >= scale) {
            const auto count = value / scale;
            return (count == 1 ? std::string("en") : danish_integer(count)) + " " + name +
                (value % scale ? " " + danish_integer(value % scale) : "");
        }
    }
    throw std::logic_error("unreachable Danish number scale");
}

}  // namespace

PlapreTextFrontend::PlapreTextFrontend(const assets::ResourceBundle & resources)
    : tokenizer_({{}, {}, resources.require_file("tokenizer_config"), resources.require_file("tokenizer_json"),
                  tokenizers::LlamaBpePreTokenizer::Gpt2}) {}

std::string PlapreTextFrontend::normalize(const std::string & text, bool preserve_line_breaks) const {
    const auto whitespace = preserve_line_breaks ? prep::Whitespace::PreserveLines : prep::Whitespace::Collapse;
    auto collapsed = prep::prepare_text(text, {prep::UnicodeForm::NFC, whitespace});
    // Discard the trailing caption only after validating the complete input.
    const auto limit = collapsed.find("--");
    if (limit != std::string::npos) {
        collapsed.resize(limit);
        collapsed = prep::prepare_text(collapsed, {prep::UnicodeForm::Preserve, prep::Whitespace::Trim});
    }
    static const std::regex number("[0-9]+(?:[,.][0-9]+)?");
    std::string result;
    size_t offset = 0;
    for (auto it = std::sregex_iterator(collapsed.begin(), collapsed.end(), number); it != std::sregex_iterator(); ++it) {
        const auto & match = *it;
        result.append(collapsed, offset, static_cast<size_t>(match.position()) - offset);
        const auto raw = match.str();
        const auto separator = raw.find_first_of(",.");
        result += danish_integer(std::stoull(raw.substr(0, separator)));
        if (separator != std::string::npos) {
            auto fraction = raw.substr(separator + 1);
            while (!fraction.empty() && fraction.back() == '0') fraction.pop_back();
            if (!fraction.empty()) {
                result += " komma";
                for (const auto digit : fraction) result += " " + danish_integer(static_cast<uint64_t>(digit - '0'));
            }
        }
        offset = static_cast<size_t>(match.position() + match.length());
    }
    result.append(collapsed, offset, std::string::npos);
    return result;
}

std::vector<int32_t> PlapreTextFrontend::encode(const std::string & text, bool target) const {
    return encode_prepared(normalize(text), target);
}

std::vector<int32_t> PlapreTextFrontend::encode_prepared(std::string normalized, bool target) const {
    // Endline chunking can leave unpunctuated lines in the same chunk.
    if (normalized.find('\n') != std::string::npos) {
        normalized = prep::prepare_text(normalized, {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse});
    }
    if (target && !normalized.empty()) {
        if (normalized.back() == ',') normalized.pop_back();
        static const prep::TerminalPunctuation ending{".", {"!", "?", ":", "…"}};
        ending.apply(normalized);
    }
    return tokenizer_.encode(normalized, false);
}

const tokenizers::LlamaBpeTokenizer & PlapreTextFrontend::tokenizer() const noexcept { return tokenizer_; }

}  // namespace engine::models::plapre
