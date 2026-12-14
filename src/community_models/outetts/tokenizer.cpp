#include "engine/community_models/outetts/tokenizer.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/tokenizers/llama_bpe.h"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace engine::models::outetts {
namespace {
namespace prep = engine::text::normalization;
const prep::PreparationOptions kTrim{prep::UnicodeForm::Preserve, prep::Whitespace::Trim};

int32_t require_id(const engine::tokenizers::LlamaBpeTokenizer &tokenizer,
                   const std::string &token) {
  const auto id = tokenizer.find_token_id(token);
  if (!id.has_value()) {
    throw std::runtime_error("OuteTTS tokenizer is missing token: " + token);
  }
  return *id;
}

std::string normalize_text(const std::string &input) {
  using namespace std::literals;
  // OuteTTS removes controls (including tabs and newlines) before collapsing
  // spaces.
  static const std::vector<text::CodepointRange> controls{
      {0, 0x1f},        {0x7f, 0x9f},     {0xad, 0xad},
      {0x200b, 0x200d}, {0x2028, 0x2029}, {0xfeff, 0xfeff}};
  auto chars =
      text::filter_codepoints(input, controls, text::CodepointFilter::Exclude);
  for (auto &cp : chars) {
    if (cp < 0x80 && cp != '`')
      continue;
    if (U"“”„‟«»"sv.find(cp) != std::u32string_view::npos)
      cp = '"';
    else if (U"‘’‛‹›`"sv.find(cp) != std::u32string_view::npos)
      cp = '\'';
    else if (U"–—―−‐"sv.find(cp) != std::u32string_view::npos)
      cp = '-';
  }
  const auto prepared =
      prep::prepare_text(text::utf32_to_utf8(chars), {prep::UnicodeForm::NFKC});
  std::string out;
  out.reserve(prepared.size());
  bool pending_space = false;
  for (size_t i = 0; i < prepared.size(); ++i) {
    const char c = prepared[i];
    if (c == '"')
      continue;
    if (c == ' ') {
      pending_space = true;
    } else if (c == '\'' && pending_space && !out.empty() &&
               text::is_ascii_alnum(static_cast<unsigned char>(out.back()))) {
      out += c;
      pending_space = false;
      if (i + 1 < prepared.size() && prepared[i + 1] == ' ')
        ++i;
    } else if (std::string_view(",.?!:;").find(c) != std::string_view::npos) {
      if (c == '.' && i + 1 < prepared.size() && prepared[i + 1] == '.') {
        out += "...";
        while (i + 1 < prepared.size() && prepared[i + 1] == '.')
          ++i;
      } else if ((c != '?' && c != '!') || out.empty() || out.back() != c) {
        out += c;
      }
      pending_space = true;
    } else {
      if (pending_space && !out.empty())
        out += ' ';
      if (c != '-' || i == 0 || prepared[i - 1] != '-')
        out += c;
      pending_space = false;
    }
  }
  return out;
}

std::string speaker_separator(const std::string &text) {
  if (text.empty())
    return {};
  const auto chars = text::utf8_to_utf32(text);
  if (std::any_of(chars.begin(), chars.end(), [](char32_t cp) {
        return text::is_cjk_unified_ideograph(cp) ||
               (cp >= 0x3040 && cp <= 0x30ff);
      })) {
    const auto last = chars.back();
    return std::u32string_view(U"。？！?!").find(last) ==
                   std::u32string_view::npos
               ? "。"
               : "";
  }
  const char last = text.back();
  return last == '.' || last == '?' || last == '!' ? " " : ". ";
}

std::string profile_codes(const OuteTTSVoiceProfile &profile,
                          const std::string &separator) {
  std::ostringstream out;
  for (size_t word_index = 0; word_index < profile.words.size(); ++word_index) {
    const auto &word = profile.words[word_index];
    std::string word_text = prep::prepare_text(word.text, kTrim);
    if (word_index + 1 == profile.words.size())
      word_text += prep::prepare_text(separator, kTrim);
    out << "<|word_start|>" << word_text << "<|features|><|t_" << std::fixed
        << std::setprecision(2) << word.duration << "|>"
        << "<|energy_" << word.features.energy << "|>"
        << "<|spectral_centroid_" << word.features.spectral_centroid << "|>"
        << "<|pitch_" << word.features.pitch << "|>"
        << "<|code|>";
    const size_t frames =
        std::min(word.codebook1.size(), word.codebook2.size());
    for (size_t frame = 0; frame < frames; ++frame) {
      out << "<|c1_" << word.codebook1[frame] << "|>"
          << "<|c2_" << word.codebook2[frame] << "|>";
    }
    out << "<|word_end|>";
    if (word_index + 1 != profile.words.size())
      out << '\n';
  }
  return out.str();
}

} // namespace

OuteTTSTextGenerationBudget
estimate_text_generation_budget(std::string_view text) {
  OuteTTSTextGenerationBudget out;
  bool in_word = false;
  for (const auto cp : engine::text::utf8_to_utf32(text)) {
    if (engine::text::is_extended_whitespace(cp)) {
      in_word = false;
    } else {
      if (!in_word) ++out.words;
      ++out.non_whitespace_codepoints;
      in_word = true;
    }
  }
  const int64_t by_words = out.words * 72;
  const int64_t by_characters = out.non_whitespace_codepoints * 12;
  out.recommended_max_new_tokens =
      std::max<int64_t>({256, by_words, by_characters}) + 128;
  return out;
}

struct OuteTTSTokenizer::Impl {
  explicit Impl(const OuteTTSAssets &assets)
      : tokenizer({
            {},
            {},
            assets.resources.require_file("tokenizer_config"),
            assets.resources.require_file("tokenizer"),
            engine::tokenizers::LlamaBpePreTokenizer::Llama3,
        }),
        eos(require_id(tokenizer, "<|im_end|>")),
        audio_end(require_id(tokenizer, "<|audio_end|>")),
        word_end(require_id(tokenizer, "<|word_end|>")) {
    for (int32_t code = 0; code <= 1024; ++code) {
      c1.emplace(require_id(tokenizer, "<|c1_" + std::to_string(code) + "|>"),
                 code);
      c2.emplace(require_id(tokenizer, "<|c2_" + std::to_string(code) + "|>"),
                 code);
    }
  }

  engine::tokenizers::LlamaBpeTokenizer tokenizer;
  int32_t eos = 0;
  int32_t audio_end = 0;
  int32_t word_end = 0;
  std::unordered_map<int32_t, int32_t> c1;
  std::unordered_map<int32_t, int32_t> c2;
};

OuteTTSTokenizer::OuteTTSTokenizer(
    std::shared_ptr<const OuteTTSAssets> assets) {
  if (assets == nullptr) {
    throw std::runtime_error("OuteTTS tokenizer requires assets");
  }
  impl_ = std::make_shared<Impl>(*assets);
}

std::vector<int32_t>
OuteTTSTokenizer::build_prompt(const std::string &text) const {
  const std::string prompt_text = normalize_text(text);
  if (prompt_text.empty()) {
    throw std::runtime_error("OuteTTS requires non-empty text");
  }
  const std::string prompt = "<|im_start|>\n<|text_start|>" + prompt_text +
                             "<|text_end|>\n<|audio_start|>\n";
  return impl_->tokenizer.encode(prompt, true);
}

std::vector<int32_t>
OuteTTSTokenizer::build_clone_prompt(const std::string &text,
                                     const OuteTTSVoiceProfile &profile) const {
  const std::string prompt_text = normalize_text(text);
  const std::string reference_text = prep::prepare_text(profile.text, kTrim);
  if (prompt_text.empty() || reference_text.empty() || profile.words.empty()) {
    throw std::runtime_error("OuteTTS voice cloning requires text, "
                             "reference_text, and reference codec frames");
  }
  const std::string separator = speaker_separator(reference_text);
  const std::string merged = reference_text + separator + prompt_text;
  const std::string prompt = "<|im_start|>\n<|text_start|>" + merged +
                             "<|text_end|>\n<|audio_start|>\n" +
                             profile_codes(profile, separator) +
                             "\n<|word_start|>";
  return impl_->tokenizer.encode(prompt, true);
}

bool OuteTTSTokenizer::is_stop_token(int32_t token) const noexcept {
  return token == impl_->eos || token == impl_->audio_end;
}

int32_t OuteTTSTokenizer::eos_id() const noexcept { return impl_->eos; }

int32_t OuteTTSTokenizer::audio_end_id() const noexcept {
  return impl_->audio_end;
}

bool OuteTTSTokenizer::append_audio_code(
    int32_t token, std::vector<int32_t> &codebook1,
    std::vector<int32_t> &codebook2) const {
  if (const auto it = impl_->c1.find(token); it != impl_->c1.end()) {
    if (it->second < 1024) {
      codebook1.push_back(it->second);
    }
    return true;
  }
  if (const auto it = impl_->c2.find(token); it != impl_->c2.end()) {
    if (it->second < 1024) {
      codebook2.push_back(it->second);
    }
    return true;
  }
  return false;
}

} // namespace engine::models::outetts
