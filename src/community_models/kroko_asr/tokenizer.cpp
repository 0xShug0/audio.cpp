#include "engine/community_models/kroko_asr/tokenizer.h"

#include "engine/framework/io/text.h"

#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::models::kroko_asr {
namespace {

constexpr std::string_view kSentencePieceSpace = "\xE2\x96\x81";

}  // namespace

KrokoTokenizer::KrokoTokenizer(
    std::vector<std::string> pieces,
    int32_t blank_id,
    int32_t unk_id)
    : pieces_(std::move(pieces)),
      blank_id_(blank_id),
      unk_id_(unk_id) {
    if (pieces_.empty() || blank_id_ < 0 ||
        blank_id_ >= static_cast<int32_t>(pieces_.size())) {
        throw std::runtime_error("Kroko tokenizer configuration is invalid");
    }
}

std::string KrokoTokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string text;
    for (const int32_t id : ids) {
        if (id == blank_id_ || id == 1) {
            continue;
        }
        if (id < 0 || id >= static_cast<int32_t>(pieces_.size())) {
            continue;
        }
        const std::string & piece = pieces_[static_cast<size_t>(id)];
        if (piece == "<unk>" || id == unk_id_) {
            text.append("\xEF\xBF\xBD");
            continue;
        }
        // Token pieces can contain partial UTF-8. Only interpret complete SentencePiece markers.
        std::string_view rest = piece;
        while (!rest.empty()) {
            const auto marker = rest.find(kSentencePieceSpace);
            text.append(rest.substr(0, marker));
            if (marker == rest.npos) break;
            if (!text.empty() && text.back() != ' ') text.push_back(' ');
            rest.remove_prefix(marker + kSentencePieceSpace.size());
        }
    }
    return engine::io::trim_ascii_whitespace(std::move(text));
}

const std::string & KrokoTokenizer::piece(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(pieces_.size())) {
        throw std::runtime_error("Kroko token id is outside the vocabulary");
    }
    return pieces_[static_cast<size_t>(id)];
}

int32_t KrokoTokenizer::blank_id() const noexcept {
    return blank_id_;
}

int32_t KrokoTokenizer::vocab_size() const noexcept {
    return static_cast<int32_t>(pieces_.size());
}

}  // namespace engine::models::kroko_asr
