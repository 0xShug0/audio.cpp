#include "engine/community_models/fish_drama3/prompt.h"
#include "engine/framework/text/chunking.h"

#include <stdexcept>

int main() {
    using engine::models::fish_drama3::drama3_chunk_text;
    std::string speaker;
    const auto chunks = engine::text::split_text_chunks(
        "<|speaker:1|> This first sentence is long enough. And this second one comes from the same speaker.",
        32, engine::text::TextChunkMode::TagAware);
    if (chunks.size() < 2) throw std::runtime_error("expected a split line");
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto expected = i == 0 ? chunks[i] : "<|speaker:1|> " + chunks[i];
        if (drama3_chunk_text(chunks[i], speaker) != expected)
            throw std::runtime_error("speaker changed across chunks");
    }
    if (drama3_chunk_text("More. <|speaker:2|> Hi. <|speaker:15|> Hello.", speaker) !=
            "<|speaker:1|> More. <|speaker:2|> Hi. <|speaker:15|> Hello." ||
        drama3_chunk_text("Next.", speaker) != "<|speaker:15|> Next.")
        throw std::runtime_error("the last inline speaker must carry over");
    if (drama3_chunk_text("\u3000<|speaker:0|> Back.", speaker) != "\u3000<|speaker:0|> Back." ||
        drama3_chunk_text("Again.", speaker) != "<|speaker:0|> Again.")
        throw std::runtime_error("explicit speaker must override the previous speaker");
    std::string fresh_speaker;
    if (drama3_chunk_text("No tag.", fresh_speaker) != "No tag.")
        throw std::runtime_error("untagged requests must retain the default speaker");
}
