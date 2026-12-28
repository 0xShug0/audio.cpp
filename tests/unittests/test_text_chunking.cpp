// Default-mode text chunking regression: CJK text (no ASCII spaces) must still
// split at the codepoint budget, with full-width punctuation as word boundaries.
#include "engine/framework/decoders/word_timestamps.h"
#include "engine/framework/text/chunking.h"

#include "../text/word_cases.h"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        std::exit(1);
    }
}

void check_chunks(const std::string & text, int64_t budget, size_t min_chunks, const std::string & label) {
    const auto chunks = engine::text::split_text_chunks(text, budget);
    if (chunks.size() < min_chunks) {
        std::cerr << "FAIL: " << label << " expected >= " << min_chunks << " chunks, got " << chunks.size()
                  << "\n";
        std::exit(1);
    }
    std::string joined;
    for (const auto & c : chunks) {
        joined += c;
    }
    require(joined == text, label + ": chunks must concatenate back to the trimmed input verbatim");
    for (const auto & c : chunks) {
        require(!c.empty(), label + ": empty chunk");
    }
}

}  // namespace

int main() {
    using namespace engine::decoders;
    using engine::text::parse_text_chunk_size_override;
    using engine::text::split_words;
    using engine::text::WordSplit;
    require(split_words("  a\x1c" "b\u3000c") == std::vector<std::string>{"a","b","c"}, "extended spaces");
    require(split_words(U"a\ufeffb\u0085c", WordSplit::JavascriptWhitespace) ==
            std::vector<std::u32string>{U"a", U"b\u0085c"}, "ECMAScript whitespace");
    for (const auto & test : engine::test::word_cases) {
        std::vector<engine::runtime::WordTimestamp> times;
        append_word_timestamps(times, test.pieces.size(), [&](size_t i) { return WordPiece{test.pieces[i]}; },
            [](size_t i, size_t j) { return engine::runtime::TimeSpan{int64_t(i), int64_t(j + 1)}; },
            WordBoundary::SpacesAndUnspacedScripts, MarkerTiming::IncludeSentencePiece);
        require(times.size() == test.words.size(), std::string(test.name) + " word count");
        for (size_t i = 0; i < times.size(); ++i) {
            const auto & expected = test.words[i];
            require(times[i].word == expected.text && times[i].span.start_sample == int64_t(expected.first) &&
                    times[i].span.end_sample == int64_t(expected.last + 1),
                    std::string(test.name) + " word and span " + std::to_string(i));
        }
    }
    require(!parse_text_chunk_size_override({}).has_value(), "omitted budget stays unset");
    for (const std::string key : {"text_chunk_size", "chunk_size"}) {
        require(!parse_text_chunk_size_override({{key, ""}}).has_value(), key + ": empty budget stays unset");
        for (const int64_t value : {int64_t{1}, int64_t{12}, int64_t{300}, std::numeric_limits<int64_t>::max()}) {
            require(parse_text_chunk_size_override({{key, std::to_string(value)}}) == value,
                    key + ": valid integer preserved");
        }
        for (const std::string input : {"12.5", "12junk", "12 ", "0", "-1", "junk", "9223372036854775808"}) {
            bool rejected = false;
            try {
                (void) parse_text_chunk_size_override({{key, input}});
            } catch (const std::exception & error) {
                rejected = true;
                if (input == "12.5" || input == "12junk" || input == "12 ") {
                    require(error.what() == key + " must be an integer", key + ": useful integer error");
                }
            }
            require(rejected, key + ": reject invalid budget " + input);
        }
    }

    // Regression: a 236-codepoint CJK paragraph with the 200-codepoint default
    // budget used to come back as a single chunk, because split_word_ranges only
    // cut at ASCII spaces and the whole paragraph parsed as one word. Must now
    // split into at least two sentence-aligned chunks.
    const std::string cjk_long =
        "大家好，我是零一B语音合成模型，现在进行流式输出测试。这段文字比较长，目的是看模型能否把整段话分成多个音频块，边合成边推送。"
        "今天的天气很好，适合外出散步，湖边的柳树已经抽出了新芽，水面倒映着蓝天白云。如果流式工作正常，客户端应该能很快收到第一个音频块。"
        "第二段继续测试分块是否稳定，这里再补充一些内容，让总字数超过上限，这样模型必须把文字切开分多次合成。流式的意义在于长文本不必等全部算完。"
        "最后再来一句收尾的话，确认整个流程完整结束，谢谢大家。";
    check_chunks(cjk_long, 200, 2, "CJK long text over budget splits");

    // Under budget: still one chunk, verbatim.
    check_chunks("短文本，不需要分块。", 200, 1, "short CJK text stays whole");

    // Clause punctuation is a valid rollback boundary when the budget cuts a
    // run of clauses: budget 12 lands inside the second clause run, so the
    // first chunk must end at the 、 (clause) boundary, not mid-run.
    {
        const std::string text = "一二三四五六七八九十，一二三四五六七八九十。";
        const auto chunks = engine::text::split_text_chunks(text, 12);
        require(chunks.size() == 2, "clause rollback produces two chunks");
        require(chunks[0] == "一二三四五六七八九十，", "first chunk ends at clause punctuation");
        require(chunks[1] == "一二三四五六七八九十。", "second chunk keeps the sentence");
    }

    // Latin text is unaffected: ASCII punctuation stays attached to its word
    // and boundaries still fall on ASCII-space words / sentence breaks.
    {
        const std::string text = "Hello world. How are you today?";
        const auto chunks = engine::text::split_text_chunks(text, 20);
        require(chunks.size() == 2, "latin splits at the sentence break");
        require(chunks[0] == "Hello world.", "first latin chunk ends at the period");
        require(chunks[1] == "How are you today?", "second latin chunk verbatim");
    }

    // A sentence that ends exactly at the budget ends the chunk; it used to be cut back to its last clause break.
    for (const auto mode : {engine::text::TextChunkMode::Default, engine::text::TextChunkMode::TagAware}) {
        const auto chunks = engine::text::split_text_chunks("One two, three four. Five six.", 20, mode);
        require(chunks == std::vector<std::string>{"One two, three four.", "Five six."},
                "a sentence at the budget is one chunk: " + (chunks.empty() ? std::string() : chunks[0]));
    }

    // A CJK run without punctuation has no word boundary. It is cut into equal
    // pieces that fit the budget instead of coming back as one over-budget
    // chunk; a Latin word longer than the budget still stays whole.
    {
        const std::string run = "一二三四五六七八九十一二三四五六七八九十一二三四五";
        const auto chunks = engine::text::split_text_chunks(run, 10);
        require(chunks.size() == 3, "unpunctuated CJK run splits into three pieces");
        require(chunks[0] == "一二三四五六七八", "first piece");
        require(chunks[1] == "九十一二三四五六", "second piece");
        require(chunks[2] == "七八九十一二三四五", "third piece");
        check_chunks(run, 10, 3, "unpunctuated CJK run");
        const auto latin = engine::text::split_text_chunks("supercalifragilistic is long", 10);
        require(latin.size() == 2 && latin[0] == "supercalifragilistic" && latin[1] == "is long",
                "latin word over budget stays whole");

        // Cuts fall only between two CJK letters: a tag or a Latin word inside
        // the run stays in one piece.
        const std::string tag = "<|emotion:contemplation|>";
        const std::string tagged = "一二三四五六七八九十" + tag + "一二三四五六七八九十";
        const auto tag_chunks = engine::text::split_text_chunks(tagged, 12);
        check_chunks(tagged, 12, 2, "CJK run with a tag");
        size_t tag_count = 0;
        for (const auto & c : tag_chunks) {
            tag_count += c.find(tag) != std::string::npos;
            require(c.find(tag) != std::string::npos || c.find('|') == std::string::npos, "tag is not cut");
        }
        require(tag_count == 1, "tag stays in exactly one chunk");
        const std::string mixed = "一二三四五六七八九十GPT一二三四五六七八九十";
        const auto mixed_chunks = engine::text::split_text_chunks(mixed, 8);
        check_chunks(mixed, 8, 2, "CJK run with a Latin word");
        size_t gpt = 0;
        for (const auto & c : mixed_chunks) {
            gpt += c.find("GPT") != std::string::npos;
        }
        require(gpt == 1, "Latin word inside a CJK run stays whole");
    }

    // Tag-aware mode: a closing quote or bracket after a sentence stop belongs to
    // that sentence. Units used to end at the stop, so the closer opened the next
    // chunk (`."` split between `.` and `"`) and dialogue attribution shifted.
    // Each budget puts the chunk boundary right after the closer.
    const auto tag_aware = [](const std::string & text, int64_t budget) {
        return engine::text::split_text_chunks(text, budget, engine::text::TextChunkMode::TagAware);
    };
    const auto expect = [&](const std::string & text, int64_t budget, const std::vector<std::string> & want) {
        const auto got = tag_aware(text, budget);
        std::string shown;
        for (const auto & c : got) shown += "[" + c + "]";
        require(got == want, "tag_aware " + text + " -> " + shown);
    };
    expect("The update costs $19.99 today and includes several new features for everyone.", 40,
           {"The update costs $19.99 today and", "includes several new features for", "everyone."});
    expect("Release v2.5.1 fixes the crash and improves startup speed on all laptops.", 35,
           {"Release v2.5.1 fixes the crash and", "improves startup speed on all", "laptops."});
    expect("Visit a.com for details.", 16, {"Visit a.com for", "details."});
    expect("Go!Next time.", 6, {"Go!", "Next", "time."});
    expect("Go!?Next time.", 4, {"Go!?", "Next", "time."});
    expect("I paid $19.99 today.", 12, {"I paid", "$19.99", "today."});
    expect("Hello.World again.", 8, {"Hello.World", "again."});
    expect("Wait...Next stop.", 10, {"Wait...", "Next stop."});
    expect("Wait...Next stop.", 7, {"Wait...", "Next", "stop."});
    for (const auto mode : {engine::text::TextChunkMode::TagAware, engine::text::TextChunkMode::Japanese}) {
        const auto chunks = engine::text::split_text_chunks(u8"今日は晴れ...明日は雨です。", 10, mode);
        require(chunks == std::vector<std::string>{u8"今日は晴れ...", u8"明日は雨です。"},
                "expected a sentence break after the ellipsis");
    }
    const auto tight = engine::text::split_text_chunks("19.99", 3, engine::text::TextChunkMode::Japanese);
    require(tight == std::vector<std::string>{"19.", "99"}, "Japanese chunk exceeded its hard limit");
    const auto prices = engine::text::split_text_chunks(
        u8"価格は19.99ドルですが、今週末の特別セールではさらに割引されて購入できます。", 20,
        engine::text::TextChunkMode::Japanese);
    require(!prices.empty() && prices.front() == u8"価格は19.99ドルですが、",
            "Japanese chunk splits a decimal before the comma");
    expect("He said \"stop.\" Then left.", 16, {"He said \"stop.\"", "Then left."});
    expect("He said 'stop.' Then left.", 16, {"He said 'stop.'", "Then left."});
    expect("He said \u201cstop.\u201d Then left.", 16, {"He said \u201cstop.\u201d", "Then left."});
    expect("He said \u2018stop.\u2019 Then left.", 16, {"He said \u2018stop.\u2019", "Then left."});
    expect("Il dit \u00abstop!\u00bb Puis parti.", 14, {"Il dit \u00abstop!\u00bb", "Puis parti."});
    expect("See (this.) Next one.", 11, {"See (this.)", "Next one."});
    expect("Ask \"why?\") Then go.", 11, {"Ask \"why?\")", "Then go."});
    expect("\u300c\u4e00\u4e8c\u4e09\u3002\u300d\u56db\u4e94\u3002", 6,
           {"\u300c\u4e00\u4e8c\u4e09\u3002\u300d", "\u56db\u4e94\u3002"});
    expect("\u300e\u4e00\u4e8c\u4e09\u3002\u300f\u56db\u4e94\u3002", 6,
           {"\u300e\u4e00\u4e8c\u4e09\u3002\u300f", "\u56db\u4e94\u3002"});
    expect("\uff08\u4e00\u4e8c\u4e09\u3002\uff09\u56db\u4e94\u3002", 6,
           {"\uff08\u4e00\u4e8c\u4e09\u3002\uff09", "\u56db\u4e94\u3002"});
    // `"`, `'` and `\u2019` that open the next word stay with it.
    expect("Wait.'Tis true.", 6, {"Wait.", "'Tis", "true."});
    expect("Wait.\u2019Tis true.", 6, {"Wait.", "\u2019Tis", "true."});
    expect("He left.\"Hi,\" she said.", 15, {"He left.", "\"Hi,\" she said."});
    expect("He left.\"'Tis.\"", 9, {"He left.", "\"'Tis.\""});
    expect("He left.\"\u2019Tis.\"", 9, {"He left.", "\"\u2019Tis.\""});
    // A long run of quotes after a stop is scanned once.
    {
        const auto chunks = tag_aware("Stop." + std::string(100000, '"') + " Next.", 200);
        require(!chunks.empty() && chunks.back() == "Next.", "tag_aware long quote run");
    }
    // Long dialogue: no chunk opens with a stray closing quote.
    {
        const std::string text =
            "\"You're late,\" Marcus said. \"I know. I'm sorry.\" She sat down. "
            "\"The bridge was closed!\" (It always was.) He shrugged.";
        for (const auto & c : tag_aware(text, 30)) {
            require(c.rfind("\" ", 0) != 0 && c.rfind(") ", 0) != 0 && c != "\"" && c != ")",
                    "tag_aware dialogue chunk opens with a closer: " + c);
        }
    }

    // A leading parenthetical is a tag like any other: kept whole, attached to the text after it and said once,
    // not copied onto every chunk.
    {
        for (const std::string lead : {"(The letter was never sent.)", "(laughs)"}) {
            const auto chunks = tag_aware(
                lead + " She read it again by the window. Then she read it once more. Then she put it away.", 40);
            size_t said = 0;
            std::string shown;
            for (const auto & c : chunks) {
                said += c.find(lead) != std::string::npos;
                shown += "[" + c + "]";
            }
            require(chunks.size() > 1 && said == 1 && chunks[0].rfind(lead + " She", 0) == 0,
                    "tag_aware leading parenthetical is said once, with its sentence: " + shown);
        }
    }

    // Tag-aware mode is word_budget plus tag protection: the same words, CJK punctuation boundaries and CJK-run
    // cuts, with every tag kept whole. A 532-codepoint Chinese passage with only commas until its final stop used to
    // come back as one tag-aware chunk, over a 200-codepoint budget; it must chunk exactly as word_budget does.
    {
        const std::string passage =
            "晋太元中，武陵人捕鱼为业，缘溪行，忘路之远近，忽逢桃花林，夹岸数百步，中无杂树，芳草鲜美，落英缤纷，渔人甚异之，复前行，"
            "欲穷其林，林尽水源，便得一山，山有小口，仿佛若有光，便舍船，从口入，初极狭，才通人，复行数十步，豁然开朗，土地平旷，屋舍"
            "俨然，有良田美池桑竹之属，阡陌交通，鸡犬相闻，其中往来种作，男女衣着，悉如外人，黄发垂髫，并怡然自乐，见渔人，乃大惊，问"
            "所从来，具答之，便要还家，设酒杀鸡作食，村中闻有此人，咸来问讯，自云先世避秦时乱，率妻子邑人来此绝境，不复出焉，遂与外人"
            "间隔，问今是何世，乃不知有汉，无论魏晋，此人一一为具言所闻，皆叹惋，余人各复延至其家，皆出酒食，停数日，辞去，此中人语云"
            "，不足为外人道也，既出，得其船，便扶向路，处处志之，及郡下，诣太守，说如此，太守即遣人随其往，寻向所志，遂迷，不复得路，"
            "南阳刘子骥，高尚士也，闻之，欣然规往，未果，寻病终，后遂无问津者，庆历四年春，滕子京谪守巴陵郡，越明年，政通人和，百废具"
            "兴，乃重修岳阳楼，增其旧制，刻唐贤今人诗赋于其上，属予作文以记之，予观夫巴陵胜状，在洞庭一湖，衔远山，吞长江，浩浩汤汤，"
            "横无际涯，朝晖夕阴，气象万千，此则岳阳楼之大观也，前人之述备矣，然则北通巫峡，南极潇湘，迁客骚人，多会。";
        const auto words = engine::text::split_text_chunks(passage, 200, engine::text::TextChunkMode::Default);
        const auto tags = tag_aware(passage, 200);
        std::string shown;
        for (const auto & c : tags) shown += "[" + c + "]";
        require(words.size() == 3 && tags == words, "tag_aware CJK passage chunks as word_budget: " + shown);

        // A bracket direction at the budget: word_budget cuts it at its spaces, tag_aware keeps it whole.
        const std::string direction = "[whisper in small voice]";
        const std::string text =
            "The old keeper leaned across the table toward the frightened boy and the guttering lamp and the long "
            "shadows on the wall and the rain that ran down the dark glass of the window and he said " + direction +
            " they are already inside the house with us tonight.";
        const auto cut = engine::text::split_text_chunks(text, 200, engine::text::TextChunkMode::Default);
        require(cut.size() == 2 && cut[0].size() > 11 && cut[0].substr(cut[0].size() - 11) == "[whisper in",
                "word_budget cuts the direction");
        const auto kept = tag_aware(text, 200);
        size_t whole = 0;
        shown.clear();
        for (const auto & c : kept) {
            whole += c.find(direction) != std::string::npos;
            shown += "[" + c + "]";
        }
        require(kept.size() == 2 && whole == 1, "tag_aware keeps the direction whole: " + shown);

        // The same inside Chinese text: a tag between CJK runs is never cut, and the runs around it still split.
        const std::string mixed = passage.substr(0, 3 * 190) + direction + passage.substr(3 * 190);
        whole = 0;
        shown.clear();
        const auto mixed_chunks = tag_aware(mixed, 200);
        for (const auto & c : mixed_chunks) {
            whole += c.find(direction) != std::string::npos;
            shown += "[" + c + "]";
            require(c.find(direction) != std::string::npos || (c.find('[') == std::string::npos &&
                                                                c.find(']') == std::string::npos),
                    "tag_aware never cuts a tag in Chinese text: " + c);
            size_t codepoints = 0;
            for (const char ch : c) codepoints += (static_cast<unsigned char>(ch) & 0xC0U) != 0x80U;
            require(codepoints <= 200, "tag_aware CJK chunk within the budget: " + c);
        }
        require(mixed_chunks.size() >= 3 && whole == 1, "tag_aware CJK text with a tag: " + shown);
    }

    // Tag-aware mode: a paired tag such as <whisper>...</whisper> and the words it wraps are one unit, as in
    // fish-speech's Drama 3 chunker, so no chunk opens the tag and leaves the next one to close it.
    expect("I'm fine. Really. <whisper>Go on without me. Leave now.</whisper> Goodbye.", 60,
           {"I'm fine. Really.", "<whisper>Go on without me. Leave now.</whisper> Goodbye."});
    // Over the budget, the words inside are chunked by the same rules with the budget less the tags, and each
    // piece is wrapped in the tags again.
    expect("<whisper>One two three. Four five six. Seven eight nine.</whisper> Done.", 40,
           {"<whisper>One two three.</whisper>", "<whisper>Four five six.</whisper>",
            "<whisper>Seven eight nine.</whisper>", "Done."});
    // A tag without its closing tag, a self-closing tag and a special token stay single units.
    expect("<laugh> Ha. Then he went home.", 12, {"<laugh> Ha.", "Then he went", "home."});
    expect("<|speaker:0|> Hi there. <pause/> Bye now.", 24, {"<|speaker:0|> Hi there.", "<pause/> Bye now."});

    // A single oversized word without any boundary still passes through whole
    // (pre-existing behavior: no hard character-level cut).
    {
        const std::string word(300, 'a');
        const auto chunks = engine::text::split_text_chunks(word, 200);
        require(chunks.size() == 1, "unbreakable oversized word stays one chunk");
        require(chunks[0] == word, "oversized word verbatim");
    }

    std::cout << "text_chunking_test: all passed\n";
    return 0;
}
