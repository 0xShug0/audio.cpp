#pragma once

#include "engine/framework/text/pronunciation/jieba_segmenter.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"

#include <iostream>

// Test-only bridge for running the original Python assertions against C++.
inline void run_mandarin_reference(const std::filesystem::path & dir) {
    using namespace engine::text;
    namespace json = engine::io::json;
    const MandarinPinyinReader reader(dir / "pinyin_chars.tsv", dir / "pinyin_phrases.tsv");
    std::unique_ptr<JiebaSegmenter> jieba;
    std::unique_ptr<MandarinPinyinReader> custom;
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto request = json::parse(line);
        const auto & op = request.require("op").as_string();
        std::vector<std::string> output;
        if (op == "jieba") {
            if (!jieba) {
                auto data = json::parse_file(dir / "jieba.json");
                jieba = std::make_unique<JiebaSegmenter>(
                    std::make_shared<const json::Value>(data.require("freq")), data.require("total").as_number(),
                    data.require("start"), data.require("trans"), data.require("emit"));
            }
            output = jieba->cut(request.require("text").as_string());
        } else if (op == "runs") {
            output = reader.split_runs(request.require("text").as_string());
        } else if (op == "train") {
            custom = std::make_unique<MandarinPinyinReader>(dir / "empty.tsv", dir / "custom.tsv");
        } else if (op == "segment" || op == "custom") {
            output = (op == "custom" ? *custom : reader).segment(request.require("text").as_string());
        } else {
            PinyinOptions options;
            options.style = static_cast<PinyinStyle>(request.require("style").as_i64());
            options.tone_sandhi = request.require("sandhi").as_bool();
            options.neutral_tone_with_five = request.require("five").as_bool();
            options.v_to_u = request.require("umlaut").as_bool();
            options.strict = request.require("strict").as_bool();
            const auto & text = request.require("text");
            if (op == "format") output.push_back(format_pinyin(text.as_string(), options));
            else if (text.is_array()) output = reader.lazy_pinyin(json::require_string_array(request, "text"), options);
            else output = reader.lazy_pinyin(text.as_string(), options);
        }
        json::Value::Array result;
        for (auto & s : output) result.push_back(json::Value::make_string(std::move(s)));
        std::cout << json::stringify(json::Value::make_array(std::move(result))) << std::endl;
    }
}
