#pragma once

#include <string>
#include <vector>

namespace engine::test {

// Each expected range is inclusive and refers to the original piece indices.
// The same fixture feeds correctness tests and frontend A/B measurements.
struct WordCase {
    const char * name;
    std::vector<std::string> pieces;
    struct Expected { std::string text; size_t first, last; };
    std::vector<Expected> words;
};

inline const std::vector<WordCase> word_cases{
    {"english", {"▁I", "'", "ve", "▁re", "-", "read", "▁4", ".", "5", "▁times", "."},
        {{"I've",0,2}, {"re-read",3,5}, {"4.5",6,8}, {"times.",9,10}}},
    {"french", {"▁L", "’", "école", "▁est", "▁fermée", "."},
        {{"L’école",0,2}, {"est",3,3}, {"fermée.",4,5}}},
    {"german", {"▁Grü", "ße", "▁aus", "▁Mün", "chen"}, {{"Grüße",0,1}, {"aus",2,2}, {"München",3,4}}},
    {"spanish", {"▁Mañ", "ana", "▁vamos", "▁al", "▁parque"}, {{"Mañana",0,1}, {"vamos",2,2}, {"al",3,3}, {"parque",4,4}}},
    {"italian", {"▁Buon", "giorno", "▁Roma", "!"}, {{"Buongiorno",0,1}, {"Roma!",2,3}}},
    {"portuguese", {"▁Amanhã", "▁de", "▁manhã"}, {{"Amanhã",0,0}, {"de",1,1}, {"manhã",2,2}}},
    {"mandarin", {"▁今天", "早", "上", "，", "我", "和", "朋友", "一起", "去", "公", "园", "散", "步", "。"},
        {{"今天",0,0}, {"早",1,1}, {"上，",2,3}, {"我",4,4}, {"和",5,5}, {"朋友",6,6},
         {"一起",7,7}, {"去",8,8}, {"公",9,9}, {"园",10,10}, {"散",11,11}, {"步。",12,13}}},
    {"japanese", {"▁明日", "の", "朝", "、", "駅", "で", "会", "い", "ます", "。"},
        {{"明日",0,0}, {"の",1,1}, {"朝、",2,3}, {"駅",4,4}, {"で",5,5}, {"会",6,6}, {"い",7,7}, {"ます。",8,9}}},
    {"korean", {"▁한국", "어를", "▁말합", "니다", "."}, {{"한국어를",0,1}, {"말합니다.",2,4}}},
    {"thai", {"▁วันนี้", "ไป", "สวน"}, {{"วันนี้",0,0}, {"ไป",1,1}, {"สวน",2,2}}},
    {"russian", {"▁Доб", "рое", "▁утро", "!"}, {{"Доброе",0,1}, {"утро!",2,3}}},
    {"arabic", {"▁مرحبا", "،", "▁بكم", "▁۱۲۳"}, {{"مرحبا،",0,1}, {"بكم",2,2}, {"۱۲۳",3,3}}},
    {"hindi", {"▁नम", "स्ते", "▁दुनिया", "।"}, {{"नमस्ते",0,1}, {"दुनिया।",2,3}}},
    {"mixed", {"▁Hello", "世界", "！", "OK", "𠀀", "です", "。"}, {{"Hello",0,0}, {"世界！",1,2}, {"OK",3,3}, {"𠀀",4,4}, {"です。",5,6}}},
    {"combining", {"▁cafe", "\u0301", "▁naïve"}, {{"cafe\u0301",0,1}, {"naïve",2,2}}},
    {"markers", {"▁", "▁", "42", " ", "▁km", " "}, {{"42",1,2}, {"km",4,4}}},
    {"bytes", {"▁caf", "\xc3", "\xa9", "▁5"}, {{"café",0,2}, {"5",3,3}}},
};

}  // namespace engine::test
