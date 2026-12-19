/*
WanaKana mapping data (63a00b5), from src/utils/{romajiToKanaMap,kanaToRomajiMap}.js
The MIT License (MIT)

Copyright (c) 2013 WaniKani Community Github

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/
#include "engine/framework/text/transliteration/japanese_kana.h"
#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <string_view>

namespace engine::text {
namespace {
using View = std::u32string_view;
struct Mapping { View key, value; };

constexpr Mapping kana_map[] = {
    {U"!", U"！"}, {U"(", U"（"}, {U")", U"）"}, {U",", U"、"}, {U"-", U"ー"}, {U".", U"。"}, {U"/", U"・"},
    {U":", U"："}, {U"?", U"？"}, {U"[", U"［"}, {U"]", U"］"}, {U"a", U"あ"}, {U"ba", U"ば"}, {U"bba", U"っば"},
    {U"bbe", U"っべ"}, {U"bbi", U"っび"}, {U"bbo", U"っぼ"}, {U"bbu", U"っぶ"}, {U"bbya", U"っびゃ"}, {U"bbye", U"っびぇ"},
    {U"bbyi", U"っびぃ"}, {U"bbyo", U"っびょ"}, {U"bbyu", U"っびゅ"}, {U"be", U"べ"}, {U"bi", U"び"}, {U"bo", U"ぼ"},
    {U"bu", U"ぶ"}, {U"bya", U"びゃ"}, {U"bye", U"びぇ"}, {U"byi", U"びぃ"}, {U"byo", U"びょ"}, {U"byu", U"びゅ"},
    {U"ca", U"か"}, {U"cca", U"っか"}, {U"cce", U"っけ"}, {U"ccha", U"っちゃ"}, {U"cche", U"っちぇ"}, {U"cchi", U"っち"},
    {U"ccho", U"っちょ"}, {U"cchu", U"っちゅ"}, {U"cchya", U"っちゃ"}, {U"cchye", U"っちぇ"}, {U"cchyi", U"っちぃ"},
    {U"cchyo", U"っちょ"}, {U"cchyu", U"っちゅ"}, {U"cci", U"っき"}, {U"cco", U"っこ"}, {U"ccu", U"っく"},
    {U"ccwa", U"っくぁ"}, {U"ccwe", U"っくぇ"}, {U"ccwi", U"っくぃ"}, {U"ccwo", U"っくぉ"}, {U"ccwu", U"っくぅ"},
    {U"ccya", U"っちゃ"}, {U"ccye", U"っちぇ"}, {U"ccyi", U"っちぃ"}, {U"ccyo", U"っちょ"}, {U"ccyu", U"っちゅ"},
    {U"ce", U"け"}, {U"cha", U"ちゃ"}, {U"che", U"ちぇ"}, {U"chi", U"ち"}, {U"cho", U"ちょ"}, {U"chu", U"ちゅ"},
    {U"chya", U"ちゃ"}, {U"chye", U"ちぇ"}, {U"chyi", U"ちぃ"}, {U"chyo", U"ちょ"}, {U"chyu", U"ちゅ"}, {U"ci", U"き"},
    {U"co", U"こ"}, {U"cu", U"く"}, {U"cwa", U"くぁ"}, {U"cwe", U"くぇ"}, {U"cwi", U"くぃ"}, {U"cwo", U"くぉ"},
    {U"cwu", U"くぅ"}, {U"cya", U"ちゃ"}, {U"cye", U"ちぇ"}, {U"cyi", U"ちぃ"}, {U"cyo", U"ちょ"}, {U"cyu", U"ちゅ"},
    {U"da", U"だ"}, {U"dda", U"っだ"}, {U"dde", U"っで"}, {U"ddha", U"っでゃ"}, {U"ddhe", U"っでぇ"}, {U"ddhi", U"っでぃ"},
    {U"ddho", U"っでょ"}, {U"ddhu", U"っでゅ"}, {U"ddi", U"っぢ"}, {U"ddo", U"っど"}, {U"ddu", U"っづ"},
    {U"ddwa", U"っどぁ"}, {U"ddwe", U"っどぇ"}, {U"ddwi", U"っどぃ"}, {U"ddwo", U"っどぉ"}, {U"ddwu", U"っどぅ"},
    {U"ddya", U"っぢゃ"}, {U"ddye", U"っぢぇ"}, {U"ddyi", U"っぢぃ"}, {U"ddyo", U"っぢょ"}, {U"ddyu", U"っぢゅ"},
    {U"de", U"で"}, {U"dha", U"でゃ"}, {U"dhe", U"でぇ"}, {U"dhi", U"でぃ"}, {U"dho", U"でょ"}, {U"dhu", U"でゅ"},
    {U"di", U"ぢ"}, {U"do", U"ど"}, {U"du", U"づ"}, {U"dwa", U"どぁ"}, {U"dwe", U"どぇ"}, {U"dwi", U"どぃ"},
    {U"dwo", U"どぉ"}, {U"dwu", U"どぅ"}, {U"dya", U"ぢゃ"}, {U"dye", U"ぢぇ"}, {U"dyi", U"ぢぃ"}, {U"dyo", U"ぢょ"},
    {U"dyu", U"ぢゅ"}, {U"e", U"え"}, {U"fa", U"ふぁ"}, {U"fe", U"ふぇ"}, {U"ffa", U"っふぁ"}, {U"ffe", U"っふぇ"},
    {U"ffi", U"っふぃ"}, {U"ffo", U"っふぉ"}, {U"ffu", U"っふ"}, {U"ffwa", U"っふぁ"}, {U"ffwe", U"っふぇ"},
    {U"ffwi", U"っふぃ"}, {U"ffwo", U"っふぉ"}, {U"ffwu", U"っふぅ"}, {U"ffya", U"っふゃ"}, {U"ffye", U"っふぇ"},
    {U"ffyi", U"っふぃ"}, {U"ffyo", U"っふょ"}, {U"ffyu", U"っふゅ"}, {U"fi", U"ふぃ"}, {U"fo", U"ふぉ"}, {U"fu", U"ふ"},
    {U"fwa", U"ふぁ"}, {U"fwe", U"ふぇ"}, {U"fwi", U"ふぃ"}, {U"fwo", U"ふぉ"}, {U"fwu", U"ふぅ"}, {U"fya", U"ふゃ"},
    {U"fye", U"ふぇ"}, {U"fyi", U"ふぃ"}, {U"fyo", U"ふょ"}, {U"fyu", U"ふゅ"}, {U"ga", U"が"}, {U"ge", U"げ"},
    {U"gga", U"っが"}, {U"gge", U"っげ"}, {U"ggi", U"っぎ"}, {U"ggo", U"っご"}, {U"ggu", U"っぐ"}, {U"ggwa", U"っぐぁ"},
    {U"ggwe", U"っぐぇ"}, {U"ggwi", U"っぐぃ"}, {U"ggwo", U"っぐぉ"}, {U"ggwu", U"っぐぅ"}, {U"ggya", U"っぎゃ"},
    {U"ggye", U"っぎぇ"}, {U"ggyi", U"っぎぃ"}, {U"ggyo", U"っぎょ"}, {U"ggyu", U"っぎゅ"}, {U"gi", U"ぎ"}, {U"go", U"ご"},
    {U"gu", U"ぐ"}, {U"gwa", U"ぐぁ"}, {U"gwe", U"ぐぇ"}, {U"gwi", U"ぐぃ"}, {U"gwo", U"ぐぉ"}, {U"gwu", U"ぐぅ"},
    {U"gya", U"ぎゃ"}, {U"gye", U"ぎぇ"}, {U"gyi", U"ぎぃ"}, {U"gyo", U"ぎょ"}, {U"gyu", U"ぎゅ"}, {U"ha", U"は"},
    {U"he", U"へ"}, {U"hha", U"っは"}, {U"hhe", U"っへ"}, {U"hhi", U"っひ"}, {U"hho", U"っほ"}, {U"hhu", U"っふ"},
    {U"hhya", U"っひゃ"}, {U"hhye", U"っひぇ"}, {U"hhyi", U"っひぃ"}, {U"hhyo", U"っひょ"}, {U"hhyu", U"っひゅ"},
    {U"hi", U"ひ"}, {U"ho", U"ほ"}, {U"hu", U"ふ"}, {U"hya", U"ひゃ"}, {U"hye", U"ひぇ"}, {U"hyi", U"ひぃ"},
    {U"hyo", U"ひょ"}, {U"hyu", U"ひゅ"}, {U"i", U"い"}, {U"ja", U"じゃ"}, {U"je", U"じぇ"}, {U"ji", U"じ"},
    {U"jja", U"っじゃ"}, {U"jje", U"っじぇ"}, {U"jji", U"っじ"}, {U"jjo", U"っじょ"}, {U"jju", U"っじゅ"},
    {U"jjya", U"っじゃ"}, {U"jjye", U"っじぇ"}, {U"jjyi", U"っじぃ"}, {U"jjyo", U"っじょ"}, {U"jjyu", U"っじゅ"},
    {U"jo", U"じょ"}, {U"ju", U"じゅ"}, {U"jya", U"じゃ"}, {U"jye", U"じぇ"}, {U"jyi", U"じぃ"}, {U"jyo", U"じょ"},
    {U"jyu", U"じゅ"}, {U"ka", U"か"}, {U"ke", U"け"}, {U"ki", U"き"}, {U"kka", U"っか"}, {U"kke", U"っけ"},
    {U"kki", U"っき"}, {U"kko", U"っこ"}, {U"kku", U"っく"}, {U"kkwa", U"っくぁ"}, {U"kkwe", U"っくぇ"},
    {U"kkwi", U"っくぃ"}, {U"kkwo", U"っくぉ"}, {U"kkwu", U"っくぅ"}, {U"kkya", U"っきゃ"}, {U"kkye", U"っきぇ"},
    {U"kkyi", U"っきぃ"}, {U"kkyo", U"っきょ"}, {U"kkyu", U"っきゅ"}, {U"ko", U"こ"}, {U"ku", U"く"}, {U"kwa", U"くぁ"},
    {U"kwe", U"くぇ"}, {U"kwi", U"くぃ"}, {U"kwo", U"くぉ"}, {U"kwu", U"くぅ"}, {U"kya", U"きゃ"}, {U"kye", U"きぇ"},
    {U"kyi", U"きぃ"}, {U"kyo", U"きょ"}, {U"kyu", U"きゅ"}, {U"la", U"ぁ"}, {U"lca", U"ヵ"}, {U"lce", U"ヶ"},
    {U"le", U"ぇ"}, {U"li", U"ぃ"}, {U"lka", U"ヵ"}, {U"lke", U"ヶ"}, {U"lo", U"ぉ"}, {U"ltsu", U"っ"},
    {U"ltu", U"っ"}, {U"lu", U"ぅ"}, {U"lwa", U"ゎ"}, {U"lya", U"ゃ"}, {U"lye", U"ぇ"}, {U"lyi", U"ぃ"},
    {U"lyo", U"ょ"}, {U"lyu", U"ゅ"}, {U"ma", U"ま"}, {U"me", U"め"}, {U"mi", U"み"}, {U"mma", U"っま"},
    {U"mme", U"っめ"}, {U"mmi", U"っみ"}, {U"mmo", U"っも"}, {U"mmu", U"っむ"}, {U"mmya", U"っみゃ"}, {U"mmye", U"っみぇ"},
    {U"mmyi", U"っみぃ"}, {U"mmyo", U"っみょ"}, {U"mmyu", U"っみゅ"}, {U"mo", U"も"}, {U"mu", U"む"}, {U"mya", U"みゃ"},
    {U"mye", U"みぇ"}, {U"myi", U"みぃ"}, {U"myo", U"みょ"}, {U"myu", U"みゅ"}, {U"n", U"ん"}, {U"n'", U"ん"},
    {U"na", U"な"}, {U"ne", U"ね"}, {U"ni", U"に"}, {U"no", U"の"}, {U"nu", U"ぬ"}, {U"nya", U"にゃ"},
    {U"nye", U"にぇ"}, {U"nyi", U"にぃ"}, {U"nyo", U"にょ"}, {U"nyu", U"にゅ"}, {U"o", U"お"}, {U"pa", U"ぱ"},
    {U"pe", U"ぺ"}, {U"pi", U"ぴ"}, {U"po", U"ぽ"}, {U"ppa", U"っぱ"}, {U"ppe", U"っぺ"}, {U"ppi", U"っぴ"},
    {U"ppo", U"っぽ"}, {U"ppu", U"っぷ"}, {U"ppya", U"っぴゃ"}, {U"ppye", U"っぴぇ"}, {U"ppyi", U"っぴぃ"},
    {U"ppyo", U"っぴょ"}, {U"ppyu", U"っぴゅ"}, {U"pu", U"ぷ"}, {U"pya", U"ぴゃ"}, {U"pye", U"ぴぇ"}, {U"pyi", U"ぴぃ"},
    {U"pyo", U"ぴょ"}, {U"pyu", U"ぴゅ"}, {U"qa", U"くぁ"}, {U"qe", U"くぇ"}, {U"qi", U"くぃ"}, {U"qo", U"くぉ"},
    {U"qqa", U"っくぁ"}, {U"qqe", U"っくぇ"}, {U"qqi", U"っくぃ"}, {U"qqo", U"っくぉ"}, {U"qqu", U"っくぅ"},
    {U"qqwa", U"っくぁ"}, {U"qqwe", U"っくぇ"}, {U"qqwi", U"っくぃ"}, {U"qqwo", U"っくぉ"}, {U"qqwu", U"っくぅ"},
    {U"qqya", U"っくゃ"}, {U"qqye", U"っくぇ"}, {U"qqyi", U"っくぃ"}, {U"qqyo", U"っくょ"}, {U"qqyu", U"っくゅ"},
    {U"qu", U"くぅ"}, {U"qwa", U"くぁ"}, {U"qwe", U"くぇ"}, {U"qwi", U"くぃ"}, {U"qwo", U"くぉ"}, {U"qwu", U"くぅ"},
    {U"qya", U"くゃ"}, {U"qye", U"くぇ"}, {U"qyi", U"くぃ"}, {U"qyo", U"くょ"}, {U"qyu", U"くゅ"}, {U"ra", U"ら"},
    {U"re", U"れ"}, {U"ri", U"り"}, {U"ro", U"ろ"}, {U"rra", U"っら"}, {U"rre", U"っれ"}, {U"rri", U"っり"},
    {U"rro", U"っろ"}, {U"rru", U"っる"}, {U"rrya", U"っりゃ"}, {U"rrye", U"っりぇ"}, {U"rryi", U"っりぃ"},
    {U"rryo", U"っりょ"}, {U"rryu", U"っりゅ"}, {U"ru", U"る"}, {U"rya", U"りゃ"}, {U"rye", U"りぇ"}, {U"ryi", U"りぃ"},
    {U"ryo", U"りょ"}, {U"ryu", U"りゅ"}, {U"sa", U"さ"}, {U"se", U"せ"}, {U"sha", U"しゃ"}, {U"she", U"しぇ"},
    {U"shi", U"し"}, {U"sho", U"しょ"}, {U"shu", U"しゅ"}, {U"shya", U"しゃ"}, {U"shye", U"しぇ"}, {U"shyi", U"しぃ"},
    {U"shyo", U"しょ"}, {U"shyu", U"しゅ"}, {U"si", U"し"}, {U"so", U"そ"}, {U"ssa", U"っさ"}, {U"sse", U"っせ"},
    {U"ssha", U"っしゃ"}, {U"sshe", U"っしぇ"}, {U"sshi", U"っし"}, {U"ssho", U"っしょ"}, {U"sshu", U"っしゅ"},
    {U"sshya", U"っしゃ"}, {U"sshye", U"っしぇ"}, {U"sshyi", U"っしぃ"}, {U"sshyo", U"っしょ"}, {U"sshyu", U"っしゅ"},
    {U"ssi", U"っし"}, {U"sso", U"っそ"}, {U"ssu", U"っす"}, {U"sswa", U"っすぁ"}, {U"sswe", U"っすぇ"},
    {U"sswi", U"っすぃ"}, {U"sswo", U"っすぉ"}, {U"sswu", U"っすぅ"}, {U"ssya", U"っしゃ"}, {U"ssye", U"っしぇ"},
    {U"ssyi", U"っしぃ"}, {U"ssyo", U"っしょ"}, {U"ssyu", U"っしゅ"}, {U"su", U"す"}, {U"swa", U"すぁ"}, {U"swe", U"すぇ"},
    {U"swi", U"すぃ"}, {U"swo", U"すぉ"}, {U"swu", U"すぅ"}, {U"sya", U"しゃ"}, {U"sye", U"しぇ"}, {U"syi", U"しぃ"},
    {U"syo", U"しょ"}, {U"syu", U"しゅ"}, {U"ta", U"た"}, {U"te", U"て"}, {U"tha", U"てゃ"}, {U"the", U"てぇ"},
    {U"thi", U"てぃ"}, {U"tho", U"てょ"}, {U"thu", U"てゅ"}, {U"ti", U"ち"}, {U"to", U"と"}, {U"tsa", U"つぁ"},
    {U"tse", U"つぇ"}, {U"tsi", U"つぃ"}, {U"tso", U"つぉ"}, {U"tsu", U"つ"}, {U"tta", U"った"}, {U"tte", U"って"},
    {U"ttha", U"ってゃ"}, {U"tthe", U"ってぇ"}, {U"tthi", U"ってぃ"}, {U"ttho", U"ってょ"}, {U"tthu", U"ってゅ"},
    {U"tti", U"っち"}, {U"tto", U"っと"}, {U"ttsa", U"っつぁ"}, {U"ttse", U"っつぇ"}, {U"ttsi", U"っつぃ"},
    {U"ttso", U"っつぉ"}, {U"ttsu", U"っつ"}, {U"ttu", U"っつ"}, {U"ttwa", U"っとぁ"}, {U"ttwe", U"っとぇ"},
    {U"ttwi", U"っとぃ"}, {U"ttwo", U"っとぉ"}, {U"ttwu", U"っとぅ"}, {U"ttya", U"っちゃ"}, {U"ttye", U"っちぇ"},
    {U"ttyi", U"っちぃ"}, {U"ttyo", U"っちょ"}, {U"ttyu", U"っちゅ"}, {U"tu", U"つ"}, {U"twa", U"とぁ"}, {U"twe", U"とぇ"},
    {U"twi", U"とぃ"}, {U"two", U"とぉ"}, {U"twu", U"とぅ"}, {U"tya", U"ちゃ"}, {U"tye", U"ちぇ"}, {U"tyi", U"ちぃ"},
    {U"tyo", U"ちょ"}, {U"tyu", U"ちゅ"}, {U"u", U"う"}, {U"va", U"ゔぁ"}, {U"ve", U"ゔぇ"}, {U"vi", U"ゔぃ"},
    {U"vo", U"ゔぉ"}, {U"vu", U"ゔ"}, {U"vva", U"っゔぁ"}, {U"vve", U"っゔぇ"}, {U"vvi", U"っゔぃ"}, {U"vvo", U"っゔぉ"},
    {U"vvu", U"っゔ"}, {U"vvya", U"っゔゃ"}, {U"vvye", U"っゔぇ"}, {U"vvyi", U"っゔぃ"}, {U"vvyo", U"っゔょ"},
    {U"vvyu", U"っゔゅ"}, {U"vya", U"ゔゃ"}, {U"vye", U"ゔぇ"}, {U"vyi", U"ゔぃ"}, {U"vyo", U"ゔょ"}, {U"vyu", U"ゔゅ"},
    {U"wa", U"わ"}, {U"we", U"うぇ"}, {U"wha", U"うぁ"}, {U"whe", U"うぇ"}, {U"whi", U"うぃ"}, {U"who", U"うぉ"},
    {U"whu", U"う"}, {U"wi", U"うぃ"}, {U"wo", U"を"}, {U"wu", U"う"}, {U"wwa", U"っわ"}, {U"wwe", U"っうぇ"},
    {U"wwha", U"っうぁ"}, {U"wwhe", U"っうぇ"}, {U"wwhi", U"っうぃ"}, {U"wwho", U"っうぉ"}, {U"wwhu", U"っう"},
    {U"wwi", U"っうぃ"}, {U"wwo", U"っを"}, {U"wwu", U"っう"}, {U"xa", U"ぁ"}, {U"xca", U"ヵ"}, {U"xce", U"ヶ"},
    {U"xe", U"ぇ"}, {U"xi", U"ぃ"}, {U"xka", U"ヵ"}, {U"xke", U"ヶ"}, {U"xn", U"ん"}, {U"xo", U"ぉ"},
    {U"xtsu", U"っ"}, {U"xtu", U"っ"}, {U"xu", U"ぅ"}, {U"xwa", U"ゎ"}, {U"xya", U"ゃ"}, {U"xye", U"ぇ"},
    {U"xyi", U"ぃ"}, {U"xyo", U"ょ"}, {U"xyu", U"ゅ"}, {U"ya", U"や"}, {U"ye", U"いぇ"}, {U"yi", U"い"},
    {U"yo", U"よ"}, {U"yu", U"ゆ"}, {U"yya", U"っや"}, {U"yye", U"っいぇ"}, {U"yyi", U"っい"}, {U"yyo", U"っよ"},
    {U"yyu", U"っゆ"}, {U"za", U"ざ"}, {U"ze", U"ぜ"}, {U"zi", U"じ"}, {U"zo", U"ぞ"}, {U"zu", U"ず"},
    {U"zya", U"じゃ"}, {U"zye", U"じぇ"}, {U"zyi", U"じぃ"}, {U"zyo", U"じょ"}, {U"zyu", U"じゅ"}, {U"zza", U"っざ"},
    {U"zze", U"っぜ"}, {U"zzi", U"っじ"}, {U"zzo", U"っぞ"}, {U"zzu", U"っず"}, {U"zzya", U"っじゃ"}, {U"zzye", U"っじぇ"},
    {U"zzyi", U"っじぃ"}, {U"zzyo", U"っじょ"}, {U"zzyu", U"っじゅ"}, {U"{", U"｛"}, {U"}", U"｝"}, {U"~", U"〜"},
    {U"‘", U"「"}, {U"’", U"」"}, {U"“", U"『"}, {U"”", U"』"},
};

constexpr Mapping romaji_map[] = {
    {U"　", U" "}, {U"、", U","}, {U"。", U"."}, {U"「", U"‘"}, {U"」", U"’"}, {U"『", U"“"}, {U"』", U"”"},
    {U"〜", U"~"}, {U"ぁ", U"a"}, {U"あ", U"a"}, {U"ぃ", U"i"}, {U"い", U"i"}, {U"ぅ", U"u"}, {U"う", U"u"},
    {U"ぇ", U"e"}, {U"え", U"e"}, {U"ぉ", U"o"}, {U"お", U"o"}, {U"か", U"ka"}, {U"が", U"ga"}, {U"き", U"ki"},
    {U"きぃ", U"kyi"}, {U"きぇ", U"kye"}, {U"きゃ", U"kya"}, {U"きゅ", U"kyu"}, {U"きょ", U"kyo"}, {U"ぎ", U"gi"},
    {U"ぎぃ", U"gyi"}, {U"ぎぇ", U"gye"}, {U"ぎゃ", U"gya"}, {U"ぎゅ", U"gyu"}, {U"ぎょ", U"gyo"}, {U"く", U"ku"},
    {U"くぃ", U"kyi"}, {U"くぇ", U"kye"}, {U"くゃ", U"kya"}, {U"くゅ", U"kyu"}, {U"くょ", U"kyo"}, {U"ぐ", U"gu"},
    {U"け", U"ke"}, {U"げ", U"ge"}, {U"こ", U"ko"}, {U"ご", U"go"}, {U"さ", U"sa"}, {U"ざ", U"za"}, {U"し", U"shi"},
    {U"しぃ", U"shyi"}, {U"しぇ", U"she"}, {U"しゃ", U"sha"}, {U"しゅ", U"shu"}, {U"しょ", U"sho"}, {U"じ", U"ji"},
    {U"じぃ", U"jyi"}, {U"じぇ", U"je"}, {U"じゃ", U"ja"}, {U"じゅ", U"ju"}, {U"じょ", U"jo"}, {U"す", U"su"},
    {U"ず", U"zu"}, {U"せ", U"se"}, {U"ぜ", U"ze"}, {U"そ", U"so"}, {U"ぞ", U"zo"}, {U"た", U"ta"}, {U"だ", U"da"},
    {U"ち", U"chi"}, {U"ちぃ", U"chyi"}, {U"ちぇ", U"che"}, {U"ちゃ", U"cha"}, {U"ちゅ", U"chu"}, {U"ちょ", U"cho"},
    {U"ぢ", U"ji"}, {U"ぢぃ", U"jyi"}, {U"ぢぇ", U"je"}, {U"ぢゃ", U"ja"}, {U"ぢゅ", U"ju"}, {U"ぢょ", U"jo"},
    {U"っ", U""}, {U"っ　", U" "}, {U"っ、", U","}, {U"っ。", U"."}, {U"っ「", U"‘"}, {U"っ」", U"’"}, {U"っ『", U"“"},
    {U"っ』", U"”"}, {U"っ〜", U"~"}, {U"っぁ", U"a"}, {U"っあ", U"a"}, {U"っぃ", U"i"}, {U"っい", U"i"}, {U"っぅ", U"u"},
    {U"っう", U"u"}, {U"っぇ", U"e"}, {U"っえ", U"e"}, {U"っぉ", U"o"}, {U"っお", U"o"}, {U"っか", U"kka"},
    {U"っが", U"gga"}, {U"っき", U"kki"}, {U"っきぃ", U"kkyi"}, {U"っきぇ", U"kkye"}, {U"っきゃ", U"kkya"},
    {U"っきゅ", U"kkyu"}, {U"っきょ", U"kkyo"}, {U"っぎ", U"ggi"}, {U"っぎぃ", U"ggyi"}, {U"っぎぇ", U"ggye"},
    {U"っぎゃ", U"ggya"}, {U"っぎゅ", U"ggyu"}, {U"っぎょ", U"ggyo"}, {U"っく", U"kku"}, {U"っくぃ", U"kkyi"},
    {U"っくぇ", U"kkye"}, {U"っくゃ", U"kkya"}, {U"っくゅ", U"kkyu"}, {U"っくょ", U"kkyo"}, {U"っぐ", U"ggu"},
    {U"っけ", U"kke"}, {U"っげ", U"gge"}, {U"っこ", U"kko"}, {U"っご", U"ggo"}, {U"っさ", U"ssa"}, {U"っざ", U"zza"},
    {U"っし", U"sshi"}, {U"っしぃ", U"sshyi"}, {U"っしぇ", U"sshe"}, {U"っしゃ", U"ssha"}, {U"っしゅ", U"sshu"},
    {U"っしょ", U"ssho"}, {U"っじ", U"jji"}, {U"っじぃ", U"jjyi"}, {U"っじぇ", U"jje"}, {U"っじゃ", U"jja"},
    {U"っじゅ", U"jju"}, {U"っじょ", U"jjo"}, {U"っす", U"ssu"}, {U"っず", U"zzu"}, {U"っせ", U"sse"}, {U"っぜ", U"zze"},
    {U"っそ", U"sso"}, {U"っぞ", U"zzo"}, {U"った", U"tta"}, {U"っだ", U"dda"}, {U"っち", U"tchi"}, {U"っちぃ", U"tchyi"},
    {U"っちぇ", U"tche"}, {U"っちゃ", U"tcha"}, {U"っちゅ", U"tchu"}, {U"っちょ", U"tcho"}, {U"っぢ", U"jji"},
    {U"っぢぃ", U"jjyi"}, {U"っぢぇ", U"jje"}, {U"っぢゃ", U"jja"}, {U"っぢゅ", U"jju"}, {U"っぢょ", U"jjo"},
    {U"っつ", U"ttsu"}, {U"っづ", U"zzu"}, {U"って", U"tte"}, {U"っで", U"dde"}, {U"っと", U"tto"}, {U"っど", U"ddo"},
    {U"っな", U"na"}, {U"っに", U"ni"}, {U"っにぃ", U"nyi"}, {U"っにぇ", U"nye"}, {U"っにゃ", U"nya"}, {U"っにゅ", U"nyu"},
    {U"っにょ", U"nyo"}, {U"っぬ", U"nu"}, {U"っね", U"ne"}, {U"っの", U"no"}, {U"っは", U"hha"}, {U"っば", U"bba"},
    {U"っぱ", U"ppa"}, {U"っひ", U"hhi"}, {U"っひぃ", U"hhyi"}, {U"っひぇ", U"hhye"}, {U"っひゃ", U"hhya"},
    {U"っひゅ", U"hhyu"}, {U"っひょ", U"hhyo"}, {U"っび", U"bbi"}, {U"っびぃ", U"bbyi"}, {U"っびぇ", U"bbye"},
    {U"っびゃ", U"bbya"}, {U"っびゅ", U"bbyu"}, {U"っびょ", U"bbyo"}, {U"っぴ", U"ppi"}, {U"っぴぃ", U"ppyi"},
    {U"っぴぇ", U"ppye"}, {U"っぴゃ", U"ppya"}, {U"っぴゅ", U"ppyu"}, {U"っぴょ", U"ppyo"}, {U"っふ", U"ffu"},
    {U"っふぃ", U"ffyi"}, {U"っふぇ", U"ffye"}, {U"っふゃ", U"ffya"}, {U"っふゅ", U"ffyu"}, {U"っふょ", U"ffyo"},
    {U"っぶ", U"bbu"}, {U"っぷ", U"ppu"}, {U"っへ", U"hhe"}, {U"っべ", U"bbe"}, {U"っぺ", U"ppe"}, {U"っほ", U"hho"},
    {U"っぼ", U"bbo"}, {U"っぽ", U"ppo"}, {U"っま", U"mma"}, {U"っみ", U"mmi"}, {U"っみぃ", U"mmyi"}, {U"っみぇ", U"mmye"},
    {U"っみゃ", U"mmya"}, {U"っみゅ", U"mmyu"}, {U"っみょ", U"mmyo"}, {U"っむ", U"mmu"}, {U"っめ", U"mme"},
    {U"っも", U"mmo"}, {U"っゃ", U"ya"}, {U"っや", U"ya"}, {U"っゅ", U"yu"}, {U"っゆ", U"yu"}, {U"っょ", U"yo"},
    {U"っよ", U"yo"}, {U"っら", U"rra"}, {U"っり", U"rri"}, {U"っりぃ", U"rryi"}, {U"っりぇ", U"rrye"},
    {U"っりゃ", U"rrya"}, {U"っりゅ", U"rryu"}, {U"っりょ", U"rryo"}, {U"っる", U"rru"}, {U"っれ", U"rre"},
    {U"っろ", U"rro"}, {U"っわ", U"wwa"}, {U"っゐ", U"wwi"}, {U"っゑ", U"wwe"}, {U"っを", U"wwo"}, {U"っん", U"n"},
    {U"っゔ", U"vvu"}, {U"っゔぁ", U"vva"}, {U"っゔぃ", U"vvyi"}, {U"っゔぇ", U"vve"}, {U"っゔぉ", U"vvo"},
    {U"っゔゃ", U"vvya"}, {U"っゔゅ", U"vvyu"}, {U"っゔょ", U"vvyo"}, {U"っ・", U"/"}, {U"っー", U"-"}, {U"っ！", U"!"},
    {U"っ（", U"("}, {U"っ）", U")"}, {U"っ：", U":"}, {U"っ？", U"?"}, {U"っ［", U"["}, {U"っ］", U"]"}, {U"っ｛", U"{"},
    {U"っ｝", U"}"}, {U"つ", U"tsu"}, {U"づ", U"zu"}, {U"て", U"te"}, {U"で", U"de"}, {U"と", U"to"}, {U"ど", U"do"},
    {U"な", U"na"}, {U"に", U"ni"}, {U"にぃ", U"nyi"}, {U"にぇ", U"nye"}, {U"にゃ", U"nya"}, {U"にゅ", U"nyu"},
    {U"にょ", U"nyo"}, {U"ぬ", U"nu"}, {U"ね", U"ne"}, {U"の", U"no"}, {U"は", U"ha"}, {U"ば", U"ba"},
    {U"ぱ", U"pa"}, {U"ひ", U"hi"}, {U"ひぃ", U"hyi"}, {U"ひぇ", U"hye"}, {U"ひゃ", U"hya"}, {U"ひゅ", U"hyu"},
    {U"ひょ", U"hyo"}, {U"び", U"bi"}, {U"びぃ", U"byi"}, {U"びぇ", U"bye"}, {U"びゃ", U"bya"}, {U"びゅ", U"byu"},
    {U"びょ", U"byo"}, {U"ぴ", U"pi"}, {U"ぴぃ", U"pyi"}, {U"ぴぇ", U"pye"}, {U"ぴゃ", U"pya"}, {U"ぴゅ", U"pyu"},
    {U"ぴょ", U"pyo"}, {U"ふ", U"fu"}, {U"ふぃ", U"fyi"}, {U"ふぇ", U"fye"}, {U"ふゃ", U"fya"}, {U"ふゅ", U"fyu"},
    {U"ふょ", U"fyo"}, {U"ぶ", U"bu"}, {U"ぷ", U"pu"}, {U"へ", U"he"}, {U"べ", U"be"}, {U"ぺ", U"pe"},
    {U"ほ", U"ho"}, {U"ぼ", U"bo"}, {U"ぽ", U"po"}, {U"ま", U"ma"}, {U"み", U"mi"}, {U"みぃ", U"myi"},
    {U"みぇ", U"mye"}, {U"みゃ", U"mya"}, {U"みゅ", U"myu"}, {U"みょ", U"myo"}, {U"む", U"mu"}, {U"め", U"me"},
    {U"も", U"mo"}, {U"ゃ", U"ya"}, {U"や", U"ya"}, {U"ゅ", U"yu"}, {U"ゆ", U"yu"}, {U"ょ", U"yo"}, {U"よ", U"yo"},
    {U"ら", U"ra"}, {U"り", U"ri"}, {U"りぃ", U"ryi"}, {U"りぇ", U"rye"}, {U"りゃ", U"rya"}, {U"りゅ", U"ryu"},
    {U"りょ", U"ryo"}, {U"る", U"ru"}, {U"れ", U"re"}, {U"ろ", U"ro"}, {U"わ", U"wa"}, {U"ゐ", U"wi"},
    {U"ゑ", U"we"}, {U"を", U"wo"}, {U"ん", U"n"}, {U"んあ", U"n'a"}, {U"んい", U"n'i"}, {U"んう", U"n'u"},
    {U"んえ", U"n'e"}, {U"んお", U"n'o"}, {U"んや", U"n'ya"}, {U"んゆ", U"n'yu"}, {U"んよ", U"n'yo"}, {U"ゔ", U"vu"},
    {U"ゔぁ", U"va"}, {U"ゔぃ", U"vyi"}, {U"ゔぇ", U"ve"}, {U"ゔぉ", U"vo"}, {U"ゔゃ", U"vya"}, {U"ゔゅ", U"vyu"},
    {U"ゔょ", U"vyo"}, {U"・", U"/"}, {U"ー", U"-"}, {U"！", U"!"}, {U"（", U"("}, {U"）", U")"}, {U"：", U":"},
    {U"？", U"?"}, {U"［", U"["}, {U"］", U"]"}, {U"｛", U"{"}, {U"｝", U"}"},
};

// Index common initials at compile time. Punctuation outside these blocks
// still uses the sorted table.
template<char32_t Start, size_t N>
constexpr auto initial_index(const Mapping (&table)[N]) {
    std::array<size_t, 257> offsets{};
    size_t i = 0;
    for (size_t c = 0; c < offsets.size(); ++c) {
        while (i < N && table[i].key.front() < Start + c) ++i;
        offsets[c] = i;
    }
    return offsets;
}

template<const auto & table, char32_t Start>
Mapping lookup(View input) {
    auto * end = std::end(table);
    auto * first = std::begin(table);
    const auto c = input.front();
    static constexpr auto index = initial_index<Start>(table);
    const auto initial = c - Start;
    if (initial < 256) {
        end = first + index[initial + 1];
        first += index[initial];
        if (first == end) return {input.substr(0, 1), input.substr(0, 1)};
        if (end == first + 1 && first->key.size() == 1) return *first;
    } else if (c < table[0].key.front() || c > table[std::size(table) - 1].key.front()) {
        return {input.substr(0, 1), input.substr(0, 1)};
    }
    Mapping best{input.substr(0, 1), input.substr(0, 1)};
    for (size_t length = 1; length <= input.size(); ++length) {
        const auto prefix = input.substr(0, length);
        first = std::lower_bound(first, end, prefix, [](const Mapping & m, View key) { return m.key < key; });
        if (first == end || first->key.substr(0, length) != prefix) break;
        if (first->key == prefix) best = *first;
    }
    return best;
}

char32_t katakana(char32_t c) {
    return c >= U'ぁ' && c <= U'ゖ' ? c + 0x60 : c;
}

void hiragana(std::u32string & text, bool long_vowels, bool romanize) {
    char32_t previous = 0;
    for (auto & c : text) {
        if (c == U'ー' && long_vowels && previous) {
            const auto syllable = lookup<romaji_map, 0x3000>(View(&previous, 1)).value;
            const auto i = syllable.empty() ? View::npos : View(U"aiueo").find(syllable.back());
            if (i != View::npos) c = (romanize ? U"あいうえお" : U"あいうえう")[i];
        } else if (katakana_with_hiragana_offset.contains(c) && c != U'ヵ' && c != U'ヶ') {
            c -= 0x60;
            previous = c;
        } else {
            previous = 0;
        }
    }
}

// WanaKana keeps Latin text beside kanji intact unless the input also contains kana.
bool converts_romaji(View text) {
    if (text.empty()) return false;
    const auto first = text.front();
    if ((first >= 0x20 && first <= 0x2f) || (first >= 0x3a && first <= 0x3f) ||
        (first >= 0x5b && first <= 0x60) || (first >= 0x7b && first <= 0x7e) ||
        View(U"‘’“”").find(first) != View::npos) return true;
    bool any = false, all = true, has_kana = false;
    for (const auto c : text) {
        const bool latin = c <= 0x7f || View(U"ĀāĒēĪīŌōŪū").find(c) != View::npos;
        any |= latin;
        all &= latin;
        has_kana |= kana.contains(c);
    }
    return all || (any && has_kana);
}

enum class Target { Mixed, Hiragana, Katakana };

std::string convert(std::string_view input, Target target, KanaOptions options) {
    auto text = utf8_to_utf32(input);
    if (target == Target::Hiragana) hiragana(text, options.convert_long_vowel_mark, false);
    if (options.pass_romaji || (target != Target::Mixed && !converts_romaji(text))) {
        if (target == Target::Katakana) std::transform(text.begin(), text.end(), text.begin(), katakana);
        return utf32_to_utf8(text);
    }
    auto lower = text;
    for (auto & c : lower) if (c >= U'A' && c <= U'Z') c += 32;
    std::u32string output;
    output.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const View rest = View(lower).substr(i);
        auto [key, value] = lookup<kana_map, 0>(rest);
        if (options.use_obsolete_kana && (key == U"wi" || key == U"we")) value = key == U"wi" ? U"ゐ" : U"ゑ";
        if (options.ime_mode && key == U"n") {
            if (rest.size() == 1) value = View(text).substr(i);
            else if (rest[1] == U'n' || rest[1] == U' ') key = rest.substr(0, 2);
        }
        const bool upper = target == Target::Katakana || (target == Target::Mixed &&
            std::all_of(text.begin() + i, text.begin() + i + key.size(), [](char32_t c) { return c >= U'A' && c <= U'Z'; }));
        for (auto c : value) output += upper ? katakana(c) : c;
        i += key.size();
    }
    return utf32_to_utf8(output);
}
} // namespace

std::string romaji_to_kana(std::string_view input, KanaOptions options) {
    return convert(input, Target::Mixed, options);
}

std::string to_hiragana(std::string_view input, KanaOptions options) {
    return convert(input, Target::Hiragana, options);
}

std::string to_katakana(std::string_view input, KanaOptions options) {
    return convert(input, Target::Katakana, options);
}

std::string kana_to_romaji(std::string_view input, bool uppercase_katakana) {
    auto text = utf8_to_utf32(input);
    const auto original = uppercase_katakana ? text : std::u32string{};
    hiragana(text, true, true);
    std::u32string output;
    output.reserve(text.size() * 2);
    for (size_t i = 0; i < text.size();) {
        const auto [key, value] = lookup<romaji_map, 0x3000>(View(text).substr(i));
        const bool upper = uppercase_katakana && std::all_of(original.begin() + i, original.begin() + i + key.size(),
            [](char32_t c) { return katakana_block.contains(c); });
        for (auto c : value) output += upper && c >= U'a' && c <= U'z' ? c - 32 : c;
        i += key.size();
    }
    return utf32_to_utf8(output);
}
} // namespace engine::text
