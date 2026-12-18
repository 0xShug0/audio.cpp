# Mandarin pinyin dictionaries

## Purpose and boundary

Use raw dictionary lookup for existing model resources or generate one reading
per Han character with the [pypinyin 0.55.0](https://github.com/mozillazg/python-pinyin/tree/v0.55.0)
rules ([MIT license](pypinyin-LICENSE.txt)). Text normalization and mapping
syllables to model tokens stay separate.

Kokoro and YingMusic keep their own number normalization outside the reader.
Magpie uppercases its input before pronunciation and maps syllables directly
to phone and tone IDs.

## Public API

Header: `engine/framework/text/pronunciation/mandarin_pinyin.h`.

| API | Behavior |
| --- | --- |
| `lookup_word(dictionary, word)` | Exact JSON lookup; returns syllables from a string or array. Missing keys return an empty vector. |
| `read_word(phrases, characters, word)` | Exact caller-segmented word first; otherwise character readings. Does not select a different phrase boundary. |
| `read_word(dictionary, word, resolve)` | Prefer an exact multi-character phrase. Otherwise call the resolver with each word-relative character index. An empty result uses the character dictionary, then the literal character. |
| `MandarinPinyinReader(words)` | Load one JSON dictionary. Single-character keys supply fallback readings. |
| `MandarinPinyinReader(characters, phrases)` | Load separate JSON character and phrase dictionaries. |
| `MandarinPinyinReader(character_path, phrase_path)` | Load and own character and phrase TSV dictionaries once. |
| `read_text(text)` | Longest phrase at each position, followed by character lookup; unknown characters retain their original bytes. |
| `pronounce(text, segmenter, coverage)` | Return one reading for each input character, with a word-start flag and a kind (syllable, literal or unresolved Han). |
| `apply_mandarin_tone_sandhi(word, readings)` | Adjust numbered readings in place for one prosodic group. Literal characters interrupt tone changes. |
| `split_runs(text)` | Split Han and non-Han runs using pypinyin character coverage. |
| `segment(text)` | Forward maximum matching against the phrase dictionary. Unmatched characters are individual segments. |
| `lazy_pinyin(text, options)` | Segment Han runs and pronounce them. Preserve each non-Han run as a single string. |
| `lazy_pinyin(words, options)` | Use supplied Han word boundaries for exact phrase lookup and tone sandhi. |
| `format_pinyin(syllable, options)` | Convert marked or numbered pinyin to the selected style. |

## Pronunciation

Existing GGUF resources can supply the dictionary directly. Choose the constructor
that matches the parsed resource.

```cpp
using engine::text::MandarinPinyinReader;
MandarinPinyinReader kokoro(zh.require("chars").as_object(), zh.require("phrases").as_object());
MandarinPinyinReader yingmusic(mandarin.require("word_pinyin").as_object());
```

Use `read_text()` for literal dictionary readings, including YingMusic’s `○` → `ling2`.
`lazy_pinyin()` preserves `○` because it falls outside pypinyin’s Han ranges.

For a standalone dictionary, generate the two TSV files once with `python tools/gguf/mandarin_pinyin_prepare.py DIRECTORY`
using `pypinyin==0.55.0`. The exporter selects the first reading for each
character or phrase position. Load the files once per frontend.

```cpp
using namespace engine::text;
MandarinPinyinReader reader(dir / "pinyin_chars.tsv", dir / "pinyin_phrases.tsv");
auto raw = reader.lazy_pinyin("你好");  // ni3 hao3
PinyinOptions options;
options.tone_sandhi = true;
auto spoken = reader.lazy_pinyin(jieba.cut("你好"), options);  // ni2 hao3
```

The audio defaults use TONE3, neutral tone 5, v for ü, strict initials and
finals, and no sandhi. Sandhi follows pypinyin's word-local third-tone, 不
and 一 rules in that order. Supplying separate words 你 and 好 keeps both
third tones. Raw text uses pypinyin's dictionary segmentation. Jieba is
optional and uses its own dictionary and HMM.

## Word boundaries and mixed text

Use `reader.pronounce(text, jieba)` for a character-aligned result. Each Han
run is segmented independently. Dictionary phrases may occur inside a word
but cannot cross a word boundary. A literal such as `5` stays distinguishable
from a neutral-tone syllable. The caller decides whether to reject or preserve
an unresolved Han character. Use `HanCoverage::UnifiedIdeographs` to restrict
pronunciation to U+4E00 through U+9FFF.

For contextual pronunciation, `read_word(dictionary, word, resolve)` borrows a
combined dictionary. The resolver receives a zero-based character index and
returns a numbered syllable or an empty string to defer to the dictionary.
The reader never stores the resolver. Use `PinyinStyle::Bopomofo` for Zhuyin
or `PinyinStyle::BopomofoFirst` for the first symbol. Both work with
`format_pinyin()` and `lazy_pinyin()` without a Zhuyin dictionary.
Tones 0 and 5 are neutral and tone 1 has no mark.

```cpp
auto syllable = format_pinyin("yue4", {PinyinStyle::Bopomofo});  // ㄩㄝˋ
auto first = format_pinyin("yuè", {PinyinStyle::BopomofoFirst});  // ㄩ
```

## Raw lookup

```cpp
using engine::text::MandarinPinyinReader;

// Use existing parsed JSON; no dictionary copy, adapter or reader setup.
auto word = MandarinPinyinReader::read_word(
    resources.require("phrases").as_object(),
    resources.require("characters").as_object(), "银行");

// Or keep an owned TSV reader in the session/frontend that uses it.
MandarinPinyinReader reader(character_path, phrase_path);
auto sentence = reader.read_text("银行家");
```

## Ownership and lifecycle

Static lookup functions borrow JSON for the duration of the call. Results own
their strings. Both JSON and TSV constructors build owned dictionaries. Construct
the reader once per frontend and release the source JSON when possible to avoid
keeping two copies. TSV files close after construction. Reads are immutable and thread-safe. There are no request caches,
stored callbacks or global initialization.

## Data and mathematical contracts

JSON keys are exact source words or characters. Values are arrays of strings or
whitespace-separated strings. Dictionary spelling is preserved, including case,
accent marks and tone zero. These operations do not infer or canonicalize tones.

The character TSV uses `hexadecimal codepoint<TAB>syllable`. The phrase TSV uses
`UTF-8 phrase<TAB>space-separated syllables`, with one syllable per character.
Blank lines and lines starting with `#` are ignored; LF and CRLF are accepted.
Phrase lookup is bounded by the longest loaded phrase. Model-specific script
boundaries remain with the caller.

## Configuration and backends

JSON and TSV dictionaries run on the CPU independently of the inference backend. Dictionaries can
come from existing model resources; no download, Python runtime or new model
option is required.

## Errors and limitations

Missing files, malformed codepoints or TSV separators, invalid JSON value types and empty
matched pronunciations fail explicitly. The two-dictionary `read_word` rejects missing character
readings and incomplete phrase readings. `read_text` preserves unresolved
characters. The pronunciation API expects TONE3 dictionaries with explicit
tones 1–5. It does not enumerate alternative readings, predict polyphones
with a learned model, or implement the Python extension hooks.

## Callers and validation

- Kokoro uses `pronounce` with the basic Han block, so a longer word
  such as 银行家 can use the embedded reading for 银行. IPA mapping and word
  separators stay in Kokoro.
- Magpie loads the bundled Jieba dictionary and HMM on first Mandarin use.
  It uses the character-aligned output of `pronounce` to
  preserve NeMo’s one-symbol-per-character handling of mixed text.
- YingMusic uses the contextual `read_word` overload with its packaged JSON
  and neural polyphone predictor. It applies `apply_mandarin_tone_sandhi`
  before converting readings to Bopomofo. Its model-local table supplies 儿 overrides.

Optional tone overrides run after standard sandhi. Each rule targets a
zero-based character within the matched prefix or suffix. Tone 5 is neutral.
Exclusions match complete words. Later rules win at the same position.
Literal characters retain their original spelling.

```cpp
using Match = engine::text::MandarinToneOverride::Match;
static const std::vector<engine::text::MandarinToneOverride> rules = {
    {Match::Prefix, U"一月", 0, 1},
    {Match::Suffix, U"儿", 0, 5, {U"儿", U"女儿"}},
};
engine::text::apply_mandarin_tone_sandhi(word, readings, rules);
```

Pass one segmented word at a time. As in YingMusic, medial 不 pronounced
bu in a three-character word takes neutral tone. Segmentation matters.
For 我不去, the groups are 我 and 不去, so 不 takes second tone.
YingMusic supplies the GGUF’s `numeric_chars` as the fourth argument.
This extends Unicode number categories to Han numerals classified as letters.
Noninitial 一 keeps first tone in numeric words regardless of the following unit.

Use the standalone operation once on underlying tones. It changes each third
tone followed by another third tone within the supplied group, handles 一 and
不 before fourth tones, and recognizes reduplication and ordinals. Grouping
affects the result. For example, 展览馆 as one group yields zhan2 lan2 guan3.
The existing `PinyinOptions::tone_sandhi` retains pypinyin compatibility.
Avoid applying both operations to the same readings.

The checkpoint-free `mandarin_pinyin_test` checks both JSON value formats,
exact-word versus longest-phrase behavior, raw pronunciation preservation,
supplementary Unicode, literal preservation, errors, ownership and concurrent
reads. It generates its small TSV fixture locally; no model assets are needed.

```bash
cmake --build build/debug --target mandarin_pinyin_test -j8
build/debug/bin/mandarin_pinyin_test --log
```

## Upstream parity

Use Python with pytest, jieba 0.42.1 and the dependencies of pypinyin's tests.
Run from the repository root after building the test above.

```bash
D=$PWD/build/logs/pypinyin
git clone --depth 1 --branch v0.55.0 https://github.com/mozillazg/python-pinyin "$D/upstream"
git clone https://github.com/fxsjy/jieba "$D/jieba"
git -C "$D/jieba" checkout 67fa2e36e72f69d9134b8a1037b83fbb070b9775
export PYTHONPATH="$D/upstream"
python tools/gguf/mandarin_pinyin_prepare.py "$D"
python tests/unittests/mandarin_reference.py "$D" >"$D/reference.log" 2>&1
```

The adapter runs the original assertions against the C++ test process.
It includes all pypinyin contrib tests. Python supplies the training prefixes
and dictionary updates for custom MMSEG fixtures. C++ performs matching.
Jieba's default-cut test checks output types, so the adapter also compares
every word boundary and the resulting readings with Python. It tests the
Python Jieba dictionary format with HMM enabled.
