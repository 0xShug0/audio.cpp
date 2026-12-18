# Mandarin pinyin dictionaries

## Purpose and boundary

Use raw dictionary lookup for existing model resources or generate one reading
per Han character with the [pypinyin 0.55.0](https://github.com/mozillazg/python-pinyin/tree/v0.55.0)
rules ([MIT license](pypinyin-LICENSE.txt)). Text normalization and mapping
syllables to model tokens stay separate.

## Public API

Header: `engine/framework/text/pronunciation/mandarin_pinyin.h`.

| API | Behavior |
| --- | --- |
| `lookup_word(dictionary, word)` | Exact JSON lookup; returns syllables from a string or array. Missing keys return an empty vector. |
| `read_word(phrases, characters, word)` | Exact caller-segmented word first; otherwise character readings. Does not select a different phrase boundary. |
| `MandarinPinyinReader(words)` | Load one JSON dictionary. Single-character keys supply fallback readings. |
| `MandarinPinyinReader(characters, phrases)` | Load separate JSON character and phrase dictionaries. |
| `MandarinPinyinReader(character_path, phrase_path)` | Load and own character and phrase TSV dictionaries once. |
| `read_text(text)` | Longest phrase at each position, followed by character lookup; unknown characters retain their original bytes. |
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
callbacks or global initialization.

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
matched pronunciations fail explicitly. `read_word` rejects missing character
readings and incomplete phrase readings. `read_text` preserves unresolved
characters. The pronunciation API expects TONE3 dictionaries with explicit
tones 1–5. It does not enumerate alternative readings, predict polyphones
with a learned model, or implement the Python extension hooks.

## Callers and validation

Kokoro uses `read_word` after its own segmentation. YingMusic uses `lookup_word`
alongside its learned polyphone predictor. Magpie owns a TSV reader and passes
its Mandarin spans to `read_text`.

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
