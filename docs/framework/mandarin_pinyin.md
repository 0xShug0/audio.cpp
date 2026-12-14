# Mandarin pinyin dictionaries

## Purpose and boundary

Read existing Mandarin pronunciation dictionaries without building a trie or
normalizing every pronunciation at startup. Segmentation, learned pronunciation
prediction, tone changes and phoneme mapping remain with the caller.

## Public API

Header: `engine/framework/text/transliteration/mandarin_pinyin.h`.

| API | Behavior |
| --- | --- |
| `lookup_word(dictionary, word)` | Exact JSON lookup; returns syllables from a string or array. Missing keys return an empty vector. |
| `read_word(phrases, characters, word)` | Exact caller-segmented word first; otherwise character readings. Does not select a different phrase boundary. |
| `MandarinPinyinReader(character_path, phrase_path)` | Load and own character and phrase TSV dictionaries once. |
| `read_text(text)` | Longest phrase at each position, followed by character lookup; unknown characters retain their original bytes. |

## Integration example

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

JSON objects are borrowed only for the static function call. Results own their
strings. The TSV reader owns its dictionaries and retains no open files after
construction. Reads are immutable and thread-safe. There are no request caches,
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

There are two concrete input forms: borrowed JSON and owned TSV dictionaries.
Both run on the CPU independently of the inference backend. Dictionaries can
come from existing model resources; no download, Python runtime or new model
option is required.

## Errors and limitations

Missing files, malformed codepoints or TSV separators, invalid JSON value types and empty
matched pronunciations fail explicitly. `read_word` rejects missing character
readings and incomplete phrase readings. `read_text` preserves unresolved
characters rather than guessing them. This is a dictionary reader, not a
polyphone predictor, sentence segmenter or text normalizer.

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
