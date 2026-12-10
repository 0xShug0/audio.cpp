# Mandarin pinyin

## Purpose and boundary

`MandarinPinyinReader` resolves Mandarin character and phrase pronunciations
from caller-supplied dictionaries. It provides one canonical representation:
lowercase syllable spellings, `v` for `ü`, and tone numbers 1–5. Neutral tone is 5.

This is a pronunciation component, separate from written-text normalization.
It does not expand numbers, segment sentences with Jieba, apply tone sandhi,
predict polyphonic readings with a neural model, or choose a tokenizer alphabet.
Those operations can surround the reader without being embedded in it.

## Public API

[Header](../../include/engine/framework/text/mandarin_pinyin_reader.h).

| API | Contract |
|---|---|
| `MandarinPinyinSyllable(pronunciation)` | Canonicalize a numbered or accented dictionary pronunciation; expose `spelling()`, `tone()` and `numbered()` |
| `MandarinPinyinReader(entries)` | Compile a list of source strings and aligned pronunciations into an immutable dictionary |
| `MandarinPinyinReader::from_tsv(bytes)` | Compile the neutral UTF-8 dictionary format described below |
| `lookup(text)` | Exact lookup; returns an immutable reading or `nullptr` |
| `resolve_readings(text, matching)` | Return one result per Unicode character, retaining original text and UTF-8 byte offsets |

`MandarinPinyinMatch` selects a dictionary operation:

- `LongestPhrase`: take the longest dictionary entry at each position, with
  single-character dictionary entries supplying default readings.
- `WholeWord`: look up the entire supplied word; if absent, use single-character
  entries only. Call this on each word from an external segmenter. It does not
  change the caller's word boundaries by matching smaller phrases inside a word.

The result kind distinguishes `Pronunciation`, `Literal` and `UnresolvedHan`.
Only `Pronunciation` has a syllable. Unresolved characters are reported rather
than dropped or assigned an invented pronunciation.

## Integration example

Load a package's dictionary once, using its asset reader to obtain `dictionary_bytes`:

```cpp
#include "engine/framework/text/mandarin_pinyin_reader.h"

#include <stdexcept>
#include <string>

std::string joined_pinyin(
    const engine::text::MandarinPinyinReader & reader,
    const std::string & input) {
    std::string result;
    for (const auto & item : reader.resolve_readings(input)) {
        if (item.kind == engine::text::MandarinPinyinReadingKind::UnresolvedHan) {
            throw std::runtime_error("Missing Chinese pronunciation: " + item.text);
        }
        result += item.syllable ? item.syllable->numbered() : item.text;
    }
    return result;
}
```

With entries for 清 and 晨, `joined_pinyin(reader, "清晨")` returns
`qing1chen2`. Whitespace, punctuation, digits, Latin text and emoji remain in
their original positions. The example's strict handling of unresolved Han is a
caller decision, made from the explicit result kind.

A phoneme tokenizer should consume `spelling()` and `tone()` instead of joining
syllables and reparsing them. An external polyphone predictor can use `lookup()`
for dictionary words and construct a `MandarinPinyinSyllable` from a predicted reading.

## Ownership and lifecycle

Construct once with model assets or another long-lived owner. Reader copies
share the immutable compiled dictionary. Returned exact-lookup pointers remain
valid while any owning reader copy lives. Resolution uses request-local state,
so concurrent calls do not share cursors, output buffers or a mutable cache.

Dictionary preparation is offline. The runtime does not import Python, download
resources, inspect model names, or retain input text between requests.

## Data and mathematical contracts

Each dictionary entry has one pronunciation per Unicode character, in source
order. Duplicate keys are rejected: merge custom vocabulary explicitly before
construction instead of relying on file order to override pronunciations.

The neutral TSV format is:

```text
# One source entry per line; a tab separates the two columns.
清	qing1
晨	chen2
重庆	chong2 qing4
```

Pronunciations may also use tone marks. `nǚ`, `nü3`, `nu:3` and `nv3` become
`nv3`. Bare syllables and tone 0 become tone 5. Conflicting marks and digits,
multiple tone digits and malformed Unicode are errors. The parser canonicalizes
syllable notation; the supplied lexicon determines the admissible pronunciations.
Source text and dictionary keys are not normalized. Apply any required Unicode
or traditional/simplified conversion explicitly before calling the reader.

Lexical tones are unchanged: `你好` resolves to `ni3hao3`, not a sandhi-adjusted
reading. Likewise, phrase boundaries are determined by the selected matching
operation or the caller's segmenter, not an implicit model-specific heuristic.

Prepare a complete dictionary from an installed pypinyin distribution:

```bash
python tools/gguf/mandarin_pinyin_dictionary_prepare.py --output-dir /path/to/package/pinyin
```

The tool writes `mandarin_pinyin.tsv`, source-version/hash metadata and license notices.
It performs no downloads. Package the data and its notices together. An existing
JSON resource can instead be decoded by its caller into `MandarinPinyinDictionaryEntry`
values; the framework does not need to understand that model's JSON layout.

## Configuration and backends

The reader has no device or backend selection. It performs CPU text processing
before tokenization and consumes no GPU memory. Models choose whether and when
to invoke it. Adding this component does not change any model's defaults or TN
rules.

There is no built-in dictionary: dictionary contents and versions are explicit
package inputs. A reader can use the exported dictionary, a selected subset, or
another lexicon following the same source-to-syllable contract.

## Errors and limitations

Malformed dictionaries, duplicate keys, pronunciation-count mismatches and
invalid UTF-8 throw `std::invalid_argument`. An empty dictionary is an error.
The caller is responsible for errors while loading resource bytes.

A missing dictionary entry produces `UnresolvedHan` for an unmatched Han
character. Other unmatched characters produce `Literal`. Neither result is a
phonetic guess. Phrase lookup supplies only the readings present in the lexicon;
it cannot replace a learned polyphone predictor or infer arbitrary name readings.

## Callers and validation

Production model frontends are unchanged by this component. The common lookup
boundary is suitable for these integrations:

| Frontend | Reader use | Formatting retained by the caller |
|---|---|---|
| XTTS v2 Chinese | Longest phrase lookup | Join numbered syllables before BPE |
| Magpie Mandarin | Longest phrase lookup | Map spellings to phonemes and tones to tone tokens |
| Kokoro Chinese | Whole-word lookup after existing segmentation | Map syllables to IPA |
| ZipVoice Chinese | Whole-word lookup after existing segmentation | Apply its tone sandhi and initial/final token mapping |
| YingMusic Mandarin | Exact dictionary lookup alongside its predictor | Keep learned polyphone selection and Bopomofo conversion |

`mandarin_pinyin_test` is a registered dependency-free unit test. It covers
notation, phrase selection, caller word boundaries, literal/source preservation,
missing readings, malformed input and immutable reader reuse.

The optional `mandarin_pinyin_reference` target is built with
`ENGINE_BUILD_EXTENDED_TESTS=ON` and takes explicit external data. Generate its
oracle with the real Python frontend, then run the C++ comparison:

```bash
python tools/gguf/mandarin_pinyin_dictionary_prepare.py --output-dir build/logs/pinyin/dictionary
python tests/text/mandarin_pinyin_reference.py --output build/logs/pinyin/reference.json
build/debug/bin/mandarin_pinyin_reference \
  --dictionary build/logs/pinyin/dictionary/mandarin_pinyin.tsv \
  --vectors build/logs/pinyin/reference.json --log
```

The oracle uses pypinyin directly for all default-character readings, all phrase
entries, notation variants, and mixed/composed input. Pre-segmented sentence
cases use Jieba words passed to pypinyin, preserving that distinct lookup contract.
Neither generated dictionaries nor reference dumps are committed to the repo.

Validation with pypinyin 0.55.0 and Jieba 0.42.1 passes 138,734 reference cases.
The focused unit test also passes through CTest.
