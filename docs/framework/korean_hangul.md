# Korean Hangul

## Purpose and boundary

Stateless Hangul decomposition and academic Latin transliteration. These helpers
prepare text; they do not perform Korean pronunciation inference or tokenization.

## Public API

Header: `engine/framework/text/transliteration/korean_hangul.h`.

- `hangul_to_jamo(text, form)`: modern syllables to conjoining Jamo by default,
  or compatibility Jamo with `HangulJamoForm::Compatibility`.
- `hangul_to_latin(text)`: academic transliteration, including boundary hyphens.

## Integration example

```cpp
#include "engine/framework/text/transliteration/korean_hangul.h"

auto jamo = engine::text::hangul_to_jamo("한글");
auto latin = engine::text::hangul_to_latin("한글"); // hangeul
```

## Ownership and lifecycle

Inputs are borrowed for the call. Results own their bytes. No session state,
external dictionary, model weights or initialization is required. Calls are
thread-safe; the immutable ambiguity table is initialized once.

## Data and mathematical contracts

Modern syllables U+AC00–U+D7A3 decompose according to Unicode section 3.12.
Latin conversion accepts composed syllables, canonical L/V/T sequences and
precomposed LV followed by T. It follows the
[hangul-romanize academic rule](https://github.com/youknowone/hangul-romanize/blob/master/hangul_romanize/rule.py)
used by XTTS: for example, `국어` becomes `gug-eo`, without pronunciation
assimilation. A hyphen separates a silent onset or an ambiguous consonant boundary.
Whitespace, punctuation and other scripts are preserved without global Unicode
normalization. Punctuation and non-syllabic text reset syllable adjacency.

## Configuration and backends

`HangulJamoForm` selects conjoining or compatibility output. Existing modern
conjoining letters are mapped in compatibility mode. Existing compatibility
letters remain literal in conjoining mode: ambiguous syllables are not guessed.
Both functions execute on the CPU independently of the inference backend.

## Errors and limitations

Malformed UTF-8 and invalid Jamo form values throw `std::invalid_argument`.
Isolated, compatibility and archaic Jamo remain literal in Latin output. This is
a modern-syllable transliterator, not complete phonetic G2P. Compatibility output
loses distinctions between initial and final letters and is not reversible.

## Callers and validation

No model has been migrated. `korean_hangul_test` checks every modern syllable
against utf8proc decomposition, canonical-form equivalence, mixed text,
compatibility output and malformed UTF-8. Its optional TSV corpus argument
compares Latin output with independently generated academic reference results.

Validated on 2026-12-09 in a Debug build: all 11,172 modern syllables matched
Unicode decomposition; 11,710 cases matched `hangul-romanize` 0.1.0, including
all 28 coda × 19 onset boundary combinations. Both composed and decomposed
inputs were checked against each Latin reference. No inference backend or model
behavior was changed.
