"""Run original pypinyin pytest assertions with the C++ implementation."""
import functools
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pypinyin
from pypinyin import Style
import pytest

directory = Path(sys.argv[1]).resolve()
tests = Path(pypinyin.__file__).resolve().parents[1] / "tests"
styles = "NORMAL TONE TONE2 TONE3 INITIALS FINALS FINALS_TONE FINALS_TONE2 FINALS_TONE3 FIRST_LETTER BOPOMOFO BOPOMOFO_FIRST".split()


def call(op, **kwargs):
    print(json.dumps(dict(op=op, **kwargs), ensure_ascii=False), file=native.stdin, flush=True)
    line = native.stdout.readline()
    if not line:
        raise RuntimeError("C++ reference test terminated")
    return json.loads(line)


def lazy(text, style=Style.NORMAL, strict=True, tone_sandhi=False, v_to_u=False,
         neutral_tone_with_five=False, neutral_tone_with_5=False, op="lazy"):
    return call(op, text=text if isinstance(text, str) else list(text), style=styles.index(Style(style).name),
                strict=strict, sandhi=tone_sandhi, umlaut=v_to_u,
                five=neutral_tone_with_five or neutral_tone_with_5)


def nested(text, style=Style.TONE, **kwargs):
    return [[x] for x in lazy(text, style, **kwargs)]


def convert(text, style, strict=True, han=None, **kwargs):
    return lazy(text, style, strict=strict, op="format", **kwargs)[0]


def mark(text):
    result = convert(text, Style.TONE2, neutral_tone_with_five=True)
    return result.index("5") - 1 if "5" in result else None


def cut(segmenter, text):
    # PrefixSet is the fixture's training data. Supply eligible keys as a
    # temporary phrase dictionary. Matching and all boundaries are native.
    global current
    from pypinyin.seg.mmseg import seg
    if segmenter is seg and not retrained:
        return call("segment", text=text)
    keys = segmenter._prefix_set._set
    if segmenter._no_non_phrases:
        keys = keys.intersection(pypinyin.constants.PHRASES_DICT)
    if keys != current:
        (directory / "empty.tsv").touch()
        with (directory / "custom.tsv").open("w", encoding="utf-8") as out:
            for key in keys:
                print(key, " ".join(["a1"] * len(key)), sep="\t", file=out)
        call("train")
        current = keys.copy()
    return call("custom", text=text)


class Adapter:
    def pytest_collection_modifyitems(self, config, items):
        excluded = []
        for item in items:
            kwargs = getattr(getattr(item, "callspec", None), "params", {}).get("kwargs", {})
            if (item.originalname == "test_ensure_finails_in_strict_mode" or kwargs.get("heteronym")
                    or Style(kwargs.get("style", Style.NORMAL)).name not in styles):
                excluded.append(item)
        items[:] = [item for item in items if item not in excluded]
        config.hook.pytest_deselected(items=excluded)

    def pytest_runtest_setup(self, item):
        global retrained
        module = item.module
        module.lazy_pinyin = lazy
        module.pinyin = nested
        module.convert = convert
        module.right_mark_index = mark
        module.simple_seg = lambda value: [run for text in ([value] if isinstance(value, str) else value)
                                           for run in call("runs", text=text)]
        module.seg = lambda text: call("segment", text=text)
        for name in vars(module).copy():
            if name.startswith(("tone_to_", "tone2_to_", "tone3_to_", "to_")):
                style = Style[name.split("to_")[-1].upper()]
                setattr(module, name, functools.partial(convert, style=style))
        if hasattr(module, "my_pinyin"):
            options = dict(tone_sandhi=item.path.stem == "test_tone_sandhi",
                           neutral_tone_with_five=item.path.stem == "test_neutral_tone",
                           v_to_u=item.path.stem == "test_uv")
            module.my_pinyin = SimpleNamespace(lazy_pinyin=functools.partial(lazy, **options))
            module.her_pinyin = module.they_pinyin = SimpleNamespace(
                lazy_pinyin=functools.partial(lazy, neutral_tone_with_five=True, v_to_u=True))
        if item.path.stem == "test_mmseg":
            module.mmseg.Seg.cut = cut
            retrained = retrained or item.originalname == "test_retrain"


def compare():
    import importlib
    import runpy
    from unittest.mock import patch
    import jieba
    from jieba import finalseg
    from pypinyin import lazy_pinyin
    from pypinyin.constants import PINYIN_DICT, PHRASES_DICT

    assert jieba.__version__ == "0.42.1"
    with patch.dict(sys.modules, imp=importlib):
        suite = runpy.run_path(str(directory / "jieba/test/jieba_test.py"))
    case = suite["JiebaTestCase"]("testDefaultCut")
    case.setUp()
    jieba.initialize()
    with (directory / "jieba.json").open("w", encoding="utf-8") as f:
        json.dump(dict(freq={k: v for k, v in jieba.dt.FREQ.items() if v > 0}, total=jieba.dt.total,
                       start=finalseg.start_P, trans=finalseg.trans_P, emit=finalseg.emit_P), f, ensure_ascii=False)

    def cpp_cut(text):
        yield from call("jieba", text=text)

    with patch.object(jieba, "cut", cpp_cut):
        case.testDefaultCut()
    case.tearDown()
    failures = 0
    sentences = suite["test_contents"] + ["南京市长江大桥，一起走。音乐银行行长，不对！重庆火锅 3.14%\r\nHello世界。"]
    sentences += [(sentences[-1] * n)[:n] for n in (512, 1024, 2048)]
    for text in sentences:
        words = list(jieba.cut(text))
        actual = list(cpp_cut(text))
        if words != actual:
            print("Jieba difference", text[:65], words[:25], actual[:25])
            failures += 1
        for value in (text, words):
            for sandhi in (False, True):
                kw = dict(style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=sandhi)
                expected = lazy_pinyin(value, **kw)
                got = lazy(value, **kw)
                if expected != got:
                    print("Pronunciation difference", text[:65], sandhi, expected[:20], got[:20])
                    failures += 1
    print("Jieba", len(sentences), "inputs,", failures, "differences", flush=True)
    from pypinyin.seg.mmseg import seg
    phrases = sorted(PHRASES_DICT)
    for i in range(0, len(phrases), 128):
        text = "".join(phrases[i:i+128])
        assert call("segment", text=text) == list(seg.cut(text)), i
    print("MMSEG concatenated phrases", len(phrases), "passed")
    for name, entries in (("characters", list(map(chr, PINYIN_DICT))), ("phrases", list(PHRASES_DICT))):
        for sandhi in (False, True):
            kw = dict(style=Style.TONE3, neutral_tone_with_five=True, tone_sandhi=sandhi)
            count = 0
            for i in range(0, len(entries), 256):
                batch = entries[i:i + 256]
                if lazy_pinyin(batch, **kw) != lazy(batch, **kw):
                    failures += 1
                    for word in batch:
                        expected = lazy_pinyin([word], **kw)
                        got = lazy([word], **kw)
                        if expected != got:
                            if count < 10:
                                print("Difference", word, expected, got)
                            count += 1
            failures += count
            print(name, len(entries), "sandhi", sandhi, "differences", count, flush=True)
    from pypinyin.contrib import tone_convert
    syllables = {s for readings in PINYIN_DICT.values() for s in readings.split(",")}
    checks = 0
    from pypinyin.style.bopomofo import converter
    for name in styles:
        if name == "FIRST_LETTER":
            continue
        if name.startswith("BOPOMOFO"):
            reference = getattr(converter, "to_" + name.lower())
            for syllable in sorted(syllables):
                assert convert(syllable, Style[name]) == reference(syllable), (name, syllable)
                checks += 1
            continue
        reference = getattr(tone_convert, "to_" + name.lower())
        for kwargs in ([{}, {"strict": False}] if name.startswith(("INITIALS", "FINALS")) else [{}]):
            for syllable in sorted(syllables):
                assert convert(syllable, Style[name], **kwargs) == reference(syllable, **kwargs), (name, syllable, kwargs)
                checks += 1
    print(len(syllables), "distinct syllables,", checks, "format checks passed")
    assert not failures


if __name__ == "__main__":
    assert pypinyin.__version__ == "0.55.0"
    current = None
    retrained = False
    targets = ["contrib", "test_others.py::test_simple_seg", "test_pinyin.py::test_heteronym_and_style_phrase", "test_standard.py", "test_style.py::test_finals_tone3_no_final"]
    targets += ["test_pinyin.py::test_" + name for name in
                ("update", "others", "zh_and_en", "seg", "support_ucs4", "36")]
    targets += ["test_others.py::test_issue_" + name for name in ("205", "266", "311", "284")]
    with subprocess.Popen(["build/debug/bin/mandarin_pinyin_test", "--log", "--reference", directory],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8") as native:
        compare()
        status = pytest.main(["-o", "addopts=", "--tb=short", *[str(tests / x) for x in targets]],
                             plugins=[Adapter()])
        native.stdin.close()
        for line in native.stdout:
            print(line, end="")
        assert native.wait() == 0
        sys.exit(status)
