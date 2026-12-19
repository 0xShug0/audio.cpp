"""Run Janome's tokenizer assertions against japanese_text_test --reference.

Reference revision mocobeta/janome aee0ab51660e2a76a818e215915efd92f9195b46.
Arguments: native test binary, Janome checkout, directory with base.dict,
user_ipadic.dict and user_simpledic.dict prepared with --analysis, optionally
a MeCab IPADIC directory. Use Janome's Noun.proper.csv.patch for the era test.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

from janome.tokenizer import Token

binary, source, dictionaries, *mecab = [Path(arg).resolve() for arg in sys.argv[1:]]
os.chdir(source)
spec = importlib.util.spec_from_file_location("reference", source / "tests/test_tokenizer.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
processes = {}


class Tokenizer:
    def __init__(self, udic=None, *, wakati=False, **kwargs):
        self.wakati = wakati
        path = mecab[0] if mecab else dictionaries / ((Path(udic).stem if udic else "base") + ".dict")
        if path not in processes:
            processes[path] = subprocess.Popen(
                [binary, "--log", "--reference", "mecab" if mecab else "ipadic", path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.process = processes[path]

    def tokenize(self, text, *, wakati=False, baseform_unk=True):
        print(json.dumps(dict(text=text, base=baseform_unk), ensure_ascii=False),
              file=self.process.stdin, flush=True)
        rows = json.loads(self.process.stdout.readline())
        if self.wakati or wakati:
            return [r[0] for r in rows]
        return [Token(SimpleNamespace(surface=r[0], node_type=r[-1]), tuple(r[1:-1])) for r in rows]


reference.Tokenizer = Tokenizer
suite = unittest.TestSuite()
for name in unittest.defaultTestLoader.getTestCaseNames(reference.TestTokenizer):
    if name.startswith("test_tokenize") and "dotfile" not in name:
        if mecab and "userdic" in name:
            continue  # external MeCab needs its own compiled user dictionary
        suite.addTest(reference.TestTokenizer(name))
try:
    result = unittest.TextTestRunner(verbosity=2).run(suite)
finally:
    for process in processes.values():
        process.stdin.close()
        if process.wait():
            raise RuntimeError("native tokenizer failed")
sys.exit(not result.wasSuccessful())
