"""Word-level tokenizer for GLiNER, shared by training and inference.

GLiNER's own default word splitter (words_splitter_type="whitespace" in
GLiNERConfig, used by every checkpoint we tried unless the caller overrides
it) uses the regex \\w+(?:[-_]\\w+)*|\\S. Python's \\w excludes Unicode
combining marks (category Mn/Mc); Tamil/Telugu dependent vowel signs are Mc,
so that regex shatters every Brahmic-script word into one token per
codepoint -- e.g. "புனித" (Tamil "punita") becomes 5
separate one-character tokens instead of one word. None of GLiNER's other
built-in splitter_types ('universal', 'hindi', 'camel', ...) fix this for
Tamil/Telugu either -- verified against the installed gliner package.

This splitter keeps a word's combining marks attached to its base letters
and only peels off *leading/trailing* punctuation characters as their own
tokens (so "Dubai." -> ["Dubai", "."], matching how real NER datasets
already tokenize punctuation). Pass it directly as GLiNER's `words_splitter`
kwarg -- it matches the (token, start, end) generator interface GLiNER
expects, so it works at both training time (training/train.py) and
inference time (GlinerDetector, below), keeping the two consistent.
"""
from __future__ import annotations

import unicodedata


def tokenize(text: str):
    """Yield (token, start, end) char-offset triples."""
    pos, n = 0, len(text)
    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break
        word_start = pos
        while pos < n and not text[pos].isspace():
            pos += 1
        word = text[word_start:pos]

        i, j = 0, len(word)
        while i < j and unicodedata.category(word[i]).startswith("P"):
            yield word[i], word_start + i, word_start + i + 1
            i += 1
        k = j
        while k > i and unicodedata.category(word[k - 1]).startswith("P"):
            k -= 1
        if k > i:
            yield word[i:k], word_start + i, word_start + k
        for t in range(k, j):
            yield word[t], word_start + t, word_start + t + 1
