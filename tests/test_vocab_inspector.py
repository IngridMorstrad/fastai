"""Tests for the vocabulary inspector in fastai.text.core.

Covers `VocabInspector` and `VocabReport`: token counting, vocabulary coverage,
OOV accounting, empty-corpus safety, and tokenizer-agnostic handling of both
plain per-string tokenizers (e.g. `str.split`) and fastai batch-style tokenizers
(which yield one iterable-of-tokens per input string).

These import the real package, so they require the fastai runtime deps (torch
etc.) that the test venv provides.
"""
import os

import pytest

# Keep matplotlib's cache inside the workspace: /tmp and /root are read-only here.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(__file__), "..", ".mplcache"))

from fastai.text.all import VocabInspector, VocabReport
from fastai.text.core import BaseTokenizer, Tokenizer, UNK, PAD


class TestVocabReportBasics:
    def _report(self):
        return VocabInspector(str.split, ['a', 'b']).inspect(['a b c', 'a'])

    def test_counts(self):
        r = self._report()
        assert r.total_tokens == 4
        assert r.unique_tokens == 3
        assert r.in_vocab_tokens == 3
        assert r.oov_tokens == 1

    def test_coverage_and_oov_rate(self):
        r = self._report()
        assert abs(r.coverage - 0.75) < 1e-9
        assert abs(r.oov_rate - 0.25) < 1e-9
        assert abs((r.coverage + r.oov_rate) - 1.0) < 1e-9

    def test_oov_types(self):
        assert self._report().oov_types == {'c'}

    def test_unique_coverage(self):
        assert abs(self._report().unique_coverage - 2 / 3) < 1e-9

    def test_most_common(self):
        assert self._report().most_common(1) == [('a', 2)]

    def test_repr_summarizes_stats(self):
        s = repr(self._report())
        assert 'VocabReport' in s and 'coverage=0.7500' in s and 'oov_rate=0.2500' in s


class TestEmptyCorpus:
    def test_no_division_by_zero(self):
        r = VocabInspector(str.split, ['a']).inspect([])
        assert r.total_tokens == 0
        assert r.unique_tokens == 0
        assert r.coverage == 0.0
        assert r.oov_rate == 0.0
        assert r.unique_coverage == 0.0
        assert r.oov_types == set()


class TestTokenizerAgnostic:
    def test_plain_per_string_tokenizer(self):
        # str.split([text]) raises, so _tokenize must fall back to str.split(text).
        r = VocabInspector(str.split, ['a', 'b']).inspect(['a b c'])
        assert r.total_tokens == 3 and r.oov_tokens == 1

    def test_fastai_batch_tokenizer(self):
        # BaseTokenizer is a batch callable: tok([text]) -> (tok_list for each item).
        r = VocabInspector(BaseTokenizer(), ['a', 'b']).inspect(['a b c'])
        assert r.total_tokens == 3 and r.oov_tokens == 1

    def test_batch_and_plain_agree(self):
        corpus = ['a b c', 'b d']
        plain = VocabInspector(str.split, ['a', 'b']).inspect(corpus)
        batch = VocabInspector(BaseTokenizer(), ['a', 'b']).inspect(corpus)
        assert plain.token_counts == batch.token_counts

    def test_real_fastai_tokenizer(self):
        # The full fastai Tokenizer (Transform, batch-style) must also be handled.
        tk = Tokenizer(BaseTokenizer())
        r = VocabInspector(tk, ['a', 'b', 'xxbos', 'xxmaj']).inspect(['a b c'])
        assert r.total_tokens > 0
        assert 'c' in r.oov_types

    def test_tokenizer_returning_single_string_is_one_token(self):
        # A per-string tokenizer that returns a bare string must be treated as a
        # single token, not split into characters.
        r = VocabInspector(lambda t: t, ['hello']).inspect(['hello'])
        assert r.total_tokens == 1
        assert r.token_counts['hello'] == 1
        assert r.coverage == 1.0


class TestOneTimeDetection:
    def test_mode_detected_once_and_stable(self):
        # A batch tokenizer whose convention is detected on the first text must be reused for every
        # later text: counts for a multi-text corpus equal the sum of the per-text expectations.
        vi = VocabInspector(BaseTokenizer(), ['a', 'b'])
        assert vi._mode is None
        r = vi.inspect(['a b c', 'b d', 'a'])
        # Detection fired exactly once and locked onto the batch convention.
        assert vi._mode == 'batch'
        # Per-text tokenization under the batch tokenizer: {a:2,b:2,c:1,d:1}; nothing char-split.
        assert dict(r.token_counts) == {'a': 2, 'b': 2, 'c': 1, 'd': 1}
        assert r.total_tokens == 6

    def test_mode_sticks_across_separate_inspect_calls(self):
        # The detected mode persists on the instance, so a second inspect() reuses it unchanged.
        vi = VocabInspector(str.split, ['a', 'b'])
        vi.inspect(['a b c'])
        assert vi._mode == 'string'
        r = vi.inspect(['a a b'])
        assert vi._mode == 'string'
        assert dict(r.token_counts) == {'a': 2, 'b': 1}


class _RaisingBatchTokenizer:
    "Batch-style tokenizer that tokenizes normally but raises on a sentinel input."
    SENTINEL = 'BOOM'
    def __call__(self, items):
        for t in items:
            if t == self.SENTINEL: raise ValueError('cannot tokenize sentinel input')
            yield t.split()


class TestBatchTokenizerErrorsPropagate:
    def test_raise_on_later_input_is_not_swallowed(self):
        # Mode is detected as batch on the first (good) text; a later sentinel input makes the
        # tokenizer raise. The error MUST propagate instead of being silently re-routed through the
        # per-string convention and mis-counted (fail loudly, per the repo's never-silently-substitute rule).
        vi = VocabInspector(_RaisingBatchTokenizer(), ['a', 'b'])
        with pytest.raises(ValueError):
            vi.inspect(['a b c', _RaisingBatchTokenizer.SENTINEL])

    def test_probe_text_tokenizes_before_the_raise(self):
        # Sanity check that the sentinel tokenizer is otherwise a valid batch tokenizer, so the test
        # above is really exercising the post-detection path rather than a broken probe.
        vi = VocabInspector(_RaisingBatchTokenizer(), ['a', 'b'])
        r = vi.inspect(['a b c'])
        assert vi._mode == 'batch'
        assert dict(r.token_counts) == {'a': 1, 'b': 1, 'c': 1}


class TestSpecialToks:
    def test_special_toks_excluded_from_counting(self):
        corpus = [f'{UNK} a {PAD} b']
        full = VocabInspector(str.split, ['a', 'b']).inspect(corpus)
        filtered = VocabInspector(str.split, ['a', 'b']).inspect(corpus, special_toks=[UNK, PAD])
        assert full.total_tokens == 4
        assert filtered.total_tokens == 2
        assert filtered.oov_tokens == 0
        assert filtered.coverage == 1.0

    def test_default_counts_everything(self):
        r = VocabInspector(str.split, ['a']).inspect([f'{UNK} a'])
        assert r.total_tokens == 2
        assert UNK in r.oov_types


class TestConstructor:
    def test_vocab_stored_as_list_and_set(self):
        vi = VocabInspector(str.split, iter(['a', 'b', 'a']))
        assert vi.vocab == ['a', 'b', 'a']
        assert vi.vocab_set == {'a', 'b'}

    def test_inspect_returns_vocab_report(self):
        assert isinstance(VocabInspector(str.split, ['a']).inspect(['a']), VocabReport)
