"""Tests for ActivationStats.hook output-type handling.

Reproduces the bug where a layer returning a plain list of tensors bypassed
the `isinstance(o, tuple)` guard and crashed in `o.float()` with
`AttributeError: 'list' object has no attribute 'float'`.
"""

import torch

from fastai.callback.hook import ActivationStats


def _make_stats():
    return ActivationStats.__new__(ActivationStats)


class TestActivationStatsHook:
    """Unit tests for ActivationStats.hook with various output types."""

    def test_tensor_output(self):
        """A plain tensor output produces a single stats dict."""
        stats = _make_stats()
        stats.with_hist = False
        o = torch.randn(4, 8)
        res = stats.hook(None, None, o)
        assert isinstance(res, dict)
        assert set(res) == {'mean', 'std', 'near_zero'}

    def test_tuple_output(self):
        """A tuple of tensors is flattened to a list of stats dicts."""
        stats = _make_stats()
        stats.with_hist = False
        o = (torch.randn(4, 8), torch.randn(4, 8))
        res = stats.hook(None, None, o)
        assert isinstance(res, list)
        assert len(res) == 2
        assert all(isinstance(r, dict) for r in res)

    def test_list_output_does_not_crash(self):
        """A plain list of tensors must not raise AttributeError (the bug)."""
        stats = _make_stats()
        stats.with_hist = False
        o = [torch.randn(4, 8), torch.randn(4, 8)]
        res = stats.hook(None, None, o)
        assert isinstance(res, list)
        assert len(res) == 2
        assert all(isinstance(r, dict) for r in res)

    def test_nested_list_output_is_flattened(self):
        """Nested lists/tuples of tensors are recursively flattened."""
        stats = _make_stats()
        stats.with_hist = False
        o = [torch.randn(4, 8), (torch.randn(4, 8), [torch.randn(4, 8)])]
        res = stats.hook(None, None, o)
        assert isinstance(res, list)
        assert len(res) == 3
        assert all(isinstance(r, dict) for r in res)

    def test_list_output_skips_non_tensors(self):
        """Non-tensor entries in a list output are ignored, not crashed on."""
        stats = _make_stats()
        stats.with_hist = False
        o = [torch.randn(4, 8), None]
        res = stats.hook(None, None, o)
        assert isinstance(res, list)
        assert len(res) == 1
