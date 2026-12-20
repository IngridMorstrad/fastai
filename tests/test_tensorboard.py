"""Tests for TensorBoardCallback.

Regression coverage for the case where the callback is not running
(``self.run`` is ``False``), which happens during ``lr_find`` or
``gather_preds``. In that path ``_setup_writer`` is never called, so
``self.writer`` does not exist. ``after_batch`` and ``after_epoch`` must
return early instead of raising ``AttributeError``.
"""

import pytest

from fastai.callback.tensorboard import TensorBoardCallback


class TestTensorBoardCallbackNotRunning:
    """Methods must be no-ops when the callback is not running."""

    def _make_not_running_cb(self):
        cb = TensorBoardCallback()
        # Mirror the state produced by ``before_fit`` when it bails out early:
        # ``run`` is False and ``_setup_writer`` was never invoked.
        cb.run = False
        return cb

    def test_writer_absent_when_not_running(self):
        """No writer is created when the callback is not running."""
        cb = self._make_not_running_cb()
        assert not hasattr(cb, "writer")

    def test_after_batch_no_writer_does_not_raise(self):
        """after_batch returns early instead of touching a missing writer."""
        cb = self._make_not_running_cb()
        # Would raise AttributeError on self.writer before the fix.
        cb.after_batch()

    def test_after_epoch_no_writer_does_not_raise(self):
        """after_epoch returns early instead of touching a missing writer."""
        cb = self._make_not_running_cb()
        # Would raise AttributeError on self.writer before the fix.
        cb.after_epoch()
