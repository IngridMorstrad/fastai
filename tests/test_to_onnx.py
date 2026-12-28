"""Tests for ``Learner.to_onnx``.

Exercises the ONNX export patched onto ``Learner`` using a tiny synthetic
regression ``Learner`` (CPU-only, no network). Verifies that a valid ONNX
model is written, that the dynamic batch-size axis is present (or absent)
depending on ``dynamic_batch``, that an explicit ``batch`` is honoured, and
that a clear error is raised when no sample input is available.
"""
import sys
import os
import tempfile

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import onnx

from fastai.test_utils import synth_learner


def _seed():
    torch.manual_seed(42)


def _axis0_dim_params(onnx_model):
    """Return the dim_param (symbolic name) of axis 0 for every graph input and output."""
    params = []
    for vi in list(onnx_model.graph.input) + list(onnx_model.graph.output):
        dims = vi.type.tensor_type.shape.dim
        params.append(dims[0].dim_param if len(dims) else '')
    return params


class TestToOnnx:
    """Unit tests for ``Learner.to_onnx``."""

    def test_writes_valid_onnx_file(self):
        """A non-empty, checker-valid ONNX file is produced at the returned path."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            f = learn.to_onnx('model.onnx')
            assert f.exists()
            assert f.stat().st_size > 0
            model = onnx.load(str(f))
            onnx.checker.check_model(model)  # raises if the graph is malformed

    def test_returns_path_under_learner_path(self):
        """The returned path is ``self.path/fname``."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            f = learn.to_onnx('model.onnx')
            assert f == learn.path / 'model.onnx'

    def test_dynamic_batch_axis_present(self):
        """With ``dynamic_batch=True`` axis 0 of every input/output is a symbolic 'batch' axis."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            f = learn.to_onnx('model.onnx', dynamic_batch=True)
            model = onnx.load(str(f))
            params = _axis0_dim_params(model)
            assert params, "expected at least one input/output"
            assert all(p == 'batch' for p in params), f"axis 0 not dynamic: {params}"

    def test_static_batch_axis_when_disabled(self):
        """With ``dynamic_batch=False`` axis 0 carries no symbolic 'batch' dim_param."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            f = learn.to_onnx('model.onnx', dynamic_batch=False)
            model = onnx.load(str(f))
            params = _axis0_dim_params(model)
            assert all(p != 'batch' for p in params), f"unexpected dynamic axis: {params}"

    def test_accepts_explicit_batch(self):
        """A caller-supplied ``batch`` is used instead of pulling one from ``dls``."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            batch = (torch.randn(4, 1), torch.randn(4, 1))
            f = learn.to_onnx('model.onnx', batch=batch)
            assert f.exists()
            onnx.checker.check_model(onnx.load(str(f)))

    def test_custom_io_names(self):
        """Caller-supplied ``input_names``/``output_names`` appear in the graph."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            f = learn.to_onnx('model.onnx', input_names=['x'], output_names=['y'])
            model = onnx.load(str(f))
            assert [i.name for i in model.graph.input] == ['x']
            assert [o.name for o in model.graph.output] == ['y']

    def test_model_mode_restored(self):
        """The model is left in its prior (training) mode after export."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            learn.model.train()
            assert learn.model.training is True
            learn.to_onnx('model.onnx')
            assert learn.model.training is True

    def test_model_eval_mode_restored(self):
        """A model left in eval mode is still in eval mode after export."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)
            learn.model.eval()
            assert learn.model.training is False
            learn.to_onnx('model.onnx')
            assert learn.model.training is False

    def test_missing_sample_input_raises(self):
        """A clear ValueError is raised when no batch is given and ``dls`` has none."""
        _seed()
        with tempfile.TemporaryDirectory() as d:
            learn = synth_learner(path=d)

            class _NoBatchDL:
                """Stand-in for ``dls`` whose ``one_batch`` cannot produce a sample."""
                n_inp = 1
                def one_batch(self): raise RuntimeError("no data")

            learn.dls = _NoBatchDL()
            with pytest.raises(ValueError, match="Could not get a sample batch"):
                learn.to_onnx('model.onnx')
