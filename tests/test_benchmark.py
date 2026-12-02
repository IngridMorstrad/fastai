"""Tests for Learner.benchmark / benchmark_model.

These tests mock the heavy torch dependency so the benchmarking logic can be
validated without installing PyTorch. A minimal fake ``torch`` module providing
just the surface that ``fastai.callback.benchmark`` touches is installed into
``sys.modules`` before the module under test is imported.
"""
import sys
import os
import types
import unittest


# --- Install a minimal fake `torch` before importing the module under test ---

class _FakeTensor:
    """A tiny stand-in for torch.Tensor supporting the ops benchmark uses."""

    def __init__(self, shape, device='cpu'):
        self.shape = tuple(shape)
        self._device = _FakeDevice(device) if isinstance(device, str) else device

    # shape / dim helpers -------------------------------------------------
    def dim(self):
        return len(self.shape)

    # device movement (returns a tensor on the requested device) ----------
    @property
    def device(self):
        return self._device

    def to(self, device):
        return _FakeTensor(self.shape, device)

    # batch resizing used by _resize_batch --------------------------------
    def repeat(self, *repeats):
        new_shape = tuple(s * r for s, r in zip(self.shape, repeats))
        return _FakeTensor(new_shape, self._device)

    def __getitem__(self, key):
        # Only leading-dim slicing (t[:batch_size]) is exercised.
        if isinstance(key, slice):
            stop = key.stop if key.stop is not None else self.shape[0]
            return _FakeTensor((stop,) + self.shape[1:], self._device)
        raise TypeError("Unsupported index for _FakeTensor")


class _FakeDevice:
    def __init__(self, spec):
        if isinstance(spec, _FakeDevice):
            self.type = spec.type
            return
        self.type = str(spec).split(':')[0]

    def __eq__(self, other):
        return isinstance(other, _FakeDevice) and other.type == self.type

    def __repr__(self):
        return f"device(type={self.type})"


class _FakeNoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _make_fake_torch(cuda_available=False, peak_memory=0):
    torch = types.ModuleType('torch')
    torch.Tensor = _FakeTensor
    torch.device = lambda spec='cpu': _FakeDevice(spec)
    torch.no_grad = lambda: _FakeNoGrad()

    cuda = types.SimpleNamespace()
    cuda.is_available = lambda: cuda_available
    cuda.synchronize = lambda device=None: None
    cuda.reset_peak_memory_stats = lambda device=None: None
    cuda.max_memory_allocated = lambda device=None: peak_memory
    torch.cuda = cuda
    return torch


def _install_fake_torch(**kwargs):
    sys.modules['torch'] = _make_fake_torch(**kwargs)


def _load_benchmark_module():
    """Import fastai.callback.benchmark fresh with the current fake torch."""
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    for name in list(sys.modules):
        if name == 'fastai.callback.benchmark':
            del sys.modules[name]
    import importlib
    return importlib.import_module('fastai.callback.benchmark')


# --- A fake model -----------------------------------------------------------

class _FakeModel:
    """Records the batch shapes it was called with and tracks train/eval mode."""

    def __init__(self, device='cpu', n_inputs=1):
        self._device = _FakeDevice(device)
        self.training = True
        self.call_shapes = []
        self.n_inputs = n_inputs

    def parameters(self):
        yield types.SimpleNamespace(device=self._device)

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def to(self, device):
        self._device = _FakeDevice(device) if isinstance(device, str) else device
        return self

    def __call__(self, *args):
        self.call_shapes.append(tuple(a.shape for a in args))
        return _FakeTensor((args[0].shape[0], 2), self._device)


class TestResizeBatch(unittest.TestCase):
    def setUp(self):
        _install_fake_torch()
        self.bm = _load_benchmark_module()

    def test_resize_up_from_single_tensor(self):
        t = _FakeTensor((4, 3, 8, 8))
        out = self.bm._resize_batch(t, 10)
        self.assertEqual(out.shape, (10, 3, 8, 8))

    def test_resize_same_size_returns_tensor(self):
        t = _FakeTensor((4, 5))
        out = self.bm._resize_batch(t, 4)
        self.assertEqual(out.shape, (4, 5))

    def test_resize_down(self):
        t = _FakeTensor((8, 2))
        out = self.bm._resize_batch(t, 3)
        self.assertEqual(out.shape, (3, 2))

    def test_resize_tuple_of_tensors(self):
        batch = (_FakeTensor((2, 3)), _FakeTensor((2, 7)))
        out = self.bm._resize_batch(batch, 6)
        self.assertIsInstance(out, tuple)
        self.assertEqual(out[0].shape, (6, 3))
        self.assertEqual(out[1].shape, (6, 7))

    def test_resize_zero_batch_raises(self):
        t = _FakeTensor((0, 3))
        with self.assertRaises(ValueError):
            self.bm._resize_batch(t, 4)


class TestBenchmarkModel(unittest.TestCase):
    def setUp(self):
        _install_fake_torch()
        self.bm = _load_benchmark_module()

    def test_returns_entry_per_batch_size(self):
        model = _FakeModel()
        sample = _FakeTensor((1, 3, 8, 8))
        res = self.bm.benchmark_model(model, sample, batch_sizes=(1, 4, 16),
                                      n_warmup=1, n_runs=2)
        self.assertEqual(sorted(res.keys()), [1, 4, 16])
        for bs in (1, 4, 16):
            self.assertIn('latency', res[bs])
            self.assertIn('throughput', res[bs])
            self.assertIn('memory', res[bs])

    def test_metrics_are_sensible(self):
        model = _FakeModel()
        sample = _FakeTensor((2, 4))
        res = self.bm.benchmark_model(model, sample, batch_sizes=(8,),
                                      n_warmup=0, n_runs=3)
        m = res[8]
        self.assertGreaterEqual(m['latency'], 0.0)
        # throughput == batch_size / latency (or inf if latency degenerates to 0)
        if m['latency'] > 0:
            self.assertAlmostEqual(m['throughput'], 8 / m['latency'], places=6)
        else:
            self.assertEqual(m['throughput'], float('inf'))

    def test_model_called_with_requested_batch_size(self):
        model = _FakeModel()
        sample = _FakeTensor((1, 5))
        self.bm.benchmark_model(model, sample, batch_sizes=(32,),
                                n_warmup=2, n_runs=4)
        # Every recorded call should have leading dim == 32.
        self.assertTrue(model.call_shapes)
        for shapes in model.call_shapes:
            self.assertEqual(shapes[0][0], 32)
        # warmup + runs calls total
        self.assertEqual(len(model.call_shapes), 2 + 4)

    def test_memory_none_on_cpu(self):
        _install_fake_torch(cuda_available=False)
        bm = _load_benchmark_module()
        model = _FakeModel(device='cpu')
        res = bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(1,),
                                 n_warmup=0, n_runs=1)
        self.assertIsNone(res[1]['memory'])

    def test_memory_reported_on_cuda(self):
        _install_fake_torch(cuda_available=True, peak_memory=123456)
        bm = _load_benchmark_module()
        model = _FakeModel(device='cuda')
        res = bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(1,),
                                 n_warmup=0, n_runs=1, device='cuda')
        self.assertEqual(res[1]['memory'], 123456)

    def test_model_mode_restored_when_training(self):
        model = _FakeModel()
        model.train()
        self.assertTrue(model.training)
        self.bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(1,),
                                n_warmup=0, n_runs=1)
        self.assertTrue(model.training)  # restored

    def test_model_stays_eval_when_already_eval(self):
        model = _FakeModel()
        model.eval()
        self.bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(1,),
                                n_warmup=0, n_runs=1)
        self.assertFalse(model.training)

    def test_multi_input_model(self):
        model = _FakeModel(n_inputs=2)
        batch = (_FakeTensor((1, 4)), _FakeTensor((1, 6)))
        res = self.bm.benchmark_model(model, batch, batch_sizes=(5,),
                                      n_warmup=0, n_runs=1)
        self.assertIn(5, res)
        # Both inputs resized to batch size 5.
        shapes = model.call_shapes[-1]
        self.assertEqual(shapes[0][0], 5)
        self.assertEqual(shapes[1][0], 5)

    def test_empty_batch_sizes_raises(self):
        model = _FakeModel()
        with self.assertRaises(ValueError):
            self.bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=())

    def test_non_positive_batch_size_raises(self):
        model = _FakeModel()
        with self.assertRaises(ValueError):
            self.bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(0,))
        with self.assertRaises(ValueError):
            self.bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(-4,))

    def test_invalid_n_runs_raises(self):
        model = _FakeModel()
        with self.assertRaises(ValueError):
            self.bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(1,),
                                    n_runs=0)

    def test_invalid_n_warmup_raises(self):
        model = _FakeModel()
        with self.assertRaises(ValueError):
            self.bm.benchmark_model(model, _FakeTensor((1, 3)), batch_sizes=(1,),
                                    n_warmup=-1)


class TestBenchmarkResult(unittest.TestCase):
    def setUp(self):
        _install_fake_torch()
        self.bm = _load_benchmark_module()

    def test_is_a_dict(self):
        r = self.bm.BenchmarkResult()
        self.assertIsInstance(r, dict)

    def test_empty_repr(self):
        self.assertEqual(repr(self.bm.BenchmarkResult()), "BenchmarkResult(empty)")

    def test_repr_contains_rows_and_handles_none_memory(self):
        r = self.bm.BenchmarkResult()
        r[1] = {'latency': 0.01, 'throughput': 100.0, 'memory': None}
        r[8] = {'latency': 0.02, 'throughput': 400.0, 'memory': 2_000_000}
        text = repr(r)
        self.assertIn('batch_size', text)
        self.assertIn('n/a', text)        # None memory rendered as n/a
        self.assertIn('2.00', text)       # 2_000_000 bytes -> 2.00 MB


class TestLearnerPatchGuard(unittest.TestCase):
    def test_patch_skipped_without_fastai(self):
        """Without the full fastai stack, importing must not raise and must
        still expose the public API."""
        _install_fake_torch()
        bm = _load_benchmark_module()
        self.assertFalse(bm._FASTAI_AVAILABLE)
        self.assertTrue(hasattr(bm, 'benchmark_model'))
        self.assertTrue(hasattr(bm, 'BenchmarkResult'))


if __name__ == '__main__':
    unittest.main()
