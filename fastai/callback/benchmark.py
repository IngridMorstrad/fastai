"""Learner.benchmark - profile inference latency, throughput, and memory usage.

Adds a `Learner.benchmark()` method that runs a trained model in inference mode
across a configurable set of batch sizes and reports, for each batch size:

- latency   : mean wall-clock time (seconds) for a single forward pass
- throughput : samples processed per second (batch_size / latency)
- memory     : peak GPU memory (bytes) allocated during the forward passes,
               or ``None`` when CUDA is unavailable

The result is a structured dict keyed by batch size so users can pick the batch
size that best balances latency, throughput, and memory for deployment.

Usage with fastai:
    from fastai.callback.benchmark import *  # registers Learner.benchmark
    results = learn.benchmark(batch_sizes=(1, 8, 32, 64))
    # results[32]['throughput'] -> samples/sec at batch size 32
"""

import time

__all__ = ['benchmark_model', 'BenchmarkResult']


# fastai's base `*` import pattern pulls in torch, patch, Learner, etc. When the
# full stack is unavailable (e.g. isolated unit testing), fall back to no-ops so
# the pure-Python benchmarking logic below remains importable and testable. The
# `Learner.benchmark` patch is only registered when real fastai is present.
try:
    from ..basics import *  # noqa: F401,F403  (Learner, patch, torch, to_device, ...)
    _FASTAI_AVAILABLE = True
except Exception:
    _FASTAI_AVAILABLE = False


class BenchmarkResult(dict):
    """A dict subclass mapping each batch size to its metrics.

    Behaves exactly like a plain ``dict`` (so it is trivially JSON-serializable
    and ergonomic to index), with a readable table-style ``__repr__`` for
    interactive use.
    """

    def __repr__(self):
        if not self:
            return "BenchmarkResult(empty)"
        header = f"{'batch_size':>10} {'latency(s)':>12} {'throughput':>12} {'memory(MB)':>12}"
        lines = [header, "-" * len(header)]
        for bs in sorted(self):
            m = self[bs]
            mem = m.get('memory')
            mem_str = f"{mem / 1e6:,.2f}" if mem is not None else "n/a"
            lines.append(
                f"{bs:>10} {m['latency']:>12.6f} {m['throughput']:>12.2f} {mem_str:>12}"
            )
        return "\n".join(lines)


def _resize_batch(sample_input, batch_size):
    """Return a copy of ``sample_input`` whose leading (batch) dim is ``batch_size``.

    ``sample_input`` may be a single tensor or a tuple/list of tensors (models
    with multiple inputs). The leading dimension is tiled by repeating existing
    rows and then sliced to the exact size, so any ``batch_size`` works even
    when the source batch is smaller.
    """
    import torch

    def _resize_one(t):
        cur = t.shape[0]
        if cur == batch_size:
            return t
        if cur == 0:
            raise ValueError("Cannot resize a sample input whose batch dimension is 0.")
        # Repeat enough times to cover batch_size, then slice to the exact count.
        n_repeat = (batch_size + cur - 1) // cur
        repeats = [n_repeat] + [1] * (t.dim() - 1)
        return t.repeat(*repeats)[:batch_size]

    if isinstance(sample_input, (tuple, list)):
        return type(sample_input)(_resize_one(t) for t in sample_input)
    return _resize_one(sample_input)


def _call_model(model, batch):
    "Invoke ``model`` on ``batch``, unpacking multi-input tuples/lists."
    if isinstance(batch, (tuple, list)):
        return model(*batch)
    return model(batch)


def _to_device(batch, device):
    "Move ``batch`` (a tensor or tuple/list of tensors) to ``device``."
    if isinstance(batch, (tuple, list)):
        return type(batch)(t.to(device) for t in batch)
    return batch.to(device)


def benchmark_model(model, sample_input, batch_sizes=(1, 8, 16, 32, 64),
                    n_warmup=3, n_runs=10, device=None):
    """Profile inference latency/throughput/memory of ``model`` across ``batch_sizes``.

    Parameters
    ----------
    model : nn.Module
        The model to benchmark. It is placed in eval mode for the duration of
        the benchmark and restored to its original mode afterwards.
    sample_input : Tensor | tuple/list of Tensor
        A representative input batch. Its leading dimension is resized to each
        requested batch size (see :func:`_resize_batch`).
    batch_sizes : iterable of int, default=(1, 8, 16, 32, 64)
        The batch sizes to profile. Must be non-empty and all positive.
    n_warmup : int, default=3
        Number of untimed warmup forward passes per batch size (e.g. to trigger
        CUDA kernel compilation / cache warming) before timing begins.
    n_runs : int, default=10
        Number of timed forward passes per batch size; reported latency is the
        mean across these runs.
    device : torch.device | str | None
        Device to run on. Defaults to the model's current device.

    Returns
    -------
    BenchmarkResult
        Dict keyed by batch size, each value a dict with keys ``latency``
        (seconds), ``throughput`` (samples/sec), and ``memory`` (peak GPU bytes
        or ``None`` on CPU).
    """
    import torch

    batch_sizes = list(batch_sizes)
    if not batch_sizes:
        raise ValueError("batch_sizes must contain at least one batch size.")
    for bs in batch_sizes:
        if not isinstance(bs, int) or bs <= 0:
            raise ValueError(f"Each batch size must be a positive int, got {bs!r}.")
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}.")
    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0, got {n_warmup}.")

    if device is None:
        try:
            device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device('cpu')
    device = torch.device(device)
    use_cuda = device.type == 'cuda' and torch.cuda.is_available()

    was_training = getattr(model, 'training', False)
    model.eval()
    model.to(device)

    results = BenchmarkResult()
    try:
        with torch.no_grad():
            for bs in batch_sizes:
                batch = _to_device(_resize_batch(sample_input, bs), device)

                for _ in range(n_warmup):
                    _call_model(model, batch)
                if use_cuda:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)

                start = time.perf_counter()
                for _ in range(n_runs):
                    _call_model(model, batch)
                if use_cuda:
                    torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start

                latency = elapsed / n_runs
                # Guard against a zero/degenerate timer so throughput stays finite.
                throughput = (bs / latency) if latency > 0 else float('inf')
                memory = torch.cuda.max_memory_allocated(device) if use_cuda else None

                results[bs] = {
                    'latency': latency,
                    'throughput': throughput,
                    'memory': memory,
                }
    finally:
        # Restore the model's original train/eval mode so benchmarking has no
        # observable side effect on the caller's learner.
        if was_training:
            model.train()

    return results


if _FASTAI_AVAILABLE:
    @patch  # noqa: F405  (provided by `from ..basics import *`)
    def benchmark(self: Learner,  # noqa: F405
                  batch_sizes=(1, 8, 16, 32, 64),
                  dl=None,
                  n_warmup=3,
                  n_runs=10,
                  device=None):
        """Profile inference latency, throughput, and memory across `batch_sizes`.

        A representative input is taken from `dl` (or the validation
        `DataLoader` by default), its leading dimension resized to each batch
        size, and the model timed in eval/`no_grad` mode. Returns a
        `BenchmarkResult` dict keyed by batch size.
        """
        if dl is None:
            dl = self.dls.valid
        xb = dl.one_batch()
        # A fastai batch is (xb..., yb...); take the model inputs (xb) only.
        n_inp = getattr(dl, 'n_inp', 1)
        model_inputs = xb[:n_inp]
        sample_input = model_inputs[0] if n_inp == 1 else model_inputs
        if device is None:
            device = getattr(self.dls, 'device', None)
        return benchmark_model(self.model, sample_input, batch_sizes=batch_sizes,
                               n_warmup=n_warmup, n_runs=n_runs, device=device)
