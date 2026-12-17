"""Tests for TabularLearner.fit_incremental (incremental / online learning).

Plain pytest (no nbdev), CPU-only, tiny synthetic data so the suite is fast.
Importing `fastai.tabular.incremental` attaches `fit_incremental` to
`TabularLearner` via fastcore's `@patch`.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from fastai.tabular.all import (
    TabularDataLoaders, tabular_learner, Categorify, Normalize, accuracy,
)
from fastai.tabular.learner import TabularLearner
import fastai.tabular.incremental  # noqa: F401  (performs the @patch)


def _make_df(n, seed):
    """Small synthetic binary-classification tabular dataset."""
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        'a': rng.rand(n),
        'b': rng.rand(n),
        'cat': rng.choice(['x', 'y', 'z'], n),
    })
    df['y'] = (df['a'] + df['b'] > 1).astype(int)
    return df


def _make_learner(n=80, seed=0):
    df = _make_df(n, seed)
    valid_start = int(n * 0.75)
    dls = TabularDataLoaders.from_df(
        df,
        cat_names=['cat'],
        cont_names=['a', 'b'],
        y_names='y',
        procs=[Categorify, Normalize],
        bs=16,
        valid_idx=list(range(valid_start, n)),
    )
    learn = tabular_learner(dls, layers=[16], metrics=accuracy)
    return learn


@pytest.fixture(autouse=True)
def _cpu_and_seed():
    """Force CPU and deterministic behaviour for every test."""
    torch.manual_seed(0)
    np.random.seed(0)
    yield


class TestFitIncrementalAttachment:
    def test_method_is_attached(self):
        """fit_incremental is patched onto TabularLearner."""
        assert hasattr(TabularLearner, 'fit_incremental')
        assert callable(TabularLearner.fit_incremental)


class TestFitIncrementalBehaviour:
    def test_runs_on_dataframe_and_returns_self(self):
        """Incremental training runs on a new DataFrame and returns the learner."""
        learn = _make_learner()
        learn.fit(1)
        new_df = _make_df(24, seed=1)
        out = learn.fit_incremental(new_df, epochs=1)
        assert out is learn

    def test_trains_requested_epochs(self):
        """The incremental step runs for exactly `epochs` epochs.

        `Recorder` resets its `values` list at the start of every `fit`, so after
        the incremental call it holds exactly one record per incremental epoch.
        """
        learn = _make_learner()
        learn.fit(1)
        new_df = _make_df(24, seed=2)
        learn.fit_incremental(new_df, epochs=3)
        assert len(learn.recorder.values) == 3

    def test_updates_model_parameters(self):
        """Incremental training actually changes the model weights."""
        learn = _make_learner()
        learn.fit(1)
        snapshot = [p.detach().clone() for p in learn.model.parameters()]
        new_df = _make_df(32, seed=3)
        learn.fit_incremental(new_df, epochs=2, lr=1e-1)
        changed = any(
            not torch.allclose(old, new)
            for old, new in zip(snapshot, learn.model.parameters())
        )
        assert changed, "Model parameters did not change after fit_incremental"

    def test_preserves_optimizer_state_warm_start(self):
        """The optimizer object is kept (warm start), not recreated."""
        learn = _make_learner()
        learn.fit(1)
        opt_before = learn.opt
        assert opt_before is not None
        new_df = _make_df(24, seed=4)
        learn.fit_incremental(new_df, epochs=1)
        assert learn.opt is opt_before, "Optimizer was reset instead of warm-started"

    def test_restores_original_training_loader(self):
        """After the incremental step the original training loader is restored."""
        learn = _make_learner()
        learn.fit(1)
        original_train = learn.dls.train
        original_n = original_train.n
        new_df = _make_df(24, seed=5)
        learn.fit_incremental(new_df, epochs=1)
        assert learn.dls.train is original_train
        assert learn.dls.train.n == original_n

    def test_default_lr_reuses_learner_lr(self):
        """With no lr given the learner's current lr is used for the step."""
        learn = _make_learner()
        learn.fit(1)
        expected_lr = learn.lr
        new_df = _make_df(24, seed=6)
        learn.fit_incremental(new_df, epochs=1)
        used_lr = learn.opt.hypers[-1]['lr']
        assert used_lr == pytest.approx(expected_lr)

    def test_one_cycle_schedule_runs(self):
        """The one_cycle=True path runs the 1cycle schedule for the step."""
        learn = _make_learner()
        learn.fit(1)
        new_df = _make_df(32, seed=7)
        out = learn.fit_incremental(new_df, epochs=2, lr=1e-2, one_cycle=True)
        assert out is learn

    def test_accepts_tabular_dataloaders(self):
        """A full TabularDataLoaders can be passed as the new data."""
        learn = _make_learner()
        learn.fit(1)
        new_df = _make_df(40, seed=8)
        new_dls = TabularDataLoaders.from_df(
            new_df,
            cat_names=['cat'],
            cont_names=['a', 'b'],
            y_names='y',
            procs=[Categorify, Normalize],
            bs=16,
            valid_idx=list(range(30, 40)),
        )
        out = learn.fit_incremental(new_dls, epochs=1)
        assert out is learn

    def test_works_before_any_fit_creates_opt(self):
        """Calling before any fit creates an optimizer and still trains."""
        learn = _make_learner()
        assert learn.opt is None
        new_df = _make_df(24, seed=9)
        learn.fit_incremental(new_df, epochs=1)
        assert learn.opt is not None


class TestFitIncrementalValidation:
    def test_zero_epochs_raises(self):
        learn = _make_learner()
        learn.fit(1)
        with pytest.raises(ValueError, match="epochs"):
            learn.fit_incremental(_make_df(10, seed=10), epochs=0)

    def test_negative_epochs_raises(self):
        learn = _make_learner()
        learn.fit(1)
        with pytest.raises(ValueError, match="epochs"):
            learn.fit_incremental(_make_df(10, seed=11), epochs=-2)

    def test_empty_dataframe_raises(self):
        learn = _make_learner()
        learn.fit(1)
        empty = _make_df(1, seed=12).iloc[0:0]
        with pytest.raises(ValueError, match="empty"):
            learn.fit_incremental(empty, epochs=1)

    def test_wrong_type_raises(self):
        learn = _make_learner()
        learn.fit(1)
        with pytest.raises(TypeError, match="new_data"):
            learn.fit_incremental([1, 2, 3], epochs=1)

    def test_validation_error_leaves_learner_untouched(self):
        """A bad call must not mutate the training loader."""
        learn = _make_learner()
        learn.fit(1)
        original_train = learn.dls.train
        with pytest.raises(TypeError):
            learn.fit_incremental(object(), epochs=1)
        assert learn.dls.train is original_train
