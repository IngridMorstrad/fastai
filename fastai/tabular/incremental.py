"""Incremental / online learning for tabular models.

Adds :meth:`TabularLearner.fit_incremental`, which continues training an
*already-fitted* :class:`~fastai.tabular.learner.TabularLearner` on **new** data
without discarding the model weights or the optimizer state (momentum, running
averages, step counts). This is a warm-start fine-tune on incremental data: the
new rows are fed through the *same* fitted `TabularProc`s (the categorical
mappings and normalization statistics learned on the original training set) so
the model keeps seeing a consistent feature space.

Why a standalone module (rather than editing ``fastai/tabular/learner.py``):
this file has no corresponding notebook under ``nbs/`` and therefore is not
touched by ``nbdev.export``. Importing it attaches ``fit_incremental`` to
``TabularLearner`` via fastcore's ``@patch`` decorator, which is the same
mechanism fastai itself uses throughout (e.g. ``Learner.fit_one_cycle``).

Usage
-----
    from fastai.tabular.all import *
    from fastai.tabular.incremental import fit_incremental  # attaches the method

    learn = tabular_learner(dls, metrics=accuracy)
    learn.fit(3)                        # initial training

    # later, a new batch of labelled rows arrives as a DataFrame
    learn.fit_incremental(new_df, epochs=2)

    # or reuse an existing one-cycle schedule for the incremental step
    learn.fit_incremental(new_df, epochs=2, lr=1e-3, one_cycle=True)
"""

from __future__ import annotations

import pandas as pd
from fastcore.basics import patch
from fastcore.foundation import L

from .learner import TabularLearner
from .core import Tabular, TabDataLoader
from .data import TabularDataLoaders
# Importing `schedule` ensures `Learner.fit_one_cycle` is patched on, so the
# `one_cycle=True` path below works even when only this module is imported.
from ..callback import schedule as _schedule  # noqa: F401

__all__ = ['fit_incremental']


def _tabular_train_dl_from_new(learn: TabularLearner, new_data, bs=None):
    """Build a *training* `TabDataLoader` for `new_data` using the learner's fitted procs.

    `new_data` may be:
      * a `pd.DataFrame` with the same columns as the original training data,
      * a `Tabular` object already built from the training `TabularPandas`,
      * a `TabDataLoader` / `DataLoader` (returned as-is, only `bs` can't be applied),
      * a `TabularDataLoaders` (its training `DataLoader` is used).

    The returned loader applies the SAME categorical mappings and normalization
    statistics that were learned on the original training set, so the incremental
    data lives in a feature space consistent with the already-trained model.
    """
    # A full DataLoaders: reuse its training loader directly.
    if isinstance(new_data, TabularDataLoaders):
        dl = new_data.train
        if len(dl.dataset) == 0:
            raise ValueError("`new_data` DataLoaders has an empty training set; nothing to learn from.")
        return dl

    # An already-constructed DataLoader (e.g. TabDataLoader): use it as-is.
    if isinstance(new_data, TabDataLoader):
        if len(new_data.dataset) == 0:
            raise ValueError("`new_data` DataLoader is empty; nothing to learn from.")
        return new_data

    # A Tabular object or a raw DataFrame: process with the fitted procs, then
    # wrap in a *training* loader (shuffled) cloned from the existing train dl.
    if isinstance(new_data, pd.DataFrame):
        if len(new_data) == 0:
            raise ValueError("`new_data` DataFrame is empty; nothing to learn from.")
        to = learn.dls.train_ds.new(new_data)
        to.process()
    elif isinstance(new_data, Tabular):
        if len(new_data) == 0:
            raise ValueError("`new_data` Tabular is empty; nothing to learn from.")
        to = new_data
    else:
        raise TypeError(
            "`new_data` must be a pandas DataFrame, a Tabular, a TabDataLoader, "
            f"or a TabularDataLoaders, got {type(new_data).__name__}."
        )

    kw = {} if bs is None else {'bs': bs}
    # `shuffle=True` so the incremental epochs see rows in varied order, matching
    # how the normal training loader behaves.
    return learn.dls.train.new(to, shuffle=True, drop_last=False, **kw)


@patch
def fit_incremental(self: TabularLearner,
        new_data,            # New labelled data: DataFrame, Tabular, TabDataLoader, or TabularDataLoaders
        epochs: int = 1,     # Number of passes over `new_data`
        lr: float = None,    # Learning rate for the incremental step; defaults to the learner's current `lr`
        bs: int = None,      # Batch size for `new_data` when built from a DataFrame/Tabular; defaults to the train dl's `bs`
        one_cycle: bool = False,  # Use the 1cycle schedule (`fit_one_cycle`) instead of a flat `fit`
        cbs=None,            # Extra `Callback`s active only during this incremental step
        wd: float = None,    # Weight decay for the incremental step; defaults to the learner's `wd`
        **kwargs
):
    """Continue training on `new_data` without resetting model or optimizer state.

    This is online / incremental learning: the existing weights and optimizer
    state are kept, and the model is fine-tuned for `epochs` passes over
    `new_data`. The new data is transformed with the procs fitted during the
    original training, so no re-fitting of categorical vocabularies or
    normalization statistics occurs.

    Fails loudly on clearly-wrong input (`epochs < 1`, empty data, wrong type)
    rather than silently doing nothing.
    """
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"`epochs` must be a positive integer, got {epochs!r}.")

    # Build the incremental training loader *before* touching any learner state so
    # that validation errors leave the learner untouched.
    inc_dl = _tabular_train_dl_from_new(self, new_data, bs=bs)

    # Warm start: create an optimizer only if one does not already exist. When it
    # does exist we keep it (and its momentum/running state) so training genuinely
    # continues rather than restarting.
    if self.opt is None:
        self.create_opt()
    if lr is None:
        lr = self.lr

    # Temporarily point the training loader at the incremental data. `self.dls`
    # is a `DataLoaders`; index 0 is the training loader. We restore it in the
    # `finally` block so the learner is unchanged for any later full-data fit.
    old_train = self.dls.loaders[0]
    self.dls.loaders[0] = inc_dl
    try:
        if one_cycle:
            # Reuse the 1cycle schedule; `reset_opt=False` preserves optimizer state.
            self.fit_one_cycle(epochs, lr_max=lr, cbs=cbs, reset_opt=False, wd=wd, **kwargs)
        else:
            self.fit(epochs, lr=lr, cbs=L(cbs), reset_opt=False, wd=wd, **kwargs)
    finally:
        self.dls.loaders[0] = old_train
    return self
