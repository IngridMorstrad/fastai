"""Tests for Learner.export_logs() (exports Recorder training metrics to JSON/CSV)."""

import csv
import json

import pytest

from fastai.test_utils import synth_learner


def _records(payload):
    """export_logs writes a bare list when with_lr=False and a {'records',...} dict otherwise."""
    return payload['records'] if isinstance(payload, dict) else payload


class TestExportLogs:
    """Unit tests for Learner.export_logs()."""

    def test_json_contains_per_epoch_records(self, tmp_path):
        """JSON output parses to one per-epoch record with the expected metric keys."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        learn.fit(2)
        path = learn.export_logs('history', format='json')
        assert path.exists()
        records = _records(json.loads(path.read_text()))
        assert len(records) == 2
        for epoch, rec in enumerate(records):
            assert rec['epoch'] == epoch
            assert 'train_loss' in rec and 'valid_loss' in rec
            assert isinstance(rec['train_loss'], float)
            assert isinstance(rec['valid_loss'], float)
            # 'time' is a log-only column and must not leak into the per-epoch record
            assert 'time' not in rec

    def test_json_includes_lrs_by_default(self, tmp_path):
        """With with_lr=True (default) the JSON payload carries the per-batch lrs."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        learn.fit(2)
        path = learn.export_logs('history', format='json')
        payload = json.loads(path.read_text())
        assert isinstance(payload, dict)
        assert 'lrs' in payload
        assert len(payload['lrs']) == len(learn.recorder.lrs)
        assert all(isinstance(lr, float) for lr in payload['lrs'])

    def test_with_lr_false_omits_lrs(self, tmp_path):
        """with_lr=False writes a bare list of per-epoch dicts and no lrs anywhere."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        learn.fit(2)
        path = learn.export_logs('history', format='json', with_lr=False)
        payload = json.loads(path.read_text())
        assert isinstance(payload, list)
        assert len(payload) == 2
        assert not (tmp_path / 'history_lrs.csv').exists()

    def test_csv_has_header_and_one_row_per_epoch(self, tmp_path):
        """CSV output has a header row plus exactly one data row per epoch."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        learn.fit(3)
        path = learn.export_logs('history', format='csv', with_lr=False)
        assert path.exists()
        rows = list(csv.DictReader(path.read_text().splitlines()))
        assert len(rows) == 3
        assert rows[0]['epoch'] == '0'
        header = list(rows[0].keys())
        assert header[0] == 'epoch'
        assert 'train_loss' in header and 'valid_loss' in header
        assert 'time' not in header

    def test_csv_with_lr_writes_lrs_sidecar(self, tmp_path):
        """CSV output with with_lr=True also writes a <fname>_lrs.csv sidecar."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        learn.fit(2)
        paths = learn.export_logs('history', format='csv')
        assert any(p.name == 'history_lrs.csv' for p in paths)
        lrs_rows = list(csv.DictReader((tmp_path / 'history_lrs.csv').read_text().splitlines()))
        assert list(lrs_rows[0].keys()) == ['step', 'lr']
        assert len(lrs_rows) == len(learn.recorder.lrs)

    def test_format_both_writes_json_and_csv(self, tmp_path):
        """format='both' writes both files and returns both paths."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        learn.fit(2)
        paths = learn.export_logs('history', format='both')
        written = {p.suffix for p in paths}
        assert '.json' in written and '.csv' in written
        assert (tmp_path / 'history.json').exists()
        assert (tmp_path / 'history.csv').exists()

    def test_no_metrics_raises_clear_error(self, tmp_path):
        """export_logs on a learner that has not trained raises an actionable error."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        with pytest.raises(Exception, match="No training metrics to export"):
            learn.export_logs('history')

    def test_unsupported_format_raises_value_error(self, tmp_path):
        """An unsupported format raises ValueError."""
        learn = synth_learner(n_trn=5, path=tmp_path)
        learn.fit(1)
        with pytest.raises(ValueError, match="Unsupported format"):
            learn.export_logs('history', format='xml')
