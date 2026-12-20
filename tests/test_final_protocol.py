"""Regression checks for the final reporting and empirical protocol."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import realdata
import reproduce


class FinalProtocolTest(unittest.TestCase):
    def test_timestamp_only_features(self):
        self.assertEqual(realdata.feature_set(False, False, False, False), realdata.FEATURES[:8])
        times = np.arange(100, dtype=float) * 120
        missing = np.full(100, np.nan)
        a = realdata.chain_features(times, np.full(100, 'unknown'), missing, 120)
        b = realdata.chain_features(times, np.full(100, 'qubic'), missing, 120, stale=np.ones(100))
        np.testing.assert_array_equal(a.iloc[:, :8], b.iloc[:, :8])

    def test_flagged_count(self):
        flags = np.array([True, False, True])
        row = realdata._scope_row('example', 'scope', np.ones(3, dtype=bool), flags,
                                 np.zeros(3), np.arange(3))
        self.assertEqual(row['flagged_blocks'], 2)
        self.assertAlmostEqual(row['share_flagged'], 2 / 3)

    def test_optional_sources_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'kit').mkdir()
            with self.assertRaises(ValueError):
                realdata.import_sources(root, official=True)

    def test_protocol_keys_do_not_collide(self):
        rows = pd.DataFrame([{'file': 'xmr_qubic2025.csv', 'scope': 'test', 'real': True,
                              'detected': True, 'delay_blocks': 1, 'share_flagged': 0.1,
                              'detector': 'test', 'protocol': protocol}
                             for protocol in ('retrospective', 'timestamp_only')])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'csv').mkdir()
            rows.to_csv(root / 'csv' / 'real_summary_review.csv', index=False)
            with patch.object(reproduce, 'ROOT', root):
                self.assertEqual(len(reproduce._real_results('review')), 2)
