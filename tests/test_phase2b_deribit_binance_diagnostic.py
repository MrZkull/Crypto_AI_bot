import tempfile
import unittest
from pathlib import Path

import pandas as pd

import phase2b_deribit_binance_diagnostic as diag


class TestPhase2BSourceDiagnostic(unittest.TestCase):
    def test_deribit_symbol_mapping(self):
        self.assertEqual(diag.deribit_instrument("ETHUSDT"), "ETH_USDC-PERPETUAL")
        self.assertEqual(diag.deribit_instrument("TRUMPUSDT"), "TRUMP_USDC-PERPETUAL")

    def test_close_time_is_binance_style(self):
        open_time = 1_700_000_000_000
        self.assertEqual(
            diag.normalized_close_time(open_time),
            open_time + 15 * 60 * 1000 - 1,
        )

    def test_classify_candidate_signal_uses_candidate_thresholds(self):
        class FakeEnsemble:
            def predict_proba(self, X):
                return [[0.46, 0.10, 0.44]]

        model = {
            "best_features": ["x"],
            "ensemble": FakeEnsemble(),
            "label_map": {0: "BUY", 1: "NO_TRADE", 2: "SELL"},
            "recommended_threshold_buy": 0.40,
            "recommended_threshold_sell": 1.01,
        }
        result = diag.classify_signal(model, pd.Series({"x": 1.0}))
        self.assertEqual(result["signal"], "BUY")

    def test_candidate_package_metadata_records_expected_f08_sha(self):
        self.assertEqual(len(diag.LOCKED_F08_CANDIDATE_SHA), 64)
        self.assertEqual(
            diag.LOCKED_F08_CANDIDATE_REF,
            "phase2d-htf-removal-candidate-20260921",
        )

    def test_empty_invalid_deribit_rows_are_rejected(self):
        frame = pd.DataFrame(
            [
                {
                    "open_time": 1_000,
                    "close_time": 1_000 + diag.ENTRY_MS,
                    "open": 10,
                    "high": 11,
                    "low": 9,
                    "close": 10,
                    "volume": 100,
                    "taker_buy_base_vol": 50,
                }
            ]
        )
        out = diag.validate_ohlcv_frame(frame, diag.BINANCE_SOURCE)
        self.assertTrue(out.empty)


    def test_batch_classifier_matches_single_classifier(self):
        class FakeEnsemble:
            def predict_proba(self, X):
                vectors = {
                    1.0: [0.46, 0.10, 0.44],
                    2.0: [0.20, 0.60, 0.20],
                    3.0: [0.30, 0.40, 0.30],
                }
                return [vectors[float(row[0])] for row in X]

        model = {
            "best_features": ["x"],
            "ensemble": FakeEnsemble(),
            "label_map": {0: "BUY", 1: "SELL", 2: "NO_TRADE"},
            "recommended_threshold_buy": 0.40,
            "recommended_threshold_sell": 0.55,
        }
        frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        single = [diag.classify_signal(model, row) for _, row in frame.iterrows()]
        batch = diag.classify_signal_batch(model, frame)
        self.assertEqual([r["signal"] for r in single], [r["signal"] for r in batch])
        for a, b in zip(single, batch):
            self.assertAlmostEqual(a["p_buy"], b["p_buy"])
            self.assertAlmostEqual(a["p_sell"], b["p_sell"])
            self.assertAlmostEqual(a["p_no_trade"], b["p_no_trade"])


if __name__ == "__main__":
    unittest.main()
