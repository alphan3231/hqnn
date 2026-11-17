"""Smoke tests for the experiment-stage code paths, on synthetic data.

These run the same functions the Kaggle stages call, so a shape/dtype/device bug
is caught locally instead of consuming a GPU slot.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lahqnn import preprocess as pp  # noqa: E402


def tiny_arrays(n=24, d=16, leads=12, length=1000):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, leads, length)).astype(np.float32)
    y = (rng.random((n, 5)) > 0.5).astype(np.float32)
    y[:, 0] = 1.0
    y[:, 1] = 0.0
    h = rng.normal(size=(n, d)).astype(np.float32)
    return X, y, h


class TestFrozenSweepPath(unittest.TestCase):
    def test_quantum_head_grid_runs_and_aggregates(self):
        from lahqnn.quantum import QuantumHead
        from lahqnn.sweep import run_head_grid

        _, y, h = tiny_arrays()
        splits = {"train": (h[:14], y[:14]), "val": (h[14:19], y[14:19]),
                  "test": (h[19:], y[19:])}
        res = run_head_grid(
            lambda cfg: QuantumHead(16, 5, 4, 1, "ring", "default.qubit"),
            splits, [{"n_qubits": 4, "depth": 1, "topo": "ring"}],
            seeds=(0,), epochs=1, batch_size=8, patience=3, device="cpu",
            log=lambda *a, **k: None,
        )
        self.assertEqual(len(res), 1)
        self.assertEqual(res["n_qubits4_depth1_toporing"]["macro_auc_test"]["macro_auc"]["n"], 1)


class TestMissingLeadPath(unittest.TestCase):
    def test_masked_features_have_expected_shape(self):
        from lahqnn.models import LAHQNN

        X, _, _ = tiny_arrays(n=6)
        m = LAHQNN(encoder="cnn", d=16, head="classical", n_qubits=4)
        m.freeze_encoder()
        mask = np.zeros(12, np.float32)
        mask[[1, 6]] = 1.0
        m_t = torch.from_numpy(mask).view(1, 12, 1)
        with torch.no_grad():
            h = m.features(torch.from_numpy(X) * m_t)
        self.assertEqual(tuple(h.shape), (6, 16))


class TestNoisePath(unittest.TestCase):
    def test_injected_artifacts_change_signal_but_stay_finite(self):
        X, _, _ = tiny_arrays(n=4)
        base = pp.clean(X)
        for kind, level in (("baseline_wander", 0.3), ("powerline_50", 0.15),
                            ("gaussian_snr_db", 10.0), ("emg", 0.15)):
            rng = np.random.default_rng(0)
            if kind == "baseline_wander":
                out = pp.add_baseline_wander(base, level, rng)
            elif kind == "powerline_50":
                out = pp.add_powerline(base, level, 50.0, rng)
            elif kind == "gaussian_snr_db":
                out = pp.add_gaussian(base, level, rng)
            else:
                out = pp.add_emg(base, level, rng)
            self.assertEqual(out.shape, base.shape)
            self.assertTrue(np.isfinite(out).all())
            self.assertGreater(np.abs(out - base).mean(), 0.0)


class TestJointTrainingPath(unittest.TestCase):
    def test_lahqnn_trains_end_to_end(self):
        from lahqnn.models import LAHQNN
        from lahqnn.train import ECGDataset, train_model

        X, y, _ = tiny_arrays(n=16)
        m = LAHQNN(encoder="cnn", d=16, head="quantum", n_qubits=4, depth=1,
                   backend="default.qubit")
        m, out = train_model(m, ECGDataset(X[:10], y[:10]), ECGDataset(X[10:13], y[10:13]),
                             ECGDataset(X[13:], y[13:]), epochs=1, batch_size=4,
                             patience=3, device="cpu", num_workers=0, amp=False,
                             log=lambda *a, **k: None)
        self.assertIn("test", out)
        self.assertEqual(out["test_predictions"].shape, (3, 5))


class TestAblationPath(unittest.TestCase):
    def test_graph_topology_variants_build(self):
        from lahqnn.models import LAHQNN

        for topo in ("none", "anatomical", "full"):
            m = LAHQNN(encoder="cnn", d=16, topo_graph=topo, head="classical", n_qubits=4)
            x = torch.randn(2, 12, 1000)
            self.assertEqual(tuple(m(x).shape), (2, 5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
