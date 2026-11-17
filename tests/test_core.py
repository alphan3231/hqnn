"""Requirement-driven tests for the LA-HQNN library.

Covers: preprocessing contract, feature extraction, lead-graph construction,
label aggregation and fold splitting, metrics, quantum-circuit semantics and
gradient flow, readout shape contract, and cache-manifest guards.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lahqnn import LEADS, SUPERCLASSES  # noqa: E402
from lahqnn import preprocess as pp  # noqa: E402
from lahqnn.features import extract, names  # noqa: E402
from lahqnn.metrics import aggregate_seeds, evaluate  # noqa: E402


class TestPreprocessing(unittest.TestCase):
    def test_clean_removes_nan_and_standardises_each_lead(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4, 12, 1000)).astype(np.float32)
        x[0, 0, :10] = np.nan
        y = pp.clean(x)
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(np.isnan(y).any())
        self.assertTrue(np.allclose(y.mean(axis=-1), 0.0, atol=1e-4))
        self.assertTrue(np.allclose(y.std(axis=-1), 1.0, atol=1e-3))

    def test_bandpass_rejects_dc_offset(self):
        t = np.arange(1000) / 100.0
        x = np.tile((5.0 + 0.3 * np.sin(2 * np.pi * 5 * t)).astype(np.float32),
                    (1, 12, 1))
        y = pp.bandpass(x)
        self.assertLess(abs(y.mean()), 0.05)

    def test_gaussian_noise_hits_target_snr(self):
        rng = np.random.default_rng(1)
        x = np.sin(2 * np.pi * 5 * np.arange(1000) / 100.0)[None, None, :].repeat(
            12, 1).repeat(64, 0).astype(np.float32)
        y = pp.add_gaussian(x, 10.0, rng)
        noise = y - x
        snr = 10 * np.log10(np.mean(x**2) / np.mean(noise**2))
        self.assertAlmostEqual(float(snr), 10.0, delta=1.5)

    def test_lead_masking_zeroes_selected_leads_only(self):
        x = np.ones((2, 12, 10), np.float32)
        keep = np.zeros(12, np.float32)
        keep[LEADS.index("II")] = 1.0
        y = pp.mask_leads(x, keep)
        self.assertTrue((y[:, LEADS.index("II")] == 1).all())
        self.assertTrue((y[:, [i for i in range(12) if i != 1]] == 0).all())


class TestFeatures(unittest.TestCase):
    def test_shape_is_21_features_per_lead(self):
        x = np.random.default_rng(0).normal(size=(3, 12, 1000)).astype(np.float32)
        f = extract(x)
        self.assertEqual(f.shape, (3, 252))
        self.assertEqual(len(names()), 252)
        self.assertTrue(np.isfinite(f).all())

    def test_constant_and_flat_leads_stay_finite(self):
        x = np.zeros((2, 12, 1000), np.float32)
        x[1, 3] = 1.0  # perfectly constant, non-zero
        f = extract(x)
        self.assertTrue(np.isfinite(f).all(), "features must never emit NaN/inf")

    def test_deterministic(self):
        x = np.random.default_rng(2).normal(size=(2, 12, 1000)).astype(np.float32)
        self.assertTrue(np.array_equal(extract(x), extract(x)))


class TestLeadGraph(unittest.TestCase):
    def test_adjacency_is_symmetric_with_self_loops(self):
        from lahqnn.graph import adjacency

        a = adjacency("anatomical")
        self.assertTrue((a == a.T).all())
        self.assertTrue((np.diag(a) == 1).all())
        self.assertEqual(a.shape, (12, 12))

    def test_adjacency_variants(self):
        from lahqnn.graph import adjacency

        self.assertTrue(np.array_equal(adjacency("none"), np.eye(12)))
        self.assertTrue((adjacency("full") == 1).all())

    def test_anatomical_edges_resolve_to_known_leads(self):
        from lahqnn import LEAD_EDGES

        for u, v in LEAD_EDGES:
            self.assertIn(u, LEADS)
            self.assertIn(v, LEADS)
            self.assertNotEqual(u, v)


class TestLabelsAndSplits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "records100").mkdir()
        import pandas as pd

        rows = [{"ecg_id": 1, "patient_id": 100, "strat_fold": 1,
                 "filename_lr": "records100/a", "scp_codes": "{'NORM': 100.0}"},
                {"ecg_id": 2, "patient_id": 101, "strat_fold": 9,
                 "filename_lr": "records100/b", "scp_codes": "{'IMI': 90.0}"},
                {"ecg_id": 3, "patient_id": 102, "strat_fold": 10,
                 "filename_lr": "records100/c", "scp_codes": "{'SR': 100.0}"}]
        pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
        pd.DataFrame([
            {"statement": "NORM", "diagnostic": 1, "diagnostic_class": "NORM"},
            {"statement": "IMI", "diagnostic": 1, "diagnostic_class": "MI"},
            {"statement": "SR", "diagnostic": 0, "diagnostic_class": np.nan},
        ]).to_csv(root / "scp_statements.csv", index=False)
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_superclass_aggregation_and_folds(self):
        from lahqnn.data import load_metadata, split_arrays

        meta = load_metadata(self.root)
        self.assertEqual(int(meta.loc[1, "NORM"]), 1)
        self.assertEqual(int(meta.loc[2, "MI"]), 1)
        self.assertEqual(int(meta.loc[3, SUPERCLASSES].sum()), 0)  # non-diagnostic only
        masks, y = split_arrays(meta)
        self.assertEqual(masks["train"].tolist(), [True, False, False])
        self.assertEqual(masks["val"].tolist(), [False, True, False])
        self.assertEqual(masks["test"].tolist(), [False, False, True])
        self.assertEqual(y.shape, (3, 5))

    def test_sanity_check_detects_patient_leakage(self):
        import pandas as pd

        from lahqnn.data import sanity_check

        meta = pd.DataFrame({
            "patient_id": [1, 1], "strat_fold": [1, 2],
            **{c: [1, 0] for c in SUPERCLASSES},
        })
        meta["path"] = ["/nope", "/nope"]
        checks = sanity_check(meta)
        self.assertEqual(checks["patient_fold_overlap"], 1)


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        y = np.eye(5)[[0, 1, 2, 3, 4, 0, 1]]
        m = evaluate(y, y * 0.9 + 0.05)
        self.assertAlmostEqual(m["macro_auc"], 1.0, places=6)
        self.assertAlmostEqual(m["macro_f1"], 1.0, places=6)

    def test_absent_class_is_reported_not_crashing(self):
        y = np.zeros((6, 5))
        y[:3, 0] = 1
        p = np.random.default_rng(0).random((6, 5))
        m = evaluate(y, p)
        self.assertTrue(np.isnan(m["per_class_auc"]["MI"]))
        self.assertFalse(np.isnan(m["macro_auc"]))

    def test_aggregate_seeds(self):
        agg = aggregate_seeds([{"macro_auc": 0.9}, {"macro_auc": 0.8},
                               {"macro_auc": 0.85}])
        self.assertAlmostEqual(agg["macro_auc"]["mean"], 0.85)
        self.assertEqual(agg["macro_auc"]["n"], 3)


class TestQuantumReadout(unittest.TestCase):
    """Circuit semantics and gradient flow (run on the CPU simulator)."""

    def test_qubit_outcomes_match_analytic_rotations(self):
        import torch

        from lahqnn.quantum import build_qnode

        nq = 2
        qnode = build_qnode(nq, 1, "linear", "lightning.qubit")
        x = torch.zeros(1, nq, dtype=torch.float64)
        w = torch.zeros(1, nq, 2, dtype=torch.float64)
        out = torch.stack(qnode(x, w))
        # zero angles -> state |0..0> -> every Z expectation is +1
        self.assertTrue(np.allclose(out.detach().numpy(), np.ones(nq), atol=1e-8))

    def test_gradient_is_nonzero_and_finite(self):
        import torch

        from lahqnn.quantum import build_qnode

        qnode = build_qnode(4, 2, "ring", "lightning.qubit")
        x = torch.rand(2, 4, dtype=torch.float64)
        w = torch.rand(2, 4, 2, dtype=torch.float64, requires_grad=True)
        out = torch.stack(qnode(x, w))
        g = torch.autograd.grad(out.sum(), w)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.abs().sum()), 0.0)

    def test_backends_agree_numerically(self):
        import torch

        import pennylane as qml

        from lahqnn.quantum import build_qnode

        try:
            qml.device("lightning.qubit", wires=4)
        except Exception:
            self.skipTest("lightning.qubit is not installed on this platform")
        outs = []
        for backend in ("default.qubit", "lightning.qubit"):
            q = build_qnode(4, 2, "ring", backend)
            # a fresh seed per backend keeps the parameters identical
            torch.manual_seed(5)
            x = torch.rand(2, 4, dtype=torch.float64)
            w = torch.rand(2, 4, 2, dtype=torch.float64)
            outs.append(torch.stack(q(x, w)).detach().numpy())
        self.assertLess(np.abs(outs[0] - outs[1]).max(), 1e-8)

    def test_topology_changes_the_state(self):
        import torch

        from lahqnn.quantum import build_qnode

        torch.manual_seed(0)
        x, w = torch.rand(1, 4), torch.rand(2, 4, 2)
        vals = {}
        for topo in ("linear", "ring", "all_to_all"):
            vals[topo] = torch.stack(build_qnode(4, 2, topo)(x, w)).detach().numpy()
        self.assertFalse(np.allclose(vals["linear"], vals["all_to_all"]))
        self.assertFalse(np.allclose(vals["linear"], vals["ring"]))


class TestModelContract(unittest.TestCase):
    def test_lahqnn_forward_shapes_and_feature_swap(self):
        import torch

        from lahqnn.models import LAHQNN

        m = LAHQNN(encoder="cnn", d=32, head="quantum", n_qubits=4, depth=1)
        x = torch.randn(3, 12, 1000)
        logits = m(x)
        self.assertEqual(tuple(logits.shape), (3, 5))
        h = m.features(x)
        self.assertEqual(tuple(h.shape), (3, 32))
        m.freeze_encoder()
        self.assertFalse(m.lead_encoder.encoder.body[0].net[0].weight.requires_grad)
        m.attach_head("classical", n_qubits=4)
        self.assertEqual(tuple(m.head(h).shape), (3, 5))

    def test_multilead_baseline_shapes(self):
        import torch

        from lahqnn.models import MultiLeadClassifier

        m = MultiLeadClassifier(encoder="resnet", d=32)
        self.assertEqual(tuple(m(torch.randn(2, 12, 1000)).shape), (2, 5))


class TestManifestGuards(unittest.TestCase):
    def test_manifest_requires_provenance_fields(self):
        from lahqnn.artifacts import make_manifest

        with self.assertRaises(ValueError):
            make_manifest(seed=0)
        m = make_manifest(dataset_version="1.0.3", split="folds-1-8/9/10", seed=0,
                          feature_dim=96, preprocessing="bp0.5-40+z")
        self.assertIn("created", m)

    def test_manifest_mismatch_is_detected(self):
        from lahqnn.artifacts import make_manifest, manifest_matches, write_manifest

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            write_manifest(p, make_manifest(dataset_version="1.0.3", split="x",
                                            seed=0, feature_dim=96,
                                            preprocessing="p"))
            self.assertTrue(manifest_matches(p, {"dataset_version": "1.0.3"}))
            self.assertFalse(manifest_matches(p, {"dataset_version": "1.0.2"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestTrainingIntegration(unittest.TestCase):
    """End-to-end smoke tests: the loop must run, learn nothing, and report metrics."""

    def _tiny(self, n=32, d=8):
        import numpy as np

        rng = np.random.default_rng(0)
        X = rng.normal(size=(n, d)).astype("float32")
        y = (rng.random((n, 5)) > 0.5).astype("float32")
        y[:, 0] = 1.0  # guarantee both classes per column are not degenerate everywhere
        return X, y

    def test_train_model_reports_val_and_test(self):
        from lahqnn.train import ArrayDataset, train_model

        from lahqnn.quantum import ClassicalHead

        X, y = self._tiny()
        head = ClassicalHead(8, 5, 4)
        _, out = train_model(head, ArrayDataset(X[:20], y[:20]),
                             ArrayDataset(X[20:26], y[20:26]),
                             ArrayDataset(X[26:], y[26:]),
                             epochs=2, batch_size=8, patience=5, device="cpu",
                             num_workers=0, amp=False, log=lambda *a, **k: None)
        for key in ("val", "test", "history", "best_val_auc", "test_predictions"):
            self.assertIn(key, out)
        self.assertEqual(out["test_predictions"].shape, (6, 5))
        self.assertTrue(0.0 <= out["test"]["macro_auc"] <= 1.0)

    def test_run_head_grid_aggregates_across_seeds(self):
        from lahqnn.quantum import ClassicalHead
        from lahqnn.sweep import run_head_grid

        X, y = self._tiny()
        splits = {"train": (X[:20], y[:20]), "val": (X[20:26], y[20:26]),
                  "test": (X[26:], y[26:])}
        res = run_head_grid(lambda cfg: ClassicalHead(8, 5, 4), splits,
                            [{"n_qubits": 4}], seeds=(0, 1), epochs=1,
                            batch_size=8, patience=5, device="cpu",
                            log=lambda *a, **k: None)
        self.assertEqual(list(res), ["n_qubits4"])
        agg = res["n_qubits4"]["macro_auc_test"]["macro_auc"]
        self.assertEqual(agg["n"], 2)
        self.assertEqual(len(agg["values"]), 2)


class TestSplitIndices(unittest.TestCase):
    def test_official_folds_map_to_splits(self):
        import pandas as pd

        from lahqnn.harness import split_indices

        meta = pd.DataFrame({"strat_fold": [1, 8, 9, 10]})
        idx = split_indices(meta)
        self.assertEqual(idx["train"].tolist(), [0, 1])
        self.assertEqual(idx["val"].tolist(), [2])
        self.assertEqual(idx["test"].tolist(), [3])
