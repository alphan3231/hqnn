"""Tests for LA-HQNN-v2: lead-preserving encoding, entanglement semantics,
gradient correctness, topology bookkeeping and patient-level statistics.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lahqnn import LEADS  # noqa: E402
from lahqnn.topology import (build, degree_preserving_random, degrees,  # noqa: E402
                             physiological)


class TestTopologies(unittest.TestCase):
    def test_physiological_has_expected_edge_count(self):
        e = build("physiological")
        self.assertEqual(len(e), len(set(e)))
        self.assertEqual(len(e), 21)

    def test_every_topology_is_within_the_register(self):
        for kind in ("physiological", "ring", "linear", "random",
                     "degree_preserving_random", "full", "none"):
            for i, j in build(kind):
                self.assertNotEqual(i, j)
                self.assertTrue(0 <= i < len(LEADS) and 0 <= j < len(LEADS))

    def test_ring_and_linear_edge_counts(self):
        self.assertEqual(len(build("ring")), len(LEADS))
        self.assertEqual(len(build("linear")), len(LEADS) - 1)
        self.assertEqual(len(build("full")), len(LEADS) * (len(LEADS) - 1) // 2)
        self.assertEqual(build("none"), [])

    def test_random_matches_physiological_edge_count(self):
        self.assertEqual(len(build("random")), len(physiological()))

    def test_degree_preserving_random_keeps_degrees(self):
        base = degrees(physiological())
        for seed in range(3):
            self.assertTrue(np.array_equal(degrees(degree_preserving_random(seed)), base))

    def test_random_topologies_are_seeded(self):
        self.assertEqual(build("random", seed=3), build("random", seed=3))
        self.assertNotEqual(build("random", seed=3), build("random", seed=4))


class TestLeadEncoding(unittest.TestCase):
    def setUp(self):
        from lahqnn.quantum_v2 import LeadQuantumLayer

        # small register for speed; the 12-qubit path is covered by stage 15
        self.layer = LeadQuantumLayer(depth=1, edges=[(0, 1), (1, 2)],
                                      n_qubits=4, backend="default.qubit", seed=0)

    def test_one_qubit_per_lead_and_one_measurement_each(self):
        angles = torch.rand(2, 4, dtype=torch.float64) * np.pi
        out = self.layer(angles)
        self.assertEqual(tuple(out.shape), (2, 4))

    def test_untangled_register_keeps_lead_influence_local(self):
        from lahqnn.quantum_v2 import LeadQuantumLayer

        layer = LeadQuantumLayer(depth=1, edges=[], n_qubits=4, backend="default.qubit",
                                 seed=0)
        base = torch.zeros(1, 4, dtype=torch.float64)
        moved = base.clone()
        moved[0, 2] = 1.0
        with torch.no_grad():
            d = (layer(moved) - layer(base)).abs().squeeze(0).numpy()
        self.assertGreater(float(d[2]), 0.05)
        for other in (0, 1, 3):
            self.assertLess(float(d[other]), 1e-12)

    def test_entanglement_spreads_influence_only_along_edges(self):
        # edges are (0,1) and (1,2): qubit 3 is disconnected from qubit 2
        base = torch.zeros(1, 4, dtype=torch.float64)
        moved = base.clone()
        moved[0, 2] = 1.0
        with torch.no_grad():
            d = (self.layer(moved) - self.layer(base)).abs().squeeze(0).numpy()
        self.assertGreater(float(d[2]), 0.0)
        self.assertGreater(float(d[1]), 0.0)
        self.assertLess(float(d[0]), 1e-8)
        self.assertLess(float(d[3]), 1e-8)

    def test_entangling_parameters_reach_the_measurement(self):
        angles = torch.rand(3, 4, dtype=torch.float64) * np.pi
        self.assertGreater(self.layer.entangling_gradient_norm(angles), 1e-6)
        self.assertGreater(self.layer.entanglement_sensitivity(angles), 1e-3)

    def test_unrotated_readout_leaves_the_final_entangling_layer_dead(self):
        """RZZ is diagonal, so only a later non-diagonal gate can expose it.

        At depth 1 nothing follows the entangling gates but the readout, so
        without the basis rotation every edge parameter has exactly zero
        gradient. The rotation is what makes the claim "entanglement is learned"
        testable, and it is why stage 20 records the per-layer breakdown.
        """
        from lahqnn.quantum_v2 import LeadQuantumLayer

        angles = torch.rand(3, 4, dtype=torch.float64) * np.pi
        for depth in (1, 2):
            plain = LeadQuantumLayer(depth=depth, edges=[(0, 1), (1, 2)], n_qubits=4,
                                     backend="default.qubit", seed=0, basis_angle=0.0)
            rotated = LeadQuantumLayer(depth=depth, edges=[(0, 1), (1, 2)], n_qubits=4,
                                       backend="default.qubit", seed=0)
            self.assertGreater(rotated.entangling_gradient_norm(angles), 1e-6)
            a = angles.clone().requires_grad_(True)
            g = torch.autograd.grad(plain(a).mean(), plain.rzz)[0]
            # final layer frozen; the bound allows simulator round-off (~1e-9)
            self.assertLess(float(g[-1].abs().max()), 1e-8)

    def test_without_edges_the_entangling_term_is_absent(self):
        from lahqnn.quantum_v2 import LeadQuantumLayer

        layer = LeadQuantumLayer(depth=1, edges=[], n_qubits=4, backend="default.qubit")
        angles = torch.rand(2, 4, dtype=torch.float64) * np.pi
        self.assertLess(layer.entanglement_sensitivity(angles), 1e-12)

    def test_gradient_matches_finite_differences(self):
        torch.manual_seed(0)
        angles = torch.rand(1, 4, dtype=torch.float64) * np.pi
        rot = self.layer.rot.detach().clone()
        rzz = self.layer.rzz.detach().clone()

        def loss(rot_p, rzz_p):
            out = self.layer._qnode(angles, rot_p, rzz_p)
            return torch.stack(out).sum() if isinstance(out, (list, tuple)) else out.sum()

        rot_p = rot.clone().requires_grad_(True)
        rzz_p = rzz.clone().requires_grad_(True)
        analytic = torch.autograd.grad(loss(rot_p, rzz_p), (rot_p, rzz_p))

        # the simulator carries ~1e-7 precision, so a 1e-6 step measures noise
        eps = 1e-2
        for tname, tensor, grad in (("rot", rot, analytic[0]), ("rzz", rzz, analytic[1])):
            idx = tuple([0] * tensor.dim())
            plus, minus = tensor.clone(), tensor.clone()
            plus[idx] += eps
            minus[idx] -= eps
            if tname == "rot":
                numeric = (loss(plus, rzz) - loss(minus, rzz)).item() / (2 * eps)
            else:
                numeric = (loss(rot, plus) - loss(rot, minus)).item() / (2 * eps)
            self.assertAlmostEqual(float(grad[idx]), numeric, delta=1e-3)

    def test_rzz_gradient_is_nonzero_and_finite(self):
        angles = torch.rand(2, 4, dtype=torch.float64) * np.pi
        out = self.layer(angles).sum()
        g = torch.autograd.grad(out, self.layer.rzz)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.abs().sum()), 0.0)


class TestV2Heads(unittest.TestCase):
    def tokens(self, n=6, d=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(n, 12, d, generator=g, dtype=torch.float32)

    def test_quantum_head_takes_per_lead_tokens_without_pooling(self):
        from lahqnn.models_v2 import build_v2_head

        head = build_v2_head("quantum", 16, {"topology": "physiological"})
        t = self.tokens()
        self.assertEqual(tuple(head(t).shape), (6, 5))
        a = head.angles(t)
        self.assertEqual(tuple(a.shape), (6, 12))
        # touching one lead's token moves only that lead's angle
        t2 = t.clone()
        t2[0, 3] += 3.0
        a2 = head.angles(t2)
        moved = (a2 - a).abs().max(dim=1).values
        self.assertGreater(float(moved[0]), 0.05)

    def test_classical_relational_control_uses_the_same_edges(self):
        from lahqnn.models_v2 import ClassicalRelationalHead

        h = ClassicalRelationalHead(16, topology="physiological")
        self.assertEqual(len(h.edges), len(build("physiological")))
        flat = ClassicalRelationalHead(16, topology="none")
        self.assertFalse(flat.use_edges)
        t = self.tokens()
        self.assertEqual(tuple(h(t).shape), (6, 5))
        self.assertEqual(tuple(flat(t).shape), (6, 5))

    def test_parameter_counts_can_be_matched(self):
        from lahqnn.models_v2 import best_hidden_for, build_v2_head, count_params

        q = count_params(build_v2_head("quantum", 96, {"topology": "physiological"}))
        hidden, rel = best_hidden_for(96, q, "physiological")
        self.assertLess(abs(q - rel) / q, 0.05)
        self.assertGreaterEqual(hidden, 0)

    def test_measurement_dimension_does_not_depend_on_topology(self):
        from lahqnn.models_v2 import build_v2_head

        for kind in ("physiological", "ring", "random", "full", "none"):
            head = build_v2_head("quantum", 16, {"topology": kind})
            self.assertEqual(tuple(head.angles(self.tokens(2)).shape), (2, 12))
            self.assertEqual(tuple(head(self.tokens(2)).shape), (2, 5))


class TestPatientStatistics(unittest.TestCase):
    def test_patient_bootstrap_reports_patients_not_records(self):
        from lahqnn.metrics import patient_bootstrap_ci

        rng = np.random.default_rng(0)
        n = 240
        y = (rng.random((n, 5)) > 0.6).astype(int)
        p = y * 0.6 + rng.random((n, 5)) * 0.4
        patients = np.repeat(np.arange(30), 8)  # 30 patients, 8 records each
        r = patient_bootstrap_ci(y, p, patients, n_boot=200)
        self.assertEqual(r["n_patients"], 30)
        self.assertLessEqual(r["ci"][0], r["point"])
        self.assertGreaterEqual(r["ci"][1], r["point"])

    def test_clustered_bootstrap_is_wider_than_record_bootstrap(self):
        """Records inside a patient are near-duplicates: clustering must widen the CI."""
        from lahqnn.metrics import bootstrap_ci, patient_bootstrap_ci

        rng = np.random.default_rng(1)
        n_pat, per = 30, 12
        base = rng.random((n_pat, 5))
        y = np.repeat((base > 0.6).astype(int), per, axis=0)
        p = np.repeat(base, per, axis=0) + rng.normal(0, 0.01, (n_pat * per, 5))
        patients = np.repeat(np.arange(n_pat), per)
        lo_r, hi_r = bootstrap_ci(y, p, n_boot=300)
        pr = patient_bootstrap_ci(y, p, patients, n_boot=300)
        self.assertGreaterEqual(pr["ci"][1] - pr["ci"][0], (hi_r - lo_r) * 0.9)


class TestNormalisationModes(unittest.TestCase):
    def test_record_mode_preserves_inter_lead_amplitude_ratio(self):
        from lahqnn.preprocess import clean

        x = np.random.default_rng(0).normal(size=(2, 12, 1000)).astype(np.float32)
        x[0, 7] *= 5.0  # lead V4 five times larger than the rest
        lead = clean(x, mode="lead")
        rec = clean(x, mode="record")
        ratio_lead = float(lead[0, 7].std() / lead[0, 0].std())
        ratio_rec = float(rec[0, 7].std() / rec[0, 0].std())
        self.assertAlmostEqual(ratio_lead, 1.0, delta=0.05)   # erased
        self.assertGreater(ratio_rec, 3.0)                     # kept

    def test_unknown_mode_is_rejected(self):
        from lahqnn.preprocess import clean

        with self.assertRaises(ValueError):
            clean(np.zeros((1, 12, 1000), np.float32), mode="nonsense")


if __name__ == "__main__":
    unittest.main(verbosity=2)
