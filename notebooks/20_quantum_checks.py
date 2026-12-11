"""LA-HQNN-v2 stage 20 — circuit-level verification, recorded as results.

The unit tests assert these properties on toy configurations. This stage records
the same measurements on the actual twelve-qubit circuit for every topology, so
the claims in the paper are backed by numbers in the artifact set rather than by
"the tests pass":

1. gradient correctness  — analytic (backprop) vs central finite differences
2. entangling gradient   — ||d<Z>/d rzz|| must be nonzero, and must collapse to
                           zero when the measurement basis is not rotated
3. entanglement spread   — 12x12 lead-influence matrix |d<Z_i>/d angle_k|, which
                           shows whether the topology routes information the way
                           its edges claim
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lahqnn.config import environment  # noqa: E402
from lahqnn.harness import ensure_deps, write_json  # noqa: E402
from lahqnn.quantum_v2 import LeadQuantumLayer  # noqa: E402
from lahqnn.topology import build as build_topology  # noqa: E402
from lahqnn.topology import describe  # noqa: E402

CONFIG = {
    "stage": "20_quantum_checks",
    "depth": 2,
    "n_qubits": 12,
    "n_angles": 4,
    "seed": 0,
    "backend": "default.qubit",
    "fd_eps": 1e-2,
    "topologies": ["physiological", "ring", "linear", "random",
                   "degree_preserving_random", "full", "none"],
}
OUT = ROOT / "artifacts" / "runs" / "lahqnn-20"


def gradient_matrix(layer, angles):
    """J[i, k] = d mean_i <Z_i> / d angle_k, via autograd on the input angles."""
    a = angles.detach().clone().requires_grad_(True)
    out = layer(a)                      # (B, 12)
    J = torch.zeros(out.shape[-1], a.shape[1], dtype=torch.float64)
    for i in range(out.shape[-1]):
        g = torch.autograd.grad(out[:, i].sum(), a, retain_graph=True)[0]
        J[i] = g.double().mean(0)
    return J.numpy()


def per_layer_gradient_norms(layer, angles):
    """Max |d<Z>/d rzz| for each circuit layer, in order.

    RZZ is diagonal in the Z basis. Its phases reach <Z> only if something
    non-diagonal acts afterwards: either the next layer's RY, or the readout
    rotation. So without the rotation the *final* layer's entangling parameters
    always receive zero gradient, and at depth 1 that is every edge parameter.
    """
    a = angles.detach().clone().requires_grad_(True)
    g = torch.autograd.grad(layer(a).mean(), layer.rzz, allow_unused=True)[0]
    if g is None:
        return [0.0] * layer.depth
    return [float(g[i].abs().max()) for i in range(layer.depth)]


def check_layer(topology: str) -> dict:
    torch.manual_seed(CONFIG["seed"])
    layer = LeadQuantumLayer(depth=CONFIG["depth"], topology=topology,
                             share_edge_params=False, backend=CONFIG["backend"],
                             seed=CONFIG["seed"]).double()
    angles = (torch.randn(CONFIG["n_angles"], CONFIG["n_qubits"], dtype=torch.float64)
              * 1.5)

    # 1. gradient correctness against central finite differences
    a = angles.clone().requires_grad_(True)
    out = layer(a)
    loss = out.mean()
    # allow_unused: the "none" topology has no RZZ gate, so that parameter is
    # legitimately outside the graph and its gradient is exactly zero
    grad = torch.autograd.grad(loss, (a, layer.rot, layer.rzz), allow_unused=True)
    analytic = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                          for g, p in zip(grad, (a, layer.rot, layer.rzz))]).double()

    eps = CONFIG["fd_eps"]
    numeric = []
    for tensor, param in ((a, "angles"), (layer.rot, "rot"), (layer.rzz, "rzz")):
        flat_idx = list(np.ndindex(*tensor.shape))
        for idx in flat_idx:
            with torch.no_grad():
                tensor[idx] += eps
                plus = layer(angles if param != "angles" else a.detach()).mean().item()
                tensor[idx] -= 2 * eps
                minus = layer(angles if param != "angles" else a.detach()).mean().item()
                tensor[idx] += eps
            numeric.append((plus - minus) / (2 * eps))
    numeric = np.asarray(numeric)

    # 2. entangling gradient, with and without the basis rotation, plus the
    #    per-layer breakdown that shows *which* entangling parameters are dead
    g_rzz = layer.entangling_gradient_norm(angles)
    per_layer = per_layer_gradient_norms(layer, angles)
    unrotated = LeadQuantumLayer(depth=CONFIG["depth"], topology=topology,
                                 share_edge_params=False, backend=CONFIG["backend"],
                                 seed=CONFIG["seed"], basis_angle=0.0).double()
    unrotated.load_state_dict(layer.state_dict())
    g_rzz_unrotated = unrotated.entangling_gradient_norm(angles)
    per_layer_unrotated = per_layer_gradient_norms(unrotated, angles)

    # 3. lead-influence matrix
    J = gradient_matrix(layer, angles)
    offdiag = J.copy()
    np.fill_diagonal(offdiag, 0.0)
    edges = set(map(tuple, build_topology(topology))) if topology != "none" else set()

    return {
        **describe(topology),
        "gradient_check": {
            "analytic_norm": float(analytic.norm()),
            "finite_difference_norm": float(np.linalg.norm(numeric)),
            "max_abs_difference": float(np.abs(analytic.numpy() - numeric).max()),
            "relative_error": float(np.linalg.norm(analytic.numpy() - numeric)
                                    / (np.linalg.norm(numeric) + 1e-12)),
        },
        "entangling_gradient_norm": g_rzz,
        "entangling_gradient_norm_without_basis_rotation": g_rzz_unrotated,
        "entangling_gradient_per_layer": per_layer,
        "entangling_gradient_per_layer_without_basis_rotation": per_layer_unrotated,
        "entanglement_sensitivity": layer.entanglement_sensitivity(angles),
        "influence": {
            "matrix": J.tolist(),
            "mean_offdiagonal": float(np.abs(offdiag).mean()),
            "max_offdiagonal": float(np.abs(offdiag).max()),
            "edge_mean": float(np.mean([abs(J[j, i]) + abs(J[i, j])
                                        for (i, j) in edges])) if edges else 0.0,
        },
    }


def main():
    ensure_deps(("pennylane", "pennylane-lightning"))
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for topo in CONFIG["topologies"]:
        r = check_layer(topo)
        results[topo] = r
        print(f"{topo:26s} edges={r['n_edges']:2d} "
              f"grad_err={r['gradient_check']['relative_error']:.2e} "
              f"|d/drzz|={r['entangling_gradient_norm']:.3e} "
              f"per-layer={['%.1e' % v for v in r['entangling_gradient_per_layer']]} "
              f"(unrotated {['%.1e' % v for v in r['entangling_gradient_per_layer_without_basis_rotation']]}) "
              f"spread={r['influence']['edge_mean']:.3e}", flush=True)

    write_json(OUT / "quantum_checks.json", {
        "config": CONFIG, "environment": environment(),
        "protocol": "twelve-qubit lead register, depth 2, backprop gradients "
                    "against central finite differences (eps=1e-2); the "
                    "unrotated readout is the same circuit with basis_angle=0",
        "results": results,
    })
    print(json.dumps({k: results[k]["gradient_check"]["relative_error"]
                      for k in results}, indent=1))


if __name__ == "__main__":
    main()
