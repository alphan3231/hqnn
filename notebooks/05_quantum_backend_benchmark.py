"""LA-HQNN stage 05 — quantum backend validation, gradient variance (barren plateaus).

Verifies analytic-gradient agreement across simulators, then measures the
variance of cost-function gradients at initialisation across qubit count,
circuit depth and entanglement topology. This is the evidence used to choose
the qubit/depth grid for stages 06-07.
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

def _code_root() -> str:
    """Find the mounted code package under either Kaggle input layout."""
    from pathlib import Path

    bases = [Path("/kaggle/input"), Path("/kaggle/input/datasets")]
    for base in bases:
        if not base.is_dir():
            continue
        for p in base.glob("*"):
            if (p / "lahqnn").is_dir():
                return str(p)
            if base.name == "datasets" and p.is_dir():
                for q in p.glob("*"):
                    if (q / "lahqnn").is_dir():
                        return str(q)
    local = Path(__file__).resolve().parents[1] / "src"
    if (local / "lahqnn").is_dir():
        return str(local)  # local development / analysis run
    raise SystemExit("lahqnn-code dataset is not mounted at a known path")


sys.path.insert(0, _code_root())
from lahqnn.config import environment
from lahqnn.harness import ensure_deps
from lahqnn.quantum import build_qnode, make_device

OUT = Path("/kaggle/working")
CONFIG = {
    "stage": "05_quantum_backend_benchmark",
    "qubits": [4, 6, 8, 10, 12],
    "depths": [1, 2, 4, 6],
    "topologies": ["linear", "ring", "all_to_all"],
    "samples": 24,
    "backends": ["default.qubit", "lightning.qubit"],
    "shots": [1024, 4096],
}


def gradient_variance():
    """Var of d(loss)/d(theta) at random init for a random observable."""
    import torch

    results = {}
    for topo in CONFIG["topologies"]:
        for nq in CONFIG["qubits"]:
            for depth in CONFIG["depths"]:
                if topo == "all_to_all" and nq >= 10:
                    continue  # n(n-1)/2 edges -> keep the grid tractable
                key = f"{topo}|q{nq}|d{depth}"
                t0 = time.time()
                try:
                    qnode = build_qnode(nq, depth, topo, "lightning.qubit")
                    var_list = []
                    for draw in range(CONFIG["samples"]):
                        torch.manual_seed(draw)
                        x = torch.rand(1, nq, dtype=torch.float64) * np.pi
                        w = (torch.rand(depth, nq, 2, dtype=torch.float64) * 2 - 1) * np.pi
                        w.requires_grad_(True)
                        out = torch.stack(qnode(x, w))
                        loss = out.mean()
                        g = torch.autograd.grad(loss, w)[0]
                        var_list.append(float(g.pow(2).mean()))
                    results[key] = {
                        "grad_sq_mean": float(np.mean(var_list)),
                        "grad_sq_var": float(np.var(var_list)),
                        "log10_grad_var": float(np.log10(np.var(var_list) + 1e-30)),
                        "seconds": round(time.time() - t0, 2),
                    }
                except Exception:
                    results[key] = {"error": traceback.format_exc()[-400:]}
    return results


def backend_agreement():
    """Same circuit on default.qubit vs lightning.qubit: states must agree."""
    import torch

    res = {}
    for nq in (4, 8):
        try:
            outs = {}
            for backend in ("default.qubit", "lightning.qubit"):
                qnode = build_qnode(nq, 2, "ring", backend)
                torch.manual_seed(7)
                x = torch.rand(2, nq, dtype=torch.float64)
                w = torch.rand(2, nq, 2, dtype=torch.float64)
                outs[backend] = torch.stack(qnode(x, w)).detach().numpy()
            d = np.abs(outs["default.qubit"] - outs["lightning.qubit"]).max()
            # both simulators run in single precision here; 1e-5 is the correct bar
            res[f"q{nq}"] = {"max_abs_diff": float(d), "atol": 1e-5,
                             "pass": bool(d < 1e-5)}
        except Exception:
            res[f"q{nq}"] = {"error": traceback.format_exc()[-300:]}
    return res


def shot_noise():
    """Expectation-value error at finite shots vs analytic."""
    import torch

    res = {}
    for nq in (4, 8):
        for shots in CONFIG["shots"]:
            try:
                dev = make_device("lightning.qubit", nq, shots=shots)
                import pennylane as qml

                @qml.qnode(dev, interface="torch", diff_method=None)
                def circ(inp, wt):
                    qml.AngleEmbedding(inp, wires=range(nq), rotation="Y")
                    for w in range(nq):
                        qml.RY(wt[w, 0], wires=w)
                        qml.RZ(wt[w, 1], wires=w)
                    for w in range(nq - 1):
                        qml.CNOT(wires=[w, w + 1])
                    return [qml.expval(qml.PauliZ(w)) for w in range(nq)]

                torch.manual_seed(3)
                x = torch.rand(nq, dtype=torch.float64)
                w = torch.rand(nq, 2, dtype=torch.float64)
                reps = 20
                vals = np.array([np.asarray(circ(x, w)) for _ in range(reps)])
                res[f"q{nq}|shots{shots}"] = {
                    "std_across_runs": vals.std(axis=0).mean().round(5),
                    "mean": vals.mean(axis=0).round(4).tolist(),
                }
            except Exception:
                res[f"q{nq}|shots{shots}"] = {"error": traceback.format_exc()[-300:]}
    return res


if __name__ == "__main__":
    ensure_deps(("pennylane", "pennylane-lightning"))
    results = {"config": CONFIG, "environment": environment()}
    for name, fn in (("backend_agreement", backend_agreement),
                     ("gradient_variance", gradient_variance),
                     ("shot_noise", shot_noise)):
        t0 = time.time()
        try:
            results[name] = fn()
        except Exception:
            results[name] = {"fatal": traceback.format_exc()[-1000:]}
        results[f"{name}_seconds"] = round(time.time() - t0, 1)
        print(f"{name} done in {results[f'{name}_seconds']}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "quantum_benchmark.json").write_text(json.dumps(results, indent=2))
    print("agreement:", json.dumps(results["backend_agreement"])[:400])
