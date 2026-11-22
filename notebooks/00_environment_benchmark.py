"""LA-HQNN stage 00 — environment + backend benchmark (Kaggle).

Measures classical and quantum-simulation throughput so later stages can pick
backends from evidence rather than habit. Writes `benchmark.json`.
"""
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

WORK = Path("/kaggle/working")
RESULTS = {}


def log(*a, **k):
    k.setdefault("flush", True)
    print(*a, **k)


def pip_install(pkgs, timeout=900):
    log("pip install:", " ".join(pkgs), flush=True)
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                            "--no-cache-dir", "--only-binary=:all:", *pkgs],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"pip TIMEOUT after {timeout}s for {pkgs}", flush=True)
        return False
    if r.returncode != 0:
        log("pip failed; stderr tail:", r.stderr[-800:], flush=True)
        return False
    log("pip ok:", " ".join(pkgs), flush=True)
    return True


def environment():
    import platform

    env = {"python": sys.version.split()[0],
           "platform": platform.platform(), "cpu_count": os.cpu_count()}
    try:
        env["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:
        pass
    env["cuda_visible"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.is_available()
        env["cuda_version"] = torch.version.cuda
        if env["cuda"]:
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_count"] = torch.cuda.device_count()
            env["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except Exception as e:
        env["torch_error"] = repr(e)
    for mod in ("numpy", "scipy", "sklearn", "pandas", "wfdb", "pennylane", "qiskit"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:
            env[mod] = None
    return env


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
from lahqnn.models import LAHQNN


def benchmark_torch():
    import torch

    out = {}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for enc in ("cnn", "resnet"):
        for dev in devices:
            try:
                model = LAHQNN(encoder=enc, d=64, head="classical", n_qubits=6).to(dev)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                x = torch.randn(32, 12, 1000, device=dev)
                y = torch.rand(32, 5, device=dev)
                crit = torch.nn.BCEWithLogitsLoss()
                # warmup
                for _ in range(2):
                    opt.zero_grad(); crit(model(x), y).backward(); opt.step()
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                n = 5
                for _ in range(n):
                    opt.zero_grad(); crit(model(x), y).backward(); opt.step()
                if dev == "cuda":
                    torch.cuda.synchronize()
                dt = (time.time() - t0) / n
                out[f"lahqnn_{enc}_{dev}"] = {
                    "sec_per_step_bs32": round(dt, 4),
                    "samples_per_sec": round(32 / dt, 1),
                    "params": sum(p.numel() for p in model.parameters()),
                }
            except Exception:
                out[f"lahqnn_{enc}_{dev}"] = {"error": traceback.format_exc()[-600:]}
    return out


def benchmark_quantum():
    import torch

    import pennylane as qml

    out = {"pennylane": qml.__version__}
    n_qubits = [4, 6, 8, 12]
    backends = ["default.qubit", "lightning.qubit"]
    if torch.cuda.is_available():
        backends += ["lightning.gpu"]
    out["backends_attempted"] = backends

    for backend in backends:
        for nq in n_qubits:
            key = f"{backend}|{nq}q|d2|ring"
            try:
                dev = qml.device(backend, wires=nq)
            except Exception as e:
                out[key] = {"unavailable": str(e)[:200]}
                continue

            @qml.qnode(dev, interface="torch",
                       diff_method="adjoint" if "lightning" in backend else "backprop")
            def circuit(inputs, weights):
                qml.AngleEmbedding(inputs, wires=range(nq), rotation="Y")
                for layer in range(2):
                    for w in range(nq):
                        qml.RY(weights[layer, w, 0], wires=w)
                        qml.RZ(weights[layer, w, 1], wires=w)
                    for w in range(nq - 1):
                        qml.CNOT(wires=[w, w + 1])
                return [qml.expval(qml.PauliZ(w)) for w in range(nq)]

            try:
                x = torch.rand(16, nq, requires_grad=True)
                w = torch.rand(2, nq, 2, requires_grad=True)
                out_val = torch.stack(circuit(x, w))
                t0 = time.time()
                reps = 5
                for _ in range(reps):
                    out_val = torch.stack(circuit(x, w))
                    g = torch.autograd.grad(out_val.sum(), w, retain_graph=False)[0]
                    _ = g
                fwd_bwd = (time.time() - t0) / reps

                t0 = time.time()
                reps = 10
                for _ in range(reps):
                    _ = torch.stack(circuit(x, w))
                fwd = (time.time() - t0) / reps
                out[key] = {
                    "fwd_bwd_sec_bs16": round(fwd_bwd, 5),
                    "fwd_sec_bs16": round(fwd, 5),
                    "grad_norm": float(g.norm()),
                }
                log(f"  quantum {key}: fwd_bwd {fwd_bwd*1000:.1f}ms", flush=True)
            except Exception:
                out[key] = {"error": traceback.format_exc()[-500:]}
                log(f"  quantum {key}: FAILED {traceback.format_exc()[-200:]}", flush=True)
    return out


def quantum_gradient_check():
    """Gradient agreement between analytic simulator backends (scientific validity)."""
    import torch

    import pennylane as qml

    res = {}
    for nq in (4, 6):
        vals = {}
        for backend, dm in (("default.qubit", "backprop"), ("lightning.qubit", "adjoint")):
            # identical parameters for both backends, otherwise the comparison is void
            torch.manual_seed(11)
            w0 = torch.rand(1, nq, 2, dtype=torch.float64)
            x = torch.rand(3, nq, dtype=torch.float64)

            def make(dev_name, diff):
                dev = qml.device(dev_name, wires=nq)

                @qml.qnode(dev, interface="torch", diff_method=diff)
                def c(inp, wt):
                    qml.AngleEmbedding(inp, wires=range(nq), rotation="Y")
                    for w in range(nq):
                        qml.RY(wt[0, w, 0], wires=w)
                        qml.RZ(wt[0, w, 1], wires=w)
                    for w in range(nq - 1):
                        qml.CNOT(wires=[w, w + 1])
                    return [qml.expval(qml.PauliZ(w)) for w in range(nq)]

                return c

            try:
                wt = w0.clone().requires_grad_(True)
                out = torch.stack(make(backend, dm)(x, wt))
                g = torch.autograd.grad(out.sum(), wt)[0]
                vals[backend] = {"out": out.detach().flatten().tolist(),
                                 "grad": g.flatten().tolist()}
            except Exception as e:
                vals[backend] = {"error": str(e)[:200]}
        res[f"{nq}q"] = vals
    return res


if __name__ == "__main__":
    env = environment()
    RESULTS["environment"] = env
    log(json.dumps(env, indent=2))

    ok = pip_install(["pennylane", "pennylane-lightning", "qiskit", "qiskit-aer"])
    gpu_ok = pip_install(["pennylane-lightning-gpu"], timeout=420) if ok else False
    RESULTS["pip_ok"] = {"base": ok, "gpu_plugin": gpu_ok}
    log("versions now:", environment())
    RESULTS["environment_after_install"] = environment()
    log(json.dumps(RESULTS["environment_after_install"], indent=2))

    # dataset presence (no copy, no download)
    ds_root = next((q for q in (Path("/kaggle/input/ptbxl-electrocardiography-database"),
                               Path("/kaggle/input/datasets/physionet/ptbxl-electrocardiography-database"))
                    if q.exists()), Path("/kaggle/input"))
    listing = sorted(str(p.relative_to(ds_root)) for p in ds_root.glob("*"))[:20]
    RESULTS["dataset_root_listing"] = listing

    for name, fn in (("torch", benchmark_torch), ("quantum", benchmark_quantum),
                     ("grad_check", quantum_gradient_check)):
        t0 = time.time()
        try:
            RESULTS[name] = fn()
        except Exception:
            RESULTS[name] = {"fatal": traceback.format_exc()[-1500:]}
        RESULTS[f"{name}_seconds"] = round(time.time() - t0, 1)

    (WORK / "benchmark.json").write_text(json.dumps(RESULTS, indent=2))
    log("=== SUMMARY ===")
    log(json.dumps(RESULTS.get("quantum", {}), indent=2)[:4000])
    log("wrote", WORK / "benchmark.json")
