# LA-HQNN — Lead-Aware Hybrid Quantum Neural Network for 12-Lead ECG

Research codebase for lead-aware hybrid quantum-classical classification of
PTB-XL diagnostic superclasses. Kaggle-first execution: the MacBook orchestrates,
Kaggle performs all heavy computation.

## Layout

```
src/lahqnn/      library (data, preprocessing, models, quantum, training)
notebooks/       Kaggle job entrypoints (00..14)
tools/           orchestration: build code dataset, push/monitor kernels
experiments/     experiment registry (jsonl) + resolved configs
artifacts/       local sync of Kaggle outputs (gitignored)
```

## Dataset

`physionet/ptbxl-electrocardiography-database` (PTB-XL v1.0.3, ODC-By,
21,837 records / 18,885 patients). Attached directly to notebooks — never
downloaded to the MacBook.

## Splits

Official PTB-XL patient-stratified folds: train 1–8, validation 9, test 10.

## Reproduce

```bash
python tools/kaggle.py code
python tools/kaggle.py push 00 --gpu
```

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-learn pandas \
    matplotlib wfdb torch pennylane pennylane-lightning
.venv/bin/python -m unittest tests.test_core tests.test_stages
```

31 tests cover the preprocessing contract, feature finiteness on dead leads,
lead-graph construction, official fold mapping, metric aggregation, quantum
circuit semantics (analytic outcome, finite gradients, backend agreement,
topology sensitivity), readout shape contracts, training-loop integration and
cache-manifest guards.

## Orchestration

```bash
python tools/kaggle.py code                              # (re)publish private code dataset
python tools/kaggle.py push 06 --gpu --dataset alphanzcan/lahqnn-artifacts
python tools/kaggle.py status 06
python tools/kaggle.py output 06                         # sync outputs to artifacts/runs
python tools/kaggle.py promote 06 --files backbone.pt frozen_features.npz
python tools/summary.py                                  # local scoreboard
python tools/manuscript.py                               # regenerate LaTeX fragments
```

Kaggle-specific constraints (input mount layout, the two-GPU-session cap,
asynchronous dataset versions, lazy PennyLane import) are documented in
`PLAN.md`.
