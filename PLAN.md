# Execution Plan — LA-HQNN on Kaggle

Last updated: 2026-12-08

## 1. Compute policy

MacBook orchestrates only. All training, preprocessing and quantum simulation run
on Kaggle. No dataset is downloaded to the MacBook; the MacBook holds code, the
orchestrator and small result artifacts (< 20 MB each).

## 2. Dataset decision (evidence-based)

| Candidate | Finding | Decision |
|---|---|---|
| `physionet/ptbxl-electrocardiography-database` | 43,674 files, **all under `WFDB/`** — no `ptbxl_database.csv`, no `scp_statements.csv` | **Rejected**: cannot recover official folds or label mapping |
| `khyeh0719/ptb-xl-dataset` | Complete release **v1.0.1**, `SHA256SUMS.txt`, LICENSE; 21,837 records / 18,885 patients | Rejected in favour of the newer official release |
| `garethwmch/ptb-xl-1-0-3` | Complete official **v1.0.3** with `ptbxl_v102_changelog.txt`, `ptbxl_v103_changelog.txt`, `SHA256SUMS.txt` (87,203 entries) | **Selected** |

Validation (stage 01, `all_passed = true`):

- 21,799 records, 18,869 patients — matches the official v1.0.3 release
- 10 official folds, patient overlap across folds = 0
- 411 records carry no diagnostic superclass → excluded (standard practice)
- Lead order `I,II,III,aVR,aVL,aVF,V1–V6` confirmed from headers
- Waveform shape (1000, 12) at 100 Hz, no NaNs, no dead leads
- 200 sampled files match `SHA256SUMS.txt`
- Superclass prevalence: NORM .436, MI .251, STTC .240, CD .225, HYP .122

Splits: train folds 1–8, validation 9, test 10.

## 3. Environment (measured, stage 00)

Kaggle GPU worker: 4 vCPU, 33.7 GB RAM, Tesla T4 ×2 (capability 7.5), PyTorch
2.11.0+cu130, Python 3.13, NumPy 2.1.3, SciPy 1.16.3, scikit-learn 1.6.1.
`wfdb`, `pennylane`, `qiskit` are **not** preinstalled and are installed per run
with pinned ranges from `src/requirements.txt`.

Operational facts learned the hard way (see `tools/kaggle.py`):

- Kaggle mounts inputs either at `/kaggle/input/<slug>/` **or** at
  `/kaggle/input/datasets/<owner>/<slug>/` depending on when the dataset was
  created. Every stage resolves both shapes; dataset discovery requires
  `ptbxl_database.csv`, so a waveforms-only mirror is rejected outright.
- Only **2 GPU sessions** may exist at once, and a *queued* kernel counts.
  Pushing a new version while the previous one is queued leaves a ghost session
  holding the slot; the remedy is `kaggle kernels delete <ref>`.
- PennyLane must be imported **lazily**: dependency installation happens inside
  the job, after module import, so a module-level `import pennylane` would pin
  `HAS_PENNYLANE = False` for the whole run.
- Dataset versions are processed asynchronously; a kernel pushed immediately
  after an upload may mount the previous version. `wait_dataset_ready` blocks
  until the version reports ready.

Measured throughput (Tesla T4, d=96): multilead ResNet1D ≈ 2.7 s/epoch on 17.1 k
training records (≈0.8 min for a 20-epoch run); lead-aware LA-HQNN backbone
≈ 10 min for 35 epochs.

## 4. Stage queue

| Stage | Purpose | Backend | Depends on | State |
|---|---|---|---|---|
| 00 | environment + backend benchmark | GPU | — | queued |
| 01 | dataset validation | CPU | — | **complete** |
| 03 | classical deep baselines | GPU | 01 | pilot pending (GPU slot) |
| 04 | handcrafted features + shallow baselines | CPU | 01 | running |
| 05 | quantum backend agreement, gradient variance | GPU | 00 | queued |
| 06 | frozen-backbone quantum vs classical readouts | GPU | 03 (backbone recipe) | queued |
| 06b | joint end-to-end hybrid training | GPU | 06 | queued |
| 07 | qubit / depth / topology scaling | GPU | 06 features | queued |
| 08 | data efficiency | GPU | 06 features | queued |
| 09 | missing-lead robustness | GPU | 06 backbone | queued |
| 10 | ECG noise robustness | GPU | 06 backbone | queued |
| 11 | depolarising + finite-shot quantum noise | CPU | 06 features | queued |
| 12 | ablations (encoder × lead-graph topology) | GPU | 06 | queued |
| 13 | statistics (Wilcoxon, Holm, bootstrap) | CPU | all | queued |
| 14 | figures + LaTeX tables | CPU | 13 | queued |

GPU concurrency is capped at 2 sessions; queued jobs count against that cap.
Stages are therefore pushed sequentially, not in parallel.

## 4b. Results obtained (all stages complete, 2026-12-10)

Test-fold macro AUC on the official patient-stratified split; mean +/- s.d.

**Classical baselines (12-channel, 5 seeds).** bi-GRU 0.9107 +/- 0.0009,
1D CNN 0.9061, SE-ResNet1D 0.9023, ResNet1D 0.8999, Transformer1D 0.8844.
Feature baselines (252 handcrafted): HGB 0.8679, RF 0.8580, LogReg 0.8517.

**Frozen LA-HQNN readouts (5 seeds).** classical 6-wire 0.9119 +/- 0.0006;
quantum 6 qubits 0.9055 +/- 0.0004, 8 qubits 0.9060, 4 qubits 0.8929.
Paired over 2,158 test records: quantum - classical = -0.0069
(95% CI -0.0098 to -0.0039). Joint end-to-end: quantum 0.8746 +/- 0.0041 vs
classical 0.9007 +/- 0.0019.

**Qubit scaling (depth 2, ring).** quantum 0.8957 (4q) -> 0.9036 (6q) ->
0.9065 (8q) -> 0.9076 (10q) -> 0.9089 (12q); width-matched classical control
0.9064 -> 0.9123 -> 0.9122 -> 0.9113 -> 0.9119. More qubits narrow but never
close the gap.

**Data efficiency.** 854 records: 0.8468 vs 0.8727; 4,271: 0.8923 vs 0.9111;
17,084: 0.9073 vs 0.9119. The gap shrinks from -0.026 to -0.005 with data.

**Missing leads.** 12 -> 1 lead: 0.9120 -> 0.8145 (classical). Quantum is ahead
only in the one-lead case (0.8181 vs 0.8145).

**Signal noise.** Quantum trails in every family; worst case EMG (0.8731 vs
0.8809), then Gaussian SNR 10 dB (0.8840 vs 0.8957).

**Quantum noise.** Depolarising p=0.02 costs 0.0018 AUC; finite-shot evaluation
(1024/4096) changes the score by <= 0.0004. The deficit is architectural.

**Ablation.** resnet + anatomical graph 0.9107, no graph 0.9101, complete graph
0.9033; cnn 0.9080, seresnet 0.9067. Graph attention is not load-bearing.

**Barren plateaus.** Initialisation-gradient variance drops ~4-6 orders from
4 to 12 qubits; all-to-all degrades fastest at fixed depth.

**Backend.** CPU `default.qubit` beats `lightning.qubit` and `lightning.gpu` at
<= 12 qubits; the classical encoder on GPU is 13-20x faster. Adjoint vs backprop
agreement 2.7e-8 (float32).

## 5. Artifact flow

```
stage 06 ──► backbone.pt + frozen_features.npz ──► la-hqnn-artifacts (private dataset)
                                                   │
                    stages 07/08/09/10/11/12 ◄─────┘
stage 13 ◄── *.json + pred_*.npz from every stage ──► statistics.json
stage 14 ◄── statistics.json + stage JSONs ─────────► figures/*.pdf|svg, tables/*.tex
```

Promotion command: `python tools/kaggle.py promote <stage> --files a.pt b.npz`.
Download of artifacts is limited to these small files (backbone ≈ 5 MB, features
≈ 8 MB, JSON/predictions ≈ tens of MB in total).

## 6. Resume semantics

- Every stage writes one JSON per completed configuration and per-seed test
  predictions, so a rerun can skip finished work.
- `06b`, `12` stop on a wall-clock budget and report `pending` seeds/variants.
- Nothing is assumed to survive `/kaggle/working`; only promoted artifact-dataset
  files are treated as persistent.

## 7. Scientific guardrails

- No checkpoint is reused unless its manifest (dataset version, split, seed,
  preprocessing, feature dimension) matches.
- Perturbation experiments (missing leads, ECG noise) recompute features from
  perturbed **signals**, never from cached clean features.
- Every headline comparison is paired across seeds and Holm-corrected.
- Results are generated into the manuscript from artifacts by
  `tools/manuscript.py`; no number is typed by hand.

## 8. Known risks

- GPU queue latency: a queued kernel holds one of two GPU slots.
- Kaggle session limit kills long jobs; per-stage budgets mitigate this.
- `lightning.gpu` may be unavailable for the image's CUDA build; stage 00 records
  the fallback used, and stage 05 verifies numerical agreement between backends.
- PTB-XL superclass labels are noisy by design; ceiling effects around 0.93 AUC
  are expected, so readout differences will be small.
