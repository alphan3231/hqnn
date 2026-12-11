# LA-HQNN — measured results

PTB-XL v1.0.3 (21,799 records / 18,869 patients), official patient-stratified folds: train 1–8, validation 9, test 10. Metric: macro AUC on the test fold.
All values are mean ± s.d. across seeds; every number is generated from the stage artifacts by `tools/report.py`.

> **This file covers the v1 study — the pooled readout.** It is preserved unchanged.
> The lead-preserving architecture (one qubit per lead, physiological RZZ) was run as a
> separate study; its results are in [`RESULTS_V2.md`](RESULTS_V2.md) and are not
> comparable with these absolute levels, because the v2 heads train on frozen per-lead
> tokens rather than the full pooled pipeline.

## Classical deep baselines (12-channel, 5 seeds)

| model | macro AUC | seeds |
|---|---|---|
| cnn | 0.9061 ± 0.0008 | 5 |
| resnet | 0.8999 ± 0.0026 | 5 |
| seresnet | 0.9023 ± 0.0017 | 5 |
| gru | 0.9107 ± 0.0009 | 5 |
| transformer | 0.8844 ± 0.0012 | 5 |

## Handcrafted-feature baselines (252 features, 5 seeds)

| model | macro AUC | seeds |
|---|---|---|
| logreg | 0.8517 ± 0.0000 | 5 |
| rf | 0.8580 ± 0.0005 | 5 |
| hgb | 0.8679 ± 0.0020 | 5 |
| mlp | 0.8425 ± 0.0015 | 5 |

## Frozen lead-aware backbone: quantum vs classical readout (5 seeds)

| readout | macro AUC | seeds |
|---|---|---|
| classical_q4 | 0.9076 ± 0.0022 | 5 |
| classical_q6 | 0.9119 ± 0.0006 | 5 |
| classical_q8 | 0.9117 ± 0.0008 | 5 |
| quantum_q4_d2_ring | 0.8929 ± 0.0057 | 5 |
| quantum_q6_d2_ring | 0.9055 ± 0.0004 | 5 |
| quantum_q8_d2_ring | 0.9060 ± 0.0018 | 5 |

## Joint end-to-end training (5 seeds)

| head | macro AUC | seeds |
|---|---|---|
| classical_q6 | 0.9007 ± 0.0019 | 5 |
| quantum_q6_d2_ring | 0.8746 ± 0.0041 | 5 |

## Qubit scaling (depth 2, ring entanglement)

| qubits | quantum | classical control |
|---|---|---|
| 4 | 0.8957 ± 0.0010 | 0.9064 ± 0.0022 |
| 6 | 0.9036 ± 0.0004 | 0.9123 ± 0.0002 |
| 8 | 0.9065 ± 0.0017 | 0.9122 ± 0.0003 |
| 10 | 0.9076 ± 0.0005 | 0.9113 ± 0.0001 |
| 12 | 0.9089 ± 0.0003 | 0.9119 ± 0.0005 |

## Data efficiency

| fraction | n_train | quantum | classical |
|---|---|---|---|
| 0.05 | 854 | 0.8468 | 0.8727 |
| 0.25 | 4271 | 0.8923 | 0.9111 |
| 1.0 | 17084 | 0.9073 | 0.9119 |

## Missing-lead robustness

| condition | quantum | classical |
|---|---|---|
| all | 0.9056 | 0.9120 |
| drop_V1 | 0.8992 | 0.9039 |
| drop_V4 | 0.9066 | 0.9117 |
| drop_II | 0.9030 | 0.9070 |
| drop_aVF | 0.9013 | 0.9075 |
| no_limb | 0.8741 | 0.8756 |
| no_precordial | 0.8724 | 0.8740 |
| two_lead | 0.8478 | 0.8477 |
| one_lead | 0.8181 | 0.8145 |

## ECG signal noise

| condition | quantum | classical |
|---|---|---|
| baseline_wander_0.3 | 0.8923 | 0.9109 |
| powerline_50_0.15 | 0.8909 | 0.9091 |
| gaussian_snr_db_10.0 | 0.8840 | 0.8957 |
| emg_0.15 | 0.8731 | 0.8809 |

## Quantum noise and finite shots

| condition | macro AUC | seeds |
|---|---|---|
| trained under q4_depol0.001 | 0.8920 ± 0.0021 | 3 |
| trained under q4_depol0.005 | 0.8917 ± 0.0022 | 3 |
| trained under q4_depol0.01 | 0.8919 ± 0.0018 | 3 |
| trained under q4_depol0.02 | 0.8906 ± 0.0020 | 3 |
| trained under q6_depol0.001 | 0.9042 ± 0.0008 | 3 |
| inference q4_analytic | 0.8925 ± 0.0020 | 3 |
| inference q4_shots1024 | 0.8925 ± 0.0019 | 3 |
| inference q4_shots4096 | 0.8924 ± 0.0021 | 3 |
| inference q6_analytic | 0.9043 ± 0.0009 | 3 |
| inference q6_shots1024 | 0.9039 ± 0.0006 | 3 |
| inference q6_shots4096 | 0.9042 ± 0.0008 | 3 |

## Ablation: encoder × lead-graph topology

| condition | quantum | classical |
|---|---|---|
| cnn_anatomical | 0.8996 | 0.9080 |
| resnet_none | 0.9005 | 0.9101 |
| resnet_anatomical | 0.8996 | 0.9107 |
| resnet_full | 0.8956 | 0.9033 |
| seresnet_anatomical | 0.9008 | 0.9067 |

## Barren plateaus

52 (qubit, depth, topology) configurations measured at initialisation. Lowest gradient variance: `ring|q12|d6` at log10 var = -10.12.

