# PMP-DBSite Revision Experiments

Independent revision experiment suite covering dual-scale decay kernel sensitivity (`exp1_tau_sensitivity.py`), architectural ordering ablation (`exp2_reversed_arch.py`), and full test-set global FP/FN distribution analysis (`exp3_fp_fn_distribution.py`).

- Graph construction: `distance_threshold = 10.0` A, `k_neighbors = 15`.
- Evaluation protocol: 5-fold soft-voting ensemble on TE129 (`data/val-129`) and TE181 (`data/val-181`).
- Run all analyses: `bash revision_experiments/run_all_revision.sh`.
- Summary numerical tables are provided in `revision_experiments/results/`.
