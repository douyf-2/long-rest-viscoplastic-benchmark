# Reproduce Study 2 prediction E2 (material B)

E2 asks whether rescaling the training rests to the recovery time of material B (family `Fx_B`, rests up to 1138 s) improves long-rest accuracy over the unscaled cross-scale family (`Fx_A`, rests of material A, up to 113.8 s), for the recurrent network (`GRU`) and the recurrent neural operator (`RNO`), on the long-rest set U+ = {50, 200, 500, 1000, 2000} s. The recorded categories are **pass** for the recurrent network and **insufficient effect** for the operator (manuscript, Table of Study 2 decisions).

This is a post hoc reproduction package built after Study 2 closed. Nothing in it was retrained or re-tuned.

## Contents

- `checkpoints/` — the 100 trained models entering E2 (2 families x 2 models x N in {4, 8, 16, 32, 64} x seeds 30-34), byte-identical to the Study 2 training lock (`assets/CHECKPOINT_SHA256.json`).
- `truth/` — compact reference solutions `(t, eps_total)` on the 40 test paths (8 load skeletons `k00`-`k07` x rests `u10`-`u14` = 50, 200, 500, 1000, 2000 s), extracted from full truths regenerated with `regen_truth_e2.py` and verified against the SHA256 recorded when the study ran (file or array content, see below).
- `assets/UPLUS_ROWS.json` — the 40 locked path specifications (load blocks, event tables, node counts) from the Study 2 geometry lock; `src/m1/params_d12hr_55C_GS1E-4.json` — parameter card of material B.
- `src/` — the verified reference integrator and the Study 2 evaluation kernels, unchanged from the study record.
- `expected/E2_EXPECTED.json` — the locked unit errors (from `S2_PERN.csv`) and the two recorded categories.

## Environment

Python 3.11 with `numpy==2.4.4`, `numba==0.68.1`, `scipy==1.17.1` and `torch==2.14.1` (CPU; used by the archived evaluation kernels). Truth regeneration needs only NumPy.

## Score E2 (about 30 min on one core)

From the repository root:

```bash
python -X utf8 -B repro_e2/score_e2.py
```

The script checks every checkpoint and compact truth against its SHA256, evaluates the 100 models on the 40 paths, compares all 4000 per-path errors with `supplementary_data/study2/S2_ERRORS.csv` and the unit errors with `expected/E2_EXPECTED.json` (relative tolerance `1e-10`, for floating-point differences between machines), prints the ratio of seed medians and the number of seeds favouring rescaling at each N, and stops with an error if either category differs from the record. It writes `E2_RESULT.json`.

## Regenerate the reference solutions (optional, about 140 CPU-hours)

```bash
python -X utf8 -B repro_e2/regen_truth_e2.py --out repro_e2/src/runs/TRUTH --workers 12
python -X utf8 -B repro_e2/score_e2.py --truth repro_e2/src/runs/TRUTH
```

Each path is integrated with the locked generator and its full `truth.npz` is compared with the SHA256 recorded by the Study 2 run (`assets/TRUTH_SHA256.json`); paths run longest first and an interrupted run resumes when the same command is repeated. The output folder must lie inside `repro_e2/src`, because the generator records paths relative to it. Reference CPU times per path are in `assets/TRUTH_CPU_SECONDS_reference.json`: the eight 2000 s paths take about 8.5 h each and dominate the wall time.

The file SHA256 of `truth.npz` also depends on the zip container written by Python's `zipfile`, which changed within Python 3.11. Each path is therefore accepted if either its file SHA256 or the SHA256 of its array content (`assets/TRUTH_CONTENT_SHA256.json`) matches; `_CHECK.json` reports both. We regenerated all 40 paths on a second computer with Python 3.11.9: the file hashes differed, the array contents matched, and re-serialising the arrays with Python 3.11.0 (the version used in the study) reproduced all 40 recorded file hashes. Paths regenerated directly with Python 3.11.0 matched the recorded file hashes. Scoring the regenerated truths reproduced all 4000 per-path errors to within 1.9e-13 relative and both E2 categories.
