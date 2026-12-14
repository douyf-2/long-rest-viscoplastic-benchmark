# Long-Rest Extrapolation Benchmark for Learned Viscoplastic Constitutive Models

Public release package accompanying the manuscript:

> **Long-rest extrapolation in neural viscoplasticity: training data design and numerical verification**
> Yanfei Dou, Dongsheng Wang, Dayong Jiang, Junyan Yi, Decheng Feng
> School of Transportation Science and Engineering, Harbin Institute of Technology

## What is included

This repository provides a self-contained, hash-verified release of the benchmark CSV tables, the verified reference constitutive integrator, standalone reproduction packages for Study 1 prediction **P4** and Study 2 prediction **E2**, a minimal case of the numerical precision gate, and a post hoc analysis script:

- `supplementary_data/` — Machine-readable CSV tables providing the decision, training, error, and readout records across Studies 1–3, together with `MANIFEST.json` (SHA-256 hashes and row counts):
  - `study1/R1.csv`–`R9.csv`: Study 1 decision, training, and supplementary-test tables.
  - `study2/S2_ERRORS.csv`, `S2_PERN.csv`, `S2_R3_UNITS.csv`, `S2_TSTAR_RESTS.csv`: Study 2 per-path errors, per-size comparisons, mismatch units, and recovery-time records.
  - `study3/S3_ABLATION.csv`, `S3_MARGINS.csv`, `S3_READOUTS.csv`, `S3_RECOVERY.csv`: Study 3 readouts, paired margins, ablations, and recovery parameters.
- `repro/` — Verified truth-generation code, archived model evaluators, 50 saved checkpoints (25 fixed-spectrum `D3` + 25 recurrent neural operator `RNO`), 4 compact use-level reference truths (`20, 50, 200, 1000 s` rests), and standalone scripts to:
  1. Reproduce Study 1 prediction **P4** (`P-S3.1`) and check every paired-seed margin against the locked record (`repro/reproduce_p4.py`).
  2. Regenerate and SHA-256-verify the full-resolution reference solutions for the four Study 1 P4 test paths from scratch using the exact verified reference integrator (`repro/regen_truth.py`).
  3. Show the precision gate failing on the one Study 1 in-distribution path whose truth error estimate exceeds `G` (`repro/precision_gate_case.py`, about 20 CPU seconds).
- `repro_e2/` — End-to-end reproduction of Study 2 prediction **E2** on material B: the locked Study 2 generator and evaluation kernels, the 100 E2 checkpoints, the 40 U+ path specifications, a script regenerating and hash-checking the 40 reference solutions (`regen_truth_e2.py`, about 140 CPU-hours) and a script recomputing all 4000 per-path errors and both E2 categories (`score_e2.py`, about 30 min). See `repro_e2/README.md`.
- `analysis/reproduce_posthoc.py` — Standalone script reading the public Study 2 CSV tables to reproduce the post hoc 2000 s extrapolation comparison (Section 5.2) and the rank-correlation sensitivity checks (Section 6.4).
- `SHA256SUMS.txt` — SHA-256 checksums for every distributed file except `SHA256SUMS.txt` itself.
- `.gitattributes` — Configures `* -text` so Git checkouts preserve exact file bytes (including LF line endings on Windows) for strict SHA-256 verification.

## Environment

Tested with Python 3.11.0 and the pinned scientific stack in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

(`numpy==2.4.4`, `numba==0.68.1`, `scipy==1.17.1`; `scipy` is required by Numba matrix kernels during forward evaluation.)

## Quick start: reproduce Study 1 P4

Run from the root of this repository (on Windows, `-X utf8` avoids console encoding errors):

```bash
python -X utf8 -B repro/reproduce_p4.py
```

The script verifies source, checkpoint, and truth SHA-256 hashes against `repro/MANIFEST.json`, evaluates all 50 checkpoints on the four rest-axis test paths (`20, 50, 200, 1000 s`), computes the pre-registered decision, checks it against `repro/expected/P4_EXPECTED.json`, and writes `P4_RESULT.json`.

On a different CPU/OS or library build, pass `--cross-machine` to allow a relative floating-point tolerance of `1e-10` while still requiring exact agreement on all discrete counts and the decision category:

```bash
python -X utf8 -B repro/reproduce_p4.py --cross-machine --out P4_RESULT_cross.json
```

To regenerate the full-resolution reference solutions for the four Study 1 P4 test paths from scratch (see `repro/README.md` for runtime and memory notes):

```bash
python -X utf8 -B repro/regen_truth.py --workers 4
```

To run the minimal precision-gate case (expected: `E_use/G = 1.33`, gate fails):

```bash
python -X utf8 -B repro/precision_gate_case.py
```

## Reproduce Study 2 E2

Scoring additionally needs `torch==2.14.1` (CPU) for the archived Study 2 kernels. Regenerate the 40 reference solutions (about 140 CPU-hours; paths run longest first, and the eight 2000 s paths take about 8.5 h each), then score:

```bash
python -X utf8 -B repro_e2/regen_truth_e2.py --out repro_e2/src/runs/TRUTH --workers 12
python -X utf8 -B repro_e2/score_e2.py --truth repro_e2/src/runs/TRUTH
```

Expected: all 4000 per-path errors within `1e-10` relative of `S2_ERRORS.csv`; **pass** for the recurrent network and **insufficient effect** for the operator.

## Post hoc analyses

To reproduce the post hoc 2000 s comparison and rank-correlation sensitivity checks from the public Study 2 CSV tables:

```bash
python -X utf8 -B analysis/reproduce_posthoc.py
```

## Scope and limitations

This release supports:
1. Bitwise reproduction of Study 1 prediction **P4** from the 50 archived checkpoints and 4 compact reference truths (`repro/reproduce_p4.py`);
2. Independent regeneration and SHA-256 verification of the full-resolution reference solutions for those four Study 1 P4 test paths (`repro/regen_truth.py`);
3. A minimal case of the Study 1 precision gate (`repro/precision_gate_case.py`);
4. End-to-end reproduction of Study 2 prediction **E2**, from regeneration of the 40 reference solutions to both categories (`repro_e2/`);
5. Machine-readable tables for Studies 1–3 under `supplementary_data/` and independent reproduction of the two post hoc analyses of Study 2 (`analysis/reproduce_posthoc.py`).

This release does **not** include from-scratch training pipelines for all model families, full evaluation harnesses for every other Study 1–3 prediction, or the raw archived dense-grid test paths of Studies 1–3 (Study 2 paths were not archived and are regenerated from scripts, seeds, and parameter cards).

## Provenance and archived records

- **Verbatim archived artifacts**: The 50 checkpoints, the 4 compact reference truths, the parameter card (`repro/assets/params_d12hr_55C.json`), the model forward kernels (`d3_model.py`, `learning_numba.py`, and companion modules under `repro/src/main_benchmark/`), the pilot path inventory (`repro/assets/MAIN_PILOT_EXPOSURE_INVENTORY_ZH.md`), and `repro/expected/P4_EXPECTED.json` are preserved byte-identical to the original study record so that bitwise verification passes without modification.
- **Chinese text and historical identifiers**: Some archived modules, diagnostic messages, checkpoint metadata, protocol identifiers, and the verbatim P4 decision string (`通过`, meaning *Pass*) retain their original Chinese text and historical filenames for provenance and hash verification. `repro/assets/MAIN_PILOT_EXPOSURE_INVENTORY_ZH.md` is the original Chinese manifest-level inventory of Study 1 pilot paths and rest durations (61 unique path specifications across groups A and B), documenting that the only rest-duration overlap with the main test axis is at `0.5 s` (within the training range `[0.2, 2] s`, excluded from all long-rest decisions).
- **Historical status labels in `R5.csv` and `R6.csv`**: The `/status` field (`DRAFT (to be sealed after author confirmation)`) in `study1/R5.csv` and `study1/R6.csv` retains the metadata label present in the original exported records; the SHA-256 digests of the source JSON tables are recorded in `supplementary_data/MANIFEST.json`. The unresolved inherited-versus-incremental cost allocation in `R6.csv` (`pending author decision`) does not enter any model comparison.
- **Study 1 CSV conversion hashes**: In `supplementary_data/MANIFEST.json`, `source_conversion.inputs` lists the SHA-256 digests of the original locked JSON tables; for tables where internal filenames and run paths were subsequently replaced with descriptive references (`R1`, `R2`, `R5`, `R6`), `source_sha256` records the pre-edit CSV digest and `sha256` records the final distributed CSV digest. Auxiliary evaluation helpers under `repro/src/` were streamlined for standalone public distribution.

## License

- **Source code** (`*.py` scripts and modules): [MIT License](LICENSE).
- **Benchmark data, CSV tables, checkpoints, and reference truths**: [CC BY 4.0](LICENSE).

## Additional archives

Full training checkpoints across all model families and large dense-grid trajectory archives are omitted here due to archive size (~287 GB on disk). During peer review they are available from the corresponding author (`wangds@hit.edu.cn`) upon request, and the full archive will be deposited upon acceptance as stated in the manuscript's Data Availability section.
