# Reproduce Study 1 Prediction P4

P4 (recorded as `P-S3.1` in the Study 1 decision table) compares the fixed-spectrum model (`D3`) and the recurrent neural operator (`RNO`), both trained on the short-rest family (`F0`). This package evaluates 25 saved checkpoints per model (5 training sizes `N` x 5 seeds) on the four rest-axis test paths at `20, 50, 200, 1000 s`.

This is a post hoc reproduction package built after the Study 1 decision ledger closed: it recomputes a reported decision from the archived evaluators, checkpoints, and reference truths and compares every value against the locked record.

## Integrity verification

`MANIFEST.json` lists every file in `repro/` (except `MANIFEST.json` itself) with its SHA-256 digest. The reproduction scripts verify the source files and inputs required by their respective workflows: `reproduce_p4.py` checks archived sources before running, checks each checkpoint and truth asset as it is loaded, and verifies `expected/P4_EXPECTED.json` only after recomputation finishes; `regen_truth.py` verifies the generator sources and assets bound in `assets/REGEN_BINDING.json`. The top-level `SHA256SUMS.txt` provides a separate integrity check for the entire distribution.

## Environment

Recorded runs used Python 3.11.0, NumPy 2.4.4, Numba 0.68.1 (`llvmlite` 0.50.0), and SciPy 1.17.1 (`scipy` is required by Numba matrix kernels):

```bash
python -m pip install numpy==2.4.4 numba==0.68.1 scipy==1.17.1
```

## Reproduce P4

Run from the repository root (the directory containing `repro/`). On Windows, `-X utf8` prevents console encoding errors when printing the original decision label:

```bash
python -X utf8 -B repro/reproduce_p4.py
```

The script prints the summary table and writes `P4_RESULT.json` in the current working directory (it never overwrites an existing output file; pass `--out PATH` to choose another filename). The expected decision (`expected/P4_EXPECTED.json`) is read and checked only after recomputation finishes, comparing every recorded paired-seed margin. On another machine or platform, pass `--cross-machine` to allow a relative floating-point difference up to `1e-10` while still requiring exact agreement on all counts and the decision category.

The per-path error `e` is the relative L2 error over all output nodes, and `E` averages `e` equally over the four rest-axis paths. `D3` wins at a given `N` when at least 4 of 5 paired seeds have lower `E` and its median `E` is at most `0.8` times the `RNO` median. P4 passes if `D3` wins at four or more values of `N`:

| N | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Seeds with lower D3 error | 5/5 | 3/5 | 5/5 | 5/5 | 5/5 |
| 0.8 median condition | yes | yes | yes | yes | yes |

Expected outcome: `D3` wins at `4/5` training-set sizes, with `0/5` reverse wins and verbatim decision category `通过` (*Pass*). The smallest absolute seed margin occurs at `N=8`, seed 23 (`-0x1.f70268bcd9940p-9`).

## Regenerate reference truths

```bash
python -X utf8 -B repro/regen_truth.py --workers 4
python -X utf8 -B repro/reproduce_p4.py --truth PATH_TO_REGEN_OUTPUT --out P4_RESULT_REGEN.json
```

`regen_truth.py` creates a new UTC-stamped output directory (or `--out PATH`), runs the verbatim verified reference integrator on paths `09, 10, 11, 12` (or a single path via `--path 09`), verifies each full `truth.npz` against its locked SHA-256 digest in `assets/REGEN_BINDING.json`, and extracts the compact `(t, eps_total)` arrays.

Regeneration is optional because the verified compact extracts are already shipped under `assets/truth/`. Full regeneration takes several CPU-hours (primarily on the `1000 s` path):

| Path | Rest (s) | CPU seconds | Wall seconds | Peak working set (bytes) |
|---|---:|---:|---:|---:|
| 10 | 50 | 2655.219 | 3104.921 | 3820572672 |
| 11 | 200 | 8387.422 | 9499.195 | 4131659776 |
| 12 | 1000 | 37436.141 | 39749.504 | 5869875200 |

## Minimal precision-gate case

```bash
python -X utf8 -B repro/precision_gate_case.py
```

The Study 1 decisions require the reference solution to be accurate to `G = min(1e-4, 0.01 e_min)`, where `e_min` is the smallest model error entering any decision (`e_min = 0x1.641c5dfca8c8dp-10 = 1.358e-3` in the locked record, so `G = 1.358e-5`). This script regenerates in-distribution test path `M1/main/ID/08` of the second evaluation with the verified integrator (about 20 CPU seconds, numpy only), checks its `truth.npz` and `ACCURACY.csv` against the SHA-256 digests in the V2 test lock, reads the use-level error estimate of the total strain, `E_use = 1.807e-5`, and applies the gate. Expected output: `E_use_over_G: 1.33`, `gate: FAIL: insufficiently precise`, `gate_with_fixed_1e_4: pass`; the result is written to `PRECISION_GATE_RESULT.json` in a new UTC-stamped directory (or `--out PATH`). The script exits with status 0 when the hashes match and the gate fails as recorded. This is why the five comparisons of Study 1 that use this path (Q1.1, the three parts of Q1.2 and the first-failure rest) are reported as insufficiently precise.
