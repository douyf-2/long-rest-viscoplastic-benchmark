"""Reproduce the base P-S3.1 decision from four use-level truths and 50 checkpoints."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _forward import asset, predictions, source_hashes
from _package import (
    ASSETS, PACKAGE, PATH_IDS, Measurement, bit_equal, configure, prevent_forbidden_reads,
    read_json, reader_manifest, require, sha256, write_json,
)

REST_TIMES = dict(zip(PATH_IDS, (20, 50, 200, 1000)))
EXPECTED_PATH = "expected/P4_EXPECTED.json"
TOLERANCE = 1e-10


def load_truth(folder, hashes):
    import numpy as np

    binding = read_json(asset("REGEN_BINDING.json", hashes))
    missing = [i for i in PATH_IDS if not (folder / f"S2_axis_{i}.npz").is_file()]
    require(not missing, "Missing verified use-level truth for S2/axis " + ", ".join(missing)
            + ". Regenerate or assemble the remaining paths before reproducing P4.")
    cards = {}
    for path_id in PATH_IDS:
        name = f"S2_axis_{path_id}.npz"
        file = folder / name if folder != ASSETS / "truth" else asset(f"truth/{name}", hashes)
        with np.load(file, allow_pickle=False) as data:
            require(set(data.files) == {"t", "eps_total"}, f"Unexpected truth arrays: {file}")
            t, y = data["t"], data["eps_total"]
            require(t.ndim == 1 and t.size > 1 and t.shape == y.shape
                    and t.dtype == y.dtype == np.float64 and t[0] == 0.0
                    and np.all(np.diff(t) > 0) and np.isfinite(y).all(), f"Invalid truth arrays: {file}")
        if folder != ASSETS / "truth":
            raw = folder / "M1" / "S2" / "axis" / path_id / "truth.npz"
            require(sha256(raw) == binding["truth_sha256"][path_id], f"Locked truth SHA256 mismatch: {raw}")
            with np.load(raw, allow_pickle=False) as archive:
                require(archive["state_fields"].tolist()[6] == "eps_total"
                        and bit_equal(t, archive["t"]) and bit_equal(y, archive["left"][:, 6]),
                        f"Extract does not match its verified source: {file}")
        cards[path_id] = t, y
    return cards


def compare_decision(actual, expected, limit):
    mismatches, within_tolerance = [], []
    maximum = 0.0

    def visit(a, b, path):
        nonlocal maximum
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            if set(a) == {"hex", "value"}:
                for side, leaf in (("actual", a), ("expected", b)):
                    value = leaf["value"]
                    if not isinstance(value, (int, float)) or float.fromhex(leaf["hex"]) != value:
                        mismatches.append(dict(field=path, reason=f"{side} hex and value disagree",
                                               actual=a, expected=b))
                if a["hex"] != b["hex"]:
                    x, y = float.fromhex(a["hex"]), float.fromhex(b["hex"])
                    relative = abs(x-y)/abs(y) if y else (0.0 if x == y else float("inf"))
                    maximum = max(maximum, relative)
                    item = dict(field=path, actual=a, expected=b,
                                relative_difference=relative if relative != float("inf") else "inf")
                    (within_tolerance if limit > 0 and relative <= limit else mismatches).append(item)
            else:
                for key in b:
                    visit(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (left, right) in enumerate(zip(a, b)):
                visit(left, right, f"{path}[{i}]")
        elif type(a) is not type(b) or a != b:
            mismatches.append(dict(field=path, actual=a, expected=b))

    visit(actual, expected, "P-S3.1")
    return dict(passed=not mismatches, bitwise=not mismatches and not within_tolerance,
                relative_tolerance=limit, maximum_relative_difference=maximum if maximum != float("inf") else "inf",
                mismatches=mismatches, within_tolerance=within_tolerance)


def compute(hashes, truth):
    from execution_stage3.opening.d3_d4_common import relative_error
    from execution_stage3.opening import decide_supp

    c = decide_supp.c
    rows = []
    for (model, n, seed, path_id), t, y in predictions(hashes):
        true_t, true_y = truth[path_id]
        require(bit_equal(t, true_t), f"Truth and prediction grids differ on S2/axis/{path_id}")
        terms = relative_error(y, true_y)
        require(isinstance(terms["e"], float), f"Undefined e on S2/axis/{path_id}: {terms['reason']}")
        rows.append(dict(family="F0", model=model, N=n, seed=seed, variant="base", axis="S2axis",
                         value=REST_TIMES[path_id], path=f"M1/S2/axis/{path_id}", **terms))
    table = c.Tables({"ERRORS": rows})
    values = tuple(REST_TIMES.values())
    comparison = decide_supp.compare_cells(table, ("F0", "D3"), ("F0", "RNO"), values)
    decision = c.result("P-S3.1", decide_supp.S3 + ":71,75", comparison["category"],
                        comparison["atomic"], comparison=comparison)
    aggregated = [
        dict(model=model, N=n, seed=seed, E=table.aggregate("F0", model, n, seed, values))
        for model, n, seed in sorted({(r["model"], r["N"], r["seed"]) for r in rows})
    ]
    return c.encode(decision), c.encode(rows), c.encode(aggregated)


def print_table(decision, comparison, out):
    grid = decision["comparison"]
    headers, seeds, medians = ["N"], ["Seeds with lower D3 error"], ["0.8 median condition"]
    for n, cell in sorted(grid["per_N"].items(), key=lambda item: int(item[0])):
        headers.append(n)
        seeds.append(f"{cell['k']}/5")
        median, = [a for a in cell["atomic"] if a["name"] == ".8 medianY-medianX"]
        medians.append("yes" if median["result"] else "no")
    for row in (headers, ["---"] * len(headers), seeds, medians):
        print("| " + " | ".join(row) + " |")
    print(f"Forward wins {grid['counts']['forward']}/5, reverse {grid['counts']['reverse']}/5, "
          f"category {decision['category']}")
    print(f"Expected decision {'matches' if comparison['passed'] else 'differs'} "
          f"(bitwise={comparison['bitwise']}, max relative difference "
          f"{comparison['maximum_relative_difference']}). {out}")
    for item in comparison["mismatches"]:
        print(f"Mismatch {item['field']}: {item['actual']} != {item['expected']}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, default=ASSETS / "truth",
                        help="Directory from regen_truth.py, or the packaged truth by default")
    parser.add_argument("--out", type=Path, default=Path.cwd() / "P4_RESULT.json")
    parser.add_argument("--cross-machine", action="store_true",
                        help="Allow relative error <= 1e-10 for comparison to recorded float hex values")
    args = parser.parse_args()
    prevent_forbidden_reads()
    configure()
    measured = Measurement()
    hashes = source_hashes(reader_manifest())
    truth = load_truth(args.truth.resolve(), hashes)
    decision, errors, aggregates = compute(hashes, truth)
    # The expected decision is located, verified and read only after the recomputation is complete.
    expected_file = PACKAGE / EXPECTED_PATH
    require(sha256(expected_file) == hashes[EXPECTED_PATH], "P4_EXPECTED.json SHA256 mismatch")
    expected = read_json(expected_file)
    comparison = compare_decision(decision, expected, TOLERANCE if args.cross_machine else 0.0)
    write_json(args.out, dict(decision=decision, per_path_errors=errors, aggregated_E=aggregates,
                              reference_check=comparison, **measured.result()))
    print_table(decision, comparison, args.out)
    return 0 if comparison["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
