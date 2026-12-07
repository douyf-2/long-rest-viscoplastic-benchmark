"""Regenerate and hash-check the full V2 truth for the four P4 paths."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _package import (
    ASSETS, PACKAGE, PATH_IDS, REPO, SRC, Measurement, checked_asset, configure,
    path_specs, prevent_forbidden_reads, read_json, require, sha256, utc_stamp, write_json,
)


def extract_truth(raw, target):
    import numpy as np

    with np.load(raw, allow_pickle=False) as data:
        fields = data["state_fields"].tolist()
        t, y = data["t"], data["left"][:, fields.index("eps_total")]
        require(t.dtype == y.dtype == np.float64 and t.ndim == 1 and t.shape == y.shape
                and np.all(np.diff(t) > 0) and np.isfinite(y).all(),
                f"Invalid use-level left truth arrays: {raw}")
        with target.open("xb") as stream:
            np.savez(stream, t=t, eps_total=y)


def worker(out, path_id):
    measured = Measurement()
    log = out / f"S2_axis_{path_id}_CHECK.json"
    record = dict(path=f"M1/S2/axis/{path_id}", command=[sys.executable, *sys.orig_argv[1:]])
    try:
        configure()
        from execution_stage3.opening_v2.generate import engine

        binding = read_json(ASSETS / "REGEN_BINDING.json")
        for source, expected in binding["generator_code_sha256"].items():
            require(sha256(SRC / source) == expected, f"Generator source SHA256 mismatch: {source}")
        param = checked_asset("params_d12hr_55C.json", binding["parameter_sha256"])
        record.update(expected_sha256=binding["truth_sha256"][path_id],
                      parameter_sha256=binding["parameter_sha256"],
                      test_lock_sha256=binding["test_lock_sha256"],
                      invocation=binding["invocation"])
        spec = path_specs(binding)[path_id]
        g = engine()
        path = out / "M1" / "S2" / "axis" / path_id
        path.mkdir(parents=True, exist_ok=False)
        # The generator uses ROOT for the log's relative output and for the card.
        # Bind those paths independently without changing its physics or serialization.
        g.ROOT = out
        original_model = g.old
        old = SimpleNamespace(**vars(original_model))

        def load_params(path_arg):
            require(path_arg == out / "m1" / param.name, f"Unexpected parameter source: {path_arg}")
            return original_model.load_params(param)

        old.load_params = load_params
        g.old = old
        events = g.event_table(spec["phases"])
        spec["y0_designated_starts"] = g.designated_starts(
            spec, events, g.output_table(events, spec["phases"])
        )
        cfg = binding["invocation"]
        print(f"Generating {record['path']} with gate={cfg['gate']}", flush=True)
        record["summary"] = g.m1_truth(spec, path, cfg["gate"], cfg["time_error_min"], cfg["sample"])
        raw = path / "truth.npz"
        record["actual_sha256"] = sha256(raw)
        require(record["actual_sha256"] == record["expected_sha256"],
                f"{record['path']}: truth.npz SHA256 mismatch ({record['actual_sha256']})")
        extract_truth(raw, out / f"S2_axis_{path_id}.npz")
        record["status"] = "PASSED"
        print(f"{record['path']} truth.npz SHA256 verified: {record['actual_sha256']}", flush=True)
    except Exception as exc:
        record.update(status="FAILED", error=str(exc))
        traceback.print_exc()
    finally:
        record.update(measured.result())
        write_json(log, record)
    return 0 if record["status"] == "PASSED" else 1


def run_workers(out, paths, workers):
    if workers == 1:
        for path_id in paths:
            if worker(out, path_id):
                return 1
        return 0

    waiting = iter(paths)
    running = {}
    try:
        while waiting is not None or running:
            while waiting is not None and len(running) < workers:
                path_id = next(waiting, None)
                if path_id is None:
                    waiting = None
                    break
                command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                           "--out", str(out), "--_worker", path_id]
                running[path_id] = subprocess.Popen(command)
            for path_id, process in list(running.items()):
                code = process.poll()
                if code is not None:
                    del running[path_id]
                    if code:
                        return code
            if running:
                time.sleep(0.25)
    finally:
        for process in running.values():
            process.terminate()
        for process in running.values():
            process.wait()
    return 0


def default_output():
    return Path.cwd() / f"{utc_stamp()}_REPRO_P4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--path", choices=PATH_IDS, action="append")
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument("--_worker", choices=PATH_IDS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = (args.out or default_output()).resolve()
    parts = [part.lower() for part in out.parts]
    require("data" not in parts and "execution_stage4" not in parts
            and not any("study2" in part for part in parts), f"Forbidden output directory: {out}")
    prevent_forbidden_reads()
    if args._worker:
        require(args.out is not None and out.is_dir(), "Worker needs an existing batch directory")
        return worker(out, args._worker)
    paths = args.path or PATH_IDS
    require(len(set(paths)) == len(paths), "Repeated --path")
    out.mkdir(parents=False, exist_ok=False)
    return run_workers(out, paths, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
