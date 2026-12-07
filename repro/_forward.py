"""Run the base D3 and RNO evaluators on the four V2 U3 input paths."""
import json
import math

from _package import MODELS, NS, PATH_IDS, SEEDS, checked_asset, path_specs, read_json, require


def units():
    for model in MODELS:
        for n in NS:
            for seed in SEEDS:
                yield model, n, seed


def unit_name(model, n, seed):
    return f"F0_{model}_N{n:02d}_s{seed:02d}"


def source_hashes(manifest):
    return {row["path"]: row["sha256"] for row in manifest["files"]}


def asset(relative, hashes):
    return checked_asset(relative, hashes[f"assets/{relative}"])


def normalize(g):
    # Match LearningInputs.norm() on the locked constants without a training reader.
    return dict(q_mean=float.fromhex(g["input"]["mean"]["hex"]),
                q_std=float.fromhex(g["input"]["std"]["hex"]),
                dt_mean=float.fromhex(g["log10_dt"]["mean"]["hex"]),
                dt_std=float.fromhex(g["log10_dt"]["std"]["hex"]),
                rms=float.fromhex(g["output"]["RMS"]["hex"]))


def checkpoint_theta(model, n, seed, g, hashes):
    import numpy as np

    path = asset(f"checkpoints/{unit_name(model, n, seed)}.npz", hashes)
    with np.load(path, allow_pickle=False) as checkpoint:
        meta = json.loads(checkpoint["metadata"].tobytes())
        identity = meta["binding"]
        theta, best = checkpoint["theta"], checkpoint["best_theta"]
        require(meta["event"] == "final" and
                (identity["family"], identity["model"], identity["N"], identity["seed"])
                == ("M1/S2/F0", model, n, seed), f"Checkpoint identity mismatch: {path}")
        require(identity["normalization"] == g, f"Checkpoint normalization mismatch: {path}")
        require(best.dtype == np.float64 and np.array_equal(theta, best) and np.isfinite(best).all(),
                f"Invalid final best_theta: {path}")
    return best


def path_inputs(binding):
    import numpy as np
    from m1s.m1s_adapter import event_table, output_table

    specs = path_specs(binding)
    cards = {}
    for path_id in PATH_IDS:
        spec = specs[path_id]
        phases = spec["phases"]
        table = output_table(event_table(phases), phases)
        t = table["t"]
        require(t.dtype == np.float64 and t[0] == 0. and np.all(np.diff(t) > 0),
                f"Invalid card grid: {spec['key']}")
        cards[path_id] = dict(t=t, x=table["qL"], xr=table["qR"], nodes=len(t),
                              duration=float(t[-1]), target=np.ones(len(t)))
    return cards


def predictions(hashes):
    import numpy as np
    from execution_stage3.d3 import d3_model
    from main_benchmark import learning_numba

    binding = read_json(asset("REGEN_BINDING.json", hashes))
    cards = path_inputs(binding)
    normalization = read_json(asset("NORMALIZATION.json", hashes))["families"]["M1/S2/F0"]
    for model, n, seed in units():
        g = normalization[str(n)]
        theta = checkpoint_theta(model, n, seed, g, hashes)
        norm = normalize(g)
        require(all(math.isfinite(v) for v in norm.values()) and norm["rms"] > 0
                and norm["q_std"] >= 0 and norm["dt_std"] >= 0, f"Invalid F0 normalization for N={n}")
        for path_id, card in cards.items():
            if model == "D3":
                _, _, y = d3_model.evaluate(theta, card, norm, gradient=False)
            else:
                _, _, y = learning_numba.evaluate("RNO", theta, card, norm, gradient=False)
            t = card["t"]
            require(y.dtype == np.float64 and y.shape == t.shape and np.isfinite(y).all(),
                    f"Invalid output: {unit_name(model, n, seed)} S2/axis/{path_id}")
            yield (model, n, seed, path_id), t, y
