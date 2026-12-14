"""Card-bound Study 2 entry points for the sealed A6 and STEP1 reductions."""

from dataclasses import dataclass
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
from types import FunctionType, SimpleNamespace

import generate_datasets as a6
from m1s import a2_gates


@dataclass(frozen=True)
class ParameterCard:
    path: Path
    sha256: str
    values: dict

    @classmethod
    def load(cls, path):
        path = Path(path)
        raw = path.read_bytes()
        values = json.loads(raw.decode("utf-8"))
        gamma = float(values["Gamma_s"])
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("Gamma_s 须为正有限数")
        return cls(path, sha256(raw).hexdigest(), values)

    def tstar(self, y):
        if y < 0:
            raise ValueError("A2 negative y0")
        return y**.7 / (.7 * float(self.values["Gamma_s"]))

    def manifest(self):
        return dict(path=self.path.resolve().relative_to(a6.ROOT).as_posix(),
                    sha256=self.sha256)


def bind(function, namespace):
    """Reuse a pure Python function with local globals and its original defaults."""
    bound = FunctionType(function.__code__, namespace, function.__name__,
                         function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("原代码绑定位置已变化：" + old)
    return source.replace(old, new, 1)


def truth_engine(card):
    gates = dict(vars(a2_gates), tstar=card.tstar)
    scope = dict(vars(a6), tstar=card.tstar,
                 refinement=bind(a2_gates.refinement, gates),
                 sensitivity=bind(a2_gates.sensitivity, gates))
    # The closed-form check already accepts P. Replace only the A6 card read
    # and pass the same card values into that check and the integrators.
    source = inspect.getsource(a6.m1_truth)
    source = replace_once(source, "sample):", "sample, P):")
    source = replace_once(source, "    P = old.load_params(ROOT/'m1/params_d12hr_55C.json')\n", "")
    exec(compile(source, a6.__file__, "exec"), scope)
    return scope["m1_truth"]


def generate_truth(card_path, spec, out, *, gate, time_min, sample):
    """Generate one supplied M1 path and write its card-bound data manifest."""
    card = ParameterCard.load(card_path)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(parameter_card=card.manifest(), path_key=spec["key"], status="RUNNING")
    a6.dump(out / "MANIFEST.json", manifest)
    try:
        truth_engine(card)(spec, out, gate, time_min, sample, card.values)
    except Exception:
        manifest["status"] = "FAIL"
        a6.dump(out / "MANIFEST.json", manifest)
        raise
    manifest.update(status="PASS", files_sha256={
        name: a6.sha(out / name) for name in a6.M1_FILES if name != "MANIFEST.json"
    })
    a6.dump(out / "MANIFEST.json", manifest)


def closed_form(card_path, events, table):
    """A6's independent constant-amplitude reference, with an explicit card."""
    return a6.constant_amplitude(events, table, ParameterCard.load(card_path).values)


def build_tstar_ref(card_path, source, entries, out):
    """Write the card-bound STEP1 reference for the supplied reader and entries."""
    from execution_stage3.opening_v2.references import load

    card = ParameterCard.load(card_path)
    opening = load("execution_stage3/opening/tstar_masks.py")
    scope = dict(vars(opening), a2_gates=SimpleNamespace(tstar=card.tstar))
    scope["tstar_of"] = bind(opening.tstar_of, scope)
    table = bind(opening.build_tstar_ref, scope)(source, entries)
    table["parameter_card"] = card.manifest()
    a6.dump(out / "TSTAR_REF.json", table)
    return table
