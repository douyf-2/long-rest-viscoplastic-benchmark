"""Minimal precision-gate case (Study 1, re-test V2): regenerate the reference
solution of in-distribution test path M1/main/ID/08 with the verified integrator,
check truth.npz and ACCURACY.csv against the locked SHA256, and apply the gate
G = min(1e-4, 0.01 e_min) to its use-level error estimate E_use of eps_total.

e_min is the smallest model error entering any Study 1 decision, taken from the
locked decision record; with it the gate fails on this path (E_use about 1.33 G),
which is why the five comparisons using this path are insufficiently precise."""
import argparse, csv, io, sys, time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _package import (ASSETS, SRC, checked_asset, configure, prevent_forbidden_reads,
                      read_json, require, sha256, utc_stamp, write_json)

KEY = 'main/ID/08'
TRUTH_SHA256 = 'f7d30f757202dbeb35965a5aae9169d63538a530fd1581a26190a92887a41b75'
ACCURACY_SHA256 = 'a391414e7ff8c3b1d48b6072cf1d480f5a83037fc327e92476b4048c1abcbe44'
E_MIN = float.fromhex('0x1.641c5dfca8c8dp-10')      # 0.0013584549298364696, locked record
E_USE_RECORDED = float.fromhex('0x1.2f1eed6459ff9p-16')  # 1.806740819301764e-05


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, help='new output directory')
    a = ap.parse_args()
    out = (a.out or Path.cwd() / f'{utc_stamp()}_PRECISION_GATE_CASE').resolve()
    prevent_forbidden_reads()
    out.mkdir(parents=False, exist_ok=False)
    configure()
    from execution_stage3.opening_v2.generate import engine
    from pilot_adapter import bind_inventory

    binding = read_json(ASSETS / 'REGEN_BINDING.json')
    for source, expected in binding['generator_code_sha256'].items():
        require(sha256(SRC / source) == expected, f'Generator source SHA256 mismatch: {source}')
    param = checked_asset('params_d12hr_55C.json', binding['parameter_sha256'])
    src = binding['pilot_inventory']
    specs, _, _ = bind_inventory(checked_asset(src['file'], src['sha256']), src['sha256']).test_specs()
    spec = next(s for s in specs if s['material'] == 'M1' and s['key'] == KEY)
    g = engine()
    path = out / 'M1' / 'main' / 'ID' / '08'
    path.mkdir(parents=True)
    g.ROOT = out
    original = g.old
    old = SimpleNamespace(**vars(original))
    old.load_params = lambda p: original.load_params(param)
    g.old = old
    events = g.event_table(spec['phases'])
    spec['y0_designated_starts'] = g.designated_starts(spec, events, g.output_table(events, spec['phases']))
    cfg = binding['invocation']
    t0 = time.process_time()
    g.m1_truth(spec, path, cfg['gate'], cfg['time_error_min'], cfg['sample'])
    cpu = time.process_time() - t0
    truth_sha, acc_sha = sha256(path / 'truth.npz'), sha256(path / 'ACCURACY.csv')
    rows = list(csv.DictReader(io.StringIO((path / 'ACCURACY.csv').read_bytes().decode('utf-8-sig'))))
    gated = [r for r in rows if r['variable'] == 'eps_total' and r['gated'] == 'True']
    require(len(gated) == 1, 'ACCURACY.csv has no unique gated eps_total row')
    e_use = float(gated[0]['E_use'])
    G = min(1e-4, 0.01 * E_MIN)
    result = dict(path=f'M1/{KEY}', truth_sha256=truth_sha, truth_sha256_match=truth_sha == TRUTH_SHA256,
                  accuracy_sha256_match=acc_sha == ACCURACY_SHA256, E_use=e_use,
                  E_use_matches_record=e_use == E_USE_RECORDED, e_min=E_MIN, G=G, E_use_over_G=e_use / G,
                  gate='FAIL: insufficiently precise' if e_use > G else 'pass',
                  gate_with_fixed_1e_4='pass' if e_use <= 1e-4 else 'FAIL', cpu_seconds=cpu)
    write_json(out / 'PRECISION_GATE_RESULT.json', result)
    for k, v in result.items():
        print(f'{k}: {v}')
    ok = result['truth_sha256_match'] and result['accuracy_sha256_match'] and e_use > G
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
