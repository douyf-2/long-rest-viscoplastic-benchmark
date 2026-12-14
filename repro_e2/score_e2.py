"""Reproduce prediction E2 of Study 2 (material B): rescaled (Fx_B) against
unscaled (Fx_A) cross-scale training of the recurrent network (GRU) and the
recurrent neural operator (RNO), over U+ = {50, 200, 500, 1000, 2000} s.

Evaluates the 100 checkpoints on the 40 test paths, computes per-path relative
L2 errors of total strain, the unit errors (median over the 8 skeletons, mean
over the 5 rests), the per-N comparison and the E2 categories, and checks them
against the locked records (S2_ERRORS.csv, expected/E2_EXPECTED.json)."""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ASSETS, CHECKPOINTS, EXPECTED, KEYS, PACKAGE, TRUTH, UPLUS, read_json, require, sha256, content_sha256

NS, SEEDS, MODELS = (4, 8, 16, 32, 64), (30, 31, 32, 33, 34), ('GRU', 'RNO')
FAM = {'rescaled': 'Fx_B', 'unscaled': 'Fx_A'}


def outperforms(ex, ey):
    wins = sum(a < b for a, b in zip(ex, ey))
    ratio = float(np.median(ex) / np.median(ey))
    return wins, ratio, wins >= 4 and ratio <= 0.8


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--truth', type=Path, default=TRUTH, help='folder of compact truths k??_u1?.npz')
    ap.add_argument('--errors-csv', type=Path,
                    default=PACKAGE.parent / 'supplementary_data' / 'study2' / 'S2_ERRORS.csv')
    ap.add_argument('--rtol', type=float, default=1e-10,
                    help='relative tolerance against the recorded errors (cross-machine floating point)')
    ap.add_argument('--out', type=Path, default=Path('E2_RESULT.json'))
    a = ap.parse_args()
    from _forward import forward

    rows = read_json(ASSETS / 'UPLUS_ROWS.json')['rows']
    cks = read_json(ASSETS / 'CHECKPOINT_SHA256.json')['checkpoints']
    truths = read_json(ASSETS / 'TRUTH_COMPACT_SHA256.json')
    cells = {}
    for name, h in cks.items():
        require(sha256(CHECKPOINTS / name) == h, f'checkpoint SHA256 mismatch: {name}')
        a_, b_, model, n, seed = name[:-4].split('_')  # e.g. Fx_B_GRU_N04_seed30
        cells[f'{a_}_{b_}', model, int(n[1:]), int(seed[4:])] = CHECKPOINTS / name
    errs, t0 = {}, time.time()
    for key in KEYS:
        tp = a.truth / f"{key.replace('/', '_')}.npz"
        require(content_sha256(tp) == truths[key], f'compact truth content SHA256 mismatch: {key}')
        with np.load(tp, allow_pickle=False) as z:
            t, u = z['t'], z['eps_total']
        k, ut = int(key[1:3]), UPLUS[key[4:]]
        for unit, p in cells.items():
            tt, y = forward(p, rows[key]['spec'])
            require(np.array_equal(tt, t), f'output grid differs: {key}')
            errs[(*unit, k, ut)] = float(np.linalg.norm(y - u) / np.linalg.norm(u))
        print(f'{key}: {len(cells)} units ({time.time()-t0:.0f} s)', flush=True)

    checked, worst = 0, 0.0
    with open(a.errors_csv, newline='') as f:
        for r in csv.DictReader(f):
            if r['card'] == 'B' and r['family'] in FAM.values() and r['seed']:
                key = (r['family'], r['model'], int(r['N']), int(r['seed']), int(r['skeleton']), float(r['UT']))
                if key in errs:
                    d = abs(errs[key] / float(r['e']) - 1)
                    worst, checked = max(worst, d), checked + 1
    require(checked == len(errs), f'{checked} of {len(errs)} errors found in {a.errors_csv.name}')
    require(worst <= a.rtol, f'per-path errors differ from the record by up to {worst:.2e}')

    exp = read_json(EXPECTED / 'E2_EXPECTED.json')
    result = dict(per_N={}, decision={}, per_path_errors_checked=checked, max_relative_difference=worst)
    for model in MODELS:
        nx = ny = 0
        for n in NS:
            E = {side: [float(np.mean([np.median([errs[fam, model, n, s, k, ut] for k in range(8)])
                                       for ut in UPLUS.values()])) for s in SEEDS] for side, fam in FAM.items()}
            for s, ex, ey in zip(SEEDS, E['rescaled'], E['unscaled']):
                rec = exp['per_N'][f'E2-{model}'][str(n)][str(s)]
                require(abs(ex / rec['rescaled'] - 1) <= a.rtol and abs(ey / rec['unscaled'] - 1) <= a.rtol,
                        f'unit error differs from S2_PERN.csv: {model} N={n} seed {s}')
            w, ratio, ox = outperforms(E['rescaled'], E['unscaled'])
            oy = outperforms(E['unscaled'], E['rescaled'])[2]
            nx, ny = nx + ox, ny + oy
            result['per_N'][f'{model}/N{n}'] = dict(E_rescaled=E['rescaled'], E_unscaled=E['unscaled'],
                                                    seeds_rescaled_lower=w, ratio_of_medians=ratio,
                                                    rescaled_outperforms=ox, unscaled_outperforms=oy)
            print(f'E2 {model} N={n:2d}: ratio {ratio:.3f}, rescaled lower for {w}/5 seeds, outperforms: {ox}')
        cat = 'pass' if nx >= 4 else 'wrong direction' if ny >= 4 else 'insufficient effect'
        require(cat == exp['decisions'][model], f'E2 {model}: {cat}, recorded {exp["decisions"][model]}')
        result['decision'][model] = cat
        print(f'E2 {model}: {cat} (matches the recorded category)')
    a.out.write_text(json.dumps(result, indent=1))
    print(f'All {checked} per-path errors within rtol {a.rtol:g} of S2_ERRORS.csv (max {worst:.1e}); wrote {a.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
