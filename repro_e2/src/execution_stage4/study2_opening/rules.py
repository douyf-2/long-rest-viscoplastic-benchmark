"""Study 2 aggregation and failure rules over locked, in-memory evidence."""
from itertools import product
from math import fsum
from statistics import median

from execution_stage3.opening import d8_d9_common as v2


NS = (4, 8, 16, 32, 64)
SKELETONS = tuple(range(8))
U = {'A': (5, 20, 50, 200, 1000), 'B': (50, 200, 500, 1000, 2000)}
SAT = {card: grid[-2:] for card, grid in U.items()}
PRECISION, MISSING = '精度', '缺失'
OUTCOMES = ('X', 'Y', '0')


def comparisons(card):
    if card == 'A':
        yield 'R1', ('main', 'B2'), ('main', 'GRU'), SAT[card], tuple(range(5))
        for model in ('GRU', 'RNO'):
            for label, grid in (('主项', U[card]), ('分项', SAT[card])):
                yield f'R2-{model} {label}', ('Fx', model), ('F0', model), grid, tuple(range(20, 25))
    else:
        seeds = tuple(range(30, 35))
        for model in ('GRU', 'RNO'):
            for label, grid in (('主项', U[card]), ('分项', SAT[card])):
                yield f'E1-{model} {label}', ('Fx_B', model), ('F0_B', model), grid, seeds
            yield f'E2-{model}', ('Fx_B', model), ('Fx_A', model), U[card], seeds
        yield 'E3', ('F0_B', 'B2'), ('F0_B', 'GRU'), SAT[card], seeds


def truth_failure(lock, manifest):
    if lock['status'] != manifest['status'] or manifest['status'] not in ('PASSED', 'FAILED'):
        raise ValueError('路径终态与测试锁不符')
    if manifest['status'] == 'PASSED':
        return None
    if manifest['category'] == 'software-defect':
        raise ValueError('软件缺陷须按 §0.7 登记修订')
    failed = manifest['failed_checks']
    if not isinstance(failed, list):
        raise ValueError('failed_checks 格式不符')
    classification = PRECISION if failed else MISSING
    if (lock['failed_checks'] != failed or lock['error'] != manifest['error']
            or lock['failure_class'] != classification):
        raise ValueError('失败记录与测试锁不符')
    return classification


def grid_summary(per_n):
    if set(per_n) != set(NS):
        raise ValueError('五档集合不符')
    def category(branch):
        return '通过' if branch.count('X') >= 4 else '方向错误' if branch.count('Y') >= 4 else '效应不足'
    choices = [OUTCOMES if per_n[n] in (PRECISION, MISSING) else (per_n[n],) for n in NS]
    possible = {category(branch) for branch in product(*choices)}
    if len(possible) == 1:
        return possible.pop()
    return '精度不足' if PRECISION in per_n.values() else '不可判定'


def paired_grid(left, right, n, grid, seeds, errors, precision_paths=(), b_bad=(), *, precision_units=()):
    details, x, y = [], {}, {}
    precision = any((k, ut) in precision_paths for k in SKELETONS for ut in grid)
    precision |= n in b_bad and any(side[1] == 'B2' for side in (left, right))
    for seed in seeds:
        lx, ry = (*left, n, None if left[1] == 'B2' else seed), (*right, n, None if right[1] == 'B2' else seed)
        a, b = [], []
        for ut in grid:
            precision |= any((*unit, k, ut) in precision_units for unit in (lx, ry) for k in SKELETONS)
            common = [(k, errors.get((*lx, k, ut)), errors.get((*ry, k, ut))) for k in SKELETONS]
            common = [(k, ex, ey) for k, ex, ey in common if ex is not None and ey is not None]
            details.append(dict(seed=seed, UT=ut, skeletons=[k for k, _, _ in common], count=len(common)))
            if len(common) >= 6:
                a.append(median(ex for _, ex, _ in common))
                b.append(median(ey for _, _, ey in common))
        if len(a) == len(grid):
            x[seed], y[seed] = fsum(a)/len(a), fsum(b)/len(b)
    result = v2.win(x, y, seeds)
    outcome = (PRECISION if precision else MISSING if result['missing'] else
               'X' if result['forward'] else 'Y' if result['reverse'] else '0')
    return dict(outcome=outcome, X=x, Y=y, common=details, atomic=result['atomic'])


def r3_skeleton(cells, table):
    indices, ds, errors = [], [], []
    for i, (d, e) in enumerate(cells):
        if d is not None and e is not None:
            indices.append(i)
            ds.append(d)
            errors.append(e)
    if len(cells) != 75:
        raise ValueError('R3 单元顺序或数量不符')
    stats = v2.permutation_stats(ds, errors, indices, 'main', table) if len(indices) >= 20 else dict(
        rho=None, exceed=None, p=None, D_rank=[], e_rank=[])
    return dict(**stats, indices=indices, valid_cells=len(indices))


def r3_summary(rows, *, precision=False):
    if len(rows) != 8:
        raise ValueError('R3 骨架数不符')
    if precision:
        return dict(category='精度不足')
    if any(row['rho'] is None for row in rows):
        return dict(category='不可判定')
    rho = median(row['rho'] for row in rows)
    significant = sum(100*(1+row['exceed']) < 50005 for row in rows)
    category = ('通过' if rho >= .5 and significant >= 6 else
                '方向错误' if rho < 0. else '效应不足')
    return dict(category=category, rho_med=rho, significant=significant)
