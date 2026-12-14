"""§0.5：逐路径使用级误差与 A6 普通档 B 检查点（不访问测试集）。"""
import math
import numpy as np


def use_error(d1, d2, G):
    if not all(math.isfinite(v) and v >= 0 for v in (d1, d2, G)):
        raise ValueError('精度差/G 必须是非负有限数')
    p = math.log2(d1)-math.log2(d2) if d1 > d2 > 0 else None
    usable = p is not None and p >= .9
    estimate = d2/(-math.expm1(-p*math.log(2.))) if usable else max(d1, d2)
    return dict(d1=d1, d2=d2, p=p, usable_order=usable, E_use=estimate,
                passed=bool(estimate <= G) if usable else bool(d1 <= G and d2 <= G), G=G)


def from_outputs(coarse, use, fine, true, G):
    arrays = [np.asarray(a, dtype=np.float64) for a in (coarse, use, fine, true)]
    if (arrays[0].ndim != 1 or not arrays[0].size or
            not all(a.shape == arrays[0].shape and np.isfinite(a).all() for a in arrays)):
        raise ValueError('三级输出形状/有限性无效')
    den = float(np.linalg.norm(arrays[3]))
    if not den > 0 or not math.isfinite(den):
        raise ValueError('真解 L2 范数无定义；不加 epsilon')
    return use_error(float(np.linalg.norm(arrays[0]-arrays[1]))/den,
                     float(np.linalg.norm(arrays[1]-arrays[2]))/den, G)


def path_gates(rows, G):
    if not rows or len({r['path'] for r in rows}) != len(rows):
        raise ValueError('e2 逐路径精度证据缺失/重复')
    return [dict(path=r['path'], **use_error(r['d1'], r['d2'], G)) for r in rows]


def b_checkpoint_gate(groups, G):
    """20 组、各 A/B，先逐卡算 E_use，再取普通档最大值。"""
    if len(groups) != 20 or len({g['key'] for g in groups}) != 20:
        raise ValueError('B 检查点必须是 20 个不同组')
    cards = []
    for group in groups:
        if set(group['cards']) != {'A', 'B'}:
            raise ValueError('B 检查点须同时有 A/B 卡')
        for card, diffs in group['cards'].items():
            if diffs.get('tier') != 'ordinary':
                raise ValueError('B 精度门只取普通档')
            cards.append(dict(group=group['key'], card=card,
                              **use_error(diffs['d1'], diffs['d2'], G)))
    return dict(E_use=max(c['E_use'] for c in cards), passed=all(c['passed'] for c in cards), cards=cards)


def compute_b_card(row, card, use_r, G, inputs):
    from .kernels import d, b_flat
    from main_benchmark.g3_common import event_output_table
    from main_benchmark.b_checkpoint_verify import checkpoint_budget
    levels = {r: b_flat(event_output_table(card), r) for r in range(use_r-1, use_r+2)}
    budget = checkpoint_budget(row, inputs, len(levels[use_r+1][6]), 'ordinary')
    ys = [d.evaluate_b(row['model'], row['theta'], levels[r], budget)['left'] for r in range(use_r-1, use_r+2)]
    evidence = from_outputs(*ys, ys[-1], G)
    return dict(tier='ordinary', d1=evidence['d1'], d2=evidence['d2'])


def compute_b_checkpoints(rows, inputs, G, *, use_r=2, dispatch=None, parallel=None):
    """A6 卡几何/预算/核复用 V1；三级共用最细级预算，B3 rest_exact 保持默认。"""
    from .kernels import d, b_flat
    from main_benchmark.g3_common import event_output_table, NS
    from main_benchmark.b_checkpoint_verify import checkpoint_budget
    wanted = {(f, m, n) for f, ms in (('M1/main', ('B1', 'B2', 'B3')),
                                     ('M1/S2/F0', ('B2',))) for m in ms for n in NS}
    if use_r not in (2, 3) or len(rows) != 20 or {(r['family'], r['model'], r['N']) for r in rows} != wanted:
        raise ValueError('B 检查点组/使用级无效')
    if parallel is not None:
        values = iter(parallel([(row, card, use_r, G) for row in rows for card in ('A', 'B')]))
        groups = [dict(key=str((row['family'], row['model'], row['N'])),
                       cards={card: next(values) for card in ('A', 'B')}) for row in rows]
        return dict(use_r=use_r, groups=groups, **b_checkpoint_gate(groups, G))
    arrays = {c: {r: b_flat(event_output_table(c), r) for r in range(use_r-1, use_r+2)} for c in ('A', 'B')}
    groups = []
    for row in rows:
        cards = {}
        for card, levels in arrays.items():
            budget = checkpoint_budget(row, inputs, len(levels[use_r+1][6]), 'ordinary')
            ys = []
            for r in range(use_r-1, use_r+2):
                def evaluate(r=r): return d.evaluate_b(row['model'], row['theta'], levels[r], budget)['left']
                ys.append(evaluate() if dispatch is None else dispatch(
                          [row['family'], row['model'], row['N'], card, r], evaluate))
            # V1 precision_gate 使用 ordinary 最细卡输出作分母（A6 口径）。
            evidence = from_outputs(*ys, ys[-1], G)
            cards[card] = dict(tier='ordinary', d1=evidence['d1'], d2=evidence['d2'])
        groups.append(dict(key=str((row['family'], row['model'], row['N'])), cards=cards))
    return dict(use_r=use_r, groups=groups, **b_checkpoint_gate(groups, G))
