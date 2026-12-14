"""D8/D9: pure table arithmetic. No dataset/checkpoint reader or model execution.

All project code executed here is SHA checked before AST-selective loading.
The selected functions keep their original source locations; no module top-level
code, imports, decorators, training, or test-reading functions are executed.
"""
import sys
sys.dont_write_bytecode = True
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_key] = '1'
import ast
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NS = (4, 8, 16, 32, 64)
MODELS = ('GRU', 'RNO', 'e2')
UT = (.02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 200, 1000)
TS = (.1, .2, .5, 1, 2, 5, 10, 20, 50, 200, 1000)
PINNED = {
    'execution_stage3/m3_dt/m3_dt.py': '4c89dec7342056d85b78e6887bbd255269c135bcde642467ca09ffc32b076cf7',
    'execution_stage3/g2_lock/PERMUTATIONS.npz': 'b770973c13c7b15d7dca6d2ca97195bbd022dfaa2215b32e0a6e49545d1a945e',
    'execution_stage3/g2_lock/PERMUTATIONS_INDEX.json': '064eb36292aa4dd4a8212888a3ad442a9580dea78a97fa22a59a892e741818ea',
    'main_benchmark/b_numba.py': '42f272df954574c06932304aa1f05fcda04aac33dc94faa2eb6bd3f4349e3463',
}
ARRAY_SHA = {'main': 'be52761485ba5cb4eb7cfd4e3a3f632824a6a39eaf70fd211b417d9fd9ab9626',
             'S1': '2bb0c77faf89a7870a94711138ce53533d898f4fe44fbad769e12c82a3be5262'}


class ImplementationStop(ValueError):
    pass


def require(condition, message, **details):
    if not condition:
        raise ImplementationStop(message + (': ' + repr(details) if details else ''))


def checked_bytes(relative):
    raw = (ROOT / relative).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINNED[relative], 'SHA256 mismatch', file=relative)
    return raw


def load_functions(relative, names, namespace):
    """OPENING_CARD_V1_DRAFT.md:275: hash first; execute only named function ASTs."""
    tree = ast.parse(checked_bytes(relative).decode('utf-8-sig'))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in nodes} == set(names), 'Missing pinned function')
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / relative), 'exec'), namespace)
    return namespace


def m3_counts(drifts):
    """MAIN_PROTOCOL_V1_DRAFT.md:197; m3_dt.py:383-404 (counts only, not its SUPP verdict)."""
    ns = load_functions('execution_stage3/m3_dt/m3_dt.py',
                        ('median_odd', 'ext_ratio', 'ext_log10', 'combo_stats'),
                        dict(math=math, require=require, NS=NS, TS=TS, SEEDS=tuple(range(5)),
                             UNDEF='不可定义', MISSING='MISSING'))
    return ns['combo_stats'](drifts, 'formal_D')


def b2_prony_readout(D, w):
    """S2:91; b_numba.py:179-188,321-322: at q=0 A_i=-D[i+1]*w[i]."""
    D, w = np.asarray(D, float), np.asarray(w, float)
    require(D.shape == (8,) and w.shape == (7,), 'B2 Prony shape')
    require(np.all(np.isfinite(D)) and np.all(D > 0) and np.all(np.isfinite(w)), 'B2 Prony domain')
    # G2*q is exactly zero at q=0; no value of G2 is borrowed for nonzero input.
    fn = load_functions('main_benchmark/b_numba.py', ('_h',), dict(G2=2.03))['_h']
    h = fn(D, w, 0., np.zeros(16))
    A = -D[1:] * w
    return dict(A=A.tolist(), h=h)


def number(value):
    """OPENING_CARD:212: accept locked scalar encoding, retain undefined as None."""
    if isinstance(value, dict):
        if 'hex' in value:
            h = value['hex']
            return float(h) if h in ('inf', '-inf') else float.fromhex(h)
        value = value.get('value')
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return float(value) if not math.isnan(float(value)) else None
    return math.inf if value == 'inf' else None


def finite(value, nonnegative=False):
    x = number(value)
    return x if x is not None and math.isfinite(x) and (not nonnegative or x >= 0) else None


SPECTRUM_STATUSES = ('OK', '实现失败', '求谱失败')     # main_spectrum.py:69
KIND_MATHEMATICAL, KIND_ACTUAL, KIND_FAILURE = 'mathematical', 'actual', 'failure'


def spectrum_missing_kind(status):
    """Spectrum status -> D9 source flag (tstar_masks.py:617-628, same vocabulary)."""
    require(status in SPECTRUM_STATUSES, 'Spectrum status outside main_spectrum.py:69 vocabulary',
            status=status)
    if status == '实现失败':
        return KIND_ACTUAL
    if status == '求谱失败':
        return KIND_FAILURE
    return None


def dt_taus_rows(payload):
    """One family='main' SPECTRA payload -> rows of decide_main.decide_q23 (PREDICTIONS:52).

    Shared by D8 (STEP3) and D10 (STEP4 variants); D10's stability.dt_taus_rows delegates here.
    Absent units (README_D5 接口 step 1) make no row, so D8 counts them as missing.  Failed rows
    carry their source flag; an OK row with an undefined tau is mathematical.  A row whose status
    and numbers disagree is a program defect (F4).
    """
    rows = []
    for unit in payload['units']:
        if unit.get('model') not in ('GRU', 'RNO'):
            continue
        taus = unit['taus']
        fine, coarse = taus['0.01'], taus['0.5']
        # GRU solves each step label on its own (main_spectrum.py:545-547): one failure is OPENING_CARD:124 F5.
        status = next((x['status'] for x in (fine, coarse) if x['status'] != 'OK'), 'OK')
        kind = spectrum_missing_kind(status)
        a, b = number(fine['tau_slow']), number(coarse['tau_slow'])
        positive = lambda x: x is not None and math.isfinite(x) and x > 0
        usable = positive(a) and positive(b)
        require(not any(x['status'] != 'OK' and positive(y) for x, y in ((fine, a), (coarse, b))),
                'Failed spectrum carries finite taus', model=unit['model'], N=unit['N'], seed=unit['seed'])
        if status == 'OK' and not usable and (a is None or b is None):
            kind = KIND_MATHEMATICAL
        rows.append(dict(family='main', model=unit['model'], N=unit['N'], seed=unit['seed'],
                         tau_0p01=fine['tau_slow'], tau_0p5=coarse['tau_slow'], missing_kind=kind,
                         spectral_valid=status == 'OK' and kind is None,
                         reason='' if status == 'OK' else '谱状态：%s' % status))
    return rows



def encode(obj):
    """OPENING_CARD:212: output decimal and exact hex; never emit JSON NaN/Infinity."""
    if isinstance(obj, np.ndarray):
        return encode(obj.tolist())
    if isinstance(obj, np.generic):
        return encode(obj.item())
    if isinstance(obj, float):
        require(not math.isnan(obj), 'NaN cannot be encoded')
        return {'value': 'inf' if obj == math.inf else '-inf' if obj == -math.inf else obj,
                'hex': obj.hex()}
    if isinstance(obj, dict):
        if set(obj) == {'value', 'hex'}:
            # Locked input scalars may already be encoded; preserve one encoding layer.
            value = number(obj)
            require(value is not None, 'Invalid pre-encoded scalar')
            return encode(value)
        return {str(k): encode(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode(v) for v in obj]
    return obj


# 条文: MAIN_PROTOCOL_V1_DRAFT.md:231-244。
def atom(name, lhs, relation, rhs):
    """MAIN_PROTOCOL:233-244: signed comparison margin (positive on the > side)."""
    a, b = number(lhs), number(rhs)
    known = a is not None and b is not None
    result = None if not known else {'>': a > b, '>=': a >= b, '<': a < b, '<=': a <= b}[relation]
    margin = None if not known else a-b if relation in ('>', '>=') else b-a
    if margin is not None and math.isnan(margin):
        margin = None
    return dict(name=name, value=lhs, threshold=rhs, relation=relation, margin=margin, result=result)


def all3(values):
    return False if False in values else None if None in values else True


def any3(values):
    return True if True in values else None if None in values else False


def result(pid, source, category, atomic=(), **extra):
    return dict(prediction_id=pid, source=source, category=category, atomic=list(atomic),
                counts=extra.pop('counts', {}), missing=extra.pop('missing', []), **extra)


NOT_PASSED = '未通过（封存条文未定类别）'


def not_passed(pid, source, atomic=(), **extra):
    """README_D8_D9.md:56 (作者决定 A1/A2/A4): gate false, sealed text names no category."""
    return result(pid, source, NOT_PASSED, atomic, **extra)


def rank(values):
    """MAIN_PROTOCOL:193-195; PREDICTIONS:29: finite ties average, +inf ties max rank."""
    require(all(v is not None and not math.isnan(v) for v in values), 'Invalid rank input')
    out = [0.] * len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        r = float(len(values)) if values[order[i]] == math.inf else (i+1+j)/2
        for k in order[i:j]:
            out[k] = r
        i = j
    return out


def corr(a, b):
    """MAIN_PROTOCOL:195: constant ranks undefined; no epsilon or correlation clipping."""
    if len(a) < 2:
        return None
    av, bv = math.fsum(a)/len(a), math.fsum(b)/len(b)
    x, y = [v-av for v in a], [v-bv for v in b]
    xx, yy = math.fsum(v*v for v in x), math.fsum(v*v for v in y)
    return None if xx == 0 or yy == 0 else math.fsum(v*w for v, w in zip(x, y))/math.sqrt(xx*yy)


def permutations(key):
    """OPENING_CARD:263,313; PERMUTATIONS_INDEX.json:7,1278; validate before np.load."""
    index_raw = checked_bytes('execution_stage3/g2_lock/PERMUTATIONS_INDEX.json')
    raw = checked_bytes('execution_stage3/g2_lock/PERMUTATIONS.npz')
    import io
    index = json.loads(index_raw)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        arr = z[key].copy()
    require(arr.shape == (10000, 75) and arr.dtype.str == '<i2', 'Permutation shape/dtype')
    require(hashlib.sha256(arr.tobytes()).hexdigest() == ARRAY_SHA[key] == index['tables'][key]['array_sha256'],
            'Permutation array SHA')
    require(np.all(np.sort(arr, axis=1) == np.arange(75)), 'Not permutations')
    return arr


def project_permutation(full, valid_indices):
    """PERMUTATIONS_INDEX.json:7: filter full permutation order, then map to valid-table indices."""
    mapping = {v: i for i, v in enumerate(valid_indices)}
    return [mapping[int(v)] for v in full if int(v) in mapping]


def permutation_stats(D, e, indices, key, full_table=None):
    """MAIN_PROTOCOL:195: >= exceedances, p=(1+integer)/10001; never round p."""
    dr, er = rank(D), rank(e)
    rho = corr(dr, er)
    if rho is None:
        return dict(rho=None, exceed=None, p=None, D_rank=dr, e_rank=er)
    table = permutations(key) if full_table is None else full_table
    require(len(table) == 10000, '10000 permutations required')
    exceed = 0
    for row in table:
        perm = project_permutation(row, indices)
        require(len(perm) == len(er), 'Projected permutation incomplete')
        exceed += int(corr(dr, [er[i] for i in perm]) >= rho)
    return dict(rho=rho, exceed=exceed, p=(1+exceed)/10001, D_rank=dr, e_rank=er)


# 条文: MAIN_PREDICTIONS_V1.md:50; MAIN_SUPPLEMENT_S1_DRAFT.md:60,66。
def correlation_category(rho, exceed, valid_cells):
    """PREDICTIONS:50; S1:60,66. Integer p<.05 iff 100*(1+exceed)<5*10001."""
    if valid_cells < 20 or rho is None:
        return '不可判定'
    if rho >= .5 and 100*(1+exceed) < 5*10001:
        return '通过'
    return '方向错误' if rho < 0 else '效应不足'


# 条文: MAIN_PREDICTIONS_V1.md:23; MAIN_SUPPLEMENT_S2_DRAFT.md:59; MAIN_SUPPLEMENT_S3_DRAFT.md:71。
def win(x, y, seeds=tuple(range(5))):
    """PREDICTIONS:23; S2:59; S3:71: paired 4/5 plus <=.8 medians (B may be single)."""
    xv = [finite(x.get(s), True) for s in seeds]
    yv = [finite(y.get(s), True) for s in seeds] if isinstance(y, dict) else [finite(y, True)]*5
    if None in xv or None in yv:
        return dict(forward=None, reverse=None, atomic=[], missing=True)
    mx, my = median(xv), median(yv)
    a = [atom('seed_%s: Y-X' % s, b-a, '>', 0.) for s, a, b in zip(seeds, xv, yv)]
    b = [atom('seed_%s: X-Y' % s, a-b, '>', 0.) for s, a, b in zip(seeds, xv, yv)]
    k, kr = sum(t['result'] for t in a), sum(t['result'] for t in b)
    a += [atom('4/5', k, '>=', 4), atom('.8 medianY-medianX', .8*my-mx, '>=', 0.)]
    b += [atom('reverse 4/5', kr, '>=', 4), atom('.8 medianX-medianY', .8*mx-my, '>=', 0.)]
    return dict(forward=k >= 4 and mx <= .8*my, reverse=kr >= 4 and my <= .8*mx,
                atomic=a+b, k=k, k_reverse=kr, median_X=mx, median_Y=my, missing=False)


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:59; MAIN_SUPPLEMENT_S3_DRAFT.md:71。
def grid_comparison(per_n):
    """S2:59; S3:71: fixed denominator 5 N; incomplete results are not negated."""
    missing = [n for n in NS if per_n[n]['forward'] is None]
    k = sum(per_n[n]['forward'] is True for n in NS)
    kr = sum(per_n[n]['reverse'] is True for n in NS)
    category = '不可判定' if missing else '通过' if k >= 4 else '方向错误' if kr >= 4 else '效应不足'
    return dict(category=category, forward=None if missing else k >= 4,
                reverse=None if missing else kr >= 4, counts=dict(forward=k, reverse=kr, total=5),
                per_N=per_n, missing=missing,
                atomic=[atom('N forward >=4', k, '>=', 4), atom('N reverse >=4', kr, '>=', 4)])


class Tables:
    """Only in-memory locked tables. No path lookup, glob, dataset/checkpoint loading."""
    def __init__(self, bundle, variant='base'):
        self.bundle, self.variant = bundle, variant

    def rows(self, key):
        obj = self.bundle.get(key, [])
        return obj.get('rows', obj.get('units', [])) if isinstance(obj, dict) else obj

    def one(self, key, **query):
        rows = [r for r in self.rows(key) if r.get('variant', 'base') == self.variant and
                all(r.get(k) == v for k, v in query.items())]
        require(len(rows) <= 1, 'Duplicate locked row', table=key, query=query)
        return rows[0] if rows else None

    def error(self, family, model, n, seed, axis, value):
        r = self.one('ERRORS', family=family, model=model, N=n, seed=seed, axis=axis, value=value)
        if r is None or r.get('status', 'OK') != 'OK':
            return None
        return finite(r.get('e'), True)

    def id_error(self, model, n, seed):
        r = self.one('MEDIANS', family='main', model=model, N=n, seed=seed, axis='ID')
        if r is None or r.get('path_count') != 16 or r.get('missing_count') != 0:
            return None
        return finite(r.get('e'), True)

    def aggregate(self, family, model, n, seed, values, axis='S2axis'):
        es = [self.error(family, model, n, seed, axis, v) for v in values]
        return None if None in es else math.fsum(es)/len(es)


def correlation_table(t, section='PQ21', family='main', seeds=tuple(range(5)), key='main', full_table=None):
    """PREDICTIONS:29-30,50; MAIN_PROTOCOL:46,193-195; S1:50-68; OPENING_CARD:124,263.

    Shared by D8 (P-Q2.1) and D9 (S-Q2.1-decay); README_D1_FIX §2.2 moves it here so that
    decide_supp.py does not pin decide_main.py.  Consume the already locked D/mask, never change
    classification based on e.  A6: spectral_valid must agree with the required numeric before a
    row can be ranked; contradictory rows reject the adaptation instead of being dropped.
    """
    rows, ds, es, indices, failures, missing_rows, rejected = [], [], [], [], [], [], []
    field = 'D_decay' if section == 'S1' else 'D'
    for index, (m, n, s) in enumerate((m, n, s) for m in MODELS for n in NS for s in seeds):
        r = t.one(section, family=family, model=m, N=n, seed=s)
        axis, value = ('S1', 200) if family == 'S1' else ('UT', 200)
        erow = t.one('ERRORS', family=family, model=m, N=n, seed=s, axis=axis, value=value)
        e = t.error(family, m, n, s, axis, value)
        raw_d = None if r is None else r.get(field)
        d = number(raw_d)
        spectral = None if r is None else r.get('spectral_valid')
        kind = None if r is None else r.get('missing_kind')
        reason = (r.get('reason', '') if r else '缺锁定掩码行')
        mathematical_e = erow is not None and erow.get('e') == '分母为零'
        note = ''
        if r is None:
            state = 'missing_row'
            missing_rows.append(dict(model=m, N=n, seed=s, kind='missing_row', reason=reason))
        elif spectral is True:
            if d is None or not (math.isfinite(d) or d == math.inf) or d < 0:
                state = 'rejected'
                rejected.append(dict(model=m, N=n, seed=s, field=field, value=raw_d,
                                     kind='spectral_valid_without_required_numeric',
                                     reason='spectral_valid=True 但 %s 缺失/非有限/负数' % field))
            elif kind == 'precision':
                state = 'failure'
                failures.append(dict(model=m, N=n, seed=s, kind='precision', reason=reason or '精度不足'))
            elif kind is not None:
                state = 'rejected'
                rejected.append(dict(model=m, N=n, seed=s, kind='source_flag_conflict',
                                     missing_kind=kind,
                                     reason='spectral_valid=True 与 missing_kind=%r 矛盾' % (kind,)))
            elif erow is None:
                state = 'failure'
                failures.append(dict(model=m, N=n, seed=s, kind='error_missing', reason='缺 UT200 误差行'))
            elif e is None and not mathematical_e:
                state = 'failure'
                failures.append(dict(model=m, N=n, seed=s, kind='nonfinite', reason='UT200 误差非有限'))
            elif e is None:
                state = 'mathematical'
                note = 'e 分母为零，数学缺失'
            else:
                state = 'valid'
        elif spectral is False:
            if kind == 'mathematical':
                state = 'mathematical'
            elif kind in ('actual', 'failure'):
                state = 'failure'
                failures.append(dict(model=m, N=n, seed=s, kind='actual_failure', reason=reason or '实际求谱失败'))
            elif kind == 'numerical':
                state = 'failure'
                failures.append(dict(model=m, N=n, seed=s, kind='nonfinite', reason=reason or '非有限'))
            elif kind == 'precision':
                state = 'failure'
                failures.append(dict(model=m, N=n, seed=s, kind='precision', reason=reason or '精度不足'))
            else:
                state = 'rejected'
                rejected.append(dict(model=m, N=n, seed=s, kind='unlabelled_invalid_spectrum',
                                     missing_kind=kind, reason=reason or 'spectral_valid=False 缺来源标志'))
        else:
            state = 'rejected'
            rejected.append(dict(model=m, N=n, seed=s, kind='spectral_flag_unreadable',
                                 spectral_valid=spectral, reason='spectral_valid 缺失或非布尔'))
        valid = state == 'valid'
        row = dict(model=m, N=n, seed=s, t_star_ref=None if r is None else r.get('t_star_ref'),
                   e_ut200=None if erow is None else erow.get('e'),
                   tau_slow=None if r is None else r.get('tau_slow', r.get('tau_decay')),
                   D=d, D_rank=None, e_rank=None, valid=valid, state=state,
                   missing_kind=kind, reason=note or (reason if not valid else ''))
        rows.append(row)
        if valid:
            ds.append(d); es.append(e); indices.append(index)
    failure_counts = {}
    for failure in failures:
        failure_counts[failure['kind']] = failure_counts.get(failure['kind'], 0) + 1
    if rejected:
        return dict(rows=rows, valid_cells=len(ds), rho=None, exceed=None, p=None,
                    verdict='不可判定', atomic=[atom('valid cells', len(ds), '>=', 20)],
                    margins={}, permutation=dict(key=key, array_sha256=ARRAY_SHA[key]),
                    failures=failures, failure_counts=failure_counts,
                    missing_rows=missing_rows, rejected=rejected,
                    ties=dict(D=len(ds)-len(set(ds)), e=len(es)-len(set(es))),
                    status='implementation_stop')
    stats = permutation_stats(ds, es, indices, key, full_table)
    for i, dr, er in zip(indices, stats['D_rank'], stats['e_rank']):
        rows[i]['D_rank'], rows[i]['e_rank'] = dr, er
    category = correlation_category(stats['rho'], stats['exceed'], len(ds))
    if failures or missing_rows:
        category = '不可判定'
    atomic = [atom('valid cells', len(ds), '>=', 20), atom('rho', stats['rho'], '>=', .5),
              atom('rho direction', stats['rho'], '<', 0.),
              atom('integer p numerator *100', None if stats['exceed'] is None else 100*(1+stats['exceed']), '<', 50005)]
    return dict(rows=rows, valid_cells=len(ds), rho=stats['rho'], exceed=stats['exceed'], p=stats['p'],
                verdict=category, atomic=atomic, margins={a['name']: a['margin'] for a in atomic},
                permutation=dict(key=key, array_sha256=ARRAY_SHA[key]), failures=failures,
                failure_counts=failure_counts, missing_rows=missing_rows, rejected=rejected,
                ties=dict(D=len(ds)-len(set(ds)), e=len(es)-len(set(es))))


def formal_refused():
    """OPENING_CARD:32,123,275: conventions need author confirmation before formal use."""
    raise ImplementationStop('Formal D8/D9 stopped before any table/path read: see README_D8_D9.md 待作者决定; '
                             'ledger/registry integration and author-confirmed conventions required')
