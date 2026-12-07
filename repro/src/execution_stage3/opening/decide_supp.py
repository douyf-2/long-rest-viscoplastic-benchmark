"""OPENING_CARD V1 D9: S1/S2/S3 table decisions; no tests/truth/checkpoints read."""
import sys
sys.dont_write_bytecode = True
import hashlib
import types
from pathlib import Path
PINNED = {'d8_d9_common.py': '9f7ef36e6e7f170b219ef58d9e690ece5e906496e1d838c5a6db247aff9d732c'}


def _load(name, module_name):
    path = Path(__file__).with_name(name)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINNED[name]:
        raise RuntimeError('D9 SHA256 mismatch before import: '+name)
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


# Shared table arithmetic lives in d8_d9_common.py; loaded with SHA-256 verification.
c = _load('d8_d9_common.py', 'opening_supp_common')
import math
from fractions import Fraction

S1 = 'MAIN_SUPPLEMENT_S1_DRAFT.md'
S2 = 'MAIN_SUPPLEMENT_S2_DRAFT.md'
S3 = 'MAIN_SUPPLEMENT_S3_DRAFT.md'
SEEDS = tuple(range(20, 25))
NS = c.NS


# 条文: MAIN_SUPPLEMENT_S1_DRAFT.md:15,46,50-68。
def decide_s1(t, full_table=None):
    """S1:15,46,50-68: decay only, mathematical exclusions; actual failures forbid a pass."""
    table = c.correlation_table(t, section='S1', family='S1', seeds=tuple(range(10, 15)),
                                   key='S1', full_table=full_table)
    d = c.result('S-Q2.1-decay', S1+':15,46,50-68', table['verdict'], table['atomic'],
                 counts=dict(valid_cells=table['valid_cells'], failures=len(table['failures']),
                             missing_rows=len(table['missing_rows']), rejected=len(table['rejected']),
                             **table['failure_counts']),
                 missing=table['failures'] + table['missing_rows'] + table['rejected'],
                 rejected=table['rejected'], table=table)
    if table.get('status'):
        d['status'] = table['status']
    return d


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:57-61; MAIN_SUPPLEMENT_S3_DRAFT.md:69-71。
def compare_cells(t, x, y, values):
    """S2:57-61; S3:69-71: equal UT averages then paired seeds, not pooled nodes."""
    per_n = {n: c.win({s: t.aggregate(x[0], x[1], n, s, values) for s in SEEDS},
                      {s: t.aggregate(y[0], y[1], n, s, values) for s in SEEDS}, SEEDS) for n in NS}
    return c.grid_comparison(per_n)


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:57-61。
def decide_d2(t):
    """S2:57-61: model-specific U+ conclusion and preregistered 200/1000 subitem."""
    models = {}
    for m in c.MODELS:
        models[m] = dict(U_plus=compare_cells(t, ('Fx', m), ('F0', m), (5, 20, 50, 200, 1000)),
                         saturation=compare_cells(t, ('Fx', m), ('F0', m), (200, 1000)))
    return c.result('S2-D2', S2+':57-61', '逐模型判定', models=models)


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:69-74。
def partial_ranks(D, e, F, strata):
    """S2:69-74: M_Z rD/M_Z re, M_Z2 F/M_Z2 re. No p value.

    Convention X3_EXACT_RANK_ALGEBRA: dummy-stratum centering followed by the one
    extra regressor is algebraically the joint least-squares projection (Frisch-Waugh-Lovell).
    Ranks are integers/half-integers; rational arithmetic detects exact
    redundant columns/zero residuals without a tolerance. Coefficients are
    reported as float64. This is not a numerical or interval certification.
    """
    rd, re = c.rank(D), c.rank(e)
    require = c.require
    require(len(D) == len(e) == len(F) == len(strata), 'X3 vector lengths')

    def center(values):
        out = [Fraction(v) for v in values]
        for layer in set(strata):
            idx = [i for i, s in enumerate(strata) if s == layer]
            avg = sum((out[i] for i in idx), Fraction(0))/len(idx)
            for i in idx:
                out[i] -= avg
        return out

    def dot(x, y):
        return sum((a*b for a, b in zip(x, y)), Fraction(0))

    def remove(x, z):
        zz = dot(z, z)
        return x.copy() if zz == 0 else [a-dot(x, z)/zz*b for a, b in zip(x, z)]

    def coefficient(x, y):
        xx, yy = dot(x, x), dot(y, y)
        if xx == 0 or yy == 0:
            return None
        return float(dot(x, y)/xx) * math.sqrt(float(xx/yy))

    d0, e0, f0 = center(rd), center(re), center(F)
    d, v = remove(d0, f0), remove(e0, f0)
    f, w = remove(f0, d0), remove(e0, d0)
    rho_d, rho_f = coefficient(d, v), coefficient(f, w)
    layers = len(set(strata))
    return dict(rho_D=rho_d, rho_F=rho_f, D_rank=rd, e_rank=re,
                residuals=dict(d=[float(x) for x in d], v=[float(x) for x in v],
                               f=[float(x) for x in f], w=[float(x) for x in w]),
                rank_Z=layers+int(dot(f0, f0) != 0), rank_Z2=layers+int(dot(d0, d0) != 0),
                family_identifiable=dot(f, f) != 0,
                zero_norm_D=dot(d, d) == 0 or dot(v, v) == 0,
                zero_norm_F=dot(f, f) == 0 or dot(w, w) == 0,
                projection_policy='X3_EXACT_RANK_ALGEBRA (作者决定 A5)')


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:78-83。
def x3_category(rho_D, rho_F):
    """S2:78-83: two descriptive strength conditions, independent of p."""
    if rho_D is None or rho_F is None:
        return '不可判定'
    a, b = rho_D >= .5, rho_F <= -.5
    return '两类关联并存' if a and b else '达到预定强度的 D–e 条件秩关联' if a else \
           '控制标量 D 后仍存在训练族关联' if b else '其余（未达预定描述强度）'


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:67-83,120。
def decide_x3(t):
    """S2:67-83,120: fixed 150 rows; >=20 valid, >=4 complete layers, each included cell >=3.

    A6: a locked row with spectral_valid=True but no required D rejects the
    adaptation; it is neither silently dropped nor counted as valid.
    """
    rows, valid, failure, rejected = [], [], [], []
    for family in ('F0', 'Fx'):
        for m in c.MODELS:
            for n in NS:
                for s in SEEDS:
                    mask = t.one('S2X3', family=family, model=m, N=n, seed=s)
                    erow = t.one('ERRORS', family=family, model=m, N=n, seed=s, axis='S2axis', value=200)
                    e = t.error(family, m, n, s, 'S2axis', 200)
                    raw_d = None if mask is None else mask.get('D')
                    D = c.number(raw_d)
                    spectral = None if mask is None else mask.get('spectral_valid')
                    kind = None if mask is None else mask.get('missing_kind')
                    reason = (mask.get('reason', '') if mask else '缺锁定掩码行')
                    if mask is None:
                        state = 'missing_row'
                        failure.append(dict(family=family, model=m, N=n, seed=s, kind='missing_row', reason=reason))
                    elif spectral is True:
                        if D is None or not (math.isfinite(D) or D == math.inf) or D < 0:
                            state = 'rejected'
                            rejected.append(dict(family=family, model=m, N=n, seed=s, D=raw_d,
                                                 kind='spectral_valid_without_required_numeric',
                                                 reason='spectral_valid=True 但 D 缺失/非有限/负数'))
                        elif kind == 'precision':
                            state = 'precision'
                            failure.append(dict(family=family, model=m, N=n, seed=s, kind='precision',
                                                reason=reason or '精度不足'))
                        elif kind is not None:
                            state = 'rejected'
                            rejected.append(dict(family=family, model=m, N=n, seed=s,
                                                 kind='source_flag_conflict', missing_kind=kind,
                                                 reason='spectral_valid=True 与 missing_kind=%r 矛盾' % (kind,)))
                        elif erow is None:
                            state = 'error_missing'
                            failure.append(dict(family=family, model=m, N=n, seed=s, kind='error_missing',
                                                reason='缺 S2axis UT200 误差行'))
                        elif e is None and erow.get('e') != '分母为零':
                            state = 'nonfinite'
                            failure.append(dict(family=family, model=m, N=n, seed=s, kind='nonfinite',
                                                reason='S2axis UT200 误差非有限'))
                        elif e is None:
                            state = 'mathematical'
                        else:
                            state = 'valid'
                    elif spectral is False:
                        if kind == 'mathematical':
                            state = 'mathematical'
                        elif kind in ('actual', 'failure'):
                            state = 'actual_failure'
                            failure.append(dict(family=family, model=m, N=n, seed=s, kind='actual_failure',
                                                reason=reason or '实际求谱失败'))
                        elif kind == 'numerical':
                            state = 'nonfinite'
                            failure.append(dict(family=family, model=m, N=n, seed=s, kind='nonfinite',
                                                reason=reason or '非有限'))
                        elif kind == 'precision':
                            state = 'precision'
                            failure.append(dict(family=family, model=m, N=n, seed=s, kind='precision',
                                                reason=reason or '精度不足'))
                        else:
                            state = 'rejected'
                            rejected.append(dict(family=family, model=m, N=n, seed=s,
                                                 kind='unlabelled_invalid_spectrum', missing_kind=kind,
                                                 reason=reason or 'spectral_valid=False 缺来源标志'))
                    else:
                        state = 'rejected'
                        rejected.append(dict(family=family, model=m, N=n, seed=s,
                                             kind='spectral_flag_unreadable', spectral_valid=spectral,
                                             reason='spectral_valid 缺失或非布尔'))
                    r = dict(family=family, model=m, N=n, seed=s, D=D, D_raw=raw_d, e=e, mask=mask,
                             spectral_valid=spectral, missing_kind=kind, state=state,
                             valid=state == 'valid', reason=reason)
                    rows.append(r)
                    if r['valid']:
                        valid.append(r)
    counts = {(m, n, f): sum(r['model'] == m and r['N'] == n and r['family'] == f for r in valid)
              for m in c.MODELS for n in NS for f in ('F0', 'Fx')}
    layers = sum(counts[(m, n, 'F0')] == counts[(m, n, 'Fx')] == 5 for m in c.MODELS for n in NS)
    # A cell with no valid row is not included; no dropping a cell that has 1 or 2 rows.
    thin = [dict(model=m, N=n, family=f, count=k) for (m, n, f), k in counts.items() if 0 < k < 3]
    stats = {} if rejected else (partial_ranks([r['D'] for r in valid], [r['e'] for r in valid],
                                                [int(r['family'] == 'Fx') for r in valid],
                                                [(r['model'], r['N']) for r in valid]) if valid else {})
    rd, rf = stats.get('rho_D'), stats.get('rho_F')
    atoms = [c.atom('valid rows', len(valid), '>=', 20), c.atom('complete layers', layers, '>=', 4),
             c.atom('thin included cells', len(thin), '<=', 0),
             c.atom('rho_D', rd, '>=', .5), c.atom('rho_F', rf, '<=', -.5)]
    category = x3_category(rd, rf)
    if len(valid) < 20 or layers < 4 or thin or failure or rejected:
        category = '不可判定'
    state_counts = {name: 0 for name in ('mathematical', 'actual_failure', 'nonfinite',
                                        'precision', 'missing_row', 'error_missing',
                                        'unexplained', 'rejected')}
    for r in rows:
        state_counts[r['state']] = state_counts.get(r['state'], 0) + 1
    state_counts.pop('valid', None)
    out = c.result('S2-X3', S2+':67-83,120', category, atoms, rows=rows, statistics=stats,
                   counts=dict(valid=len(valid), complete_layers=layers,
                               per_cell=[dict(model=m, N=n, family=f, valid=k) for (m, n, f), k in counts.items()],
                               **state_counts),
                   missing=failure, thin_cells=thin, incomplete=bool(failure or rejected), rejected=rejected,
                   direction_note='与谱正相关方向相反' if rd is not None and rd < 0 else '',
                   formal_status='作者决定 A5：X3_EXACT_RANK_ALGEBRA，无 p 值')
    if rejected:
        out['status'] = 'implementation_stop'
    return out


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:91-99。
def d1a_bound(p, A, a, phat, Ahat, ahat, T):
    """S2:91-99: stable rate-order pairing (ties original index), B(T), T-independent C."""
    vals = [p, phat, T] + list(A)+list(a)+list(Ahat)+list(ahat)
    c.require(len(A) == len(a) == len(Ahat) == len(ahat) == 7, 'D1a seven Prony terms')
    c.require(all(c.finite(v) is not None for v in vals), 'D1a finite parameters')
    c.require(T >= 0 and all(x > 0 for x in list(a)+list(ahat)), 'D1a positive rate / time')
    ia, ih = sorted(range(7), key=lambda i: a[i]), sorted(range(7), key=lambda i: ahat[i])
    a, A = [a[i] for i in ia], [A[i] for i in ia]
    ahat, Ahat = [ahat[i] for i in ih], [Ahat[i] for i in ih]
    dp = abs(phat-p)
    B = math.fsum([dp]+[abs(h-v)*math.exp(-b*T) for h, v, b in zip(Ahat, A, ahat)]+
                  [abs(v)*abs(b-u)*T*math.exp(-min(b, u)*T) for v, u, b in zip(A, a, ahat)])
    C = math.fsum([dp]+[abs(h-v) for h, v in zip(Ahat, A)]+
                  [abs(v)*abs(b-u)/(math.e*min(b, u)) for v, u, b in zip(A, a, ahat)])
    return dict(B=B, C=C, truth_pairing=ia, B2_pairing=ih,
                epsilon_analytic=math.fsum([p]+[v*math.exp(-u*T) for v, u in zip(A, a)]),
                epsilon_hat_analytic=math.fsum([phat]+[v*math.exp(-u*T) for v, u in zip(Ahat, ahat)]))


# 条文: MAIN_PROTOCOL_V1_DRAFT.md:233; MAIN_SUPPLEMENT_S2_DRAFT.md:118-120。
def stable_inequality(base, variants):
    """MAIN_PROTOCOL:233; S2:118-120: zero margin exact agreement accepted; no positive floor."""
    if base['result'] is None or any(v['result'] is None for v in variants):
        return dict(stable=False, reason='缺失', delta=None)
    if not variants:
        return dict(stable=False, reason='缺少预定数值复核', delta=None)
    margin = base['margin']
    if margin is None or any(v['margin'] is None for v in variants):
        return dict(stable=False, reason='裕量不可定义', delta=None)
    delta = max(abs(v['margin']-margin) for v in variants)
    same = all(v['result'] == base['result'] for v in variants)
    return dict(stable=delta <= abs(margin)/10 and same, delta=delta, margin=margin,
                boolean_agreement=same, relation=base['relation'])


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:91-99,118-120; OPENING_CARD_V1_DRAFT.md:239,387。
def decide_d1a(t):
    """S2:91-99,118-120; OPENING_CARD:239,387: ten B2 sets, S2/axis/11 only, independent point errors.

    Base-variant convention (scheme A, base t*): this function only decides the BASE
    atoms.  Each variant assembles its own D1a rows in its STEP4 bundle and is re-decided by D10's
    generic judge/stabilize; D1A_INPUTS.json is read-only here.  A point carries independent PCF
    epsilon/epsilon_hat; the bound is computed from those same outputs, so a point whose atoms hold
    is a consistency check of the derivation, not a discovery.

    Convention for undefined atoms: a (family, N, T) point that exists but whose atoms are
    undefined (a non-finite point value or bound) counts as 缺点, so the decision is 不可判定.
    """
    out, missing, violations = [], [], []
    for family in ('F0', 'Fx'):
        for n in NS:
            row = t.one('D1A_INPUTS', family=family, model='B2', N=n, seed=None)
            if row is None:
                missing.append(dict(family=family, N=n, reason='缺参'))
                continue
            ts = c.finite(row.get('t_star_ref'))
            if ts is None or ts < 0 or row.get('path_key') != 'S2/axis/11':
                missing.append(dict(family=family, N=n, reason='t*/首休止卡缺失'))
                continue
            times = sorted(set(c.UT+(.1*ts, ts, 2*ts)))
            for T in times:
                points = [r for r in row.get('points', []) if c.number(r.get('T')) == T]
                c.require(len(points) <= 1, 'Duplicate D1a point')
                if not points:
                    missing.append(dict(family=family, N=n, T=T, reason='缺独立点值'))
                    continue
                point = points[0]
                try:
                    args = [c.number(row.get(k)) if k in ('p', 'p_hat') else [c.number(x) for x in row[k]]
                            for k in ('p', 'A', 'a', 'p_hat', 'A_hat', 'a_hat')]
                    bound = d1a_bound(*args, T)
                except (c.ImplementationStop, KeyError, TypeError):
                    missing.append(dict(family=family, N=n, T=T, reason='缺参/正率条件不成立'))
                    continue
                e, eh = c.finite(point.get('epsilon')), c.finite(point.get('epsilon_hat'))
                abserr = None if e is None or eh is None else abs(eh-e)
                atoms = [c.atom('B(T)-abs_error', None if abserr is None else bound['B']-abserr, '>=', 0.),
                         c.atom('C-B(T)', bound['C']-bound['B'], '>=', 0.)]
                r = dict(family=family, N=n, T=T, **bound, abs_error=abserr, atomic=atoms,
                         valid_starts=row.get('valid_starts'), independent_point_source=point.get('source'))
                out.append(r)
                if any(a['result'] is None for a in atoms):
                    missing.append(dict(family=family, N=n, T=T, reason='点值或界非有限'))
                elif any(a['result'] is False for a in atoms):
                    violations.append(dict(family=family, N=n, T=T))
    category = '不可判定' if missing else '理论适用/实现核对失败' if violations else '符合推导'
    return c.result('S2-D1a', S2+':91-99,118-120; OPENING_CARD_V1_DRAFT.md:239,387', category,
                    rows=out, missing=missing, violations=violations,
                    formal_status='作者 2026-11-11 确认（方案 A，基准 t*）')


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:101-108。
def d1b_proxy(tau_decay, tstar):
    """S2:101-108: no actual e involved; tail tested in log domain, not 0/0 after underflow."""
    tau, ts = c.finite(tau_decay), c.finite(tstar)
    if tau is None or ts is None or tau <= 0 or ts <= 0:
        return dict(group='undefined', atomic=[], passed=None, reason='有限正尺度条件不成立')
    try:
        q = tau/ts
    except (OverflowError, ZeroDivisionError):
        q = math.inf
    if not math.isfinite(q) or q == 0:
        return dict(group='undefined', atomic=[], passed=None, failure_kind='numerical',
                    reason='比值上溢/下溢；不可裁剪')
    nu = 1/(1-.3)
    # Signs/margins computed through expm1 in q and in log-domain inequalities.
    # E(.1)-[exp(-bound)-.9^nu] equals exp(-.1/q)-exp(-bound).
    l01, l1, lratio = -.1/q, -1/q, -1/q
    E01 = math.exp(l01)-.9**nu
    E1 = math.exp(l1)
    group = 'slow' if q > 10 else 'fast' if q < .1 else 'middle'
    atoms = []
    if group == 'slow':
        margin = math.exp(-.01)*math.expm1(l01+.01)
        atoms = [c.atom('E(.1)-slow lower', margin, '>', 0.), c.atom('log E(1)>-.1', l1, '>', -.1),
                 c.atom('log tail>-.1', lratio, '>', -.1), c.atom('log tail<0', lratio, '<', 0.)]
    elif group == 'fast':
        margin = math.exp(-1)*math.expm1(l01+1)
        # Finite q>0 implies mathematical positivity even if exp(l1) underflows.
        atoms = [c.atom('E(.1)-fast upper', margin, '<', 0.), c.atom('q>0 implies E(1)>0', q, '>', 0.),
                 c.atom('log E(1)<-10', l1, '<', -10.), c.atom('q>0 implies tail>0', q, '>', 0.),
                 c.atom('log tail<-10', lratio, '<', -10.)]
    return dict(q_tau=q, group=group, E_0p1=E01, E_1=E1, E_1_underflow=E1 == 0.,
                log_tail=lratio, atomic=atoms, passed=c.all3([a['result'] for a in atoms]) if atoms else None)


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:101-108,120。
def decide_d1b(t):
    """S2:101-108,120: group>=3, all inequalities, thresholds not in either group."""
    rows, failures = [], []
    for family in ('F0', 'Fx'):
        for m in c.MODELS:
            for n in NS:
                for s in SEEDS:
                    mask = t.one('D1b', family=family, model=m, N=n, seed=s)
                    proxy = d1b_proxy(None if mask is None else mask.get('tau_decay'),
                                      None if mask is None else mask.get('t_star_ref'))
                    if mask is None or mask.get('failure') or proxy.get('failure_kind'):
                        failures.append(dict(family=family, model=m, N=n, seed=s,
                                             reason=proxy.get('reason', '缺行/输入失败')))
                    rows.append(dict(family=family, model=m, N=n, seed=s, **proxy))
    groups = {}
    for group in ('slow', 'fast'):
        members = [r for r in rows if r['group'] == group]
        category = d1b_group_category(len(members), all(r['passed'] is True for r in members), incomplete=bool(failures))
        groups[group] = dict(category=category, cells=len(members), success=sum(r['passed'] is True for r in members))
    return c.result('S2-D1b', S2+':101-108,120', '分组核对', rows=rows, groups=groups, missing=failures)


# 条文: MAIN_SUPPLEMENT_S2_DRAFT.md:108,120。
def d1b_group_category(cells, all_passed, precision_ok=True, incomplete=False):
    """S2:108,120: no 80% tolerance for a constructed inequality; unresolvable is undecidable."""
    return '不可判定' if cells < 3 or not precision_ok or incomplete else '符合推导' if all_passed else '构造/实现不一致'


# 条文: MAIN_SUPPLEMENT_S3_DRAFT.md:79-87。
def four_cell_category(wins):
    """S3:79-87: non() applies only to complete/valid booleans; no category from missing."""
    names = ('D0_R0', 'D0_Rx', 'Dx_D0', 'Rx_R0', 'Rx_D0', 'Dx_Rx', 'Dx_R0')
    if any(wins.get(k) is None for k in names):
        return '不可判定'
    a = wins
    if a['D0_R0'] and a['D0_Rx'] and not a['Dx_D0']:
        return '短族 D3 处方占优'
    if a['Rx_R0'] and a['Rx_D0'] and not a['Dx_Rx']:
        return '跨族 RNO 处方占优'
    if a['Dx_D0'] and a['Dx_Rx'] and a['Dx_R0']:
        return '联合处方进一步改善'
    if not a['D0_R0'] and not a['Rx_R0'] and not a['Dx_R0']:
        return '三种处方均未达改善门'
    return '处方优劣未定'


# 条文: MAIN_SUPPLEMENT_S3_DRAFT.md:69-87。
def decide_s31_s32(t):
    """S3:69-87: U3 reaggregation, six pairs, two predictions and mutually exclusive four-cell table."""
    cells = {'R0': ('F0', 'RNO'), 'Rx': ('Fx', 'RNO'), 'D0': ('F0', 'D3'), 'Dx': ('Fx', 'D3')}
    pairs = (('D0', 'R0'), ('Dx', 'D0'), ('D0', 'Rx'), ('Rx', 'R0'), ('Dx', 'Rx'), ('Dx', 'R0'))
    comparisons, wins = {}, {}
    for x, y in pairs:
        d = compare_cells(t, cells[x], cells[y], (20, 50, 200, 1000))
        comparisons[x+'_'+y] = d
        wins[x+'_'+y], wins[y+'_'+x] = d['forward'], d['reverse']
    d31 = c.result('P-S3.1', S3+':71,75', comparisons['D0_R0']['category'], comparisons['D0_R0']['atomic'], comparison=comparisons['D0_R0'])
    d32 = c.result('P-S3.2', S3+':71,77-87', comparisons['Dx_D0']['category'], comparisons['Dx_D0']['atomic'],
                   comparisons=comparisons, four_cell_category=four_cell_category(wins), wins=wins)
    return d31, d32


# 条文: MAIN_SUPPLEMENT_S3_DRAFT.md:36-38,65,69,89。
def decide_s33(t):
    """S3:36-38,89: ALL positive finite rests, zero separately; nonfinite fails; do not extend band."""
    rows, values = [], []
    for r in t.rows('PS33'):
        if r.get('variant', 'base') != t.variant:
            continue
        v = c.number(r.get('t_star_ref'))
        valid = v is not None and math.isfinite(v) and v > 0
        covered = valid and 1e-7 <= v <= 1e3
        rows.append(dict(r, positive_finite=valid, covered=covered, no_active_recovery=v == 0,
                         atomic=[c.atom('t* lower', v if valid else None, '>=', 1e-7),
                                 c.atom('t* upper', v if valid else None, '<=', 1e3)]))
        if valid:
            values.append(v)
    # S3:65,69,89: four fixed U3 paths, each twenty complete weeks/rests.
    roster = [(path, rest) for path in ('S2/axis/09', 'S2/axis/10', 'S2/axis/11', 'S2/axis/12') for rest in range(20)]
    actual = [(r.get('path_key'), r.get('rest_ordinal')) for r in rows]
    c.require(len(set(actual)) == len(actual), 'Duplicate P-S3.3 rest')
    complete = set(actual) == set(roster)
    invalid = [r for r in rows if c.number(r.get('t_star_ref')) is None or not math.isfinite(c.number(r.get('t_star_ref'))) or c.number(r.get('t_star_ref')) < 0]
    cat = '不可判定' if not complete else '失败' if invalid else '不可判定' if not values else \
          '覆盖' if all(1e-7 <= v <= 1e3 for v in values) else '失败'
    return c.result('P-S3.3', S3+':36-38,89', cat, rows=rows, counts=dict(total=len(rows),
                    positive_finite=len(values), zero=sum(r['no_active_recovery'] for r in rows), invalid=len(invalid)),
                    complete=complete, fixed_band=dict(lower=1e-7, upper=1e3))


# 条文: MAIN_SUPPLEMENT_S3_DRAFT.md:36,46,48; OPENING_CARD_V1_DRAFT.md:220。
def d3_spectrum_report():
    """S3:36,46,48; OPENING_CARD:220: decay spectrum vs complete 22-state spectrum, descriptive only."""
    taus = [10.**(-7+j/2) for j in range(21)]
    rates = [-1/tau for tau in taus]
    units = [dict(family=f, model='D3', N=n, seed=s, decay_spectrum=rates, full_state_spectrum=rates+[0.],
                  tau_decay=1000., tau_slow=math.inf) for f in ('F0', 'Fx') for n in NS for s in SEEDS]
    return c.result('D3-spectrum', S3+':36,46,48', '分报', rows=units, taus=taus, decay_spectrum=rates,
                    full_state_spectrum=rates+[0.], tau_decay=1000., tau_slow=math.inf,
                    excluded_from=['P-Q2.1', 'S-Q2.1-decay', 'S2-X3'], judgment=False)


# 条文: OPENING_CARD_V1_DRAFT.md:69,269,287。
def decide_all(bundle, variant='base', full_table=None):
    """OPENING_CARD:69,269,287: supplements, original prediction identities preserved."""
    t = c.Tables(bundle, variant)
    d31, d32 = decide_s31_s32(t)
    return dict(DECISIONS_SUPPL=dict(variant=variant, decisions=[decide_s1(t, full_table), decide_d2(t),
                decide_x3(t), decide_d1a(t), decide_d1b(t), d31, d32, decide_s33(t), d3_spectrum_report()]))


# 条文: OPENING_CARD_V1_DRAFT.md:269。
def decide(prediction_id, table, variant='base'):
    """OPENING_CARD:269: independent, in-memory entry; no file/path reads."""
    t = c.Tables(table, variant)
    funcs = {'S-Q2.1-decay': decide_s1, 'S2-D2': decide_d2, 'S2-X3': decide_x3,
             'S2-D1a': decide_d1a, 'S2-D1b': decide_d1b, 'P-S3.3': decide_s33}
    if prediction_id == 'D3-spectrum':
        return d3_spectrum_report()
    if prediction_id in ('P-S3.1', 'P-S3.2'):
        return decide_s31_s32(t)[int(prediction_id == 'P-S3.2')]
    return funcs[prediction_id](t)


if __name__ == '__main__':
    try:
        c.formal_refused()
    except c.ImplementationStop as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
