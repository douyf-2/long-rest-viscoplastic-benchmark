"""§1.1：只构造几何规格，不读真解，不运行模型。"""
from collections import Counter
import math
import numpy as np
from execution_stage1.dataset_paths import (
    square, draw_skeleton, fingerprint, prefix, pilot_inventory, all_core_specs)
from m2.verification_paths import walk

UT = (.02, .05, .1, .2, .5, 1., 2., 5., 10., 20., 50., 200., 1000.)
HOLDS = (.1, .2, .5, 1., 2., 5., 10., 20., 50., 200., 1000.)


def is_test(s):
    return not any(x in ('train', 'validation') for x in s['key'].split('/'))


def logdraw(u, a, b):
    return float(np.exp(np.log(a)+u*(np.log(b)-np.log(a))))


def rejection_reasons(specs, full, pilot_prefixes, strict=False):
    reasons = []
    for s in specs:
        identity = (s['material'], fingerprint(s['phases']))
        for label, fps in full.items():
            if identity in fps:
                reasons.append(s['key']+':'+label)
        # S1/S2 的严格首前缀规则沿用 V1：针对 pilot 首加载前缀。
        if strict and s['material'] == 'M1' and prefix(s['phases']) in pilot_prefixes:
            reasons.append(s['key']+':pilot-first-prefix')
    return reasons


def test_specs():
    old, _, source = all_core_specs()  # 规格代码与 pilot 清单；绝不打开 data。
    pilots, _ = pilot_inventory()
    pilot_phases = [square(p['Q'], p['LT'], p['UT'], p['n']) for p in pilots]
    pilot_prefixes = {prefix(ph) for ph in pilot_phases}
    full = {'pilot-full': {('M1', fingerprint(ph)) for ph in pilot_phases},
            'V1-test-full': {(s['material'], fingerprint(s['phases'])) for s in old if is_test(s)},
            'train-validation-full': {(s['material'], fingerprint(s['phases'])) for s in old if not is_test(s)}}
    seen, specs, audit, groups = set(), [], [], []

    def spec(key, phases, metadata, material='M1'):
        return dict(key=key, material=material, phases=phases, metadata=metadata)

    def accept_group(label, seed, draw, strict=False):
        rng = np.random.Generator(np.random.PCG64(seed))
        rejected = []
        while True:
            before = rng.bit_generator.state
            candidates, parameters, extra = draw(rng)
            reasons = rejection_reasons(candidates, full, pilot_prefixes, strict)+extra
            reasons += [s['key']+':V2-full' for s in candidates
                        if (s['material'], fingerprint(s['phases'])) in seen]
            record = dict(parameters=parameters, rng_before=before,
                          rng_after=rng.bit_generator.state, reasons=reasons)
            if reasons:
                rejected.append(record)
                continue
            groups.append(dict(group=label, seed=seed, **record, rejected=rejected))
            for s in candidates:
                s['metadata'].update(seed=seed, rng_before=before,
                                     rng_after=rng.bit_generator.state, rejected=rejected)
                seen.add((s['material'], fingerprint(s['phases'])))
                overlap = s['material'] == 'M1' and prefix(s['phases']) in pilot_prefixes
                audit.append(dict(key=s['key'], material=s['material'], group=label,
                                  pilot_full_duplicate=False, pilot_prefix_overlap=overlap,
                                  strict_prefix=strict))
                specs.append(s)
            return

    # ID 每条连续消费同一随机流，保留 V1 draw_skeleton / 排序 / 拒绝口径。
    rng = np.random.Generator(np.random.PCG64(20261503))
    rejected_all = []
    for i in range(16):
        rejected = []
        while True:
            before = rng.bit_generator.state
            raw, blocks, qo, lo = draw_skeleton(rng)
            s = spec(f'main/ID/{i:02d}', sum((square(*b) for b in blocks), []),
                     dict(seed=20261503, index=i, raw=raw, blocks=blocks, Q_order=qo, LT_order=lo))
            why = rejection_reasons([s], full, pilot_prefixes)
            if any(b[2] in (.7, 3., 7., 30., 100.) for b in blocks):
                why.append('pilot-extrapolation-UT')
            if ('M1', fingerprint(s['phases'])) in seen:
                why.append('cross-split-full')
            if not why:
                break
            rejected.append(dict(raw=raw, rng_before=before, rng_after=rng.bit_generator.state, reasons=why))
        s['metadata'].update(rng_before=before, rng_after=rng.bit_generator.state, rejected=rejected)
        seen.add(('M1', fingerprint(s['phases'])))
        specs.append(s)
        audit.append(dict(key=s['key'], material='M1', pilot_full_duplicate=False,
                          pilot_prefix_overlap=prefix(s['phases']) in pilot_prefixes))
        rejected_all.extend(rejected)
    groups.append(dict(group='M1/main/ID', seed=20261503,
                       parameters=[s['metadata']['blocks'] for s in specs], rejected=rejected_all))

    def axis_ut(r):
        u = [float(r.uniform(0., 1.)) for _ in range(2)]
        q, lt = logdraw(u[0], 300., 1000.), logdraw(u[1], .1, 1.6)
        return ([spec(f'main/axis_UT/{i:02d}', square(q, lt, t, 20), dict(UT=t, Q=q, LT=lt))
                 for i, t in enumerate(UT)], dict(U=u, Q_a=q, LT_a=lt), [])
    accept_group('M1/main/axis_UT', 20261504, axis_ut)

    def axis_order(r):
        u = [float(r.uniform(0., 1.)) for _ in range(4)]
        q, midlt, lt, midq = (logdraw(u[0], 300., 1000.), logdraw(u[1], .1, 1.6),
                             logdraw(u[2], .1, 1.6), logdraw(u[3], 300., 1000.))
        orders = [[(q, l, 1., 20) for l in ls] for ls in ((1.6, midlt, .1), (.1, midlt, 1.6))]
        orders += [[(v, lt, 1., 20) for v in qs] for qs in ((1000., midq, 300.), (300., midq, 1000.))]
        return ([spec(f'main/axis_order/{i:02d}', sum((square(*b) for b in bs), []), dict(blocks=bs))
                 for i, bs in enumerate(orders)], dict(U=u, Q_o=q, LT_mid=midlt, LT_o=lt, Q_mid=midq), [])
    accept_group('M1/main/axis_order', 20261505, axis_order)

    def amplitude(r):
        u = [float(r.uniform(0., 1.)) for _ in range(5)]
        qs = sorted(logdraw(v, 150., 300.) for v in u[:2])+sorted(logdraw(v, 1000., 1500.) for v in u[2:4])
        lt = logdraw(u[4], .1, 1.6)
        return ([spec(f'main/axis_amplitude/{i:02d}', square(q, lt, 1., 20), dict(Q=q, LT=lt))
                 for i, q in enumerate(qs)], dict(U=u, Q=qs, LT_m=lt), [])
    accept_group('M1/main/axis_amplitude/00-03', 20261506, amplitude)

    def random_amplitude(r):
        qs = np.exp(r.uniform(np.log(300.), np.log(1000.), 20)).tolist()
        return ([spec('main/axis_amplitude/04', sum((square(q, .4, 1., 1) for q in qs), []), dict(Q=qs))],
                dict(Q=qs, LT=.4), [])
    accept_group('M1/main/axis_amplitude/04', 20261507, random_amplitude)

    def cycles(r):
        u = [float(r.uniform(0., 1.)) for _ in range(2)]
        q, lt = logdraw(u[0], 300., 1000.), logdraw(u[1], .1, 1.6)
        return ([spec(f'main/axis_cycles/{i:02d}', square(q, lt, 1., n), dict(n=n, Q=q, LT=lt))
                 for i, n in enumerate((60, 120, 240))], dict(U=u, Q_c=q, LT_c=lt), [])
    accept_group('M1/main/axis_cycles', 20261508, cycles)

    def s1(r):
        u = float(r.uniform(0., 1.)); q = logdraw(u, 700., 900.)
        return [spec('S1/new_prefix/00', square(q, .8, 200., 20), dict(U=u, Q=q))], dict(U=u, Q=q), []
    accept_group('M1/S1/new_prefix', 20261509, s1, True)

    def s2(r):
        u = [float(r.uniform(0., 1.)) for _ in range(2)]
        q, lt = logdraw(u[0], 300., 1000.), logdraw(u[1], .1, 1.6)
        return ([spec(f'S2/axis/{i:02d}', square(q, lt, t, 20), dict(UT=t, Q=q, LT=lt, reused_by='S3'))
                 for i, t in enumerate(UT)], dict(U=u, Q_s=q, LT_s=lt), [])
    accept_group('M1/S2/axis', 20261510, s2, True)

    rng = np.random.Generator(np.random.PCG64(20261543))
    for i in range(16):
        before = rng.bit_generator.state
        t, e, raw = walk(rng)
        s = spec(f'main/ID/{i:02d}', list(zip(t.tolist(), e.tolist())),
                 dict(seed=20261543, index=i, raw=raw, rng_before=before, rng_after=rng.bit_generator.state), 'M3')
        # V1 walk 无重抽规则；若出现重复，不猜额外的 walk 重抽方式。
        if rejection_reasons([s], full, pilot_prefixes) or ('M3', fingerprint(s['phases'])) in seen:
            raise ValueError('需作者决定：M3 ID walk 完整重复')
        seen.add(('M3', fingerprint(s['phases']))); specs.append(s)
        audit.append(dict(key=s['key'], material='M3', pilot_full_duplicate=False, pilot_prefix_overlap=False))
    groups.append(dict(group='M3/main/ID', seed=20261543, parameters='walk; metadata.raw 逐条存储', rejected=[]))

    def holds(r):
        u = [float(r.uniform(0., 1.)) for _ in range(2)]
        ae, ap = .0036+.0008*u[0], .018+.004*u[1]
        return ([spec(f'main/{label}/{i:02d}', [(0., 0.), (1., a), (1.+t, a)],
                      dict(T=t, prefix=label, amplitude=a), 'M3')
                 for label, a in (('H_el', ae), ('H_pl', ap)) for i, t in enumerate(HOLDS)],
                dict(U=u, A_el=ae, A_pl=ap), [])
    accept_group('M3/main/H_el+H_pl', 20261544, holds)
    assert len(specs) == len(seen) == 93
    return specs, audit, dict(pilot_source=source, groups=groups)


def summary(specs, audit, draws):
    return dict(counts=dict(Counter(s['material']+'/'+s['key'].rsplit('/', 1)[0] for s in specs)),
                physical_paths=len(specs), draws=draws,
                pilot_prefix_overlap=[a for a in audit if a['pilot_prefix_overlap']])


def accept_m3_hold(label, t, epl, dgamma):
    """生成后验收；dgamma[j] 对应 (t[j],t[j+1])，初始塑性应变为零。"""
    t, epl, dg = map(lambda x: np.asarray(x, dtype=np.float64), (t, epl, dgamma))
    if (t.ndim != 1 or epl.shape != t.shape or dg.shape != (len(t)-1,)
            or len(t) < 2 or not all(np.isfinite(a).all() for a in (t, epl, dg))
            or t[0] != 0 or epl[0] != 0 or not np.all(np.diff(t) > 0) or np.any(dg < 0)):
        raise ValueError('M3 验收数组/时间/塑性增量无效')
    if label == 'H_el':
        passed = bool(np.all(np.diff(epl) == 0.) and np.all(dg == 0.))
    elif label == 'H_pl':
        passed = bool(np.any(dg[t[1:] <= 1.] > 0.))
    else:
        raise ValueError('未知 M3 保持族')
    if not passed:
        raise ValueError(label+' 生成门失败；保留失败，不改幅值')
    return True
