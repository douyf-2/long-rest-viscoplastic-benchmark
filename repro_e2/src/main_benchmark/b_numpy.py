"""Independent float64 B-series reference; no torch or old adapter imports."""
from .g3_common import (Audit, COLS, G2, G3Failure, RATES, require)
import math
import numpy as np


def monotone_root(fun, derivative, lo, hi, tolerance, kind, audit):
    original = (float(lo), float(hi))

    def finite(x):
        f = float(fun(x))
        require(math.isfinite(f), 'Non-finite numpy root residual',
                'solver_failure', kind=kind, x=x, residual=f)
        return f

    flo, fhi = finite(lo), finite(hi)
    initial = (flo, fhi)
    require(lo <= hi and flo <= 0 <= fhi, 'Invalid numpy root bracket',
            'solver_failure', kind=kind, bracket=original, residuals=initial)

    def done(x, fx, reason, iterations):
        audit.root(dict(kind=kind, initial_bracket=original, initial_residuals=initial,
                        bracket=(lo, hi), endpoint_residuals=(flo, fhi),
                        accepted=x, residual=fx, tolerance=tolerance,
                        stop=reason, iterations=iterations))
        return x

    if flo == 0:
        return done(lo, flo, 'exact_lo', 0)
    if fhi == 0:
        return done(hi, fhi, 'exact_hi', 0)
    if min(abs(flo), abs(fhi)) <= tolerance:
        x, fx = (lo, flo) if abs(flo) <= abs(fhi) else (hi, fhi)
        return done(x, fx, 'tolerance_endpoint', 0)
    x = lo+(hi-lo)/2
    for iteration in range(201):
        fx = finite(x)
        if abs(fx) <= tolerance:
            return done(x, fx, 'tolerance', iteration)
        if fx < 0:
            lo, flo = x, fx
        else:
            hi, fhi = x, fx
        require(lo < hi and flo <= 0 <= fhi, 'Lost numpy bracket', 'solver_failure')
        if math.nextafter(lo, math.inf) == hi:
            flo, fhi = finite(lo), finite(hi)
            require(flo <= 0 <= fhi, 'Invalid adjacent numpy bracket', 'solver_failure')
            x, fx = (lo, flo) if abs(flo) <= abs(fhi) else (hi, fhi)
            return done(x, fx, 'adjacent', iteration)
        if iteration == 200:
            raise G3Failure('solver_exhaustion_200', 'Numpy root exhausted 200 updates',
                            kind=kind, bracket=(lo, hi), residuals=(flo, fhi))
        slope = float(derivative(x))
        trial = x-fx/slope if math.isfinite(slope) and slope > 0 else math.nan
        x = trial if lo < trial < hi else lo+(hi-lo)/2
    raise AssertionError('unreachable')


def parameters(model, theta):
    columns = COLS[model]
    require(len(theta) == len(columns), 'Numpy parameter dimension mismatch')
    with np.errstate(over='raise', under='ignore', invalid='raise'):
        values = np.exp(np.asarray(theta, dtype=np.float64))
    require(np.all(np.isfinite(values)) and np.all(values > 0),
            'Invalid numpy log parameters', 'nonfinite')
    return dict(zip(columns, map(float, values)))


def initial(model, p):
    state = dict(w=np.zeros(7, dtype=np.float64))
    if model != 'B3':
        state.update(p=0., K=p['a_K'])
    if model == 'B1':
        state['r'] = 0.
    return state


def hvalue(p, state, q):
    return p['D0']*q + float(np.dot(np.asarray([p['D'+str(i)] for i in range(1, 8)]),
                                  G2*q-state['w']))


def output(model, p, state, q):
    h = hvalue(p, state, q)
    return h+(state['p'] if model != 'B3' else 0.)


def jump(state, qold, qnew):
    new = dict(state)
    new['w'] = state['w']+G2*(qnew-qold)
    return new


def step(model, p, old, q0, q1, width, audit, trajectory=False):
    require(width > 0 and min(q0, q1) >= 0, 'Invalid numpy step input', 'domain_failure')
    start = hvalue(p, old, q0)
    x = np.asarray(RATES, dtype=np.float64)*width
    phi = -np.expm1(-x)/x
    small = x < 1e-8
    phi[small] = 1-x[small]/2+x[small]**2/6
    new = dict(old)
    new['w'] = np.exp(-x)*old['w']+G2*(q1-q0)*phi
    end = hvalue(p, new, q1)
    vp, hr, updated, ftrial = 'absent', 'absent', False, None
    if model != 'B3':
        po, ko, kappa = old['p'], old['K'], p['kappa2']
        a = p['a1']*q1-p['a0']
        ftrial = a+ko*math.expm1(-kappa*po)
        vp = 'active' if ftrial > 0 else ('boundary' if ftrial == 0 else 'copy')
        dp = 0.
        if ftrial > 0:
            def residual(delta):
                force = a+ko*math.expm1(-kappa*(po+delta))
                return delta-width*max(force, 0.)

            def slope(delta):
                z = math.exp(-kappa*(po+delta))
                force = a-ko*(1-z)
                return 1+width*ko*kappa*z if force > 0 else 1.
            dp = monotone_root(residual, slope, 0., width*max(a, 0.),
                               audit.budget.p, 'p', audit)
        new['p'] = po+dp
        if model == 'B1':
            hr = ('active' if new['p'] > 0 and end < start else
                  'boundary' if new['p'] == 0 or end == start else 'copy')
            if new['p'] > 0 and end < start:
                y = new['p']-old['r']
                require(y >= 0, 'Negative numpy HR drive', 'domain_failure', y=y)
                if y > 0:
                    s1, ahr = p['S1'], width*p['Gamma_s']

                    def rr(delta):
                        return delta-ahr*(y-delta)**s1

                    def dr(delta):
                        z = y-delta
                        if z == 0 and s1 < 1:
                            return math.inf
                        return 1+ahr*s1*(z**(s1-1) if z else float(s1 == 1))
                    delta = monotone_root(rr, dr, 0., y, audit.budget.r, 'r', audit)
                    new['r'] = old['r']+delta
                    updated = delta > 0
                    if delta != 0:
                        ki, c, s3 = p['a_K'], p['c_H'], p['S3']

                        def rk(k):
                            return k-ko+c*delta*(k/ki)**s3

                        def dk(k):
                            if k == 0 and s3 < 1:
                                return math.inf
                            return 1+c*delta*s3/ki*((k/ki)**(s3-1) if k else float(s3 == 1))
                        new['K'] = monotone_root(rk, dk, 0., ko, audit.budget.k, 'K', audit)
    values = [*new['w'], end, output(model, p, new, q1)]
    values += [v for k, v in new.items() if k != 'w']
    require(all(math.isfinite(float(v)) for v in values), 'Non-finite numpy state', 'nonfinite')
    if model != 'B3':
        require(new['p'] >= old['p'] >= 0 and new['K'] > 0,
                'Numpy VP state domain', 'domain_failure')
        if model == 'B1':
            require(new['r'] >= old['r'] >= 0 and new['r'] <= new['p']+1e-15
                    and new['K'] <= old['K'], 'Numpy HR state domain', 'domain_failure')
            if trajectory:
                require(old['K'] <= p['a_K'], 'Numpy trajectory K exceeds initial K', 'domain_failure')
        else:
            require(new['K'] == old['K'], 'B2 K changed', 'domain_failure')
    audit.branch(vp, hr, updated, ftrial=ftrial, h_start=start, h_end=end,
                 p_new=new.get('p'), r_new=new.get('r'), K_new=new.get('K'))
    return new


def simulate(model, theta, table, steps, budget_card, sink=None, deadline=None):
    p = parameters(model, theta)
    state = initial(model, p)
    audit = Audit(budget_card, sink, deadline)
    nodes = table['nodes']
    left, right = [0.], []
    q = 0.
    cursor = 0
    for index, node in enumerate(nodes):
        if node.jump:
            before = dict(w=state['w'].tolist(), **{k: v for k, v in state.items() if k != 'w'})
            state = jump(state, node.qleft, node.qright)
            if sink:
                sink('event', dict(node=index, t=node.t, left=before,
                                   right={k: v.tolist() if isinstance(v, np.ndarray) else v
                                          for k, v in state.items()},
                                   qleft=node.qleft, qright=node.qright, jump_done=True))
        right.append(output(model, p, state, node.qright))
        if index == len(nodes)-1:
            break
        a, b = node.t, nodes[index+1].t
        q0, q1 = node.qright, nodes[index+1].qleft
        while cursor < len(steps) and steps[cursor].interval == index:
            s = steps[cursor]
            qa = q0+(q1-q0)*((s.a-a)/(b-a))
            qb = q0+(q1-q0)*((s.b-a)/(b-a))
            audit.step_index = cursor
            state = step(model, p, state, qa, qb, s.dt, audit, trajectory=True)
            cursor += 1
        left.append(output(model, p, state, q1))
        q = q1
    require(cursor == len(steps), 'Numpy step table not consumed')
    values = np.asarray(left, dtype=np.float64)
    return dict(left=values, right=np.asarray(right), state=state,
                loss=float(np.mean((values/.01)**2)), audit=audit)
