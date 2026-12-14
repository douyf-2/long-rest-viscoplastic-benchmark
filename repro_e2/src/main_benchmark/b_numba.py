"""Compiled B-series forward with accepted-point implicit log tangents.

Mirrors b_numpy/b_torch branch logic and the accepted-point implicit tangents of
b_torch (VPRoot, RecoveryRoot, HardeningRoot). No persistent JIT cache.
"""
import math
import numpy as np
from numba import njit
from .g3_common import G2, RATES, COLS, G3Failure, require, integration_steps

B1_INDEX = dict(a1=0, a0=1, a_K=2, kappa2=3, D0=4, Gamma_s=12, S1=13, S3=14, c_H=15)
NP = 16
OK, SOLVER_FAILURE, DOMAIN_FAILURE, EXHAUSTED = 0, 1, 2, 3
NONFINITE = 4
K_ZERO = 5
compiled_steps = njit(cache=False)(integration_steps)


def prepare(table, steps):
    """Flatten nodes and h0 step table exactly as b_numpy.simulate consumes them."""
    nodes = table['nodes']
    jump = np.zeros(len(nodes), dtype=np.bool_)
    qleft = np.zeros(len(nodes))
    qright = np.zeros(len(nodes))
    end = np.zeros(len(nodes), dtype=np.int64)
    qa, qb, dt = [], [], []
    cursor = 0
    for index, node in enumerate(nodes):
        jump[index], qleft[index], qright[index] = node.jump, node.qleft, node.qright
        if index < len(nodes)-1:
            a, b = node.t, nodes[index+1].t
            q0, q1 = node.qright, nodes[index+1].qleft
            while cursor < len(steps) and steps[cursor].interval == index:
                s = steps[cursor]
                qa.append(q0+(q1-q0)*((s.a-a)/(b-a)))
                qb.append(q0+(q1-q0)*((s.b-a)/(b-a)))
                dt.append(s.dt)
                cursor += 1
        end[index] = cursor
    assert cursor == len(steps)
    return jump, qleft, qright, end, np.asarray(qa), np.asarray(qb), np.asarray(dt)


def prepare_path(table):
    """O(nodes) storage; stream the identical G3 h0 schedule inside the kernel."""
    nodes = table['nodes']
    return (np.array([n.jump for n in nodes]), np.array([n.qleft for n in nodes]),
            np.array([n.qright for n in nodes]), np.zeros(len(nodes), dtype=np.int64),
            np.empty(0), np.empty(0), np.empty(0), np.array([n.t for n in nodes]))


@njit(cache=False)
def _schedule(index, cursor, end, qa, qb, dt, times, qleft, qright, exact_rest=False):
    if exact_rest:
        if len(times):
            width = times[index+1]-times[index]
        else:
            first = 0 if index == 0 else end[index-1]
            width = 0.
            for j in range(first,end[index]):
                width += dt[j]
        yield 0.,0.,width
        return
    if len(times):
        a, b = times[index], times[index+1]
        q0, q1 = qright[index], qleft[index+1]
        for start, stop, intended in compiled_steps(a, b, 1):
            yield (q0+(q1-q0)*((start-a)/(b-a)),
                   q0+(q1-q0)*((stop-a)/(b-a)), stop-start)
    else:
        cursor = 0 if index == 0 else end[index-1]
        while cursor < end[index]:
            yield qa[cursor], qb[cursor], dt[cursor]
            cursor += 1


@njit(cache=False)
def _vp_residual(x, width, drive, k, rate, p):
    return x-width*max(drive+k*math.expm1(-rate*(p+x)), 0.)


@njit(cache=False)
def _vp_slope(x, width, drive, k, rate, p):
    z = math.exp(-rate*(p+x))
    return 1+width*k*rate*z if drive-k*(1-z) > 0 else 1.


@njit(cache=False)
def _r_residual(x, a, y, s):
    return x-a*(y-x)**s


@njit(cache=False)
def _r_slope(x, a, y, s):
    z = y-x
    if z == 0:
        return math.inf if s < 1 else (1+a if s == 1 else 1.)
    return 1+a*s*z**(s-1)


@njit(cache=False)
def _k_residual(x, old, c, dr, ki, s):
    return x-old+c*dr*(x/ki)**s


@njit(cache=False)
def _k_slope(x, old, c, dr, ki, s):
    if x == 0:
        return math.inf if s < 1 and dr > 0 else (1+c*dr/ki if s == 1 else 1.)
    return 1+c*dr*s/ki*(x/ki)**(s-1)


@njit(cache=False)
def _residual(kind, x, c0, c1, c2, c3, c4):
    if kind == 0:
        return _vp_residual(x, c0, c1, c2, c3, c4)
    if kind == 1:
        return _r_residual(x, c0, c1, c2)
    return _k_residual(x, c0, c1, c2, c3, c4)


@njit(cache=False)
def _slope(kind, x, c0, c1, c2, c3, c4):
    if kind == 0:
        return _vp_slope(x, c0, c1, c2, c3, c4)
    if kind == 1:
        return _r_slope(x, c0, c1, c2)
    return _k_slope(x, c0, c1, c2, c3, c4)


@njit(cache=False)
def root(kind, lo, hi, tol, c0, c1, c2, c3, c4, audit):
    """Same bracket/tolerance/Newton/bisection/adjacent policy as b_torch.root_solve."""
    fl = _residual(kind, lo, c0, c1, c2, c3, c4)
    fh = _residual(kind, hi, c0, c1, c2, c3, c4)
    if not (math.isfinite(fl) and math.isfinite(fh)) or not (lo <= hi and fl <= 0 <= fh):
        return math.nan, SOLVER_FAILURE
    if fl == 0:
        audit[kind, 0] += 1
        return lo, OK
    if fh == 0:
        audit[kind, 1] += 1
        return hi, OK
    if min(abs(fl), abs(fh)) <= tol:
        audit[kind, 2] += 1
        audit[kind, 6] = max(audit[kind, 6], min(abs(fl), abs(fh)))
        return (lo if abs(fl) <= abs(fh) else hi), OK
    x = lo+(hi-lo)/2
    for n in range(201):
        y = _residual(kind, x, c0, c1, c2, c3, c4)
        if not math.isfinite(y):
            return math.nan, SOLVER_FAILURE
        if abs(y) <= tol:
            audit[kind, 3] += 1
            audit[kind, 6] = max(audit[kind, 6], abs(y))
            return x, OK
        if y < 0:
            lo, fl = x, y
        else:
            hi, fh = x, y
        if np.nextafter(lo, math.inf) == hi:
            fl = _residual(kind, lo, c0, c1, c2, c3, c4)
            fh = _residual(kind, hi, c0, c1, c2, c3, c4)
            if not (math.isfinite(fl) and math.isfinite(fh) and fl <= 0 <= fh):
                return math.nan, SOLVER_FAILURE
            audit[kind, 4] += 1
            audit[kind, 6] = max(audit[kind, 6], min(abs(fl), abs(fh)))
            return (lo if abs(fl) <= abs(fh) else hi), OK
        if n == 200:
            audit[kind, 5] += 1
            return math.nan, EXHAUSTED
        d = _slope(kind, x, c0, c1, c2, c3, c4)
        candidate = x-y/d if math.isfinite(d) and d > 0 else math.nan
        x = candidate if lo < candidate < hi else lo+(hi-lo)/2
    return math.nan, EXHAUSTED


@njit(cache=False)
def _h(D, w, q, dh):
    """h = D0 q + sum D_i (G2 q - w_i); dh = d h / d log D."""
    h = D[0]*q
    dh[:] = 0.
    dh[4] = D[0]*q
    for i in range(7):
        v = G2*q-w[i]
        h += D[i+1]*v
        dh[5+i] = D[i+1]*v
    return h


@njit(cache=False, nogil=True)
def _simulate(model, theta, jump, qleft, qright, end, qa, qb, dt, tol_p, tol_r, tol_k, rates, times, audit,
              branches=None,rest_exact=False,rest_audit=None):
    P = np.exp(theta)
    a1, a0, aK, kap = P[0], P[1], P[2], P[3]
    D = P[4:12]
    gam, s1, s3, cH = P[12], P[13], P[14], P[15]
    w = np.zeros(7)
    p, r, K = 0., 0., aK
    dp, dr_, dK = np.zeros(NP), np.zeros(NP), np.zeros(NP)
    dK[2] = aK
    dh0, dh1 = np.zeros(NP), np.zeros(NP)
    n = len(jump)
    left = np.zeros(n)
    dleft = np.zeros((n, NP))
    cursor = 0
    for index in range(n):
        if jump[index]:
            for i in range(7):
                w[i] += G2*(qright[index]-qleft[index])
        if index == n-1:
            break
        start_cursor = np.int64(cursor)
        exact = rest_exact and model != 1 and qright[index] == 0 and qleft[index+1] == 0
        if exact and model == 2 and not (-a0+K*math.expm1(-kap*p) < 0):
            exact = False
            if rest_audit is not None:
                rest_audit[index] = -1  # interval falls back to the original h0 schedule
        elif exact and rest_audit is not None:
            rest_audit[index] = 1
        for q0, q1, width in _schedule(index, start_cursor, end, qa, qb, dt, times, qleft, qright,exact):
            start = _h(D, w, q0, dh0)
            for i in range(7):
                x = rates[i]*width
                phi = 1-x/2+x*x/6 if x < 1e-8 else -math.expm1(-x)/x
                w[i] = math.exp(-x)*w[i]+G2*(q1-q0)*phi
            hend = _h(D, w, q1, dh1)
            p_old, r_old, K_old = p, r, K
            dp_old = dp.copy()
            dK_old = dK.copy()
            drive = a1*q1-a0
            trial = drive+K_old*math.expm1(-kap*p_old)
            if exact and model == 2 and not trial < 0:
                return left,dleft,DOMAIN_FAILURE,cursor
            vp_flag = 2 if model == 3 else (1 if trial > 0 else 0)
            hr_flag, updated = 2, False
            if model != 3 and trial > 0:
                x, status = root(0, 0., width*max(drive, 0.), tol_p, width, drive, K_old, kap, p_old, audit)
                if status != OK:
                    return left, dleft, status, cursor
                z = math.exp(-kap*(p_old+x))
                force = drive+K_old*math.expm1(-kap*(p_old+x))
                if force >= 0:
                    den = 1+width*K_old*kap*z
                    c_po = -width*K_old*kap*z/den
                    c_ko = width*math.expm1(-kap*(p_old+x))/den
                    c_a1 = width*q1/den
                    c_a0 = -width/den
                    c_kap = -width*K_old*(p_old+x)*z/den
                    for j in range(NP):
                        dx = c_po*dp_old[j]+c_ko*dK_old[j]
                        if j == 0:
                            dx += c_a1*a1
                        elif j == 1:
                            dx += c_a0*a0
                        elif j == 3:
                            dx += c_kap*kap
                        dp[j] = dp_old[j]+dx
                p = p_old+x
            hp = hend-start
            if model == 1:
                hr_flag = 1 if p > 0 and hp < 0 else 0
            if model == 1 and p > 0 and hp < 0:
                y = p-r_old
                if y < 0:
                    return left, dleft, DOMAIN_FAILURE, cursor
                if y > 0:
                    a = width*gam
                    xr, status = root(1, 0., y, tol_r, a, y, s1, 0., 0., audit)
                    if status != OK:
                        return left, dleft, status, cursor
                    zr = y-xr
                    if zr == 0:
                        cy = 1. if s1 < 1 else (a/(1+a) if s1 == 1 else 0.)
                        cg, cs = 0., 0.
                    else:
                        lb = math.log(a)+math.log(s1)+(s1-1)*math.log(zr)
                        b = math.exp(lb) if lb < 709. else math.inf
                        if math.isfinite(b):
                            cy, cg, cs = b/(1+b), width*zr**s1/(1+b), a*zr**s1*math.log(zr)/(1+b)
                        else:
                            cy, cg, cs = 1., 0., 0.
                    dxr = np.empty(NP)
                    for j in range(NP):
                        dxr[j] = cy*(dp[j]-dr_[j])
                    dxr[12] += cg*gam
                    dxr[13] += cs*s1
                    r = r_old+xr
                    updated = xr > 0
                    for j in range(NP):
                        dr_[j] += dxr[j]
                    if xr != 0:
                        xk, status = root(2, 0., K_old, tol_k, K_old, cH, xr, aK, s3, audit)
                        if status != OK:
                            return left, dleft, status, cursor
                        if not xk > 0:
                            return left, dleft, K_ZERO, cursor
                        ratio = xk/aK
                        power = ratio**s3
                        den = 1+cH*xr*s3/aK*ratio**(s3-1)
                        k_ko, k_dr = 1/den, -cH*power/den
                        k_ki = cH*xr*s3*power/aK/den
                        k_c, k_s = -xr*power/den, -cH*xr*power*math.log(ratio)/den
                        for j in range(NP):
                            dK[j] = k_ko*dK_old[j]+k_dr*dxr[j]
                        dK[2] += k_ki*aK
                        dK[15] += k_c*cH
                        dK[14] += k_s*s3
                        K = xk
            if not (math.isfinite(hend) and np.all(np.isfinite(dp)) and np.all(np.isfinite(dK))):
                return left, dleft, NONFINITE, cursor
            if not (p >= p_old >= 0 and K > 0 and r >= r_old >= 0 and r <= p+1e-15
                    and K <= K_old and K_old <= aK):
                return left, dleft, DOMAIN_FAILURE, cursor
            if branches is not None:
                # G3 crossing_flags: boundary/copy merge; active HR stays active
                # even when its accepted increment rounds to zero.
                branches[cursor] = vp_flag+3*hr_flag+9*int(updated)
            cursor += 1
        q = qleft[index+1]
        hval = _h(D, w, q, dh1)
        left[index+1] = hval+p
        for j in range(NP):
            dleft[index+1, j] = dh1[j]+dp[j]
    return left, dleft, OK, cursor


def loss_and_grad(left, dleft):
    v = left/.01
    return float(np.mean(v**2)), (2*v/.01) @ dleft/len(left)


RATE_ARRAY = np.asarray(RATES, dtype=np.float64)


def simulate(model, theta, arrays, budget, *, record_branches=False,rest_exact=True):
    """Return left outputs, Jacobian and root diagnostics; reject invalid parameters."""
    theta = np.asarray(theta, dtype=np.float64)
    require(theta.shape == (len(COLS[model]),), 'Compiled parameter dimension')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        physical = np.exp(theta)
    require(np.all(np.isfinite(physical)) and np.all(physical > 0),
            'Invalid compiled log parameters', 'nonfinite')
    full = np.zeros(16)
    if model == 'B3':
        full[4:12] = theta
        columns = slice(4, 12)
    else:
        full[:len(theta)] = theta
        columns = slice(0, len(theta))
    audit = np.zeros((3, 7))
    times = arrays[7] if len(arrays) == 8 else np.empty(0)
    require(not record_branches or not len(times), 'Branch recording needs a flat schedule')
    branches = np.empty(len(arrays[6]), dtype=np.uint8) if record_branches else None
    rest_audit = np.zeros(len(arrays[0])-1,dtype=np.int8)
    result = _simulate(int(model[1]), full, *arrays[:7], budget.p, budget.r, budget.k,
                       RATE_ARRAY, times, audit, branches,rest_exact,rest_audit)
    left, jac, status, cursor = result
    categories = {SOLVER_FAILURE: 'solver_failure', DOMAIN_FAILURE: 'domain_failure',
                  EXHAUSTED: 'solver_exhaustion_200', NONFINITE: 'nonfinite',
                  K_ZERO: 'domain_failure'}
    if status != OK:
        raise G3Failure(categories[status], 'Compiled trajectory failed', step=cursor,
                        cause='accepted_K_zero' if status == K_ZERO else 'state_or_root',
                        root_audit=audit.tolist())
    require(np.all(np.isfinite(left)) and np.all(np.isfinite(jac)),
            'Non-finite compiled output/tangent', 'nonfinite')
    return dict(left=left, jacobian=jac[:, columns], root_audit=audit,
                branches=branches[:cursor] if branches is not None else None,
                rest_exact=rest_exact,rest_intervals=np.flatnonzero(rest_audit == 1).tolist(),
                rest_fallback_intervals=np.flatnonzero(rest_audit == -1).tolist(),
                root_columns=['exact_lo', 'exact_hi', 'tolerance_endpoint', 'tolerance',
                              'adjacent', 'exhausted', 'max_abs_residual'], steps=cursor)


def simulate_b1(theta, *args):
    """Compatibility entry point for the original feasibility script."""
    return _simulate(1, theta, *args, np.empty(0), np.zeros((3, 7)))
