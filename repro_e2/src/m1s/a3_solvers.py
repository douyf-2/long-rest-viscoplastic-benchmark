"""A3 root layer. Equations/brackets remain those of frozen M1 v3.

Every float-limit return carries both freshly evaluated endpoints. Ordinary
and tight runs share this rule; exhaustion never returns a historical best.
"""
import math
from m1.m1_model import SolverFailure


def solve_increasing(F, dF, lo, hi, tol, max_iter, float_limit_ok=True):
    def limit(iterations):
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi
                and math.nextafter(lo, math.inf) == hi):
            return None
        flo, fhi = F(lo), F(hi)
        if not (math.isfinite(flo) and math.isfinite(fhi) and flo <= 0 <= fhi):
            raise SolverFailure('A3 float-limit bracket lost finite residual/sign')
        # Nominal residual target takes precedence over float-limit labelling.
        x, fx = (hi, fhi) if abs(fhi) < abs(flo) else (lo, flo)
        if abs(fx) <= tol:
            return x, fx, iterations, 'tol', 0., None
        return x, fx, iterations, 'float_limit', hi-lo, dict(
            lo=lo, hi=hi, F_lo=flo, F_hi=fhi, width=hi-lo,
            lo_hex=lo.hex(), hi_hex=hi.hex(), selected=x, residual=fx,
            tolerance=tol, iterations=iterations)

    flo = F(lo)
    if abs(flo) <= tol:
        return lo, flo, 0, 'tol', 0., None
    fhi = F(hi)
    if abs(fhi) <= tol:
        return hi, fhi, 0, 'tol', 0., None
    if not (math.isfinite(flo) and math.isfinite(fhi) and flo < 0 < fhi):
        raise SolverFailure('root not bracketed: F(lo)=%r F(hi)=%r' % (flo, fhi))
    result = limit(0)
    if result is not None:
        return result
    x, fx = hi, fhi
    for it in range(1, max_iter+1):
        d = dF(x)
        xn = x-fx/d if d > 0 and math.isfinite(d) else None
        if xn is None or not lo < xn < hi:
            xn = .5*(lo+hi)
        fn = F(xn)
        if not math.isfinite(fn):
            raise SolverFailure('nonfinite root residual')
        if fn < 0:
            lo, flo = xn, fn
        else:
            hi, fhi = xn, fn
        if abs(fn) <= tol:
            return xn, fn, it, 'tol', 0., None
        result = limit(it)
        if result is not None:
            return result
        x, fx = xn, fn
    raise SolverFailure('max_iter=%d exhausted' % max_iter)


def new_solver_stat():
    from m1.m1_model import _new_solver_stat
    return dict(_new_solver_stat(), float_limit_records=[])


def account(stat, sol, where):
    from m1.m1_model import M1Model
    M1Model._account(stat, sol[:5], where)
    if sol[3] == 'float_limit':
        record = dict(sol[5], step=where)
        stat['float_limit_records'].append(record)
        stat['last_float_limit'] = record


def vp_increment(G0, p, k1, dt, P, tol, max_iter, float_limit_ok=False):
    """Backward-Euler VP increment (protocol 1.5 step 2).  G0 = tau - alpha*I1* - kappa0."""
    c = (1.0 - P["beta"] / 3.0) * dt * P["Gamma_vp"]
    s0 = P["sigma0_y"]
    N = P["N"]
    k2 = P["kappa2"]

    def over(x):
        return G0 - k1 * (-math.expm1(-k2 * (p + x)))

    def F(x):
        o = over(x)
        return x - c * (o / s0) ** N if o > 0.0 else x

    def dF(x):
        o = over(x)
        if o <= 0.0:
            return 1.0
        return 1.0 + c * N * (o / s0) ** (N - 1.0) / s0 * k1 * k2 * math.exp(-k2 * (p + x))

    f_trial = over(0.0)
    U = c * (f_trial / s0) ** N
    # Strictly the protocol interval [0, U]: if rounding makes R(U) < 0, U is accepted
    # only when |R(U)| <= tol; otherwise solve_increasing raises SolverFailure.
    return solve_increasing(F, dF, 0.0, U, tol, max_iter, float_limit_ok)

def hr_increment(y, k1, dt, P, tol_r, tol_s, max_iter, float_limit_ok=False):
    """Backward-Euler HR update for y = p - q_vp > 0 (protocol 1.5 step 4).

    Returns (dq, k1_new, res_r_tuple, res_s_tuple); each tuple is the
    solve_increasing result (x, residual, iterations, kind, width) or None."""
    cq = dt * P["Gamma_s"]
    s1 = P["S1"]

    def r(x):
        return x - cq * (y - x) ** s1

    def dr(x):
        z = y - x
        if z <= 0.0:
            return math.inf
        return 1.0 + cq * s1 * z ** (s1 - 1.0)

    hi = min(y, cq * y ** s1)
    rhi = r(hi)
    if rhi < 0.0 and abs(rhi) > tol_r:
        hi = y  # estimate lost its sign to rounding: fall back to the protocol interval [0, y]
    sol_r = solve_increasing(r, dr, 0.0, hi, tol_r, max_iter, float_limit_ok)
    dq = sol_r[0]
    if dq == 0.0:
        return 0.0, k1, sol_r, None
    S2 = P["S2"]
    S3 = P["S3"]
    ki = P["kappa1_init"]

    def s(kap):
        return kap - k1 + S2 * dq * (kap / ki) ** S3

    def ds(kap):
        return 1.0 + S2 * dq * S3 * (kap / ki) ** (S3 - 1.0) / ki

    lo = k1 - S2 * dq * (k1 / ki) ** S3
    if lo <= 0.0:
        lo = 0.0
    slo = s(lo)
    if slo > 0.0 and abs(slo) > tol_s:
        lo = 0.0  # estimate lost its sign to rounding: fall back to the protocol interval (0, kappa1_old]
    sol_s = solve_increasing(s, ds, lo, k1, tol_s, max_iter, float_limit_ok)
    return dq, sol_s[0], sol_r, sol_s
