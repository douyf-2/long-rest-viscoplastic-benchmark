"""M1 material point: D12HR 55 C VE-VP-HR, 1D uniaxial-compression reduction.

Implements sealed protocol M1 V2, section 1.5 (event convention, time
integration, solver tolerances and stopping rules).  Compression positive;
kPa, s; strain dimensionless.  Only the standard library and numpy are used.
"""
import json
import math

import numpy as np


class SolverFailure(RuntimeError):
    pass


class StateViolation(RuntimeError):
    pass


def load_params(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def solve_increasing(F, dF, lo, hi, tol, max_iter, float_limit_ok=False):
    """Root of an increasing scalar function on [lo, hi]: safeguarded Newton.

    Returns (x, residual, iterations, kind, width) with kind "tol" (|F| <= tol)
    or "float_limit" (protocol V2 1.5, only when float_limit_ok: finite lo < hi,
    F(lo) <= 0 <= F(hi), nextafter(lo, +inf) == hi; the endpoint with the smaller
    |F| is returned, lo on a tie).  Anything else -- including max_iter
    exhaustion -- raises SolverFailure; no best-so-far value is ever returned.
    """
    flo = F(lo)
    if abs(flo) <= tol:
        return lo, flo, 0, "tol", 0.0
    fhi = F(hi)
    if abs(fhi) <= tol:
        return hi, fhi, 0, "tol", 0.0
    if not (flo < 0.0 < fhi):
        raise SolverFailure("root not bracketed: F(lo)=%r F(hi)=%r" % (flo, fhi))
    x, fx = hi, fhi
    for it in range(1, max_iter + 1):
        if math.nextafter(lo, math.inf) >= hi:
            if (float_limit_ok and lo < hi and math.isfinite(lo) and math.isfinite(hi)):
                flo = F(lo)
                fhi = F(hi)
                if flo <= 0.0 <= fhi:
                    if abs(fhi) < abs(flo):
                        return hi, fhi, it - 1, "float_limit", hi - lo
                    return lo, flo, it - 1, "float_limit", hi - lo
            raise SolverFailure("bracket at float limit with |F| > tol (lo=%r hi=%r)" % (lo, hi))
        d = dF(x)
        xn = x - fx / d if (d > 0.0 and math.isfinite(d)) else None
        if xn is None or not (lo < xn < hi):
            xn = 0.5 * (lo + hi)
        fn = F(xn)
        if abs(fn) <= tol:
            return xn, fn, it, "tol", 0.0
        if fn < 0.0:
            lo, flo = xn, fn
        else:
            hi, fhi = xn, fn
        x, fx = xn, fn
    raise SolverFailure("max_iter=%d exhausted" % max_iter)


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


class Path:
    """Piecewise-linear q(t) with jumps at knots.  knots: list of (t, qL, qR)."""

    def __init__(self, knots, dt):
        self.dt = dt
        self.kn = []
        for t, qL, qR in knots:
            x = t / dt
            k = int(round(x))
            if abs(x - k) > 1e-6:
                raise ValueError("knot t=%r not on grid dt=%r" % (t, dt))
            if qL < 0.0 or qR < 0.0:
                raise ValueError("q must be >= 0 (protocol 1.4)")
            self.kn.append((k, float(qL), float(qR)))
        ks = [k for k, _, _ in self.kn]
        if ks[0] != 0 or any(b <= a for a, b in zip(ks, ks[1:])):
            raise ValueError("knots must start at 0 and increase")
        self.n_end = ks[-1]


NODE_FIELDS = ("h", "p", "qvp", "k1", "evp", "kappa")
INTERVAL_FIELDS = ("ftrial", "resR", "resr", "ress", "iters")


class Recorder:
    """Left-limit node values (index k), interval values and flags (index k for
    interval k->k+1), right limits at jump nodes, optional sparse queries."""

    def __init__(self, n_nodes, fields=("h", "p", "qvp", "k1"), flags=True, query=None,
                 interval_fields=()):
        self.arr = {f: np.full(n_nodes + 1, np.nan) for f in fields}
        self.iarr = {f: np.zeros(n_nodes) for f in interval_fields}
        self.flags = {f: np.zeros(n_nodes, dtype=np.int8) for f in ("vp", "trig", "upd")} if flags else None
        self.right = []  # (k, h, p, qvp, k1) right limits at jump nodes
        self.query = {} if query is not None else None
        self.qset = set(query) if query is not None else None


def _new_solver_stat():
    return {"calls": 0, "stop_tol": 0, "stop_float_limit": 0, "max_iter": 0, "max_abs_res": 0.0,
            "max_abs_res_float_limit": 0.0, "max_width_float_limit": 0.0,
            "last_float_limit": None}


class M1Model:
    def __init__(self, P, path, tol_scale=1.0, float_limit_ok=False):
        self.P = P
        self.path = path
        self.dt = path.dt
        sol = P["solver"]
        self.tol_R = sol["tol_R"] * tol_scale
        self.tol_r = sol["tol_r"] * tol_scale
        self.tol_s = sol["tol_s"] * tol_scale
        self.max_iter = int(sol["max_iter"])
        self.float_limit_ok = float_limit_ok
        lam = P["lambda"]
        self.E = [math.exp(-l * self.dt) for l in lam]
        self.PHI = []
        for l in lam:
            x = l * self.dt
            self.PHI.append(1.0 - x / 2.0 + x * x / 6.0 if x < 1e-8 else -math.expm1(-x) / x)
        # state at t = 0^- (protocol 1.5)
        self.k = 0
        self.j = 0
        self.jump_done = False
        self.w = [0.0] * len(lam)
        self.h = 0.0
        self.p = 0.0
        self.evp = 0.0
        self.qvp = 0.0
        self.k1 = float(P["kappa1_init"])
        self.stats = {"max_abs_h": 0.0, "max_abs_p": 0.0, "max_abs_qvp": 0.0, "max_abs_dk1": 0.0,
                      "n_vp": 0, "n_trig": 0, "n_upd": 0, "n_vp_and_trig": 0,
                      "solvers": {"R": _new_solver_stat(), "r": _new_solver_stat(), "s": _new_solver_stat()}}

    @staticmethod
    def _account(stat, sol, where):
        x, res, it, kind, width = sol
        stat["calls"] += 1
        if it > stat["max_iter"]:
            stat["max_iter"] = it
        a = abs(res)
        if kind == "tol":
            stat["stop_tol"] += 1
            if a > stat["max_abs_res"]:
                stat["max_abs_res"] = a
        else:
            stat["stop_float_limit"] += 1
            if a > stat["max_abs_res_float_limit"]:
                stat["max_abs_res_float_limit"] = a
            if width > stat["max_width_float_limit"]:
                stat["max_width_float_limit"] = width
            stat["last_float_limit"] = {"k": where, "x": x, "res": res, "width": width}

    # ----- state persistence (protocol 1.10) -----
    def state(self):
        hx = float.hex
        return {"k": self.k, "j": self.j, "jump_done": self.jump_done,
                "w": [hx(v) for v in self.w], "h": hx(self.h), "p": hx(self.p),
                "evp": hx(self.evp), "qvp": hx(self.qvp), "k1": hx(self.k1),
                "dt": hx(self.dt)}

    def save(self, fname):
        with open(fname, "w", encoding="utf-8") as fh:
            json.dump(self.state(), fh)

    @classmethod
    def load(cls, fname, P, path, **kw):
        with open(fname, encoding="utf-8") as fh:
            st = json.load(fh)
        m = cls(P, path, **kw)
        fh_ = float.fromhex
        if fh_(st["dt"]) != path.dt:
            raise ValueError("dt mismatch")
        m.k = st["k"]
        m.j = st["j"]
        m.jump_done = st["jump_done"]
        m.w = [fh_(v) for v in st["w"]]
        m.h = fh_(st["h"])
        m.p = fh_(st["p"])
        m.evp = fh_(st["evp"])
        m.qvp = fh_(st["qvp"])
        m.k1 = fh_(st["k1"])
        return m

    # ----- VE strain from q and w -----
    def _hval(self, q, w):
        P = self.P
        g2 = P["g2"]
        D = P["D"]
        s = 0.0
        for n in range(len(w)):
            s += D[n] * (g2 * q - w[n])
        return P["g0"] * P["D0"] * q + P["g1"] * s

    def process_jump(self, rec=None):
        """Node jump at the current node (processed once, protocol 1.5)."""
        if self.jump_done:
            return
        kj, qL, qR = self.path.kn[self.j]
        if self.k == kj and qR != qL:
            g2dq = self.P["g2"] * (qR - qL)
            for n in range(len(self.w)):
                self.w[n] += g2dq
            self.h = self._hval(qR, self.w)
            if not math.isfinite(self.h):
                raise StateViolation("non-finite h at jump k=%d" % self.k)
            if rec is not None:
                rec.right.append((self.k, self.h, self.p, self.qvp, self.k1))
        self.jump_done = True

    def run(self, K, rec=None):
        """Advance from the current node to node K (left limit at K recorded;
        a jump at K is not processed)."""
        if K > self.path.n_end:
            raise ValueError("K beyond path end")
        P = self.P
        kn = self.path.kn
        dt = self.dt
        E, PHI = self.E, self.PHI
        nP = len(E)
        g2 = P["g2"]
        pc = P["p_c"]
        alpha = P["alpha"]
        k0 = P["kappa0"]
        k2 = P["kappa2"]
        k1i = P["kappa1_init"]
        st = self.stats
        sR, sr, ss = st["solvers"]["R"], st["solvers"]["r"], st["solvers"]["s"]
        ra = rec.arr if rec is not None else {}
        rh, rp, rq, rk = ra.get("h"), ra.get("p"), ra.get("qvp"), ra.get("k1")
        rev, rka = ra.get("evp"), ra.get("kappa")
        ia = rec.iarr if rec is not None else {}
        iftr, iR, ir, is_, iit = ia.get("ftrial"), ia.get("resR"), ia.get("resr"), ia.get("ress"), ia.get("iters")
        fl = rec.flags if rec is not None else None
        qset = rec.qset if rec is not None else None
        if rec is not None and self.k == 0:
            if rh is not None: rh[0] = self.h
            if rp is not None: rp[0] = self.p
            if rq is not None: rq[0] = self.qvp
            if rk is not None: rk[0] = self.k1
            if rev is not None: rev[0] = self.evp
            if rka is not None: rka[0] = k0 + self.k1 * (-math.expm1(-k2 * self.p))
        while self.k < K:
            k = self.k
            if not self.jump_done and k == kn[self.j][0]:
                self.process_jump(rec)
            kj, _, qRj = kn[self.j]
            kj1, qLn, _ = kn[self.j + 1]
            q0 = qRj if k == kj else qRj + (qLn - qRj) * (k - kj) / (kj1 - kj)
            q1 = qLn if k + 1 == kj1 else qRj + (qLn - qRj) * (k + 1 - kj) / (kj1 - kj)
            # 1. VE
            w = self.w
            gdq = g2 * (q1 - q0)
            for n in range(nP):
                w[n] = E[n] * w[n] + gdq * PHI[n]
            h_start = self.h
            h1 = self._hval(q1, w)
            # 2. VP
            p = self.p
            k1 = self.k1
            G0 = q1 - alpha * (3.0 * pc + q1) / 3.0 - k0
            f_trial = G0 - k1 * (-math.expm1(-k2 * p))
            vp = f_trial > 0.0
            resR = resr = ress = 0.0
            iters = 0
            if vp:
                sol = vp_increment(G0, p, k1, dt, P, self.tol_R, self.max_iter, self.float_limit_ok)
                self._account(sR, sol, k)
                dp = sol[0]
                resR = sol[1]
                iters += sol[2]
                p_new = p + dp
                self.evp = self.evp + dp
                st["n_vp"] += 1
            else:
                p_new = p
            # 3-4. HR
            trig = p_new > 0.0 and h1 < h_start
            upd = False
            qvp = self.qvp
            k1_new = k1
            if trig:
                st["n_trig"] += 1
                y = p_new - qvp
                if y > 0.0:
                    dq, k1_new, sol_r, sol_s = hr_increment(y, k1, dt, P, self.tol_r, self.tol_s,
                                                            self.max_iter, self.float_limit_ok)
                    self._account(sr, sol_r, k)
                    resr = sol_r[1]
                    iters += sol_r[2]
                    if sol_s is not None:
                        self._account(ss, sol_s, k)
                        ress = sol_s[1]
                        iters += sol_s[2]
                    qvp = qvp + dq
                    upd = True
                    st["n_upd"] += 1
                if vp:
                    st["n_vp_and_trig"] += 1
            # state-domain checks (V7; stop immediately on violation)
            if not (math.isfinite(h1) and math.isfinite(p_new) and math.isfinite(qvp) and math.isfinite(k1_new)):
                raise StateViolation("non-finite state at k=%d" % k)
            if p_new < p or qvp < self.qvp or qvp < 0.0 or qvp > p_new + 1e-15:
                raise StateViolation("p/qvp domain violation at k=%d" % k)
            if not (0.0 < k1_new <= k1 <= k1i):
                raise StateViolation("kappa1 domain violation at k=%d" % k)
            if k1_new != k1 and not upd:
                raise StateViolation("kappa1 changed outside HR_update at k=%d" % k)
            if p_new != p and not vp:
                raise StateViolation("p changed outside VP interval at k=%d" % k)
            if self.evp != p_new:
                raise StateViolation("evp != p at k=%d" % k)
            self.h = h1
            self.p = p_new
            self.qvp = qvp
            self.k1 = k1_new
            self.k = k + 1
            self.jump_done = False
            if self.k == kj1:
                self.j += 1  # event cursor; at the final knot the loop ends since K <= n_end
            # running stats and recording (left limit at node k+1)
            a = abs(h1)
            if a > st["max_abs_h"]: st["max_abs_h"] = a
            if p_new > st["max_abs_p"]: st["max_abs_p"] = p_new
            if qvp > st["max_abs_qvp"]: st["max_abs_qvp"] = qvp
            d = abs(k1_new - k1i)
            if d > st["max_abs_dk1"]: st["max_abs_dk1"] = d
            if rec is not None:
                kk = self.k
                if rh is not None: rh[kk] = h1
                if rp is not None: rp[kk] = p_new
                if rq is not None: rq[kk] = qvp
                if rk is not None: rk[kk] = k1_new
                if rev is not None: rev[kk] = self.evp
                if rka is not None: rka[kk] = k0 + k1_new * (-math.expm1(-k2 * p_new))
                if iftr is not None: iftr[k] = f_trial
                if iR is not None: iR[k] = resR
                if ir is not None: ir[k] = resr
                if is_ is not None: is_[k] = ress
                if iit is not None: iit[k] = iters
                if fl is not None:
                    fl["vp"][k] = vp
                    fl["trig"][k] = trig
                    fl["upd"][k] = upd
                if qset is not None and kk in qset:
                    rec.query[kk] = (h1, p_new, qvp, k1_new)
