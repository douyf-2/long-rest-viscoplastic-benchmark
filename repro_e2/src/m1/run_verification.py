"""Run the V gates (and, if all pass, the Q gates) of sealed protocol M1 V2.

Usage:  python -B m1/run_verification.py
Order (protocol 0.3): V1 -> V2 -> V3 -> R1-R4 -> V8 -> V4 -> V5; V6/V7 checked on
applicable runs (V7 also enforced inside the model loop).  Stops at the first
failing gate; the run directory is then renamed with suffix _FAILED.
"""
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m1_model as MM  # noqa: E402
import m1_reference as MR  # noqa: E402

ROOT = os.path.dirname(HERE)
PROTO = os.path.join(ROOT, "M1_PROTOCOL_V2.md")
PARAMS = os.path.join(HERE, "params_d12hr_55C.json")
SEAL = {"sec0": "d7bca216dcd6502887e8d36c809e1a84761b8f15ccb686edcb979493228df0ab",
        "sec1": "de809aeeb77cead572d29bbf6986144140d7bc80bdc2d0395013d10e3cb12827"}
DTS = [1e-3, 5e-4, 2.5e-4, 1.25e-4]
Q_DTS = [2.5e-4, 1.25e-4]
QD = 827.0
PLATEAU_ABS = 1e-12

LOG = None


def log(msg):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    if LOG is not None:
        LOG.write(line + "\n")
        LOG.flush()


def sha256_file(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def seal_hashes():
    txt = open(PROTO, "rb").read().decode("utf-8").replace("\r\n", "\n")
    L = txt.split("\n")
    out = {}
    for key, (a, b) in {"sec0": ("## 0. 预测、核验门与判定规则", "-----8<----- 第 0 节结束 -----8<-----"),
                        "sec1": ("## 1. 协议正文", "-----8<----- 协议节结束 -----8<-----")}.items():
        ia = [i for i, l in enumerate(L) if l == a]
        ib = [i for i, l in enumerate(L) if l == b]
        assert len(ia) == 1 and len(ib) == 1
        out[key] = hashlib.sha256(("\n".join(L[ia[0]:ib[0] + 1]) + "\n").encode("utf-8")).hexdigest()
    return out


# ---------------- paths (protocol 1.8) ----------------
def build(phases):
    """phases: list of (duration, q_start, q_end) -> knots (t, qL, qR)."""
    knots, t, prev = [], 0.0, 0.0
    for dur, qs, qe in phases:
        knots.append((t, prev, qs))
        t += dur
        prev = qe
    knots.append((t, prev, prev))
    return knots


def hold(d, q):
    return (d, q, q)


def square(Q, LT, UT, n):
    ph = []
    for _ in range(n):
        ph += [hold(LT, Q), hold(UT, 0.0)]
    return ph


PATHS = {
    "Z1": [hold(1000.0, 0.0)],
    "L1": [hold(10.0, QD)],
    "L1s": [hold(0.01, QD)],
    "L2": square(QD, 0.1, 0.9, 10),
    "L3": [(0.05, 0.0, QD), hold(0.4, QD), (0.05, QD, 0.0), hold(2.0, 0.0)] * 3,
    "L4": sum(([hold(0.4, 137.9 * 1.2 ** k), hold(200.0, 0.0)] for k in range(8)), []),
    "N1": [hold(100.0, 40.0)],
    "S1": [hold(1.6, QD), hold(200.0, 0.0)],
    "S2": square(QD, 0.1, 0.9, 60) + [hold(200.0, 0.0)],
    "S3": square(QD, 1.6, 1.0, 10),
}


def qa_phases(UT):
    return square(QD, 1.6, UT, 9) + [hold(0.6, QD)]


def qb_phases(LT):
    n = int(math.floor(15.0 / LT + 1e-9))
    rem = 15.0 - n * LT
    if abs(rem) < 1e-9:
        return square(QD, LT, 0.9, n - 1) + [hold(LT, QD)]
    return square(QD, LT, 0.9, n) + [hold(rem, QD)]


def qc_phases():
    ph = []
    for b in range(4):
        ph += square(QD, 0.1, 0.9, 60)
        if b < 3:
            ph.append(hold(200.0, 0.0))
    return ph


def acc_load_time_to_t(phases, T):
    acc, t = 0.0, 0.0
    for dur, qs, qe in phases:
        if qs > 0.0 and qe > 0.0:
            if acc + dur >= T - 1e-12:
                return t + (T - acc)
            acc += dur
        t += dur
    raise ValueError("T beyond path")


def node(t, dt):
    x = t / dt
    k = int(round(x))
    assert abs(x - k) < 1e-6
    return k


def rest_intervals(knots, dt):
    kn = MR.knots_to_idx(knots, dt)
    n = kn[-1][0]
    rest = np.zeros(n, dtype=bool)
    load = np.zeros(n, dtype=bool)
    for (ka, _, qa), (kb, qb, _) in zip(kn[:-1], kn[1:]):
        if qa == 0.0 and qb == 0.0:
            rest[ka:kb] = True
        elif qa > 0.0 and qb > 0.0:
            load[ka:kb] = True
    return rest, load


# ---------------- helpers ----------------
def run_model(P, knots, dt, fields=("h", "p", "qvp", "k1"), flags=True, query=None, record=True,
              interval_fields=(), **kw):
    path = MM.Path(knots, dt)
    m = MM.M1Model(P, path, **kw)
    rec = MM.Recorder(path.n_end, fields=fields, flags=flags, query=query,
                      interval_fields=interval_fields) if record else None
    t0 = time.time()
    m.run(path.n_end, rec)
    return m, rec, time.time() - t0


def plateau(Ec, Ef):
    """Protocol V2 V4: both errors <= 1e-12 (both zero counts as zero error)."""
    return Ec <= PLATEAU_ABS and Ef <= PLATEAU_ABS


def pair_ok(Ec, Ef):
    """Error decreases strictly, or the pair is in the round-off plateau."""
    return Ef < Ec or plateau(Ec, Ef)


def obs_order(Ec, Ef):
    """Observed order; None ("not applicable") in the plateau or if an error is zero."""
    if plateau(Ec, Ef) or Ec == 0.0 or Ef == 0.0:
        return None
    return math.log2(Ec / Ef)


def solver_rows(tag, m):
    rows = []
    for name, sd in m.stats["solvers"].items():
        r = {"run": tag, "solver": name}
        r.update({k: v for k, v in sd.items() if k != "last_float_limit"})
        r["last_float_limit"] = json.dumps(sd["last_float_limit"])
        rows.append(r)
    return rows


def write_csv(rundir, name, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(rundir, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def bits_equal(a, b):
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    if a.dtype == np.float64:
        return bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))
    return bool(np.array_equal(a, b))


# ---------------- V gates ----------------
def gate_V1(P, rundir):
    rows, ok = [], True
    for dt in DTS:
        m, _, sec = run_model(P, build(PATHS["Z1"]), dt, record=False)
        s = m.stats
        r = {"dt": dt, "max_abs_h": s["max_abs_h"], "max_abs_p": s["max_abs_p"], "max_abs_qvp": s["max_abs_qvp"],
             "max_abs_dk1": s["max_abs_dk1"], "n_vp": s["n_vp"], "n_trig": s["n_trig"], "seconds": round(sec, 1)}
        r["exact_zero"] = s["max_abs_h"] == 0 and s["max_abs_p"] == 0 and s["max_abs_qvp"] == 0 and s["max_abs_dk1"] == 0
        r["pass"] = (s["max_abs_h"] <= 1e-15 and s["max_abs_p"] <= 1e-15 and s["max_abs_qvp"] <= 1e-15
                     and s["max_abs_dk1"] <= 1e-12 and s["n_vp"] == 0 and s["n_trig"] == 0)
        ok &= r["pass"]
        rows.append(r)
        log("V1 dt=%g pass=%s (%.1fs)" % (dt, r["pass"], sec))
    write_csv(rundir, "V1.csv", rows)
    return ok, rows


def gate_V2(P, rundir):
    rows, ok = [], True
    cases = []
    for name in ("L1", "L2", "L3", "L4"):
        for dt in DTS:
            cases.append((name, dt))
    cases += [("L1s", 1e-6), ("L4", 0.2)]
    for g2 in (1.0, 2.03):
        Pv = dict(P)
        Pv["Gamma_vp"] = 0.0
        Pv["g2"] = g2
        for name, dt in cases:
            knots = build(PATHS[name])
            m, rec, sec = run_model(Pv, knots, dt, fields=("h",), flags=False)
            n = m.path.n_end
            idx = np.arange(n + 1, dtype=np.int64)
            ref = MR.ve_direct(knots, dt, idx, Pv, side="left")
            err = float(np.max(np.abs(rec.arr["h"] - ref)))
            peak = float(np.max(np.abs(ref)))
            if rec.right:
                ridx = np.array([r[0] for r in rec.right], dtype=np.int64)
                rref = MR.ve_direct(knots, dt, ridx, Pv, side="right")
                rerr = float(np.max(np.abs(np.array([r[1] for r in rec.right]) - rref)))
            else:
                rerr = 0.0
            e = max(err, rerr)
            thr = 1e-14 + 1e-10 * peak
            r = {"g2": g2, "path": name, "dt": dt, "max_err_left": err, "max_err_right": rerr, "peak": peak,
                 "threshold": thr, "pass": e <= thr, "seconds": round(sec, 1)}
            ok &= r["pass"]
            rows.append(r)
            log("V2 g2=%g %s dt=%g err=%.3e thr=%.3e pass=%s" % (g2, name, dt, e, thr, r["pass"]))
            del rec, ref
    write_csv(rundir, "V2.csv", rows)
    return ok, rows


def gate_V3(P, rundir):
    rows, ok = [], True
    for dt in DTS:
        m, _, sec = run_model(P, build(PATHS["N1"]), dt, record=False)
        s = m.stats
        r = {"dt": dt, "n_vp": s["n_vp"], "max_p": s["max_abs_p"], "evp": m.evp, "n_trig": s["n_trig"]}
        r["pass"] = s["n_vp"] == 0 and s["max_abs_p"] == 0.0 and m.evp == 0.0 and s["n_trig"] == 0
        ok &= r["pass"]
        rows.append(r)
        log("V3 dt=%g pass=%s" % (dt, r["pass"]))
    write_csv(rundir, "V3.csv", rows)
    return ok, rows


R_CASES = {
    "R1": {"p": 0.001, "q0": 0.0, "k": 1800.0, "T": 10.0, "on": [(0.0, 10.0)]},
    "R2": {"p": 0.01, "q0": 0.004, "k": 900.0, "T": 20.0, "on": [(0.0, 20.0)]},
    "R3": {"p": 0.005, "q0": 0.005, "k": 1200.0, "T": 10.0, "on": [(0.0, 10.0)]},
    "R4": {"p": 0.001, "q0": 0.0, "k": 1800.0, "T": 13.0, "on": [(0.0, 2.0), (5.0, 13.0)]},
}
R_DTS = [0.1, 0.05, 0.025, 0.0125]


def r_run(P, c, dt, start=None, stop=None):
    n = node(c["T"], dt)
    active = np.zeros(n, dtype=bool)
    for a, b in c["on"]:
        active[node(a, dt):node(b, dt)] = True
    q = np.empty(n + 1)
    kap = np.empty(n + 1)
    if start is None:
        k0, qc, kc = 0, c["q0"], c["k"]
    else:
        k0, qc, kc = start
    q[k0], kap[k0] = qc, kc
    sol = P["solver"]
    kend = n if stop is None else stop
    for k in range(k0, kend):
        if active[k]:
            y = c["p"] - qc
            if y > 0.0:
                dq, knew, _, _ = MM.hr_increment(y, kc, dt, P, sol["tol_r"], sol["tol_s"], int(sol["max_iter"]))
                qn = qc + dq
                if not (math.isfinite(qn) and math.isfinite(knew)):
                    raise MM.StateViolation("R case: non-finite state at k=%d" % k)
                if qn < qc or knew > kc or knew <= 0.0 or (knew != kc and dq == 0.0):
                    raise MM.StateViolation("R case: state-domain violation at k=%d" % k)
                qc, kc = qn, knew
        q[k + 1], kap[k + 1] = qc, kc
    tact = np.concatenate([[0.0], np.cumsum(active) * dt])
    return q, kap, tact, active, (kend, qc, kc)


def gate_R(P, rundir):
    rows, ok = [], True
    errs = {}
    for name, c in R_CASES.items():
        for dt in R_DTS:
            q, kap, tact, active, _ = r_run(P, c, dt)
            qr, kr = MR.hr_analytic(c["p"], c["q0"], c["k"], tact, P)
            eq = float(np.max(np.abs(q - qr)))
            ek = float(np.max(np.abs(kap - kr)))
            dom = bool(np.all(q >= c["q0"] - 1e-12) and np.all(q <= c["p"] + 1e-12) and np.all(kap > 0)
                       and np.all(kap <= c["k"] + 1e-7))
            dqs = np.diff(q)
            dks = np.diff(kap)
            direction = bool(np.all(dqs >= 0) and np.all(dks <= 0))
            if name in ("R1", "R2", "R4"):
                direction &= bool(q[-1] > q[0] and kap[-1] < kap[0])
            hold_ok = True
            if name == "R3":
                hold_ok = bool(np.max(np.abs(q - q[0])) <= 1e-12 and np.max(np.abs(kap - kap[0])) <= 1e-7)
            if name == "R4":
                a, b = node(2.0, dt), node(5.0, dt)
                hold_ok = bool(np.max(np.abs(q[a:b + 1] - q[a])) <= 1e-12 and np.max(np.abs(kap[a:b + 1] - kap[a])) <= 1e-7)
            cont_ok = True
            cont_dq = cont_dk = 0.0
            if name == "R4":
                kc = node(5.0, dt)
                _, _, _, _, st = r_run(P, c, dt, stop=kc)
                st = (st[0], float.fromhex(st[1].hex()), float.fromhex(st[2].hex()))
                q2, k2, _, _, _ = r_run(P, c, dt, start=st)
                cont_dq = float(np.max(np.abs(q2[kc:] - q[kc:])))
                cont_dk = float(np.max(np.abs(k2[kc:] - kap[kc:])))
                cont_ok = cont_dq <= 1e-12 and cont_dk <= 1e-7
            win = tact <= 1.0 + 1e-12
            errs[(name, dt)] = (eq, ek, float(np.max(np.abs(q[win] - qr[win]))), float(np.max(np.abs(kap[win] - kr[win]))))
            r = {"case": name, "dt": dt, "err_q": eq, "err_k": ek, "domain": dom, "direction": direction,
                 "hold": hold_ok, "cont_dq": cont_dq, "cont_dk": cont_dk, "cont": cont_ok}
            r["pass_local"] = dom and direction and hold_ok and cont_ok
            ok &= r["pass_local"]
            rows.append(r)
    summ = []
    for name in ("R1", "R2", "R4"):
        E = [errs[(name, dt)] for dt in R_DTS]
        acc = E[-1][0] <= 1e-5 and E[-1][1] <= 2.0
        mono = all(pair_ok(E[i][0], E[i + 1][0]) and pair_ok(E[i][1], E[i + 1][1]) for i in range(3))
        s = {"case": name, "finest_err_q": E[-1][0], "finest_err_k": E[-1][1], "accuracy": acc, "monotone": mono}
        if name == "R1":
            oq = [obs_order(E[i][2], E[i + 1][2]) for i in range(3)]
            ok_ = [obs_order(E[i][3], E[i + 1][3]) for i in range(3)]
            s["order_q"] = oq
            s["order_k"] = ok_
            s["order_ok"] = all(o is None or o >= 0.9 for o in oq[1:] + ok_[1:])
        else:
            s["order_ok"] = True
        s["pass"] = acc and mono and s["order_ok"]
        ok &= s["pass"]
        summ.append(s)
        log("R %s finest err q=%.3e k=%.3e pass=%s" % (name, E[-1][0], E[-1][1], s["pass"]))
    write_csv(rundir, "R_cases.csv", rows)
    write_csv(rundir, "R_summary.csv", summ)
    return ok, rows + summ


def gate_V8(P, rundir):
    """Protocol V2 V8: relative gate, 1e-3 x the V4 maximum-error gate of each quantity."""
    knots = build(PATHS["S2"])
    dt = 2.5e-4
    a, ra, _ = run_model(P, knots, dt, flags=False)
    b, rb, _ = run_model(P, knots, dt, flags=False, tol_scale=0.01, float_limit_ok=True)
    n = a.path.n_end
    ref = MR.pcf_square(knots, dt, P)
    ref["h"] = MR.ve_direct(knots, dt, np.arange(n + 1, dtype=np.int64), P, side="left")
    ref["eps_total"] = ref["h"] + ref["p"]
    A = dict(ra.arr)
    B = dict(rb.arr)
    A["eps_total"] = A["h"] + A["p"]
    B["eps_total"] = B["h"] + B["p"]
    rows, ok = [], True
    for f in ("p", "qvp", "h", "eps_total", "k1"):
        diff = float(np.max(np.abs(A[f] - B[f])))
        if f == "k1":
            gate = 1e-3 * 2.0
            peak = float("nan")
        else:
            peak = float(np.max(np.abs(ref[f])))
            gate = 1e-3 * (1e-6 + 0.002 * peak)
        r = {"quantity": f, "max_diff": diff, "ref_peak_S2": peak, "gate": gate, "pass": diff <= gate}
        if f == "h":
            r["bitwise_equal"] = bits_equal(A["h"], B["h"])
        ok &= r["pass"]
        rows.append(r)
    write_csv(rundir, "V8.csv", rows)
    write_csv(rundir, "V8_solvers.csv", solver_rows("normal", a) + solver_rows("tight", b))
    log("V8 %s pass=%s" % ([(r["quantity"], "%.3e/%.3e" % (r["max_diff"], r["gate"])) for r in rows], ok))
    return ok, rows


def gate_V4_V6(P, rundir):
    rows, ok = [], True
    fields = ("p", "qvp", "h", "eps_total", "k1")
    v6rows = []
    order_rows = []
    for name in ("S1", "S2", "S3"):
        knots = build(PATHS[name])
        E = []
        for dt in DTS:
            m, rec, sec = run_model(P, knots, dt)
            n = m.path.n_end
            idx = np.arange(n + 1, dtype=np.int64)
            ref = MR.pcf_square(knots, dt, P)
            ref["h"] = MR.ve_direct(knots, dt, idx, P, side="left")
            ref["eps_total"] = ref["h"] + ref["p"]
            num = dict(rec.arr)
            num["eps_total"] = num["h"] + num["p"]
            e = {f: float(np.max(np.abs(num[f] - ref[f]))) for f in fields}
            pk = {f: float(np.max(np.abs(ref[f]))) for f in fields}
            extra = {}
            if name == "S1":
                k16 = node(1.6, dt)
                extra["err_p_t1.6"] = abs(num["p"][k16] - ref["p"][k16])
                tstar = ref["rests"][0]["t_star"]
                extra["t_star"] = tstar
                kc = node(1e-3, dt)
                lo, hi = node(1.6, dt), 1.6 + tstar / 2.0
                sel = np.arange(lo, n + 1, kc)
                sel = sel[sel * dt <= hi + 1e-12]
                extra["err_k1_window"] = float(np.max(np.abs(num["k1"][sel] - ref["k1"][sel])))
            E.append((e, extra))
            r = {"path": name, "dt": dt, "seconds": round(sec, 1)}
            for f in fields:
                r["err_" + f] = e[f]
                r["peak_" + f] = pk[f]
            r.update(extra)
            rows.append(r)
            # V6
            rest, load = rest_intervals(knots, dt)
            trig = rec.flags["trig"].astype(bool)
            vp = rec.flags["vp"].astype(bool)
            expected = rest & (rec.arr["p"][1:] > 0.0)
            mism = int(np.sum(trig != expected))
            both = int(np.sum(trig & vp))
            vp_out = int(np.sum(vp & ~load))
            v6 = {"path": name, "dt": dt, "mismatch": mism, "vp_and_trig": both, "vp_outside_load": vp_out,
                  "n_trig": int(trig.sum()), "n_upd": int(rec.flags["upd"].sum()), "n_vp": int(vp.sum()),
                  "max_iter_R": m.stats["solvers"]["R"]["max_iter"], "max_res_R": m.stats["solvers"]["R"]["max_abs_res"],
                  "max_iter_r": m.stats["solvers"]["r"]["max_iter"], "max_res_r": m.stats["solvers"]["r"]["max_abs_res"],
                  "max_iter_s": m.stats["solvers"]["s"]["max_iter"], "max_res_s": m.stats["solvers"]["s"]["max_abs_res"],
                  "float_limit_stops": sum(m.stats["solvers"][x]["stop_float_limit"] for x in "Rrs")}
            v6["pass"] = mism == 0 and both == 0 and vp_out == 0
            v6rows.append(v6)
            log("V4 %s dt=%g err p=%.3e qvp=%.3e h=%.3e k1=%.3e | V6 mism=%d (%.1fs)" %
                (name, dt, e["p"], e["qvp"], e["h"], e["k1"], mism, sec))
            del rec, ref, num
        # acceptance for this path
        fin, _ = E[-1]
        peaks = {f: rows[-1]["peak_" + f] for f in fields}
        acc = all(fin[f] <= 1e-6 + 0.002 * peaks[f] for f in ("p", "qvp", "h", "eps_total")) and fin["k1"] <= 2.0
        mono = {f: all(pair_ok(E[i][0][f], E[i + 1][0][f]) for i in range(3)) for f in fields}
        orow = {"path": name, "accuracy": acc}
        for f in fields:
            orow["mono_" + f] = mono[f]
        order_ok = True
        if name == "S1":
            op = [obs_order(E[i][1]["err_p_t1.6"], E[i + 1][1]["err_p_t1.6"]) for i in range(3)]
            okk = [obs_order(E[i][1]["err_k1_window"], E[i + 1][1]["err_k1_window"]) for i in range(3)]
            orow["order_p_t1.6"] = op
            orow["order_k1_window"] = okk
            order_ok = all(o is None or o >= 0.9 for o in op[1:] + okk[1:])
        orow["order_ok"] = order_ok
        orow["pass"] = acc and all(mono.values()) and order_ok
        ok &= orow["pass"]
        order_rows.append(orow)
        log("V4 %s summary %s" % (name, orow))
    v6ok = all(r["pass"] for r in v6rows)
    write_csv(rundir, "V4_errors.csv", rows)
    write_csv(rundir, "V4_summary.csv", order_rows)
    write_csv(rundir, "V6.csv", v6rows)
    return ok, v6ok, rows, order_rows, v6rows


def gate_V5(P, rundir):
    knots = build(PATHS["S2"])
    dt = 2.5e-4
    m, rec, _ = run_model(P, knots, dt, fields=MM.NODE_FIELDS, interval_fields=MM.INTERVAL_FIELDS)
    n = m.path.n_end
    final_state = m.state()
    cps = [("load_mid", node(30.05, dt), False), ("rest_mid", node(30.55, dt), False),
           ("jump_before", node(31.0, dt), False), ("jump_after", node(31.0, dt), True)]
    rows, ok = [], True
    for label, c, after in cps:
        path = MM.Path(knots, dt)
        a = MM.M1Model(P, path)
        a.run(c, None)
        if after:
            a.process_jump(None)
        fn = os.path.join(rundir, "V5_state_%s.json" % label)
        a.save(fn)
        b = MM.M1Model.load(fn, P, MM.Path(knots, dt))
        rb = MM.Recorder(n, fields=MM.NODE_FIELDS, interval_fields=MM.INTERVAL_FIELDS)
        b.run(n, rb)
        bitwise = all(bits_equal(rb.arr[f][c + 1:], rec.arr[f][c + 1:]) for f in MM.NODE_FIELDS)
        bitwise &= all(bits_equal(rb.iarr[f][c:], rec.iarr[f][c:]) for f in MM.INTERVAL_FIELDS)
        bitwise &= all(bits_equal(rb.flags[f][c:], rec.flags[f][c:]) for f in ("vp", "trig", "upd"))
        bitwise &= b.state() == final_state
        ref_right = [r for r in rec.right if (r[0] > c or (r[0] == c and not after))]
        bitwise &= [tuple(float.hex(v) for v in r[1:]) for r in rb.right] == \
                   [tuple(float.hex(v) for v in r[1:]) for r in ref_right]
        bitwise &= [r[0] for r in rb.right] == [r[0] for r in ref_right]
        d = {f: float(np.max(np.abs(rb.arr[f][c + 1:] - rec.arr[f][c + 1:]))) for f in MM.NODE_FIELDS}
        row = {"checkpoint": label, "node": c, "after_jump": after, "bitwise_equal": bitwise}
        row.update({"diag_" + k: v for k, v in d.items()})
        row["pass"] = bitwise
        ok &= bitwise
        rows.append(row)
        log("V5 %s bitwise=%s" % (label, bitwise))
    write_csv(rundir, "V5.csv", rows)
    return ok, rows


# ---------------- Q gates ----------------
def classify_order(vals, keys):
    """vals: dict T -> [v_high, v_mid, v_low] expected strictly decreasing."""
    direction = True
    effect = True
    for T in keys:
        a, b, c = vals[T]
        if not (a > b > c):
            direction = False
        else:
            if (a - b) / b < 0.01 or (b - c) / c < 0.01:
                effect = False
    if not direction:
        return "方向错误"
    if not effect:
        return "方向正确但效应不足1%"
    return "通过"


def gate_Q(P, rundir):
    rows = []
    res = {}
    # Q1
    cat = {}
    for dt in Q_DTS:
        vals = {}
        for UT in (200.0, 1.0, 0.05):
            ph = qa_phases(UT)
            Ts = (5.0, 10.0, 15.0)
            qn = [node(acc_load_time_to_t(ph, T), dt) for T in Ts]
            m, rec, sec = run_model(P, build(ph), dt, fields=(), flags=False, query=qn)
            for T, k in zip(Ts, qn):
                vals.setdefault(T, []).append(rec.query[k][1])
                rows.append({"gate": "Q1", "dt": dt, "UT": UT, "T_acc": T, "p": rec.query[k][1]})
            log("Q1 dt=%g UT=%g done (%.1fs)" % (dt, UT, sec))
        cat[dt] = classify_order(vals, (5.0, 10.0, 15.0))
    res["Q1"] = cat[Q_DTS[0]] if cat[Q_DTS[0]] == cat[Q_DTS[1]] else "未定"
    res["Q1_by_dt"] = cat
    # Q2
    cat = {}
    for dt in Q_DTS:
        vals = {}
        for LT in (0.1, 0.4, 1.6):
            ph = qb_phases(LT)
            Ts = (3.0, 6.0, 9.0, 12.0, 15.0)
            qn = [node(acc_load_time_to_t(ph, T), dt) for T in Ts]
            m, rec, sec = run_model(P, build(ph), dt, fields=(), flags=False, query=qn)
            for T, k in zip(Ts, qn):
                vals.setdefault(T, []).append(rec.query[k][1])
                rows.append({"gate": "Q2", "dt": dt, "LT": LT, "T_acc": T, "p": rec.query[k][1],
                             "path_length": build(ph)[-1][0]})
            log("Q2 dt=%g LT=%g done (%.1fs)" % (dt, LT, sec))
        cat[dt] = classify_order(vals, (3.0, 6.0, 9.0, 12.0, 15.0))
    res["Q2"] = cat[Q_DTS[0]] if cat[Q_DTS[0]] == cat[Q_DTS[1]] else "未定"
    res["Q2_by_dt"] = cat
    # Q3
    q3 = {}
    for dt in Q_DTS:
        mh, _, s1 = run_model(P, build(qc_phases()), dt, record=False)
        Pn = dict(P)
        Pn["S2"] = 0.0
        mn, _, s2 = run_model(Pn, build(qc_phases()), dt, record=False)
        ratio = mh.p / mn.p
        drop = P["kappa1_init"] - mh.k1
        sub = {"i_ratio": ratio >= 1.5, "ii_evp": 0.0044 <= mh.p <= 0.0176, "iii_drop": 415.0 <= drop <= 1660.0}
        q3[dt] = sub
        rows.append({"gate": "Q3", "dt": dt, "evp_end_HR": mh.p, "evp_end_noHR": mn.p, "ratio": ratio,
                     "k1_end_HR": mh.k1, "k1_drop": drop, **sub})
        log("Q3 dt=%g evp_HR=%.5f%% evp_noHR=%.5f%% ratio=%.3f k1_end=%.1f (%.1fs+%.1fs)" %
            (dt, 100 * mh.p, 100 * mn.p, ratio, mh.k1, s1, s2))
    if q3[Q_DTS[0]] == q3[Q_DTS[1]]:
        res["Q3"] = q3[Q_DTS[0]]
    else:
        res["Q3"] = "未定"
    res["Q3_by_dt"] = q3
    write_csv(rundir, "Q.csv", rows)
    return res, rows


# ---------------- main ----------------
def main():
    global LOG
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rundir = os.path.join(HERE, "runs", stamp)
    os.makedirs(rundir)
    LOG = open(os.path.join(rundir, "run.log"), "w", encoding="utf-8")
    start = datetime.datetime.now(datetime.timezone.utc)
    sh = seal_hashes()
    manifest = {
        "protocol": "M1_PROTOCOL_V2.md (V2, sealed 2026-10-26T07:20:19Z)",
        "protocol_sec0_sha256": sh["sec0"], "protocol_sec1_sha256": sh["sec1"],
        "seal_match": sh == SEAL,
        "params_sha256": sha256_file(PARAMS),
        "code_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in
                        ("m1_model.py", "m1_reference.py", "run_verification.py")},
        "command": " ".join([sys.executable] + sys.argv),
        "python": platform.python_version(), "numpy": np.__version__,
        "start_utc": start.isoformat(timespec="seconds"),
    }
    results = {}
    failed = None
    report_lines = []

    def finish():
        manifest["end_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        manifest["results"] = results
        manifest["failed_at"] = failed
        with open(os.path.join(rundir, "MANIFEST.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2, default=str)
        with open(os.path.join(rundir, "REPORT_ZH.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(report_lines) + "\n")
        LOG.close()

    try:
        if sh != SEAL:
            raise RuntimeError("protocol hash mismatch: %r" % sh)
        P = MM.load_params(PARAMS)
        log("start; seal hashes match; params %s" % manifest["params_sha256"][:12])
        for gname, fn in (("V1", gate_V1), ("V2", gate_V2), ("V3", gate_V3), ("R1-R4", gate_R), ("V8", gate_V8)):
            t0 = time.time()
            ok, _ = fn(P, rundir)
            results[gname] = {"pass": ok, "seconds": round(time.time() - t0, 1)}
            log("%s pass=%s" % (gname, ok))
            if not ok:
                failed = gname
                break
        if failed is None:
            t0 = time.time()
            ok4, ok6, _, summ, _ = gate_V4_V6(P, rundir)
            results["V4"] = {"pass": ok4, "summary": summ}
            results["V6"] = {"pass": ok6}
            results["V7"] = {"pass": True, "note": "enforced in model loop on every run; no violation raised"}
            log("V4 pass=%s V6 pass=%s (%.1fs)" % (ok4, ok6, time.time() - t0))
            if not ok4:
                failed = "V4"
            elif not ok6:
                failed = "V6"
        if failed is None:
            ok5, _ = gate_V5(P, rundir)
            results["V5"] = {"pass": ok5}
            if not ok5:
                failed = "V5"
        if failed is None:
            log("all V gates passed; running Q gates")
            qres, _ = gate_Q(P, rundir)
            results["Q"] = qres
    except Exception as exc:  # solver failure, state violation, bug
        failed = failed or ("exception: %s" % type(exc).__name__)
        results["exception"] = traceback.format_exc()
        log(traceback.format_exc())
    report_lines += [
        "# M1 核验运行报告（%s，协议 V2）" % stamp,
        "",
        "协议：M1 V2（已封存）；第 0 节 %s，协议节 %s；封存哈希一致：%s。" % (sh["sec0"][:12], sh["sec1"][:12], sh == SEAL),
        "代码 SHA256：" + "；".join("%s %s" % (k, v[:12]) for k, v in manifest["code_sha256"].items()) +
        "；参数卡 %s。" % manifest["params_sha256"][:12],
        "",
        "## 数值核验（V 门）",
        "",
    ]
    for g in ("V1", "V2", "V3", "R1-R4", "V8", "V4", "V6", "V7", "V5"):
        if g in results:
            report_lines.append("- %s：%s" % (g, "通过" if results[g]["pass"] else "**未通过**"))
    if failed:
        report_lines += ["", "**停止于：%s。** 按协议 0.5 处理，结果目录保留并加 _FAILED。" % failed]
        if "exception" in results:
            report_lines += ["", "```", results["exception"], "```"]
    if "Q" in results:
        q = results["Q"]
        report_lines += ["", "## 已发表结论的复现（Q 门，P7–P9；非前瞻预测）", "",
                         "- Q1（P7，间歇时长排序）：%s（各级 Δt：%s）" % (q["Q1"], q["Q1_by_dt"]),
                         "- Q2（P8，加载时长排序）：%s（各级 Δt：%s）" % (q["Q2"], q["Q2_by_dt"]),
                         "- Q3（P9 + 量级，**非盲测**，见协议 0.2）：%s（各级 Δt：%s）" % (q["Q3"], q["Q3_by_dt"]),
                         "", "数值细节见 Q.csv。"]
    report_lines += ["", "各门数值见同目录 CSV；MANIFEST.json 记录哈希、命令行与起止时间。"]
    finish()
    if failed:
        os.rename(rundir, rundir + "_FAILED")
        print("FAILED at %s -> %s_FAILED" % (failed, rundir), flush=True)
        return 1
    print("DONE -> %s" % rundir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
