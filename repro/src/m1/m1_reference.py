"""Independent reference solutions for M1 (sealed protocol M1 V1 rev.1, section 1.7).

Must not import m1_model.  Reads the parameter card itself.
- ve_direct: direct Prony superposition over the whole input history (1.7.1).
- pcf_square: piecewise closed-form solution on constant-amplitude square paths (1.7.2).
- hr_analytic: HR subsystem closed form with fixed p and external activation (R1-R4).
"""
import json
import math

import numpy as np


def load_params(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def knots_to_idx(knots, dt):
    out = []
    for t, qL, qR in knots:
        x = t / dt
        k = int(round(x))
        if abs(x - k) > 1e-6:
            raise ValueError("knot not on grid")
        out.append((k, float(qL), float(qR)))
    return out


def q_at(kn, idx, side):
    """Input q at node indices idx (int64 array), left or right limit."""
    q = np.zeros(idx.shape)
    for (ka, _, qa), (kb, qb, _) in zip(kn[:-1], kn[1:]):
        m = (idx > ka) & (idx < kb)
        if m.any():
            q[m] = qa + (qb - qa) * (idx[m] - ka) / (kb - ka)
    for k, qL, qR in kn:
        q[idx == k] = qR if side == "right" else qL
    return q


def ve_direct(knots, dt, idx, P, side="left", chunk=1_000_000):
    """Axial VE strain h at node indices idx by direct superposition (no recursion)."""
    kn = knots_to_idx(knots, dt)
    lam = P["lambda"]
    D = P["D"]
    g0, g1, g2, D0 = P["g0"], P["g1"], P["g2"], P["D0"]
    jumps = [(k, qR - qL) for k, qL, qR in kn if qR != qL]
    segs = []
    for (ka, _, qa), (kb, qb, _) in zip(kn[:-1], kn[1:]):
        if qb != qa:
            segs.append((ka, kb, (qb - qa) / ((kb - ka) * dt)))
    out = np.empty(idx.shape)
    for s in range(0, idx.size, chunk):
        ii = idx[s:s + chunk]
        q = q_at(kn, ii, side)
        trans = np.zeros(ii.shape)
        for n in range(len(lam)):
            ln = lam[n]
            acc = np.zeros(ii.shape)
            for kj, dq in jumps:
                m = (ii >= kj) if side == "right" else (ii > kj)
                if m.any():
                    tau = (ii[m] - kj) * dt
                    acc[m] += dq * (-np.expm1(-ln * tau))
            for ka, kb, r in segs:
                m = ii > ka
                if m.any():
                    im = ii[m]
                    ke = np.minimum(im, kb)
                    ta = (im - ka) * dt
                    te = (im - ke) * dt
                    acc[m] += r * ((ke - ka) * dt - (np.exp(-ln * te) - np.exp(-ln * ta)) / ln)
            trans += D[n] * acc
        out[s:s + chunk] = g0 * D0 * q + g1 * g2 * trans
    return out


def pcf_square(knots, dt, P):
    """Continuous piecewise closed form (left limits at all nodes) for q in {0, Q}.

    Returns dict with arrays p, qvp, k1 (length n_end+1) and list of rest-phase
    info (start node, P, y0, t_star)."""
    kn = knots_to_idx(knots, dt)
    n_end = kn[-1][0]
    p_arr = np.zeros(n_end + 1)
    q_arr = np.zeros(n_end + 1)
    k_arr = np.zeros(n_end + 1)
    a = (1.0 - P["beta"] / 3.0) * P["Gamma_vp"] / P["sigma0_y"]
    if P["N"] != 1.0:
        raise ValueError("PCF requires N = 1")
    k2 = P["kappa2"]
    ki = P["kappa1_init"]
    S1, S2, S3, Gs = P["S1"], P["S2"], P["S3"], P["Gamma_s"]
    pc, alpha, k0 = P["p_c"], P["alpha"], P["kappa0"]
    p0, q0, K = 0.0, 0.0, ki
    p_arr[0], q_arr[0], k_arr[0] = p0, q0, K
    rests = []
    for (ka, _, Qa), (kb, Qb, _) in zip(kn[:-1], kn[1:]):
        if Qa != Qb:
            raise ValueError("PCF only for piecewise-constant paths")
        m = np.arange(ka + 1, kb + 1)
        tau = (m - ka) * dt
        if Qa > 0.0:
            G = Qa - alpha * (3.0 * pc + Qa) / 3.0 - k0
            if G - K * (-math.expm1(-k2 * p0)) <= 0.0:
                pv = np.full(m.shape, p0)
            else:
                B = G - K
                if B != 0.0:
                    zm1 = (B * np.expm1(k2 * p0 + a * k2 * B * tau) + K * np.expm1(a * k2 * B * tau)) / B
                    pv = np.log1p(zm1) / k2
                else:
                    pv = np.log(math.exp(k2 * p0) + a * k2 * K * tau) / k2
            p_arr[m] = pv
            q_arr[m] = q0
            k_arr[m] = K
            p0 = float(pv[-1])
        else:
            y0 = p0 - q0
            if p0 > 0.0 and y0 > 0.0:
                e = 1.0 - S1
                y = np.maximum(y0 ** e - e * Gs * tau, 0.0) ** (1.0 / e)
                dq = y0 - y
                r0 = K / ki
                kv = ki * (r0 ** (1.0 - S3) + (S3 - 1.0) * (S2 / ki) * dq) ** (1.0 / (1.0 - S3))
                rests.append({"start_node": ka, "P": p0, "y0": y0, "t_star": y0 ** e / (e * Gs)})
                q_arr[m] = q0 + dq
                k_arr[m] = kv
                q0 = float(q_arr[kb])
                K = float(kv[-1])
            else:
                q_arr[m] = q0
                k_arr[m] = K
            p_arr[m] = p0
    return {"p": p_arr, "qvp": q_arr, "k1": k_arr, "rests": rests}


def hr_analytic(p, q0, kstart, t_active, P):
    """HR subsystem closed form at cumulative active times t_active (array)."""
    S1, S2, S3, Gs, ki = P["S1"], P["S2"], P["S3"], P["Gamma_s"], P["kappa1_init"]
    y0 = p - q0
    e = 1.0 - S1
    if y0 > 0.0:
        y = np.maximum(y0 ** e - e * Gs * t_active, 0.0) ** (1.0 / e)
    else:
        y = np.zeros_like(t_active)
    dq = y0 - y
    r0 = kstart / ki
    kap = ki * (r0 ** (1.0 - S3) + (S3 - 1.0) * (S2 / ki) * dq) ** (1.0 / (1.0 - S3))
    return q0 + dq, kap
