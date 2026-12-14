"""Sealed A2 reductions; no stepping, model, or root-budget changes."""
import math
import numpy as np
from execution_stage1.common import convergence, bit_equal, rel

VARIABLES = [(0, 'h'), (1, 'p'), (2, 'qvp'), (3, 'k1'),
             (4, 'evp'), (6, 'eps_total')]


def rest_indices(events, table):
    # Exactly stored event times, after unloading jump and before positive time.
    return [int(np.flatnonzero(table['t'] == a)[0])
            for (a, _, qa), (_, qb, _) in zip(events, events[1:])
            if qa == qb == 0.]


def time_tolerance(y, rho):
    if y < 0 or not 0 < rho < 1:
        raise ValueError('A2 y/rho domain')
    return y * min(math.expm1(math.log1p(rho)/.7),
                   -math.expm1(math.log1p(-rho)/.7))


def tstar(y):
    if y < 0:
        raise ValueError('A2 negative y0')
    return y**.7 / (.7e-3)


def scaled_difference(a, b, den):
    return float(np.max(np.abs(a-b)))/den if den else (
        0. if np.array_equal(a, b) else float('inf'))


def refinement(card, events, table, solutions, rights, gate=1e-4,
               time_error_min=None):
    """Four or more/three levels; adjacent differences on fixed finest scales."""
    fine = solutions[-1]
    rows = []
    for k, label in VARIABLES:
        den = 1800. if k == 3 else float(np.sqrt(np.mean(fine[:, k]**2)))
        absdiff = [float(np.max(np.abs(a[:, k]-b[:, k])))
                   for a, b in zip(solutions, solutions[1:])]
        if k == 6:
            den = float(np.linalg.norm(fine[:, k]))
            diffs = [float(np.linalg.norm(a[:, k]-b[:, k]))/den if den else
                     (0. if np.array_equal(a[:, k], b[:, k]) else float('inf'))
                     for a, b in zip(solutions, solutions[1:])]
        else:
            diffs = [d/den if den else (0. if d == 0 else float('inf'))
                     for d in absdiff]
        c = convergence(diffs, gate)
        old_pass = c['passed'] and c['use_estimate'] <= gate
        row = dict(card=card, variable=label, normalization=den,
                   p_min=c['p_min'], E_finest=c['finest_estimate'],
                   E_use=c['use_estimate'], empirical=c['empirical'],
                   gated=k == 6, gate=gate if k == 6 else '',
                   original_scale_pass=old_pass, passed=old_pass if k == 6 else True)
        row.update({f'd{i}': d for i, d in enumerate(diffs)})
        row.update({f'abs_d{i}': d for i, d in enumerate(absdiff)})
        rows.append(row)
    indices = rest_indices(events, table)
    ys = [a[indices, 1]-a[indices, 2] for a in rights]
    rho = gate if time_error_min is None else min(gate, .01*time_error_min)
    tolerances = [time_tolerance(float(y), rho) for y in ys[-1]]
    yd = [max((abs(float(a[j]-b[j]))/T if T else
               (0. if all(y[j] == 0. for y in ys) else float('inf'))
               for j, T in enumerate(tolerances)), default=0.)
          for a, b in zip(ys, ys[1:])]
    c = convergence(yd, 1.)
    good = c['passed'] and c['use_estimate'] <= 1.
    row = dict(card=card, variable='y0_over_Ty', gate=1., gated=True,
               rho_t=rho, p_min=c['p_min'], E_finest=c['finest_estimate'],
               E_use=c['use_estimate'], empirical=c['empirical'], passed=good)
    row.update({f'd{i}': d for i, d in enumerate(yd)})
    rows.append(row)
    starts = []
    for j, idx in enumerate(indices):
        yr = float(ys[-1][j]); tr = tstar(yr)
        item = dict(card=card, output_index=idx, t=float(table['t'][idx]),
                    y_ref=yr, T_y=tolerances[j], rho_t=rho,
                    zero_branch=yr == 0.)
        for level, y in enumerate(ys):
            value = float(y[j]); tv = tstar(value)
            item.update({f'y_L{level}': value, f'tstar_L{level}': tv,
                         f'tstar_rel_ref_L{level}': abs(tv-tr)/tr if tr else
                         (0. if tv == 0 else float('inf'))})
        for level, (a, b) in enumerate(zip(ys, ys[1:])):
            item[f'y_abs_d{level}'] = abs(float(a[j]-b[j]))
            ta, tb = tstar(float(a[j])), tstar(float(b[j]))
            item[f'tstar_rel_d{level}'] = abs(ta-tb)/tr if tr else (
                0. if ta == tb == 0. else float('inf'))
        starts.append(item)
    return rows, starts


def sensitivity(card, events, table, base, base_right, tight, tight_right,
                gate=1e-4, time_error_min=None):
    rows = []
    for k, label in VARIABLES:
        den = 1800. if k == 3 else float(np.sqrt(np.mean(base[:, k]**2)))
        d = scaled_difference(tight[:, k], base[:, k], den)
        absolute = float(np.max(np.abs(tight[:, k]-base[:, k])))
        good = True
        if k == 6:
            d = rel(tight[:, k], base[:, k]); good = d <= .01*gate
        if k == 0:
            good = bit_equal(tight[:, k], base[:, k])
        rows.append(dict(card=card, variable=label, difference=d,
                         absolute_difference=absolute, gated=k in (0, 6),
                         gate=.01*gate if k == 6 else '', passed=good))
    rho = gate if time_error_min is None else min(gate, .01*time_error_min)
    for idx in rest_indices(events, table):
        yr = float(base_right[idx, 1]-base_right[idx, 2])
        yt = float(tight_right[idx, 1]-tight_right[idx, 2])
        T = time_tolerance(yr, rho); delta = abs(yt-yr)
        rows.append(dict(card=card, variable='y0_over_Ty', output_index=idx,
                         t=float(table['t'][idx]), y_ref=yr, T_y=T,
                         difference=delta/T if T else (0. if delta == 0 else float('inf')),
                         absolute_difference=delta, gate=.01, gated=True,
                         tstar_ref=tstar(yr), tstar_tight=tstar(yt),
                         tstar_relative_change=abs(tstar(yt)-tstar(yr))/tstar(yr)
                         if yr else (0. if yt == 0 else float('inf')),
                         passed=delta <= .01*T))
    return rows
