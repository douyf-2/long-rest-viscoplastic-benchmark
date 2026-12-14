"""Main spectrum program: MAIN_PROTOCOL_V1 §6 and §7.4 (sealed 2026-10-27T06:19:35Z).

At the start of a selected rest (after the unloading event is processed, before any positive time,
q = 0) the module takes the model state h0, the hidden-state Jacobian J (GRU: one-step map at a given
dt; RNO: continuous dg/dxi; e2: Prony {-lambda_n} plus d NN/d(ell, z)), float64 eigenvalues, the
pre-registered classification and tau.  It is importable read-only: SUPP_TAU_INV_V1 imports h0 and J,
SUPP_GRU_DT_V1 0.8 imports tau at dt_max.  Sealed ranges are re-hashed at start (whole-line unique
delimiters); MAIN_PREDICTIONS_V1 0.2 is the source of the tau_slow definition and "first UT >= 5 s".

    python -B execution_stage3/main_spectrum/main_spectrum.py --unit
    python -B execution_stage3/main_spectrum/main_spectrum.py --smoke --out <new dir>
    python -B execution_stage3/main_spectrum/main_spectrum.py --formal ...     (refused, see README)

No mode opens a test path or a test truth file, or runs a model on a test card.  Trained models run
only on training/validation paths; constructed cards use untrained models.
"""
import os
import sys

sys.dont_write_bytecode = True
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))
# g3_common sets every BLAS/OMP thread variable to 1 before numpy/torch are imported.
from main_benchmark.g3_common import ROOT, require, G3Failure, sha_file, encode, dump_new, utc, G2, RATES
import argparse
import json
import math
import time
import numpy as np
import torch
from main_benchmark.learning_data import features, standardize
from main_benchmark.learning_models import NeuralModel, initialize, mlp, COUNTS
from main_benchmark import learning_numba as LN
from execution_stage3.gru_dt import gru_dt as GD   # generic helpers only (seals, pins, checkpoints, cards)

ENTRY = Path(__file__).resolve()
HERE = ENTRY.parent
PROTOCOL = ROOT/'MAIN_PROTOCOL_V1_DRAFT.md'
PREDICTIONS = ROOT/'MAIN_PREDICTIONS_V1.md'
RESULT_SHELLS = ROOT/'paper/RESULT_SHELLS.md'
SEALS = (
    ('main_section0', '## 0. 预测引用、准入与判定规则', '-----8<----- 第 0 节结束 -----8<-----', 3534,
     '85035f94f422993b8e434d2a03b2f5a7ec542561c00b5b905f349f3a186781ac'),
    ('main_protocol', '## 1. 协议正文', '-----8<----- 协议节结束 -----8<-----', 28100,
     '46857fdd1b8741d936e9bb3094300487d1fa2a42d26534e5d0adaf7ce1b598e7'))
PREDICTION_SEALS = (
    ('predictions_section0', '## 0. 预测、定义与判定规则', '-----8<----- 第 0 节结束 -----8<-----', 7445,
     'c91d0fbd8c54f11467cab68de5cea96eec1a461bfccfc048380c8ef8b14df466'),)
PURPOSE = 'main_spectrum'
PSMOKE = PURPOSE+':smoke (train/validation only)'
FORMAL_ENABLED = False      # constant; this version always refuses --formal (tests not opened)

# §6 / §7.4 / MAIN_PREDICTIONS_V1 0.2 constants (sealed values, not tuning).
DT_FORMAL = .5                               # GRU formal tau
DT_GRU = (('0.01', .01), ('0.1', .1), ('0.5', .5))
LONG_REST = 5.                               # predictions 0.2: first rest with UT >= 5 s
BAND = 1e-8                                  # near-neutral diagnostic band (warning only)
RESIDUAL_MAX = 1e-6                          # eigenpair normalized residual
# Author decisions 2026-11-07 (not in the sealed text): Jacobian checks and residual normalization.
ANALYTIC_REL = 1e-12                         # max|J_AD - J_chain| / max|J_AD|
FD_ABS, FD_REL = 1e-7, 1e-4                  # §7.1 gradient gate form, Frobenius norms
FD_FACTORS = (1., .5)                        # §7.2: step u^(1/3) max(1,|x_j|) and half step
U = float(np.finfo(np.float64).eps)          # 2^-52, as §7.1 "u^(2/3) ~ 3.7e-11"
UNDEF = GD.UNDEF                             # '不可定义'
NO_DECAY = '数学未定义（无衰减模态）'
IMPL_FAIL, SPEC_FAIL, OK = '实现失败', '求谱失败', 'OK'

FORMAL_RUN = ROOT/'m1/runs/20261031-061224-575372_FORMAL'
E2_RUN = ROOT/'m1/runs/20261102-005121-349133_E2_FORMAL'
NS = (4, 8, 16, 32, 64)
# Bound in this version: main only (P-Q2.1 units).  F0/Fx/S1 are added in a later version (README).
FAMILIES = {
    'main': dict(data='M1/main', seeds=tuple(range(5)), card='M1/main/axis_UT/11', ut=200.,
                 models={'GRU': (FORMAL_RUN, 'M1_main_GRU_N{n:02d}_seed{s:02d}_c10'),
                         'RNO': (FORMAL_RUN, 'M1_main_RNO_N{n:02d}_seed{s:02d}_c02'),
                         'e2': (E2_RUN, 'M1_main_e2_N{n:02d}_seed{s:02d}_c12')}),
}
PINNED = dict(GD.PINNED)
PINNED.update({
    'execution_stage3/gru_dt/gru_dt.py': 'd449d833569dc4ac41a4175569a1e13ed813c6d21c2de5ca5e23b58fee82cd8c',
    'main_benchmark/learning_numba.py': '3c21b6044a317eabfa0607e7a8a74bb06bdb918e09d2b059ae1754a54149c551',
})


# ------------------------------------------------------------------ small helpers
def hexs(a):
    return [hexs(v) for v in a] if isinstance(a, (list, tuple, np.ndarray)) and np.ndim(a) > 0 else float(a).hex()


def cplx(values):
    """Complex array -> [{'re', 'im'}] with decimal and hex (g3_common.encode handles floats only)."""
    return [dict(re=float(np.real(v)), im=float(np.imag(v))) for v in np.asarray(values).ravel()]


def maxabs(a):
    return float(np.max(np.abs(a))) if np.size(a) else 0.


def fro(a):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64)))


# ------------------------------------------------------------------ cards and rest selection
def card_table(phases):
    """Output table of a card (parameters only), checked bitwise against the generator."""
    events = GD.event_table(phases)
    table = GD.output_table_cap(events, phases, .5)
    ref = GD.output_table(events, phases)
    for k in ('t', 'qL', 'qR', 'event'):
        require(GD.bit_equal(table[k], ref[k]), 'Card table differs from generator output_table', array=k)
    return table


def path_arrays(table):
    return dict(t=table['t'], x=table['qL'], xr=table['qR'])


def select_rest(table, rule):
    """'first_long': first q=0 rest with duration >= 5 s (predictions 0.2, main §6 'first long rest');
    'first': first q=0 rest (S1 §0.4 / S2 'first-cycle unloading'; SUPP_TAU_INV 0.4 validation)."""
    require(rule in ('first_long', 'first'), 'Unknown rest rule', rule=rule)
    segs = table['segments']
    rests = [s for s in segs if s['rest']]
    hits = [s for s in rests if rule == 'first' or s['duration'] >= LONG_REST]
    require(bool(hits), 'No rest matches the rule', 'domain_failure', rule=rule)
    s = hits[0]
    u = s['nodes'][0]-1                       # node at the rest start (event time a)
    t, ql, qr = table['t'], table['qL'], table['qR']
    require(u >= 1 and GD.bits(t[u]) == GD.bits(s['a']) and qr[u] == 0. and ql[u+1] == 0.,
            'Rest start node', node=u)
    return dict(rule=rule, segment=s['j'], node=u, t=float(t[u]), duration=s['duration'],
                q_left=float(ql[u]), q_right=float(qr[u]), unloading_jump=bool(ql[u] != qr[u]),
                first_rest_segment=rests[0]['j'], is_first_rest=bool(rests[0]['j'] == s['j']))


# ------------------------------------------------------------------ Jacobian checks (author 2026-11-07)
def fd_jacobian(fun, x, cols, factor):
    """Central differences, step factor*u^(1/3)*max(1,|x_j|); divided by the representable spacing."""
    x = np.array(x, dtype=np.float64)
    out = []
    for j in cols:
        step = factor*U**(1/3)*max(1., abs(float(x[j])))
        xp, xm = x.copy(), x.copy()
        xp[j] += step
        xm[j] -= step
        out.append((np.asarray(fun(xp))-np.asarray(fun(xm)))/(xp[j]-xm[j]))
    return np.column_stack(out)


def jacobian_checks(J, J_chain, fun, x, cols):
    """§7.4 'J finite, AD agrees with the analytic chain rule and central differences'."""
    finite = bool(np.all(np.isfinite(J)))
    den = maxabs(J)
    diff = maxabs(J-J_chain) if finite else math.inf
    rel = (0. if diff == 0 else math.inf) if den == 0 else diff/den
    fd = []
    for factor in FD_FACTORS:
        Jfd = fd_jacobian(fun, x, cols, factor)
        err = fro(J-Jfd) if finite and np.all(np.isfinite(Jfd)) else math.inf
        lim = FD_ABS+FD_REL*max(fro(J), fro(Jfd)) if math.isfinite(err) else math.nan
        fd.append(dict(factor=factor, error_F=err, limit=lim, passed=bool(math.isfinite(err) and err <= lim)))
    ok = finite and rel <= ANALYTIC_REL and all(r['passed'] for r in fd)
    return dict(finite=finite, analytic_max_rel=rel, analytic_limit=ANALYTIC_REL, analytic_passed=bool(rel <= ANALYTIC_REL),
                fd=fd, passed=bool(ok))


# ------------------------------------------------------------------ eigen-decomposition and classification (§7.4)
def eigen(J, eig=np.linalg.eig):
    """float64 eigenpairs and r_i = ||J v - lam v||_2 / (||J||_F ||v||_2) (author 2026-11-07; 0 when J = 0)."""
    J = np.asarray(J, dtype=np.float64)
    try:
        vals, vecs = eig(J)
    except np.linalg.LinAlgError as exc:
        return dict(ok=False, reason='eig LinAlgError: '+str(exc))
    vals, vecs = np.asarray(vals, dtype=np.complex128), np.asarray(vecs, dtype=np.complex128)
    if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(vecs))):
        return dict(ok=False, reason='non-finite eigenpair', values=vals, vectors=vecs)
    nJ = fro(J)
    res = []
    for i in range(len(vals)):
        v = vecs[:, i]
        num = float(np.linalg.norm(J@v-vals[i]*v))
        den = nJ*float(np.linalg.norm(v))
        res.append(0. if num == 0 else (num/den if den > 0 else math.inf))
    return dict(ok=bool(max(res, default=0.) <= RESIDUAL_MAX), reason=None if max(res, default=0.) <= RESIDUAL_MAX
                else 'eigenpair residual > 1e-6', values=vals, vectors=vecs, residuals=res,
                max_residual=max(res, default=0.))


def mode_rows(values, kind, dt, block, neural_scale=None):
    """Per-mode class and tau.  Continuous: Re<0 decay, =0 neutral, >0 growth, tau=-1/Re.
    Discrete: |mu|<1 decay (mu=0 -> tau 0), =1 neutral, >1 growth, tau=-dt/ln|mu|.  Neural block also gets
    the near-neutral warning (continuous |Re| <= 1e-8 L_N, discrete ||mu|-1| <= 1e-8); Prony does not."""
    rows = []
    for v in values:
        v = complex(v)
        if kind == 'continuous':
            re = v.real
            cls = 'decay' if re < 0 else 'neutral' if re == 0 else 'growth'
            tau = -1/re if cls == 'decay' else None
            near = (abs(re) <= BAND*neural_scale) if block == 'neural' else None
        else:
            m = float(abs(v))
            cls = 'decay' if m < 1 else 'neutral' if m == 1 else 'growth'
            tau = (0. if m == 0 else -dt/math.log(m)) if cls == 'decay' else None
            near = (abs(m-1) <= BAND) if block == 'neural' else None
        rows.append(dict(re=v.real, im=v.imag, block=block, cls=cls, tau=tau, near_neutral=near))
    return rows


def summarize(rows):
    """tau_slow (P-Q2.1: +inf if any neutral/growth mode) and tau_decay (P-Q2.2/S1: max over decaying modes)."""
    decay = [r['tau'] for r in rows if r['cls'] == 'decay']
    other = [r for r in rows if r['cls'] != 'decay']
    return dict(tau_slow=math.inf if other else max(decay), tau_decay=max(decay) if decay else NO_DECAY,
                counts=dict(decay=len(decay), neutral=sum(r['cls'] == 'neutral' for r in rows),
                            growth=sum(r['cls'] == 'growth' for r in rows),
                            near_neutral=sum(bool(r['near_neutral']) for r in rows)))


def analyse(J, checks, kind, dt=None, fixed=(), eig=np.linalg.eig):
    """J (neural block) -> status, raw eigenpairs, residuals, classes, tau.  fixed = Prony rates (e2)."""
    out = dict(kind=kind, dt=dt, J=np.asarray(J), checks=checks, status=OK, reasons=[])
    if not checks['passed']:
        out['status'] = IMPL_FAIL
        out['reasons'].append('Jacobian check failed')
    if checks['finite']:
        e = eigen(J, eig)
        out['eigen'] = dict(ok=e['ok'], reason=e['reason'], max_residual=e.get('max_residual'),
                            residuals=e.get('residuals'))
        if 'values' in e:
            out['eigen']['values'] = e['values']
            out['eigen']['vectors'] = e['vectors']
        if not e['ok'] and out['status'] == OK:
            out['status'] = SPEC_FAIL
        if not e['ok']:
            out['reasons'].append(e['reason'])
    if out['status'] != OK:
        out.update(tau_slow=UNDEF, tau_decay=UNDEF, modes=None)
        return out
    vals = out['eigen']['values']
    scale = max(1., max((abs(complex(v)) for v in vals), default=0.)) if kind == 'continuous' else None
    rows = mode_rows([-r for r in fixed], kind, dt, 'prony') if fixed else []
    rows += mode_rows(vals, kind, dt, 'neural', scale)
    out.update(modes=rows, neural_scale_L_N=scale, **summarize(rows))
    return out


def record(spec):
    """JSON form of analyse(): J, eigenvalues (decimal+hex), eigenvectors (hex), residuals, modes."""
    r = {k: v for k, v in spec.items() if k not in ('J', 'eigen')}
    r['J'] = spec['J']
    if 'eigen' in spec:
        e = dict(spec['eigen'])
        if 'values' in e:
            e['values'] = cplx(e['values'])
            vec = e.pop('vectors')
            e['vectors_hex'] = dict(re=hexs(np.real(vec)), im=hexs(np.imag(vec)))
        r['eigen'] = e
    return r


# ------------------------------------------------------------------ GRU
def gru_input_row(norm, dt):
    """Rest input (x_k+, x_(k+1)-, log10 dt) for q = 0, built by learning_data.features itself."""
    f, _ = features(dict(t=np.array([0., dt]), x=np.zeros(2), xr=np.zeros(2)), norm)
    return f[0].copy()


def gru_map(module, h, row):
    """One-step hidden map F(h) of the trained nn.GRU (theta already set on module)."""
    x = torch.as_tensor(np.asarray(row, dtype=np.float64)).view(1, 1, 3)
    out, _ = module.core(x, h.reshape(1, 1, 32))
    return out.reshape(32)


def gru_map_np(module, h, row):
    with torch.no_grad():
        return gru_map(module, torch.as_tensor(np.asarray(h, dtype=np.float64)), row).numpy().copy()


def gru_jacobian(module, h0, row):
    """Formal J = dF/dh by torch reverse-mode AD, float64 (deterministic, single thread)."""
    h = torch.as_tensor(np.array(h0, dtype=np.float64))
    J = torch.autograd.functional.jacobian(lambda v: gru_map(module, v, row), h)
    return J.detach().numpy().copy()


def gru_jacobian_chain(theta, h, row):
    """Analytic chain rule of the PyTorch GRU cell (r, z, n gate order)."""
    Wih, Whh = theta[:288].reshape(96, 3), theta[288:3360].reshape(96, 32)
    bih, bhh = theta[3360:3456], theta[3456:3552]
    gi, gh = Wih@row+bih, Whh@h+bhh
    sig = lambda v: 1/(1+np.exp(-v))
    r, z = sig(gi[:32]+gh[:32]), sig(gi[32:64]+gh[32:64])
    n = np.tanh(gi[64:]+r*gh[64:])
    dr = (r*(1-r))[:, None]*Whh[:32]
    dz = (z*(1-z))[:, None]*Whh[32:64]
    dn = (1-n*n)[:, None]*(r[:, None]*Whh[64:]+gh[64:][:, None]*dr)
    return (1-z)[:, None]*dn+np.diag(z)+(h-n)[:, None]*dz


def gru_rest_state(module, theta, path, norm, u):
    """h0 = hidden state after the interval ending at the unloading node u (the zero-time event is not
    a step, §4.1); taken from the full-path sequence, whose readout is checked bitwise against forward."""
    module.set_theta(theta)
    feat, _ = features(path, norm)
    x = torch.as_tensor(feat, dtype=torch.float64)
    with torch.no_grad():
        hs, _ = module.core(x.unsqueeze(0))
        hs = hs[0]
        y = torch.cat((torch.zeros(1, dtype=torch.float64), module.out(hs).squeeze(-1)*norm['rms']))
        ref = module(path, norm)
    require(GD.bit_equal(y.numpy(), ref.numpy()), 'GRU sequence readout differs from NeuralModel.forward')
    h0 = hs[u-1].numpy().copy()
    nxt = gru_map_np(module, h0, feat[u])
    gap = maxabs(nxt-hs[u].numpy())
    require(gap <= 1e-12, 'GRU one-step map does not reproduce the next sequence state', gap=gap)
    return h0, dict(forward_bitwise=True, rest_row=feat[u].copy(), one_step_vs_sequence_maxabs=gap,
                    output_at_rest_start=float(ref[u]))


def gru_unit(theta, norm, table, rest, dts):
    module = NeuralModel('GRU')
    h0, info = gru_rest_state(module, theta, path_arrays(table), norm, rest['node'])
    require(GD.bit_equal(info['rest_row'][:2], gru_input_row(norm, 1.)[:2]), 'Rest q input differs from features')
    per_dt = []
    for label, dt in dts:
        row = gru_input_row(norm, dt)
        J = gru_jacobian(module, h0, row)
        checks = jacobian_checks(J, gru_jacobian_chain(theta, h0, row), lambda h: gru_map_np(module, h, row),
                                 h0, range(32))
        spec = analyse(J, checks, 'discrete', dt)
        per_dt.append(dict(label=label, input_row=row, **spec))
    formal = [r for r in per_dt if r['dt'] == DT_FORMAL]
    return dict(state=h0, state_info=info, per_dt=per_dt, formal_label=formal[0]['label'] if formal else None)


# ------------------------------------------------------------------ RNO (continuous dg/dxi, §6)
def rno_states(theta, path, norm, target):
    """learning_numba.rno_kernel forward replayed interval by interval with its own njit net;
    every node output must equal the kernel bitwise."""
    x, _ = features(path, norm)
    t = path['t']
    left_k, *_ = LN.rno_kernel(theta, t, x[:, 0], x[:, 1], norm['rms'], target, False)
    n = len(t)
    states, left = np.zeros((n, 4)), np.zeros(n)
    for k in range(n-1):
        count = math.ceil((t[k+1]-t[k])/.05)
        h = (t[k+1]-t[k])/count
        require(0 < h <= .05, 'RNO step cap')
        xi = states[k].copy()
        for j in range(count):
            q = x[k, 0]+(x[k, 1]-x[k, 0])*(j/count)
            v = np.empty(5)
            v[0], v[1:] = q, xi
            out, _, _ = LN.net(theta[1281:], v, 5, 32, 4)
            xi += h*out
        states[k+1] = xi
        v = np.empty(5)
        v[0], v[1:] = x[k, 1], xi
        out, _, _ = LN.net(theta[:1281], v, 5, 32, 1)
        left[k+1] = out[0]*norm['rms']
    require(GD.bit_equal(left, left_k), 'RNO replay differs from rno_kernel')
    return states, x


def rno_field(module, q0, xi):
    return module.g(torch.cat((torch.tensor([q0], dtype=torch.float64), xi)))


def rno_jacobian(module, q0, xi0):
    xi = torch.as_tensor(np.array(xi0, dtype=np.float64))
    return torch.autograd.functional.jacobian(lambda v: rno_field(module, q0, v), xi).detach().numpy().copy()


def mlp_jacobian_chain(w, x, ni, width, no):
    """Analytic input Jacobian of the two-layer tanh MLP in learning_numba.net layout."""
    a = ni*width; b = a+width; c = b+width*width; d = c+width; e = d+no*width
    W1, b1 = w[:a].reshape(width, ni), w[a:b]
    W2, b2, W3 = w[b:c].reshape(width, width), w[c:d], w[d:e].reshape(no, width)
    h1 = np.tanh(W1@x+b1)
    h2 = np.tanh(W2@h1+b2)
    return W3@((1-h2*h2)[:, None]*(W2@((1-h1*h1)[:, None]*W1)))


def rno_unit(theta, norm, table, rest, target, repeats=('0.01', '0.5')):
    path = path_arrays(table)
    states, x = rno_states(theta, path, norm, target)
    u = rest['node']
    xi0 = states[u].copy()                    # the jump only changes the input (§4.1)
    q0 = float(x[u, 0])
    require(x[u, 0] == x[u, 1], 'RNO rest input not constant')
    module = NeuralModel('RNO')
    module.set_theta(theta)
    Js = [rno_jacobian(module, q0, xi0) for _ in repeats]
    repeat_equal = all(GD.bit_equal(J, Js[0]) for J in Js)
    require(repeat_equal, 'Continuous RNO J differs between repeats (§7.3: difference must be 0)')
    J = Js[0]
    xin = np.concatenate(([q0], xi0))
    chain = mlp_jacobian_chain(theta[1281:], xin, 5, 32, 4)[:, 1:]
    fun = lambda xi: LN.net(theta[1281:], np.concatenate(([q0], xi)), 5, 32, 4)[0]
    spec = analyse(J, jacobian_checks(J, chain, fun, xi0, range(4)), 'continuous')
    return dict(state=xi0, state_info=dict(forward_bitwise=True, q_tilde=q0), repeat_labels=list(repeats),
                repeat_bitwise_equal=repeat_equal, formal=spec)


# ------------------------------------------------------------------ e2 (Prony U eig(dNN/d(ell,z)), §6)
def e2_states(theta, path, norm, target):
    """learning_numba.evaluate('e2') forward replayed interval by interval with its own njit
    e2_interval (same tolerance/E1 settings as the audit record); node outputs must equal it bitwise."""
    t, ql, qr = path['t'], path['x'], path['xr']
    full = dict(t=t, x=ql, xr=qr, target=target, duration=float(t[-1]), nodes=len(t))
    _, _, values, rec = LN.evaluate('e2', theta, full, norm, gradient=False, return_audit=True)
    P = np.exp(theta[:12])
    nv = np.array((norm['q_mean'], norm['q_std'], norm['rms']))
    rs, growth, scale = rec['rest_step'], rec['rest_growth'], rec['rest_scale']
    hints = LN.rest_hints(t, ql, qr, rs, growth, scale)
    audit = np.zeros((4, 7))
    n = len(t)
    states, left = np.zeros((n, 10)), np.zeros(n)
    states[0, 8] = math.log(P[2])
    for k in range(n-1):
        init = states[k].copy()
        init[:7] += G2*(qr[k]-ql[k])
        s, _ = LN.e2_interval(theta, P, nv, init, t[k], t[k+1], qr[k], ql[k+1], rec['root_tolerance'], audit,
                              False, rs, hints[k], growth, scale)
        states[k+1] = s
        left[k+1] = LN.hvalue(P[4:12], LN.basis(s[:7], ql[k+1]))+s[7]
    require(GD.bit_equal(left, values), 'e2 replay differs from learning_numba.evaluate')
    return states, rec


def e2_rest_state(states, path, u):
    """After the unloading event: w += G2 (q+ - q-) exactly as e2_kernel; p, ell, z unchanged."""
    X = states[u].copy()
    X[:7] += G2*(path['xr'][u]-path['x'][u])
    return X


def e2_features(theta, norm, X):
    """Closure input at the rest start (continuous limit, §6): q~(0), p/rms, ell-ln a_K, z, hdot/rms with
    hdot = sum_n D_n lambda_n w_n (fsum).  Also the VP trial value (must be < 0: VP inactive)."""
    P = np.exp(theta[:12])
    D = P[4:12]
    terms = [float(D[i+1])*RATES[i]*float(X[i]) for i in range(7)]
    hdot = math.fsum(terms)
    qt = (0.-norm['q_mean'])/norm['q_std'] if norm['q_std'] else 0.
    x = np.array((qt, X[7]/norm['rms'], X[8]-math.log(P[2]), X[9], hdot/norm['rms']))
    trial = P[0]*0.-P[1]+math.exp(X[8])*math.expm1(-P[3]*X[7])
    return x, dict(hdot=hdot, trial=trial, D=D.copy(), ell_reference=math.log(P[2]))


def e2_module(theta):
    """Torch copy of the closure MLP (5->32->32->2) in the learning_numba.net layout."""
    net = mlp(5, 32, 2)
    offset = 12
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.as_tensor(theta[offset:offset+p.numel()].reshape(p.shape)))
            offset += p.numel()
    require(offset == COUNTS['e2'], 'e2 closure serialization')
    return net


def e2_closure_jacobian(net, x):
    """d(ell_dot, z_dot)/d(input) by torch AD, (2,5); columns 2:4 are the formal (ell, z) block."""
    v = torch.as_tensor(np.array(x, dtype=np.float64))
    return torch.autograd.functional.jacobian(lambda a: net(a), v).detach().numpy().copy()


def e2_full_jacobian(Jx, aux, rms):
    """Supplementary 10-state continuous J on X = (7w, p, ell, z) at q = 0 (structure diagnostic only)."""
    J = np.zeros((10, 10))
    for i in range(7):
        J[i, i] = -RATES[i]
        J[8:, i] = Jx[:, 4]*(float(aux['D'][i+1])*RATES[i]/rms)
    J[8:, 7] = Jx[:, 1]/rms                    # p row stays 0: VP inactive at q = 0 (trial < 0)
    J[8:, 8:] = Jx[:, 2:4]
    return J


def e2_unit(theta, norm, table, rest, target):
    path = path_arrays(table)
    states, rec = e2_states(theta, path, norm, target)
    X = e2_rest_state(states, path, rest['node'])
    x, aux = e2_features(theta, norm, X)
    require(aux['trial'] < 0, 'e2 VP active at the rest start', 'domain_failure', trial=aux['trial'])
    net = e2_module(theta)
    Jx = e2_closure_jacobian(net, x)
    J = Jx[:, 2:4].copy()
    chain = mlp_jacobian_chain(theta[12:], x, 5, 32, 2)[:, 2:4]
    def fun(lz):
        v = x.copy()
        v[2:4] = lz
        return LN.net(theta[12:], v, 5, 32, 2)[0]
    spec = analyse(J, jacobian_checks(J, chain, fun, x[2:4], range(2)), 'continuous', fixed=RATES)
    Jf = e2_full_jacobian(Jx, aux, norm['rms'])
    ef = eigen(Jf)
    supp = dict(label='补充结构诊断（不进入正式分类）', J=Jf, ok=ef['ok'], reason=ef['reason'],
                max_residual=ef.get('max_residual'))
    if 'values' in ef:
        supp['values'] = cplx(ef['values'])
        supp['modes'] = mode_rows(ef['values'], 'continuous', None, 'full')
    return dict(state=X, state_info=dict(forward_bitwise=True, features=x, closure_input_jacobian=Jx,
                                         root_tolerance=rec['root_tolerance'], rest_step=rec['rest_step'],
                                         rest_growth=rec['rest_growth'], **aux),
                formal=spec, supplementary_10_state=supp,
                note='前向 ḣ 用剔除跳变的内步差分，谱用连续极限 ΣD_nλ_nw_n；不称两者已验证等价（§6）。')


# ------------------------------------------------------------------ one unit
def unit_spectrum(model, theta, norm, table, rule, *, target=None, dts=DT_GRU):
    """h0, J, eigenpairs, classes and tau for one (model, checkpoint, card, rest rule).

    target only feeds the kernel's own loss in the bitwise replay check; outputs do not depend on it.
    Constructed or formal cards pass a dummy (np.ones); no truth is needed."""
    require(model in ('GRU', 'RNO', 'e2') and len(theta) == COUNTS[model], 'Model/theta')
    rest = select_rest(table, rule)
    target = np.ones(len(table['t'])) if target is None else np.asarray(target, dtype=np.float64)
    if model == 'GRU':
        body = gru_unit(theta, norm, table, rest, dts)
    elif model == 'RNO':
        body = rno_unit(theta, norm, table, rest, target)
    else:
        body = e2_unit(theta, norm, table, rest, target)
    return dict(model=model, rest=rest, norm=dict(norm), **body)


def unit_record(u):
    """JSON form of unit_spectrum()."""
    r = {k: v for k, v in u.items() if k not in ('per_dt', 'formal')}
    if 'per_dt' in u:
        r['per_dt'] = [record(x) for x in u['per_dt']]
    if 'formal' in u:
        r['formal'] = record(u['formal'])
    return r


def tau_summary(u):
    """Compact (label -> status, tau_slow, tau_decay) view of one unit."""
    if u['model'] == 'GRU':
        return {x['label']: dict(status=x['status'], tau_slow=x['tau_slow'], tau_decay=x['tau_decay'])
                for x in u['per_dt']}
    f = u['formal']
    labels = u.get('repeat_labels') or ['continuous']
    return {lab: dict(status=f['status'], tau_slow=f['tau_slow'], tau_decay=f['tau_decay']) for lab in labels}


def gru_dt_tau_rows(units):
    """SUPP_GRU_DT_V1 0.8 rows for gru_dt.read_tau_table: tau_slow (main definition, +inf rule) at dt_max
    and at .5 s, with tau_decay alongside.  A failed spectrum is written without 'hex' (the reader stops)."""
    rows = []
    for key, u in units:
        family, n, seed = key
        by = {x['label']: x for x in u['per_dt']}
        def field(label, name):
            v = by[label][name]
            return encode(v) if isinstance(v, float) else dict(undefined=v)
        rows.append(dict(family=family, N=n, seed=seed, tau_dt_max=field('dt_max', 'tau_slow'),
                         tau_0p5=field('0.5', 'tau_slow'), tau_decay_dt_max=field('dt_max', 'tau_decay'),
                         tau_decay_0p5=field('0.5', 'tau_decay'),
                         status={k: by[k]['status'] for k in ('dt_max', '0.5')}))
    return dict(rows=rows)


def gru_dts_with_dt_max():
    return DT_GRU+(('dt_max', GD.dt_max()),)


# ------------------------------------------------------------------ unit tests (constructed only, no data)
def unit_tests():
    log = []
    def ok(name, cond, **info):
        require(bool(cond), 'Unit test failed: '+name, **info)
        log.append(dict(test=name, passed=True))
    close = lambda a, b, tol=1e-14: abs(a-b) <= tol*max(1., abs(b))
    passed = dict(finite=True, passed=True)
    # Discrete classification and tau (exact formula values).
    J = np.diag([.5, 0., 1., 1.5, -.25])
    s = analyse(J, passed, 'discrete', .5)
    taus = sorted(r['tau'] for r in s['modes'] if r['cls'] == 'decay')
    ok('discrete classes', [r['cls'] for r in s['modes']] == ['decay', 'decay', 'neutral', 'growth', 'decay'])
    ok('discrete tau = -dt/ln|mu|, mu=0 -> 0', taus == sorted([-.5/math.log(.5), 0., -.5/math.log(.25)]))
    ok('discrete tau_slow +inf with neutral/growth', s['tau_slow'] == math.inf)
    ok('discrete tau_decay = max decaying', s['tau_decay'] == -.5/math.log(.5))
    s = analyse(np.diag([.5, .9]), passed, 'discrete', .5)
    ok('discrete all decaying: tau_slow = max', s['tau_slow'] == -.5/math.log(.9) == s['tau_decay'])
    s = analyse(np.zeros((3, 3)), passed, 'discrete', .5)
    ok('all mu = 0: tau_slow = tau_decay = 0, residual 0', s['tau_slow'] == 0. == s['tau_decay']
       and s['eigen']['max_residual'] == 0.)
    a, b = .6, .3
    s = analyse(np.array([[a, -b], [b, a]]), passed, 'discrete', .5)
    ok('complex pair |mu| = sqrt(a^2+b^2)', all(close(r['tau'], -.5/math.log(math.hypot(a, b)), 1e-13)
                                                for r in s['modes']) and abs(abs(s['modes'][0]['im'])-b) < 1e-15)
    s = analyse(np.diag([1.0000001, .9999999]), passed, 'discrete', .5)
    ok('discrete growth / decay just off the unit circle', [r['cls'] for r in s['modes']] == ['growth', 'decay'])
    # Continuous.
    s = analyse(np.diag([-1., -.1, 0., .2]), passed, 'continuous')
    ok('continuous classes', [r['cls'] for r in s['modes']] == ['decay', 'decay', 'neutral', 'growth'])
    ok('continuous tau = -1/Re', [r['tau'] for r in s['modes'][:2]] == [1., 10.] and s['tau_slow'] == math.inf
       and s['tau_decay'] == 10.)
    s = analyse(np.diag([-2., -.5]), passed, 'continuous')
    ok('continuous all decaying', s['tau_slow'] == 2. == s['tau_decay'] and s['counts']['decay'] == 2)
    s = analyse(np.diag([0., 0.]), passed, 'continuous')
    ok('continuous no decay: tau_decay undefined, tau_slow inf', s['tau_decay'] == NO_DECAY and s['tau_slow'] == math.inf)
    # Near-neutral band (warning only, never reclassifies).
    s = analyse(np.diag([-1e-8, -np.nextafter(1e-8, 1.), -1e-9, -.5]), passed, 'continuous')
    ok('continuous band L_N = 1 boundary', [r['near_neutral'] for r in s['modes']] == [True, False, True, False]
       and all(r['cls'] == 'decay' for r in s['modes']))
    s = analyse(np.diag([-4., -4e-8, -np.nextafter(4e-8, 1.)]), passed, 'continuous')
    ok('continuous band scales with L_N = max|lambda_N| = 4', s['neural_scale_L_N'] == 4.
       and [r['near_neutral'] for r in s['modes']] == [False, True, False])
    s = analyse(np.diag([1-5e-9, 1-2e-8, 1+5e-9]), passed, 'discrete', .5)
    ok('discrete band ||mu|-1| <= 1e-8', [r['near_neutral'] for r in s['modes']] == [True, False, True]
       and [r['cls'] for r in s['modes']] == ['decay', 'decay', 'growth'])
    # e2: fixed Prony plus the neural block; Prony gets no band and does not enter L_N.
    s = analyse(np.diag([-1e-3, 0.]), passed, 'continuous', fixed=RATES)
    ok('e2 Prony taus are 1/rate', [r['tau'] for r in s['modes'][:7]] == [-1/(-r) for r in RATES]
       and [r['tau'] for r in s['modes'][:7]] == [1/r for r in RATES])
    ok('e2 Prony has no band flag, L_N from neural block only',
       all(r['near_neutral'] is None for r in s['modes'][:7]) and s['neural_scale_L_N'] == 1.)
    ok('e2 neutral neural mode -> tau_slow inf; tau_decay max over all decaying',
       s['tau_slow'] == math.inf and s['tau_decay'] == 1000. and s['modes'][8]['near_neutral'] is True)
    s = analyse(np.diag([-1e-3, -2.]), passed, 'continuous', fixed=RATES)
    ok('e2 all decaying: slowest of Prony and neural', s['tau_slow'] == 1000.)
    ok('Prony slowest tau = 1/10^-1.5', max(1/r for r in RATES) == 1/10.**-1.5)
    # Status rules (author 2026-11-07).
    s = analyse(np.array([[np.nan, 0.], [0., 1.]]), dict(finite=False, passed=False), 'continuous')
    ok('non-finite J -> implementation failure, no tau', s['status'] == IMPL_FAIL and s['tau_slow'] == UNDEF)
    s = analyse(np.eye(2), dict(finite=True, passed=False), 'continuous')
    ok('failed Jacobian check -> implementation failure, eigenpairs kept', s['status'] == IMPL_FAIL and
       'values' in s['eigen'])
    bad = lambda M: (np.linalg.eig(M)[0]+1e-3, np.linalg.eig(M)[1])
    s = analyse(np.diag([-1., -2.]), passed, 'continuous', eig=bad)
    ok('eigenpair residual > 1e-6 -> spectrum failure, raw kept, no classification',
       s['status'] == SPEC_FAIL and s['modes'] is None and s['eigen']['max_residual'] > RESIDUAL_MAX)
    def raise_eig(M):
        raise np.linalg.LinAlgError('constructed')
    s = analyse(np.eye(2), passed, 'continuous', eig=raise_eig)
    ok('eig LinAlgError -> spectrum failure', s['status'] == SPEC_FAIL and s['tau_decay'] == UNDEF)
    e = eigen(np.array([[0., 1.], [0., 0.]]))
    ok('defective Jordan block: residual within 1e-6', e['ok'] and e['max_residual'] <= RESIDUAL_MAX)
    rng = np.random.default_rng(7)
    M = rng.normal(size=(32, 32))
    e = eigen(M)
    ok('random 32x32 residual tiny', e['ok'] and e['max_residual'] < 1e-13, r=e['max_residual'])
    ok('residual is scale-invariant', abs(eigen(1e6*M)['max_residual']-e['max_residual']) < 1e-13)
    # Jacobian checks: FD helper on a known function, analytic gate.
    f = lambda v: np.array([v[0]**2, v[0]*v[1], math.sin(v[1])])
    x0 = np.array([1.5, -.7])
    Jt = np.array([[3., 0.], [-.7, 1.5], [0., math.cos(-.7)]])
    c = jacobian_checks(Jt, Jt, f, x0, range(2))
    ok('FD gates pass on exact J', c['passed'] and c['analytic_max_rel'] == 0.)
    c = jacobian_checks(Jt+np.array([[0., 0.], [0., 0.], [0., 1e-3]]), Jt, f, x0, range(2))
    ok('FD and analytic gates fail on a wrong J', not c['passed'] and not c['analytic_passed'])
    c = jacobian_checks(np.array([[np.inf]]), np.zeros((1, 1)), lambda v: v, np.zeros(1), range(1))
    ok('non-finite J fails checks', not c['passed'] and not c['finite'])
    # Linear GRU-type map (analytic): W_hz = W_hn = 0 and W_ih = 0 give F(h) = (1-z) n + z h, J = diag(z).
    zt = np.array([.5, .9, .99, .999]+[.1]*28)
    theta = np.zeros(COUNTS['GRU'])
    rng = np.random.default_rng(11)
    theta[288:288+32*32] = rng.normal(size=32*32)               # W_hr arbitrary: r does not enter J here
    theta[3360+32:3360+64] = np.log(zt/(1-zt))                   # b_iz; b_hz = 0
    theta[3360+64:3360+96] = rng.normal(size=32)                 # b_in
    norm0 = dict(q_mean=400., q_std=250., dt_mean=-1.9, dt_std=.3, rms=.0036)
    module = NeuralModel('GRU')
    module.set_theta(theta)
    h0 = rng.uniform(-.5, .5, size=32)
    row = gru_input_row(norm0, .5)
    Jg = gru_jacobian(module, h0, row)
    zs = 1/(1+np.exp(-theta[3360+32:3360+64]))
    ok('linear GRU map: AD J = diag(z)', maxabs(Jg-np.diag(zs)) <= 4*U)
    ok('linear GRU map: chain rule J = diag(z)', maxabs(gru_jacobian_chain(theta, h0, row)-np.diag(zs)) <= 4*U)
    s = analyse(Jg, jacobian_checks(Jg, gru_jacobian_chain(theta, h0, row), lambda h: gru_map_np(module, h, row),
                                    h0, range(32)), 'discrete', .5)
    ok('linear GRU map: checks pass, tau_i = -dt/ln z_i, tau_slow from z = .999',
       s['status'] == OK and close(s['tau_slow'], -.5/math.log(.999), 1e-12)
       and s['counts']['decay'] == 32)
    hstar = np.tanh(theta[3360+64:3360+96])
    ok('linear GRU map: known fixed point h* = n', maxabs(gru_map_np(module, hstar, row)-hstar) <= 4*U)
    # Nonlinear GRU: AD vs chain rule vs FD on random weights.
    thetar = rng.uniform(-1/math.sqrt(32), 1/math.sqrt(32), size=COUNTS['GRU'])*2
    module.set_theta(thetar)
    Jr = gru_jacobian(module, h0, row)
    c = jacobian_checks(Jr, gru_jacobian_chain(thetar, h0, row), lambda h: gru_map_np(module, h, row), h0, range(32))
    ok('random GRU: AD = chain (1e-12) and FD gates', c['passed'], checks=c)
    ok('GRU input row: q columns = standardize(0), dt column = standardize(log10 dt)',
       row[0] == row[1] == standardize(np.zeros(1), 400., 250.)[0]
       and row[2] == standardize(np.log10(np.array([.5])), -1.9, .3)[0])
    rows_dt = [gru_input_row(norm0, dt) for _, dt in gru_dts_with_dt_max()]
    ok('GRU dts: .01, .1, .5 and dt_max (hex 0x1.6bcc41e900000p-2)',
       [dt for _, dt in gru_dts_with_dt_max()] == [.01, .1, .5, float.fromhex(GD.DT_MAX_HEX)]
       and len({r[2] for r in rows_dt}) == 4)
    ok('GRU AD Jacobian deterministic (bitwise repeat)', GD.bit_equal(gru_jacobian(module, h0, row), Jr))
    # Linear RNO-type field (analytic): zero pre-activations at q = 0, xi = 0 give J = W3 W2 W1[:, 1:].
    lam = np.array([-1., -2., -.5, -.1])
    th = np.zeros(COUNTS['RNO'])
    g = np.zeros(1380)
    W1 = np.zeros((32, 5)); W1[:4, 1:] = np.eye(4); W1[:, 0] = rng.normal(size=32)
    W2 = np.eye(32)
    W3 = np.zeros((4, 32)); W3[:, :4] = np.diag(lam)
    g[:160] = W1.ravel(); g[192:192+1024] = W2.ravel(); g[1248:1248+128] = W3.ravel()
    th[1281:] = g
    rm = NeuralModel('RNO')
    rm.set_theta(th)
    Jn = rno_jacobian(rm, 0., np.zeros(4))
    ok('linear RNO field: AD J = diag(lambda)', GD.bit_equal(Jn, np.diag(lam)))
    ok('linear RNO field: chain J', GD.bit_equal(mlp_jacobian_chain(th[1281:], np.zeros(5), 5, 32, 4)[:, 1:],
                                                 np.diag(lam)))
    fun = lambda xi: LN.net(th[1281:], np.concatenate(([0.], xi)), 5, 32, 4)[0]
    s = analyse(Jn, jacobian_checks(Jn, np.diag(lam), fun, np.zeros(4), range(4)), 'continuous')
    ok('linear RNO field: tau = 1, .5, 2, 10; tau_slow = 10', s['status'] == OK and
       sorted(r['tau'] for r in s['modes']) == [.5, 1., 2., 10.] and s['tau_slow'] == 10.)
    ok('torch RNO g and numba net agree (layout)', maxabs(rno_field(rm, .3, torch.tensor([.1, -.2, .3, .05],
       dtype=torch.float64)).detach().numpy()-LN.net(th[1281:], np.array([.3, .1, -.2, .3, .05]), 5, 32, 4)[0]) <= 1e-15)
    # Linear e2 closure (analytic): J_NN designed 2x2, Prony fixed.
    th2 = np.zeros(COUNTS['e2'])
    w = np.zeros(1314)
    A = np.array([[-.01, .02], [0., -.001]])
    V1 = np.zeros((32, 5)); V1[0, 2] = 1.; V1[1, 3] = 1.; V1[2:6, :] = rng.normal(size=(4, 5))
    V3 = np.zeros((2, 32)); V3[:, :2] = A
    w[:160] = V1.ravel(); w[192:1216] = np.eye(32).ravel(); w[1248:1312] = V3.ravel()
    th2[12:] = w
    net = e2_module(th2)
    xz = np.zeros(5)
    Jx = e2_closure_jacobian(net, xz)
    ok('linear e2 closure: AD d/d(ell,z) = A', GD.bit_equal(Jx[:, 2:4], A))
    fun2 = lambda lz: LN.net(th2[12:], np.concatenate((xz[:2], lz, xz[4:])), 5, 32, 2)[0]
    s = analyse(Jx[:, 2:4], jacobian_checks(Jx[:, 2:4], mlp_jacobian_chain(th2[12:], xz, 5, 32, 2)[:, 2:4],
                                             fun2, xz[2:4], range(2)), 'continuous', fixed=RATES)
    ok('linear e2 closure: tau_NN = 100, 1000; tau_slow = 1000', s['status'] == OK and
       sorted(r['tau'] for r in s['modes'][7:]) == [100., 1000.] and s['tau_slow'] == 1000.)
    ok('torch e2 net and numba net agree (layout)', maxabs(net(torch.tensor([.3, -.1, .2, .4, -.5],
       dtype=torch.float64)).detach().numpy()-LN.net(th2[12:], np.array([.3, -.1, .2, .4, -.5]), 5, 32, 2)[0]) <= 1e-15)
    aux = dict(D=np.arange(1., 9.))
    Jf = e2_full_jacobian(Jx, aux, .0036)
    ef = eigen(Jf)
    want = sorted([-r for r in RATES]+[0.]+[-.01, -.001])
    got = sorted(float(np.real(v)) for v in ef['values'])
    ok('e2 10-state J: block lower-triangular, spectrum = Prony U {0 (p)} U eig(A)',
       np.all(Jf[:8, 8:] == 0) and np.all(Jf[:7, 7] == 0) and np.all(Jf[7] == 0)
       and np.all(Jf[:7, :7] == np.diag([-r for r in RATES])) and ef['ok']
       and all(abs(a_-b_) <= 1e-12*max(1., abs(b_)) for a_, b_ in zip(got, want)), got=got)
    # e2 rest jump and features.
    st = np.zeros((3, 10)); st[1, :7] = np.arange(7.); st[1, 7:] = (.002, -3., .4)
    p = dict(t=np.array([0., .1, .2]), x=np.array([0., 500., 0.]), xr=np.array([500., 0., 0.]))
    Xr = e2_rest_state(st, p, 1)
    ok('e2 rest state: w += G2 (q+ - q-), p/ell/z unchanged', GD.bit_equal(Xr[:7], np.arange(7.)+G2*(0.-500.))
       and GD.bit_equal(Xr[7:], st[1, 7:]))
    th3 = np.zeros(COUNTS['e2']); th3[:12] = np.log(np.arange(1., 13.)*1e-3)
    xf, ax = e2_features(th3, norm0, Xr)
    P3 = np.exp(th3[:12])
    ok('e2 features: hdot = fsum D_n lambda_n w_n; ell - ln a_K; VP trial < 0',
       ax['hdot'] == math.fsum(float(P3[5+i])*RATES[i]*float(Xr[i]) for i in range(7))
       and xf[2] == Xr[8]-math.log(P3[2]) and xf[1] == Xr[7]/.0036 and xf[4] == ax['hdot']/.0036
       and xf[0] == (0.-400.)/250. and ax['trial'] < 0)
    # Rest selection on constructed cards (card parameters only).
    card = GD.square(450., .3, 1., 1)+GD.square(450., .3, 6.3, 2)
    tab = card_table(card)
    r1, r2 = select_rest(tab, 'first'), select_rest(tab, 'first_long')
    ok('rest rule first: 1 s rest; first_long: first rest >= 5 s', r1['segment'] == 1 and r1['duration'] == 1.
       and r2['segment'] == 3 and r2['duration'] == 6.3 and not r2['is_first_rest'] and r1['is_first_rest'])
    ok('rest start node: after unloading, q = 0', all(r['q_left'] == 450. and r['q_right'] == 0. and r['unloading_jump']
                                                      and tab['t'][r['node']] == r['t'] for r in (r1, r2)))
    tab5 = card_table(GD.square(450., .3, 5., 1))
    ok('first_long includes UT = 5 s exactly', select_rest(tab5, 'first_long')['duration'] == 5.)
    tab4 = card_table(GD.square(450., .3, np.nextafter(5., 0.), 2))
    try:
        select_rest(tab4, 'first_long')
        refused = False
    except G3Failure:
        refused = True
    ok('first_long refuses a card whose rests are all < 5 s', refused)
    # gru_dt 0.8 table round trip through gru_dt.read_tau_table (75 constructed keys).
    keys = [(f, n, s_) for f, seeds in (('main', range(5)), ('F0', range(20, 25)), ('S1', range(10, 15)))
            for n in NS for s_ in seeds]
    fake = []
    for i, k in enumerate(keys):
        per = [dict(label=lab, tau_slow=(math.inf if i % 7 == 0 else 1.+i), tau_decay=1.+i, status=OK)
               for lab in ('0.5', 'dt_max')]
        fake.append((k, dict(per_dt=per)))
    tab_rows = json.loads(json.dumps(gru_dt_tau_rows(fake), allow_nan=False))
    saved = GD.read_json                      # in-memory read: --unit writes no file (read-only sandbox)
    GD.read_json = lambda _path: tab_rows
    try:
        got = GD.read_tau_table('<in-memory>', [dict(family=f, N=n, seed=s_) for f, n, s_ in keys])
    finally:
        GD.read_json = saved
    ok('gru_dt.read_tau_table reads the 0.8 rows (inf kept)', len(got) == 75 and got[keys[0]]['tau_0p5'] == math.inf
       and got[keys[1]]['tau_dt_max'] == 2.)
    # Formal refusal.
    try:
        formal_gate(argparse.Namespace(test_open_record=None))
        refused = False
    except G3Failure as exc:
        refused = exc.category == 'formal_refused'
    ok('formal: FORMAL_ENABLED is the constant False and the gate refuses', FORMAL_ENABLED is False and refused)
    return log


# ------------------------------------------------------------------ modes
def setup():
    env = GD.thread_setup()
    seals = GD.verify_seals(PROTOCOL, SEALS)
    seals.update(GD.verify_seals(PREDICTIONS, PREDICTION_SEALS))
    entry_sha = sha_file(ENTRY)
    imported = GD.verify_imports(PINNED, exclude=[ENTRY])
    return env, seals, entry_sha, imported


CREATED = []


def new_dir(path):
    out = Path(path).resolve()
    require(not out.exists(), 'Output directory must be new', path=str(out))
    out.mkdir(parents=True)
    CREATED.append(out)
    return out


def record_failure(exc):
    """Failed runs are kept: FAILURE.json in the directory this process created."""
    if CREATED and not (CREATED[-1]/'FAILURE.json').exists():
        dump_new(CREATED[-1]/'FAILURE.json', dict(utc=utc(), failure=getattr(exc, 'category', type(exc).__name__),
                 message=str(exc), details=getattr(exc, 'details', None), command=[sys.executable, '-B']+sys.argv,
                 entry_sha256=sha_file(ENTRY)))


def checkpoint(fam, model, n, seed):
    spec = FAMILIES[fam]
    run, pattern = spec['models'][model]
    ck = GD.read_checkpoint(run/pattern.format(n=n, s=seed), family=spec['data'], model=model, n=n, seed=seed)
    require(ck['status'] == 'OK', 'Checkpoint missing', task=pattern.format(n=n, s=seed))
    return ck


def model_norm(inputs, data, n, ck):
    require(inputs.normalization[data][str(n)] == ck['binding']['normalization'],
            'Normalization differs from checkpoint binding')
    return inputs.norm(data, n)


def stored_card(inputs, reg, data, rel):
    """Train/validation path (hash-checked read); the card table rebuilt from the registry parameters must
    equal the stored t, q-, q+ bitwise.  Returns (stored path, card table)."""
    path = inputs.load(data, rel, PSMOKE)
    spec = reg[rel]
    stored = [tuple(float(x) for x in p) for p in path['table']['phases']]
    require(GD.same_phases(stored, [tuple(p) for p in spec['phases']]), 'Registry phases differ from EVENTS.json')
    table = card_table(spec['phases'])
    for a, b in (('t', 't'), ('qL', 'x'), ('qR', 'xr')):
        require(GD.bit_equal(table[a], path[b]), 'Stored grid differs from card table', path=rel, array=a)
    return path, table


def check_isolation(inputs):
    rejected = []
    for rel, fam in (('M1/main/axis_UT/11', 'M1/main'), ('M1/S1/new_prefix/00', 'M1/main'),
                     ('M1/S2/axis/11', 'M1/S2/F0'), ('M1/main/ID/00', 'M1/main')):
        try:
            inputs.read(rel, fam, 'truth.npz', PSMOKE)
        except G3Failure as exc:
            rejected.append(dict(path=rel, message=str(exc)))
        else:
            raise RuntimeError('test path was not rejected')
    require(not inputs.reads and len(rejected) == 4, 'Test rejection check')
    return rejected


def smoke(args):
    env, seals, entry_sha, imported = setup()
    out = new_dir(args.out)
    t0, w0 = time.process_time(), time.monotonic()
    report = dict(unit=unit_tests())
    inputs = GD.SuppInputs((PSMOKE,))
    reg = GD.registry()
    report['test_rejection'] = check_isolation(inputs)
    # Formal card: parameters only, rest rules must coincide (no model is run on it).
    fc = card_table(reg[FAMILIES['main']['card']]['phases'])
    ra, rb = select_rest(fc, 'first_long'), select_rest(fc, 'first')
    require(ra['node'] == rb['node'] and ra['duration'] == FAMILIES['main']['ut'], 'Formal card rest rules')
    report['formal_card_rest'] = dict(card=FAMILIES['main']['card'], first_long=ra, first=rb,
                                      note='card parameters only; no model run, no truth read')
    data = FAMILIES['main']['data']
    vrel = inputs.validation_rows(data, PSMOKE)[0]['relative_path']
    units, cks, loaded = [], [], {}
    for model in ('GRU', 'RNO', 'e2'):
        for n in (4, 64):
            ck = checkpoint('main', model, n, 0)
            GD.verify_binding_code(ck['binding'], imported)
            norm = model_norm(inputs, data, n, ck)
            cks.append(dict(family='main', model=model, N=n, seed=0, file=ck['file'], sha256=ck['sha256'],
                            task=ck['task'], best_epoch_snapshot=ck['best_epoch_snapshot']))
            trel = inputs.rows(data, n)[0]['relative_path']
            for rel in (trel, vrel):
                if rel not in loaded:
                    loaded[rel] = stored_card(inputs, reg, data, rel)
                path, table = loaded[rel]
                c0 = time.process_time()
                u = unit_spectrum(model, ck['theta'], norm, table, 'first', target=path['target'],
                                  dts=gru_dts_with_dt_max())
                cpu = time.process_time()-c0
                st = [u['formal']] if model != 'GRU' else u['per_dt']
                require(all(x['status'] == OK for x in st), 'Spectrum status not OK', model=model, N=n, path=rel,
                        status=[x['status'] for x in st], reasons=[x['reasons'] for x in st])
                units.append(dict(family='main', model=model, N=n, seed=0, path=rel,
                                  role=inputs.whitelist[rel]['role'], cpu_seconds=cpu,
                                  taus=tau_summary(u), record=unit_record(u)))
    # Determinism: one more extraction per model class must reproduce h0 and J bitwise.
    det = []
    for model in ('GRU', 'RNO', 'e2'):
        ck = checkpoint('main', model, 4, 0)
        norm = model_norm(inputs, data, 4, ck)
        path, table = loaded[vrel]
        a = unit_spectrum(model, ck['theta'], norm, table, 'first', target=path['target'])
        b = unit_spectrum(model, ck['theta'], norm, table, 'first', target=None)   # dummy target
        Ja = [x['J'] for x in a['per_dt']] if model == 'GRU' else [a['formal']['J']]
        Jb = [x['J'] for x in b['per_dt']] if model == 'GRU' else [b['formal']['J']]
        same = GD.bit_equal(a['state'], b['state']) and all(GD.bit_equal(x, y) for x, y in zip(Ja, Jb))
        require(same, 'h0/J not reproducible bitwise (or depend on the dummy target)', model=model)
        det.append(dict(model=model, path=vrel, h0_and_J_bitwise=True, dummy_target_same=True))
    report['determinism'] = det
    # Constructed long-rest card with untrained models (no trained model on a non-train/validation card).
    card = GD.square(450., .3, 1., 1)+GD.square(450., .3, 6.3, 2)
    table = card_table(card)
    ck = checkpoint('main', 'e2', 4, 0)
    norm = model_norm(inputs, data, 4, ck)
    constructed = []
    for model, theta in (('GRU', initialize('GRU', 0, 1.)), ('RNO', initialize('RNO', 0, 1.)),
                         ('e2', initialize('e2', 0, 1., classical=ck['theta'][:12]))):
        for rule in ('first', 'first_long'):
            u = unit_spectrum(model, theta, norm, table, rule, dts=gru_dts_with_dt_max())
            constructed.append(dict(model=model, rule=rule, rest=u['rest'], taus=tau_summary(u)))
    e2c = [c for c in constructed if c['model'] == 'e2']
    require(all(c['taus']['continuous']['tau_slow'] == math.inf and c['taus']['continuous']['status'] == OK
                for c in e2c), 'Untrained e2 (zero last layer) must give a neutral closure block')
    report['constructed_card'] = dict(card='square(450,.3,1,1)+square(450,.3,6.3,2)',
                                      models='initialize(seed 0, c 1), untrained; e2 classical from N4 seed 0 B2 part',
                                      rows=constructed)
    report['units'] = [{k: v for k, v in u.items() if k != 'record'} for u in units]
    report['cpu_seconds'], report['wall_seconds'] = time.process_time()-t0, time.monotonic()-w0
    report['reads_by_purpose'] = inputs.reads_by_purpose()
    report['test_paths_opened'] = sum(1 for r in inputs.reads if r['path'].rsplit('/', 1)[0] in inputs.tests)
    require(report['test_paths_opened'] == 0, 'Test path read')
    dump_new(out/'READS.json', inputs.reads)
    dump_new(out/'SPECTRA.json', dict(units=units))
    dump_new(out/'SMOKE.json', report)
    GD.write_manifest(out, mode='smoke', seals=seals, entry_sha=entry_sha, imported=imported, checkpoints=cks,
                      protocol=PROTOCOL, entry=ENTRY, pinned=PINNED,
                      extra=dict(result_shells=dict(path='paper/RESULT_SHELLS.md', sha256=sha_file(RESULT_SHELLS)),
                                 predictions='MAIN_PREDICTIONS_V1.md'))
    return report


# ------------------------------------------------------------------ formal (refused before test opening)
def formal_gate(args):
    """Formal spectra belong to the test-opening flow (RESULT_SHELLS: lock the spectrum table before
    connecting errors).  This version refuses unconditionally; enabling needs a new, re-reviewed version."""
    require(FORMAL_ENABLED, 'Formal mode refused', 'formal_refused', reasons=[
        '本版本不开放正式模式（FORMAL_ENABLED = False）：正式谱属于测试集打开流程',
        '本版本只绑定 main 族；F0、Fx、S1 待检查点在本机后接入',
        '启用须另出版本并复审'])
    rec = Path(args.test_open_record) if args.test_open_record else None
    require(rec is not None and rec.is_file() and GD.read_json(rec).get('status') == 'TEST_SET_OPENED',
            'Formal mode refused', 'formal_refused', reasons=['缺有效的测试集打开记录'])


def formal(args):
    """Main family, 75 units, UT200 card (parameters only; no truth), rule first_long == first."""
    formal_gate(args)                                  # raises in this version
    env, seals, entry_sha, imported = setup()          # pragma: unreachable before test opening
    out = new_dir(ROOT/'m1/runs'/(time.strftime('%Y%m%d-%H%M%S', time.gmtime())+'_MAIN_SPECTRUM'))
    inputs = GD.SuppInputs((PSMOKE,))
    reg = GD.registry()
    spec = FAMILIES['main']
    table = card_table(reg[spec['card']]['phases'])
    ra, rb = select_rest(table, 'first_long'), select_rest(table, 'first')
    require(ra['node'] == rb['node'] and ra['duration'] == spec['ut'], 'Formal card rest rules')
    units, cks = [], []
    for model in ('GRU', 'RNO', 'e2'):
        for n in NS:
            for s in spec['seeds']:
                ck = checkpoint('main', model, n, s)
                GD.verify_binding_code(ck['binding'], imported)
                norm = model_norm(inputs, spec['data'], n, ck)
                u = unit_spectrum(model, ck['theta'], norm, table, 'first_long', dts=gru_dts_with_dt_max())
                units.append(dict(family='main', model=model, N=n, seed=s, card=spec['card'], taus=tau_summary(u),
                                  record=unit_record(u)))
                cks.append(dict(family='main', model=model, N=n, seed=s, file=ck['file'], sha256=ck['sha256']))
    dump_new(out/'SPECTRA.json', dict(units=units, rest=ra))
    write = GD.write_manifest(out, mode='formal', seals=seals, entry_sha=entry_sha, imported=imported,
                              checkpoints=cks, protocol=PROTOCOL, entry=ENTRY, pinned=PINNED)
    return write


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--unit', action='store_true')
    g.add_argument('--smoke', action='store_true')
    g.add_argument('--formal', action='store_true')
    p.add_argument('--out')
    p.add_argument('--test-open-record')
    args = p.parse_args(argv)
    if args.unit:
        setup()
        rows = unit_tests()
        print(json.dumps(dict(unit_tests=len(rows), all_passed=True), ensure_ascii=False))
        return 0
    if args.formal:
        formal(args)
        return 0
    require(args.out, '--out is required')
    report = smoke(args)
    print(json.dumps(dict(mode='smoke', unit_tests=len(report['unit']), units=len(report['units']),
                          cpu_seconds=report['cpu_seconds'], reads=report['reads_by_purpose'],
                          test_paths_opened=report['test_paths_opened']), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except G3Failure as exc:
        record_failure(exc)
        print(json.dumps(dict(failure=exc.category, message=str(exc), details=encode(exc.details)),
                         ensure_ascii=False, default=str))
        sys.exit(2)
    except Exception as exc:
        record_failure(exc)
        raise
