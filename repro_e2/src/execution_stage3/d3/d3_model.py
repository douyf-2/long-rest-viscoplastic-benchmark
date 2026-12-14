"""S3 D3 fixed-spectrum model: MAIN_SUPPLEMENT_S3_DRAFT.md §0.3 (S3 range sealed, SHA256 62eca7e7…d7be).

State X = (z_0..z_20, P), all zero at t0.  tau_j = 10^(-7+j/2) s, fixed, non-trainable.
v = (q~, z, P) in R^23;  B: 23-24-24-22, F: 23-24-24-1, tanh hidden, linear output, W then b.
Substep (left-end physical q and old state; m = ceil(dt/.05 s), delta = dt/m):
    q == 0 :  z <- exp(-delta/tau) z,  P unchanged  (B not evaluated)
    q != 0 :  z <- exp(-delta/tau) z + [-expm1(-delta/tau)] u b_j(v_old)
              P <- P + delta u softplus(b_P(v_old)) / 1 s,       u = q / 1000 kPa
Readout at node k+1 (left side, as RNO R3):  eps = S_y [P + F(q~, z, P) - F(q~_0, 0, P)].
Input interpolation, standardization, left readout and zero output at t0 follow RNO R3
(main_benchmark.learning_numba.rno_kernel / learning_data.features).  Serialization: B then F.
This module is new; it imports, but never modifies, main_benchmark.
"""
import math
from pathlib import Path
import sys

ROOT_PATH = Path(__file__).resolve().parents[2]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))
# g3_common sets BLAS/OMP limits before numpy, torch or numba are imported.
from main_benchmark.g3_common import require
from main_benchmark.learning_data import features, standardize
from main_benchmark.learning_numba import net, net_reverse, valve
import numpy as np
from numba import njit

NZ, NS, NV = 21, 22, 23
TAU = np.array([10.**(-7+j/2) for j in range(NZ)])
B_SIZE, F_SIZE = 1726, 1201
COUNT = B_SIZE+F_SIZE  # 2927
SHAPES = [(24, 23), (24,), (24, 24), (24,), (22, 24), (22,),   # B
          (24, 23), (24,), (24, 24), (24,), (1, 24), (1,)]     # F
STEP_CAP = .05
Q_UNIT = 1000.  # kPa


def initialize(seed, c=1., return_rng_state=False):
    """Fresh PCG64(seed); B then F, each layer W then b, U[-1/sqrt(fan_in), 1/sqrt(fan_in)], times c."""
    rng = np.random.Generator(np.random.PCG64(seed))
    arrays, fan = [], None
    for shape in SHAPES:
        if len(shape) == 2:
            fan = shape[1]
        bound = 1/math.sqrt(fan)
        arrays.append(rng.uniform(-bound, bound, size=shape).ravel()*c)
    theta = np.concatenate(arrays)
    require(len(theta) == COUNT and sum(int(np.prod(s)) for s in SHAPES[:6]) == B_SIZE, 'D3 parameter count')
    return (theta, rng.bit_generator.state) if return_rng_state else theta


@njit(cache=False)
def softplus(x):
    return max(x, 0.)+math.log1p(math.exp(-abs(x)))


@njit(cache=False)
def sigmoid(x):
    if x >= 0:
        return 1/(1+math.exp(-x))
    e = math.exp(x)
    return e/(1+e)


@njit(cache=False)
def decay(h):
    return np.exp(-h/TAU), -np.expm1(-h/TAU)


@njit(cache=False)
def substep(B, s, j, count, qr0, ql1, qs, qe, h, E, G, x):
    """Substep j of an interval, in place on s; True if B was evaluated (q != 0 at the left end)."""
    q = qr0+(ql1-qr0)*(j/count)
    if q == 0.:
        s[:NZ] = E*s[:NZ]
        return False
    u = q/Q_UNIT
    x[0] = qs+(qe-qs)*(j/count)
    x[1:] = s
    out, _, _ = net(B, x, NV, 24, NS)
    sp = softplus(out[NZ])
    s[:NZ] = E*s[:NZ]+G*(u*out[:NZ])
    s[NZ] = s[NZ]+h*u*sp
    return True


@njit(cache=False)
def interval(B, s, qr0, ql1, qs, qe, h, count, E, G):
    """One output interval; returns the new state and the number of loaded (B-evaluating) substeps."""
    s = s.copy()
    x = np.empty(NV)
    loaded = 0
    for j in range(count):
        loaded += substep(B, s, j, count, qr0, ql1, qs, qe, h, E, G, x)
    return s, loaded


@njit(cache=False)
def readout(F, qt, q0t, s):
    """P + F(q~, z, P) - F(q~_0, 0, P); multiply by S_y outside."""
    x = np.empty(NV)
    x[0] = qt
    x[1:] = s
    a, _, _ = net(F, x, NV, 24, 1)
    x0 = np.zeros(NV)
    x0[0] = q0t
    x0[NS] = s[NZ]
    b, _, _ = net(F, x0, NV, 24, 1)
    return s[NZ]+a[0]-b[0]


@njit(cache=False)
def grid(t0, t1):
    count = math.ceil((t1-t0)/STEP_CAP)
    h = (t1-t0)/count
    if not 0 < h <= STEP_CAP:
        raise ValueError('D3 step cap')
    return count, h


@njit(cache=False, nogil=True)
def forward(theta, t, qs, qe, ql, qr, q0t, rms, initial, deadline=math.inf):
    """States at every node (from `initial` at t[0]) and left outputs (left[0] = 0 as RNO R3)."""
    B, F = theta[:B_SIZE], theta[B_SIZE:]
    n = len(t)
    states = np.zeros((n, NS))
    states[0] = initial
    left = np.zeros(n)
    steps = 0
    loaded = 0
    for k in range(n-1):
        valve(deadline)
        count, h = grid(t[k], t[k+1])
        E, G = decay(h)
        s, m = interval(B, states[k], qr[k], ql[k+1], qs[k], qe[k], h, count, E, G)
        states[k+1] = s
        left[k+1] = rms*readout(F, qe[k], q0t, s)
        steps += count
        loaded += m
    return states, left, steps, loaded


@njit(cache=False, nogil=True)
def d3_kernel(theta, t, qs, qe, ql, qr, q0t, rms, target, gradient, deadline=math.inf):
    states, left, steps, loaded = forward(theta, t, qs, qe, ql, qr, q0t, rms, np.zeros(NS), deadline)
    n = len(t)
    grad = np.zeros(len(theta))
    error = np.linalg.norm((left-target)/rms)
    den = np.linalg.norm(target/rms)
    loss = error/den
    if not gradient or error == 0:
        return left, loss, grad, steps, loaded
    B, F = theta[:B_SIZE], theta[B_SIZE:]
    gB, gF = grad[:B_SIZE], grad[B_SIZE:]
    dl = (left-target)/(rms*error*den)
    adj = np.zeros(NS)
    x = np.empty(NV)
    x0 = np.zeros(NV)
    dy = np.empty(NS)
    for k in range(n-2, -1, -1):
        valve(deadline)
        d = dl[k+1]  # d loss / d(left/S_y), as rno_kernel
        s = states[k+1]
        x[0] = qe[k]
        x[1:] = s
        _, h1, h2 = net(F, x, NV, 24, 1)
        dx1 = net_reverse(F, x, h1, h2, np.array((d,)), gF, NV, 24, 1)
        x0[:] = 0.
        x0[0] = q0t
        x0[NS] = s[NZ]
        _, h1, h2 = net(F, x0, NV, 24, 1)
        dx0 = net_reverse(F, x0, h1, h2, np.array((-d,)), gF, NV, 24, 1)
        adj[:NZ] += dx1[1:NS]
        adj[NZ] += d+dx1[NS]+dx0[NS]
        count, h = grid(t[k], t[k+1])
        E, G = decay(h)
        tape = np.empty((count+1, NS))
        tape[0] = states[k]
        for j in range(count):
            tape[j+1] = tape[j]
            substep(B, tape[j+1], j, count, qr[k], ql[k+1], qs[k], qe[k], h, E, G, x)
        if not np.array_equal(tape[count], states[k+1]):
            raise ValueError('D3 replay mismatch')
        for j in range(count-1, -1, -1):
            q = qr[k]+(ql[k+1]-qr[k])*(j/count)
            if q == 0.:
                adj[:NZ] = E*adj[:NZ]
                continue
            u = q/Q_UNIT
            x[0] = qs[k]+(qe[k]-qs[k])*(j/count)
            x[1:] = tape[j]
            out, h1, h2 = net(B, x, NV, 24, NS)
            dy[:NZ] = adj[:NZ]*G*u
            dy[NZ] = adj[NZ]*h*u*sigmoid(out[NZ])
            dx = net_reverse(B, x, h1, h2, dy, gB, NV, 24, NS)
            adj[:NZ] = E*adj[:NZ]+dx[1:NS]
            adj[NZ] = adj[NZ]+dx[NS]
    return left, loss, grad, steps, loaded


def inputs_of(path, norm):
    """Standardized endpoints exactly as RNO R3 (features), physical left/right q and q~_0."""
    feat, _ = features(path, norm)
    q0t = float(standardize(np.zeros(1), norm['q_mean'], norm['q_std'])[0])
    return feat[:, 0].copy(), feat[:, 1].copy(), q0t


def evaluate(theta, path, norm, gradient=True, deadline=None, return_audit=False):
    theta = np.asarray(theta, dtype=np.float64)
    require(theta.shape == (COUNT,) and np.all(np.isfinite(theta)), 'D3 theta', 'nonfinite')
    # Physical gate u = q/1000 kPa: P accumulates at a non-negative rate only for q >= 0.
    require(np.all(path['x'] >= 0) and np.all(path['xr'] >= 0), 'D3 needs q >= 0 (compression)', 'domain_failure')
    qs, qe, q0t = inputs_of(path, norm)
    values, loss, g, steps, loaded = d3_kernel(theta, path['t'], qs, qe, path['x'], path['xr'], q0t, norm['rms'],
                                               path['target'], gradient, math.inf if deadline is None else deadline)
    require(np.isfinite(loss) and np.all(np.isfinite(values)) and np.all(np.isfinite(g)),
            'Non-finite D3 output/gradient', 'nonfinite')
    result = (float(loss), g, values)
    record = dict(steps=int(steps), loaded_steps=int(loaded), step_cap=STEP_CAP, roots=[])
    return result+(record,) if return_audit else result


def states_of(theta, path, norm, initial=None, deadline=None):
    """Node states and left outputs (for engineering checks only)."""
    qs, qe, q0t = inputs_of(path, norm)
    initial = np.zeros(NS) if initial is None else np.asarray(initial, dtype=np.float64)
    states, left, steps, loaded = forward(np.asarray(theta, dtype=np.float64), path['t'], qs, qe, path['x'],
                                          path['xr'], q0t, norm['rms'], initial,
                                          math.inf if deadline is None else deadline)
    return states, left, steps, loaded


def torch_reference(theta, path, norm):
    """Independent float64 torch autograd reference (slow; short paths only)."""
    import torch
    th = torch.tensor(np.asarray(theta, dtype=np.float64), requires_grad=True)
    B, F = th[:B_SIZE], th[B_SIZE:]

    def mlp(w, x, no):
        W1, b1 = w[:24*23].reshape(24, 23), w[552:576]
        W2, b2 = w[576:1152].reshape(24, 24), w[1152:1176]
        W3, b3 = w[1176:1176+no*24].reshape(no, 24), w[1176+no*24:1176+no*24+no]
        return W3@torch.tanh(W2@torch.tanh(W1@x+b1)+b2)+b3

    qs, qe, q0t = inputs_of(path, norm)
    t, ql, qr, rms = path['t'], path['x'], path['xr'], norm['rms']
    tau = torch.tensor(TAU)
    s = torch.zeros(NS, dtype=torch.float64)
    out = [torch.zeros((), dtype=torch.float64)]
    for k in range(len(t)-1):
        count = math.ceil((t[k+1]-t[k])/STEP_CAP)
        h = (t[k+1]-t[k])/count
        E, G = torch.exp(-h/tau), -torch.expm1(-h/tau)
        for j in range(count):
            q = qr[k]+(ql[k+1]-qr[k])*(j/count)
            if q == 0.:
                s = torch.cat((E*s[:NZ], s[NZ:]))
                continue
            u = q/Q_UNIT
            v = torch.cat((torch.tensor([qs[k]+(qe[k]-qs[k])*(j/count)], dtype=torch.float64), s))
            b = mlp(B, v, NS)
            sp = torch.clamp(b[NZ], min=0.)+torch.log1p(torch.exp(-b[NZ].abs()))
            s = torch.cat((E*s[:NZ]+G*(u*b[:NZ]), (s[NZ]+h*u*sp).reshape(1)))
        x1 = torch.cat((torch.tensor([qe[k]], dtype=torch.float64), s))
        x0 = torch.cat((torch.tensor([q0t], dtype=torch.float64), torch.zeros(NZ, dtype=torch.float64), s[NZ:]))
        out.append(rms*(s[NZ]+mlp(F, x1, 1)[0]-mlp(F, x0, 1)[0]))
    pred = torch.stack(out)
    target = torch.as_tensor(path['target'])
    loss = torch.linalg.vector_norm((pred-target)/rms)/torch.linalg.vector_norm(target/rms)
    g, = torch.autograd.grad(loss, th)
    return float(loss.detach()), g.numpy().copy(), pred.detach().numpy().copy()
