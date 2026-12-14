"""§1.3：前向核；级内分步复用 order_probe，V1 源码不动。"""
import math
import numpy as np
from numba import njit
from execution_stage3.v2_probe import order_probe as probe

d, bn, ol = probe.d, probe.bn, probe.ol
lv_steps, lv_interval = probe.lv_steps, probe.lv_interval


def level(value, maximum, name):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(name+' 级数无效')
    return value


def root_parameters(base_upper, k, rms, tier='ordinary'):
    level(k, 8, 'e2')
    if base_upper <= 0 or not math.isfinite(rms) or rms <= 0 or tier not in ('ordinary', 'tight'):
        raise ValueError('e2 根预算参数无效')
    upper = 4*base_upper*2**(k-1)
    tau = min(3e-15, .01*1e-4/upper)
    return int(upper), tau, tau*rms*(.01 if tier == 'tight' else 1.)


@njit(cache=False)
def kernel(theta, t, ql, qr, norm, tol, rest_step, growth, scale, k):
    # 来自 order_probe.lv_kernel；额外返回逐节点状态，供前缀重放/谱接入。
    P = np.exp(theta[:12])
    states = np.zeros((len(t), 10)); states[0, 8] = math.log(P[2])
    left = np.zeros(len(t)); audit = np.zeros((4, 7)); steps = 0
    hints = d.refined_rest_hints(t, ql, qr, rest_step, growth, scale)
    for i in range(len(t)-1):
        initial = states[i].copy()
        initial[:7] += probe.G2*(qr[i]-ql[i])
        state, count = lv_interval(theta, P, norm, initial, t[i], t[i+1], qr[i], ql[i+1],
                                   tol, audit, rest_step, hints[i], growth, scale, k)
        states[i+1] = state
        left[i+1] = probe.hvalue(P[4:12], probe.basis(state[:7], ql[i+1]))+state[7]
        steps += count
    return left, states, audit, steps


def e2_level(theta, path, norm, k, *, root_tier='ordinary'):
    level(k, 8, 'e2')
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (1326,) or not np.isfinite(theta).all():
        raise ValueError('e2 参数维数/有限性无效')
    physical = np.exp(theta[:12])
    if not np.all(np.isfinite(physical)) or not np.all(physical > 0):
        raise ValueError('e2 物理参数域无效')
    t, ql, qr = (np.asarray(path[f], dtype=np.float64) for f in ('t', 'x', 'xr'))
    if (t.ndim != 1 or len(t) < 2 or ql.shape != t.shape or qr.shape != t.shape
            or not all(np.isfinite(x).all() for x in (t, ql, qr)) or not np.all(np.diff(t) > 0)):
        raise ValueError('e2 路径数组无效')
    b = probe.root_budget('B2', theta[:12], norm['rms'], path['duration'], path['nodes'])
    upper, tau, tol = root_parameters(b.upper, k, norm['rms'], root_tier)
    rest_step = .01 if ol.DEFAULT_E1 else ol.DEFAULT_REST_STEP
    growth = 1.25 if ol.DEFAULT_E1 else 0.
    scale = 2.**-(k-1)
    left, states, audit, steps = kernel(theta, t, ql, qr,
        np.array((norm['q_mean'], norm['q_std'], norm['rms'])), tol, rest_step, growth, scale, k)
    calls = float(audit[:3, :6].sum())
    if calls > upper:
        raise ValueError('e2 root-call budget exceeded')
    if (not np.isfinite(left).all() or not np.isfinite(states).all()
            or not np.all(np.isfinite(np.exp(states[:, 8]))) or np.any(states[:, 7] < 0)):
        raise ValueError('e2 状态域/有限性失败')
    return left, dict(k=k, steps=int(steps), root_calls=calls, root_budget_upper=upper,
                      tau=tau, root_tolerance=tol, root_tier=root_tier,
                      rest_step=rest_step, rest_growth=growth,
                      rest_scale=scale, states=states, roots=audit)


def b_flat(table, r):
    level(r, 4, 'B')
    # probe.b_flat 对非空路径与 D7 平铺表相同；空路径使用 D7 的空数组约定。
    if len(table['nodes']) < 2:
        return d.b_arrays(table, half=True)
    return probe.b_flat(table, r)
