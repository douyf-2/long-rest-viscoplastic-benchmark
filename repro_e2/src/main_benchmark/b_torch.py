"""CPU float64 B/e2 kernels and accepted-point implicit root VJPs."""
from .g3_common import Audit, COLS, G2, H0, RATES, G3Failure, require
import math
import torch
from torch.autograd.function import once_differentiable

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
DTYPE = torch.float64


def tensor(value, grad=False):
    return torch.tensor(value, dtype=DTYPE, device='cpu', requires_grad=grad)


def value(x):
    return float(x.detach()) if isinstance(x, torch.Tensor) else float(x)


def root_solve(residual, slope, lower, upper, tol, name, audit):
    """Independent scalar binary64 solve; never records an iteration graph."""
    lo, hi = float(lower), float(upper)
    initial = (lo, hi)

    def evaluate(x):
        y = float(residual(x))
        require(math.isfinite(y), 'Non-finite torch root residual', 'solver_failure',
                kind=name, x=x, residual=y)
        return y

    fl, fh = evaluate(lo), evaluate(hi)
    initial_f = (fl, fh)
    require(lo <= hi and fl <= 0 <= fh, 'Invalid torch root bracket', 'solver_failure',
            kind=name, bracket=initial, residuals=initial_f)

    def accept(x, y, stop, n):
        audit.root(dict(kind=name, initial_bracket=initial, initial_residuals=initial_f,
                        bracket=(lo, hi), endpoint_residuals=(fl, fh), accepted=x,
                        residual=y, stop=stop, iterations=n, tolerance=tol,
                        derivative_contract='accepted-point IFT; iterations detached'))
        return x

    if fl == 0:
        return accept(lo, fl, 'exact_lo', 0)
    if fh == 0:
        return accept(hi, fh, 'exact_hi', 0)
    if min(abs(fl), abs(fh)) <= tol:
        x, y = (lo, fl) if abs(fl) <= abs(fh) else (hi, fh)
        return accept(x, y, 'tolerance_endpoint', 0)
    x = lo+(hi-lo)/2
    for n in range(201):
        y = evaluate(x)
        if abs(y) <= tol:
            return accept(x, y, 'tolerance', n)
        if y < 0:
            lo, fl = x, y
        else:
            hi, fh = x, y
        require(lo < hi and fl <= 0 <= fh, 'Lost torch root bracket', 'solver_failure')
        if math.nextafter(lo, math.inf) == hi:
            fl, fh = evaluate(lo), evaluate(hi)
            require(fl <= 0 <= fh, 'Invalid adjacent torch bracket', 'solver_failure')
            x, y = (lo, fl) if abs(fl) <= abs(fh) else (hi, fh)
            return accept(x, y, 'adjacent', n)
        if n == 200:
            raise G3Failure('solver_exhaustion_200', 'Torch root exhausted 200 updates',
                            kind=name, bracket=(lo, hi), residuals=(fl, fh))
        d = float(slope(x))
        candidate = x-y/d if math.isfinite(d) and d > 0 else math.nan
        x = candidate if lo < candidate < hi else lo+(hi-lo)/2
    raise AssertionError('unreachable')


def tangent_record(audit, name, accepted, partials, limit):
    require(all(math.isfinite(x) for x in partials), 'Non-finite implicit tangent',
            'nondifferentiable', kind=name, accepted=accepted, partials=partials)
    row = dict(step=audit.step_index, kind=name, accepted=accepted,
               partials=partials, contract=limit)
    if audit.sink:
        audit.sink('tangent', row)
    else:
        if not hasattr(audit, 'tangents'):
            audit.tangents = []
        audit.tangents.append(row)


class VPRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, po, ko, a1, a0, kappa, q, width, tolerance, audit, active_limit):
        p, k, b1, b0, rate = map(value, (po, ko, a1, a0, kappa))
        drive = b1*q-b0

        def f(x):
            return x-width*max(drive+k*math.expm1(-rate*(p+x)), 0.)

        def df(x):
            z = math.exp(-rate*(p+x))
            return 1+width*k*rate*z if drive-k*(1-z) > 0 else 1.
        switch_limit = active_limit == 'vp_switch_i'
        x = (0. if switch_limit and drive <= 0 else
             root_solve(f, df, 0., width*max(drive, 0.), tolerance, 'p', audit))
        tangent_p, tangent_x = (0., 0.) if switch_limit else (p, x)
        z = math.exp(-rate*(tangent_p+tangent_x))
        force = drive+k*math.expm1(-rate*(p+x))
        if switch_limit or force > 0 or (force == 0 and active_limit):
            denominator = 1+width*k*rate*z
            parts = (-width*k*rate*z/denominator,
                     width*math.expm1(-rate*(tangent_p+tangent_x))/denominator,
                     width*q/denominator, -width/denominator,
                     -width*k*(tangent_p+tangent_x)*z/denominator)
        else:
            parts = (0.,)*5
        ctx.partials = parts
        tangent_record(audit, 'p', x, parts, 'analytic VP switch limit at p=delta=0; forward unchanged'
                       if switch_limit else 'accepted active residual; copy handled outside')
        return po.new_tensor(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return tuple(grad*c for c in ctx.partials)+(None,)*5


class RecoveryRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, gamma, exponent, width, tolerance, audit):
        drive, g, s = map(value, (y, gamma, exponent))
        require(drive >= 0, 'Negative torch HR drive', 'domain_failure', y=drive)
        a = width*g

        def f(x):
            return x-a*(drive-x)**s

        def df(x):
            z = drive-x
            if z == 0:
                return math.inf if s < 1 else (1+a if s == 1 else 1.)
            return 1+a*s*z**(s-1)
        x = root_solve(f, df, 0., drive, tolerance, 'r', audit)
        z = drive-x
        if z == 0:
            parts = (1. if s < 1 else (a/(1+a) if s == 1 else 0.), 0., 0.)
            label = 'endpoint interior limit; chain y=p_new-r_old retained'
        else:
            log_b = math.log(a)+math.log(s)+(s-1)*math.log(z)
            b = math.exp(log_b) if log_b < 709. else math.inf
            denominator = 1+b
            parts = (b/denominator if math.isfinite(b) else 1.,
                     width*z**s/denominator, a*z**s*math.log(z)/denominator)
            label = 'accepted-point IFT'
        ctx.partials = parts
        tangent_record(audit, 'r', x, parts, label)
        return y.new_tensor(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return tuple(grad*c for c in ctx.partials)+(None,)*3


class HardeningRoot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ko, delta, ki, coupling, exponent, tolerance, audit):
        old, dr, initial_k, c, s = map(value, (ko, delta, ki, coupling, exponent))

        def f(k):
            return k-old+c*dr*(k/initial_k)**s

        def df(k):
            if k == 0:
                return math.inf if s < 1 and dr > 0 else (1+c*dr/initial_k if s == 1 else 1.)
            return 1+c*dr*s/initial_k*(k/initial_k)**(s-1)
        x = root_solve(f, df, 0., old, tolerance, 'K', audit)
        require(x > 0, 'Accepted K=0 is outside domain', 'domain_failure')
        ratio = x/initial_k
        power = ratio**s
        den = 1+c*dr*s/initial_k*ratio**(s-1)
        parts = (1/den, -c*power/den, c*dr*s*power/initial_k/den,
                 -dr*power/den, -c*dr*power*math.log(ratio)/den)
        ctx.partials = parts
        tangent_record(audit, 'K', x, parts,
                       'active K residual; dr=0 gives dK_old-c*(K_old/K_init)^S3*d(dr)')
        return ko.new_tensor(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return tuple(grad*c for c in ctx.partials)+(None,)*2


def parameters(model, theta):
    columns = COLS['B2' if model == 'e2' else model]
    require(theta.dtype == DTYPE and theta.device.type == 'cpu', 'Torch requires CPU float64')
    require(len(theta) >= len(columns), 'Torch parameter dimension mismatch')
    values = torch.exp(theta[:len(columns)])
    require(bool(torch.isfinite(values).all()) and bool((values > 0).all()),
            'Invalid torch log parameters', 'nonfinite')
    return dict(zip(columns, values.unbind()))


def initial(model, p):
    state = dict(w=torch.zeros(7, dtype=DTYPE))
    if model != 'B3':
        state['p'] = tensor(0.)
        if model == 'e2':
            state.update(ell=torch.log(p['a_K']), z=tensor(0.))
        else:
            state['K'] = p['a_K']
    if model == 'B1':
        state['r'] = tensor(0.)
    return state


def hvalue(p, state, q):
    d = torch.stack([p['D'+str(i)] for i in range(1, 8)])
    return p['D0']*q+torch.dot(d, G2*q-state['w'])


def output(model, p, state, q):
    return hvalue(p, state, q)+(state['p'] if model != 'B3' else 0.)


def jump(state, qold, qnew):
    new = dict(state)
    new['w'] = state['w']+G2*(qnew-qold)
    return new


def ve_step(p, old, q0, q1, width):
    start = hvalue(p, old, q0)
    x = tensor(RATES)*width
    phi = torch.where(x < 1e-8, 1-x/2+x*x/6, -torch.expm1(-x)/x)
    new = dict(old)
    new['w'] = torch.exp(-x)*old['w']+G2*(q1-q0)*phi
    end = hvalue(p, new, q1)
    return new, start, end


def b2_classical_step(p, old, q0, q1, width, audit, active=None, switch_identity=None):
    """B2 and e2 call this same VE/VP kernel."""
    new, start, end = ve_step(p, old, q0, q1, width)
    ko = old['K'] if 'K' in old else torch.exp(old['ell'])
    trial = p['a1']*q1-p['a0']+ko*torch.expm1(-p['kappa2']*old['p'])
    executed = value(trial) > 0
    solve = executed if active is None else active
    new['p'] = old['p']
    if solve:
        new['p'] = old['p']+VPRoot.apply(old['p'], ko, p['a1'], p['a0'], p['kappa2'],
                                        q1, width, audit.budget.p, audit, switch_identity or True)
    return new, start, end, trial, solve


def mlp(weights, features):
    require(weights.numel() == 1314, 'NN count must be 1314')
    offset = 0
    x = features
    for layer, (fan_in, fan_out) in enumerate(((5, 32), (32, 32), (32, 2))):
        size = fan_in*fan_out
        w = weights[offset:offset+size].reshape(fan_out, fan_in)
        offset += size
        b = weights[offset:offset+fan_out]
        offset += fan_out
        x = w@x+b
        if layer < 2:
            x = torch.tanh(x)
    require(offset == 1314, 'NN serialization mismatch')
    return x


def step(model, p, old, q0, q1, width, audit, weights=None, normalization=None,
         ell_reference=None, force=None, trajectory=False):
    require(width > 0 and min(q0, q1) >= 0, 'Invalid torch step', 'domain_failure')
    force = {} if force is None else force
    if model == 'B3':
        start = hvalue(p, old, q0)
        x = tensor(RATES)*width
        phi = torch.where(x < 1e-8, 1-x/2+x*x/6, -torch.expm1(-x)/x)
        new = dict(w=torch.exp(-x)*old['w']+G2*(q1-q0)*phi)
        end, trial, vp_active = hvalue(p, new, q1), None, False
    else:
        new, start, end, trial, vp_active = b2_classical_step(
            p, old, q0, q1, width, audit, force.get('vp'), force.get('switch_identity'))
    hr_flag, hr_update = 'absent', False
    if model == 'B1':
        drive = new['p']-old['r']
        hp, pp = value(end-start), value(new['p'])
        active = pp > 0 and hp < 0
        hr_flag = 'active' if active else ('boundary' if hp == 0 or pp == 0 else 'copy')
        do_hr = force.get('hr', active)
        if do_hr:
            require(value(drive) >= 0, 'Negative torch HR drive', 'domain_failure')
            if value(drive) > 0 or force.get('hr_limit', False):
                dr = RecoveryRoot.apply(drive, p['Gamma_s'], p['S1'], width, audit.budget.r, audit)
                new['r'] = old['r']+dr
                hr_update = value(dr) > 0
                if value(dr) != 0 or force.get('hr_limit', False):
                    new['K'] = HardeningRoot.apply(old['K'], dr, p['a_K'], p['c_H'],
                                                   p['S3'], audit.budget.k, audit)
    closure = None
    if model == 'e2':
        require(width <= .01, 'Closure inner step exceeds .01s', 'representation_failure')
        require(weights is not None and normalization is not None and ell_reference is not None,
                'Missing e2 closure inputs')
        qmean, qstd, rms = (normalization[k] for k in ('q_mean', 'q_std', 'rms'))
        hdot = (end-start)/width
        features = torch.stack((tensor((q1-qmean)/qstd), new['p']/rms,
                                old['ell']-ell_reference, old['z'], hdot/rms))
        closure = mlp(weights, features)
        new['ell'] = old['ell']+width*closure[0]
        new['z'] = old['z']+width*closure[1]
        if audit.sink:
            audit.sink('closure', dict(step=audit.step_index, inputs=features.detach().tolist(),
                                      outputs=closure.detach().tolist(), hdot=value(hdot),
                                      width=width, h_start=value(start), h_end=value(end)))
    flattened = torch.cat([v.reshape(-1) for v in new.values()]+[end.reshape(1)])
    require(bool(torch.isfinite(flattened).all()), 'Non-finite torch state', 'nonfinite')
    if model != 'B3':
        require(value(new['p']) >= value(old['p']) >= 0, 'Torch VP domain', 'domain_failure')
        if model == 'e2':
            kval = value(torch.exp(new['ell']))
            require(math.isfinite(kval) and kval > 0, 'e2 exp(ell) domain', 'domain_failure')
        else:
            require(value(new['K']) > 0, 'Torch K domain', 'domain_failure')
            if model == 'B1':
                require(value(new['r']) >= value(old['r']) >= 0 and
                        value(new['r']) <= value(new['p'])+1e-15 and
                        value(new['K']) <= value(old['K']), 'Torch HR domain', 'domain_failure')
                if trajectory:
                    require(value(old['K']) <= value(p['a_K']),
                            'Torch trajectory K exceeds initial K', 'domain_failure')
            else:
                require(value(new['K']) == value(old['K']), 'Torch B2 K changed', 'domain_failure')
    vp_flag = ('absent' if model == 'B3' else 'active' if vp_active else
               'boundary' if value(trial) == 0 else 'copy')
    audit.branch(vp_flag, hr_flag, hr_update, ftrial=None if trial is None else value(trial),
                 h_start=value(start), h_end=value(end), p_new=value(new.get('p', 0.)),
                 K_new=value(new.get('K', 0.)), forced=force,
                 K_copy_derivative='identity' if model == 'B1' and not hr_update else None)
    return new


def frozen_state(state):
    return {k: v.detach().clone() for k, v in state.items()}


def state_values(state):
    return {k: v.detach().tolist() for k, v in state.items()}


def simulate(model, theta, table, steps, budget_card, weights=None, normalization=None,
             sink=None, deadline=None, stop_right_event=None, tape=None):
    p = parameters(model, theta)
    state = initial(model, p)
    reference = torch.log(p['a_K']) if model == 'e2' else None
    audit = Audit(budget_card, sink, deadline)
    nodes = table['nodes']
    left, right = [tensor(0.)], []
    cursor = 0
    for index, node in enumerate(nodes):
        if tape is not None and index > 0:
            tape.append(('loss', frozen_state(state), node.qleft))
        if node.jump:
            if tape is not None:
                tape.append(('jump',))
            before = state_values(state)
            state = jump(state, node.qleft, node.qright)
            if sink:
                sink('event', dict(node=index, event=node.event, t=node.t,
                                   left=before, right=state_values(state),
                                   qleft=node.qleft, qright=node.qright, jump_done=True))
        right.append(output(model, p, state, node.qright))
        if stop_right_event is not None and node.jump and node.event == stop_right_event:
            return dict(state=frozen_state(state), q=node.qright, t=node.t, audit=audit,
                        prefix_stopped_right=True, ell_reference=reference)
        if index == len(nodes)-1:
            break
        a, b = node.t, nodes[index+1].t
        q0, q1 = node.qright, nodes[index+1].qleft
        while cursor < len(steps) and steps[cursor].interval == index:
            s = steps[cursor]
            qa = q0+(q1-q0)*((s.a-a)/(b-a))
            qb = q0+(q1-q0)*((s.b-a)/(b-a))
            audit.step_index = cursor
            if tape is not None:
                tape.append(('step', frozen_state(state), qa, qb, s.dt))
            state = step(model, p, state, qa, qb, s.dt, audit, weights,
                         normalization, reference, trajectory=True)
            cursor += 1
        left.append(output(model, p, state, q1))
    require(cursor == len(steps), 'Torch step table not consumed')
    values = torch.stack(left)
    return dict(left=values, right=torch.stack(right), state=state,
                loss=torch.mean((values/.01)**2), audit=audit)


def path_gradient(model, theta_values, table, steps, budget_card, fixed_weights=None,
                  normalization=None, sink=None, deadline=None):
    """Reverse local autograd VJPs with stored states; no long trajectory graph."""
    theta = tensor(theta_values, grad=True)
    weights = theta[12:] if model == 'e2' and len(theta) == 1326 else fixed_weights
    tape = []
    with torch.no_grad():
        result = simulate(model, theta, table, steps, budget_card, weights,
                          normalization, sink, deadline, tape=tape)
    gradient = torch.zeros_like(theta)
    adjoint = {k: torch.zeros_like(v) for k, v in result['state'].items()}
    replay = Audit(budget_card, sink, deadline)
    loss_count = len(table['nodes'])
    reverse_step = len(steps)-1
    for index, operation in enumerate(reversed(tape)):
        if operation[0] == 'jump':
            continue
        old = {k: v.detach().clone().requires_grad_(True) for k, v in operation[1].items()}
        p = parameters(model, theta)
        reference = torch.log(p['a_K']) if model == 'e2' else None
        weights = theta[12:] if model == 'e2' and len(theta) == 1326 else fixed_weights
        inputs = (theta,)+tuple(old.values())
        if operation[0] == 'loss':
            eps = output(model, p, old, operation[2])
            target = (eps/.01)**2/loss_count
            derivatives = torch.autograd.grad(target, inputs, allow_unused=True)
            for k, derivative in zip(old, derivatives[1:]):
                if derivative is not None:
                    adjoint[k] = adjoint[k]+derivative
        else:
            _, _, qa, qb, width = operation
            replay.step_index = reverse_step
            reverse_step -= 1
            new = step(model, p, old, qa, qb, width, replay, weights,
                       normalization, reference, trajectory=True)
            derivatives = torch.autograd.grad(tuple(new.values()), inputs,
                                               grad_outputs=tuple(adjoint.values()),
                                               allow_unused=True)
            adjoint = {k: torch.zeros_like(v) if d is None else d
                       for (k, v), d in zip(old.items(), derivatives[1:])}
        if derivatives[0] is not None:
            gradient += derivatives[0]
        if deadline and time_monotonic() > deadline:
            raise G3Failure('budget_truncation', 'Task exceeded 12h during reverse VJP')
    p = parameters(model, theta)
    init = initial(model, p)
    dependent = [(v, adjoint[k]) for k, v in init.items() if v.requires_grad]
    if dependent:
        extra = torch.autograd.grad(tuple(v for v, _ in dependent), theta,
                                    grad_outputs=tuple(g for _, g in dependent), allow_unused=True)[0]
        if extra is not None:
            gradient += extra
    require(bool(torch.isfinite(gradient).all()), 'Non-finite trajectory gradient', 'nonfinite')
    require(result['audit'].roots+replay.roots <= budget_card.upper,
            'Forward plus reverse recomputation exceeds U', 'solver_failure')
    if sink:
        sink('reverse_vjp', dict(primal_root_calls=result['audit'].roots,
                                replay_root_calls=replay.roots, upper=budget_card.upper,
                                gradient=gradient.detach().tolist()))
    result['gradient'] = gradient.detach()
    result['reverse_audit'] = replay
    return result


def time_monotonic():
    import time
    return time.monotonic()


def single_scalar(model, p, state, q, kstar, ellstar):
    terms = [(state['w']/(G2*600))**2]
    h = hvalue(p, state, q)
    eps = output(model, p, state, q)
    terms += [(h/.01).reshape(1)**2, (eps/.01).reshape(1)**2]
    if model != 'B3':
        terms += [(state['p']/.01).reshape(1)**2]
        if model == 'e2':
            terms += [(state['ell']-ellstar).reshape(1)**2, state['z'].reshape(1)**2]
        else:
            terms += [((state['K']-kstar)/kstar).reshape(1)**2]
        if model == 'B1':
            terms += [(state['r']/.01).reshape(1)**2]
    return torch.cat(terms).sum()


def directional_branches(model, theta, old, q, width, budget_card, coordinate, sign,
                         weights=None, normalization=None, ell_reference=None,
                         switch_identity=None):
    """Resolve exact equality branches from analytic first coordinate tangents."""
    if model == 'B3':
        return {}, dict(status='smooth', vp='absent', hr='absent')
    p = parameters(model, theta)
    _, start, end = ve_step(p, old, q, q, width)
    ko = old['K'] if 'K' in old else torch.exp(old['ell'])
    trial = p['a1']*q-p['a0']+ko*torch.expm1(-p['kappa2']*old['p'])
    executed = value(trial) > 0

    def derivative(x):
        if not x.requires_grad:
            return 0.
        g = torch.autograd.grad(x, theta, retain_graph=True, allow_unused=True)[0]
        return 0. if g is None else value(g[coordinate])

    vp = executed
    if switch_identity == 'vp_switch_i':
        column = COLS['B2' if model == 'e2' else model][coordinate] if coordinate < len(p) else None
        vp = (column == 'a1' and sign > 0) or (column == 'a0' and sign < 0)
    elif value(trial) == 0:
        vp = sign*derivative(trial) > 0
    force = dict(vp=vp)
    if switch_identity:
        force['switch_identity'] = switch_identity
    if model == 'B1':
        dh = derivative(end-start)
        ppositive = value(old['p']) > 0 or vp
        falling = value(end-start) < 0 or (value(end-start) == 0 and sign*dh < 0)
        force.update(hr=ppositive and falling, hr_limit=ppositive and falling)
    info = dict(status='side_limit', force=force, trial=value(trial), switch_identity=switch_identity,
                trial_derivative=derivative(trial), h_difference=value(end-start),
                h_difference_derivative=derivative(end-start),
                unresolved_flat_boundary=False)
    return force, info
