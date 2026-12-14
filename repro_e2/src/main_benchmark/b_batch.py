"""Batched torch CPU float64 FD primals with scalar-order reductions."""
import base64
import hashlib
import json
import math
import time
from typing import List
import numpy as np
import torch
from . import b_torch as bt
from .g3_common import COLS, G2, RATES, require, G3Failure, crossing_flags

BATCH_SIZE = 64
STOPS = ('exact_lo', 'exact_hi', 'tolerance_endpoint', 'tolerance', 'adjacent')
ROOT_FIELDS = ('initial_lo', 'initial_hi', 'initial_fl', 'initial_fh', 'lo', 'hi',
               'fl', 'fh', 'accepted', 'residual', 'tolerance', 'stop', 'iterations')
BRANCH_FIELDS = ('vp', 'hr', 'update', 'trial', 'h_start', 'h_end', 'p_new', 'K_new')
FLAGS = ('absent', 'copy', 'boundary', 'active')


@torch.jit.script
def scalar_dots(d: torch.Tensor, v: torch.Tensor):
    values = torch.jit.annotate(List[torch.Tensor], [])
    for i in range(d.size(0)):
        values.append(torch.dot(d[i], v[i]))
    return torch.stack(values)


@torch.jit.script
def scalar_networks(weights: torch.Tensor, features: torch.Tensor):
    values = torch.jit.annotate(List[torch.Tensor], [])
    for i in range(weights.size(0)):
        w = weights[i]
        x = w[:160].reshape(32, 5)@features[i]+w[160:192]
        x = torch.tanh(x)
        x = w[192:1216].reshape(32, 32)@x+w[1216:1248]
        x = torch.tanh(x)
        x = w[1248:1312].reshape(2, 32)@x+w[1312:1314]
        values.append(x)
    return torch.stack(values)


def scalar_math(fn, *args):
    # Keep the reference's libm calls, including endpoint powers.
    return np.fromiter((fn(*xs) for xs in zip(*args)), dtype=np.float64, count=len(args[0]))


def exp(x):
    return scalar_math(math.exp, x)


def expm1(x):
    return scalar_math(math.expm1, x)


def power(x, y):
    return scalar_math(lambda a, b: a**b, x, y)


def root_solve(fun, derivative, lower, upper, tolerance):
    """Same bracket, update, and stopping order independently in every lane."""
    lo, hi = lower.copy(), upper.copy()
    fl, fh = fun(lo), fun(hi)
    require(bool(np.all(np.isfinite(fl) & np.isfinite(fh) & (lo <= hi) & (fl <= 0) & (fh >= 0))),
            'Invalid batched root bracket', 'solver_failure', lower=lo, upper=hi, flo=fl, fhi=fh)
    rows = np.empty((len(lo), len(ROOT_FIELDS)), dtype=np.float64)
    rows[:, :4] = np.stack((lo, hi, fl, fh), axis=1)
    live = np.ones(len(lo), dtype=bool)
    x = lo+(hi-lo)/2

    def accept(mask, xx, ff, reason, iteration):
        if not mask.any():
            return
        rows[mask, 4:10] = np.stack((lo[mask], hi[mask], fl[mask], fh[mask], xx[mask], ff[mask]), axis=1)
        rows[mask, 10:] = tolerance, STOPS.index(reason), iteration
        live[mask] = False

    accept(live & (fl == 0), lo, fl, 'exact_lo', 0)
    accept(live & (fh == 0), hi, fh, 'exact_hi', 0)
    choose = np.abs(fl) <= np.abs(fh)
    accept(live & (np.minimum(np.abs(fl), np.abs(fh)) <= tolerance),
           np.where(choose, lo, hi), np.where(choose, fl, fh), 'tolerance_endpoint', 0)
    for n in range(201):
        if not live.any():
            return rows[:, 8].copy(), rows
        y = fun(x)
        require(bool(np.all(np.isfinite(y[live]))), 'Non-finite batched residual', 'solver_failure',
                x=x, residual=y, live=live, iteration=n)
        accept(live & (np.abs(y) <= tolerance), x, y, 'tolerance', n)
        neg, pos = live & (y < 0), live & (y >= 0)
        lo[neg], fl[neg] = x[neg], y[neg]
        hi[pos], fh[pos] = x[pos], y[pos]
        require(bool(np.all((lo[live] < hi[live]) & (fl[live] <= 0) & (fh[live] >= 0))),
                'Lost batched root bracket', 'solver_failure')
        adjacent = live & (np.nextafter(lo, math.inf) == hi)
        if adjacent.any():
            al, ah = fun(lo), fun(hi)
            fl[adjacent], fh[adjacent] = al[adjacent], ah[adjacent]
            require(bool(np.all((fl[adjacent] <= 0) & (fh[adjacent] >= 0))),
                    'Invalid adjacent batched bracket', 'solver_failure')
            choose = np.abs(fl) <= np.abs(fh)
            accept(adjacent, np.where(choose, lo, hi), np.where(choose, fl, fh), 'adjacent', n)
        if not live.any():
            return rows[:, 8].copy(), rows
        if n == 200:
            raise G3Failure('solver_exhaustion_200', 'Batched root exhausted 200 updates',
                            lower=lo, upper=hi, flo=fl, fhi=fh, live=live)
        slope = derivative(x)
        trial = np.full(len(lo), np.nan)
        valid = live & np.isfinite(slope) & (slope > 0)
        trial[valid] = x[valid]-y[valid]/slope[valid]
        x = np.where(valid & (lo < trial) & (trial < hi), trial, lo+(hi-lo)/2)
    raise AssertionError('unreachable')


def packed(array):
    a = np.ascontiguousarray(array)
    return dict(dtype=a.dtype.str, shape=a.shape,
                base64=base64.b64encode(a.tobytes()).decode('ascii'))


class Records:
    def __init__(self, count, steps, budget, deadline=None):
        self.count, self.budget, self.deadline = count, budget, deadline
        self.branches = np.empty((steps, count, len(BRANCH_FIELDS)), dtype=np.float64)
        self.roots, self.tangents, self.closures, self.events = [], [], [], []
        self.used = 0
        self.emitted_roots = self.emitted_steps = self.emitted_closures = self.emitted_events = 0
        self.schema_emitted = False
        self.pending = None

    def root(self, step, kind, lanes, rows, partials):
        self.roots.append((step, kind, lanes.copy(), rows))
        self.tangents.append(partials)
        self.pending = None
        require(bool(np.isfinite(partials).all()), 'Non-finite batched implicit tangent',
                'nondifferentiable', kind=kind, accepted=rows[:, 8], partials=partials)

    def summaries(self):
        summaries = []
        # Cache the exact bytes used by Audit.branch.
        encoded = {}
        crossing_encoded = {}
        for lane in range(self.count):
            sequence, branches, sync, stops, calls = hashlib.sha256(), {}, 0, {}, 0
            crossing_sequence = hashlib.sha256()
            for row in self.branches[:, lane]:
                vp, hr, update = FLAGS[int(row[0])], FLAGS[int(row[1])], bool(row[2])
                key = f'{vp}/{hr}/{update}'
                branches[key] = branches.get(key, 0)+1
                sync += int(vp == 'active' and update)
                if key not in encoded:
                    encoded[key] = json.dumps(dict(vp=vp, hr=hr, update=update), sort_keys=True).encode()
                    crossing_encoded[key] = json.dumps(crossing_flags(vp, hr, update), sort_keys=True).encode()
                sequence.update(encoded[key])
                crossing_sequence.update(crossing_encoded[key])
            for step, kind, lanes, rows in self.roots:
                where = np.flatnonzero(lanes == lane)
                if len(where):
                    key = kind+':'+STOPS[int(rows[where[0], 11])]
                    stops[key] = stops.get(key, 0)+1
                    calls += 1
            require(calls <= self.budget.upper, 'Batched root calls exceed U', 'solver_failure')
            summaries.append(dict(actual_root_calls=calls, upper=self.budget.upper,
                                  branches=branches, synchronous_steps=sync,
                                  branch_sequence_sha256=sequence.hexdigest(),
                                  crossing_sequence_sha256=crossing_sequence.hexdigest(), root_stops=stops))
        return summaries

    def emit(self, sink):
        if not self.schema_emitted:
            self.emit_schema(sink)
            self.schema_emitted = True
        for first in range(self.emitted_roots, len(self.roots), 128):
            groups = self.roots[first:first+128]
            count = sum(len(lanes) for _, _, lanes, _ in groups)
            index = np.empty((count, 3), dtype=np.int64)
            tangents = np.zeros((count, 5), dtype=np.float64)
            offset = 0
            for (step, kind, lanes, rows), partials in zip(groups, self.tangents[first:first+128]):
                end = offset+len(lanes)
                index[offset:end, 0] = step
                index[offset:end, 1] = ('p', 'r', 'K').index(kind)
                index[offset:end, 2] = lanes
                tangents[offset:end, :partials.shape[1]] = partials
                offset = end
            sink('batch_roots', dict(index=packed(index),
                                     values=packed(np.concatenate([g[3] for g in groups])),
                                     tangents=packed(tangents)))
            self.emitted_roots = first+len(groups)
        for first in range(self.emitted_steps, self.used, 512):
            end = min(first+512, self.used)
            sink('batch_branches', dict(first_step=first, values=packed(self.branches[first:end])))
            self.emitted_steps = end
        for first in range(self.emitted_closures, len(self.closures), 512):
            end = min(first+512, len(self.closures))
            sink('batch_closures', dict(first_step=first, values=packed(np.asarray(self.closures[first:end]))))
            self.emitted_closures = end
        if self.emitted_events < len(self.events):
            sink('batch_events', dict(events=self.events[self.emitted_events:]))
            self.emitted_events = len(self.events)

    def write_all(self, sink):
        saved = (self.emitted_roots, self.emitted_steps, self.emitted_closures,
                 self.emitted_events, self.schema_emitted)
        self.emitted_roots = self.emitted_steps = self.emitted_closures = self.emitted_events = 0
        self.schema_emitted = False
        try:
            self.emit(sink)
        finally:
            (self.emitted_roots, self.emitted_steps, self.emitted_closures,
             self.emitted_events, self.schema_emitted) = saved

    def emit_schema(self, sink):
        sink('batch_record_schema', dict(format='lossless binary64 arrays; base64 C order',
             root_fields=ROOT_FIELDS, branch_fields=BRANCH_FIELDS, flags=FLAGS, stops=STOPS,
             root_index_fields=('step', 'kind[p,r,K]', 'lane'),
             tangent_contracts=('accepted active residual', 'accepted-point/endpoint interior limit',
                                'active K residual including dr=0 limit'),
             branch_conventions='forced={}; B1 K copy derivative is identity when update=false',
             absent_trial='NaN payload denotes absent VP; not a state value',
             closure_fields=('q', 'p/rms', 'ell-ell_init', 'z', 'hdot/rms',
                             'out0', 'out1', 'hdot', 'width', 'h_start', 'h_end'),
             budget=vars(self.budget)))


def hvalue(d0, d, state, q):
    v = G2*q-state['w']
    # Batched reductions change rounding and therefore some root stop counts.
    return d0*q+scalar_dots(d, v)


def prepared(table, steps):
    result = []
    constants = {}
    nodes = table['nodes']
    for s in steps:
        node, following = nodes[s.interval:s.interval+2]
        qa = node.qright+(following.qleft-node.qright)*((s.a-node.t)/(following.t-node.t))
        qb = node.qright+(following.qleft-node.qright)*((s.b-node.t)/(following.t-node.t))
        key = s.dt, qb-qa
        if key not in constants:
            x = bt.tensor(RATES)*s.dt
            phi = torch.where(x < 1e-8, 1-x/2+x*x/6, -torch.expm1(-x)/x)
            constants[key] = torch.exp(-x), G2*(qb-qa)*phi
        result.append((s.interval, qa, qb, s.dt, *constants[key]))
    return result


def _evaluate(model, coordinates, budget, schedule, table=None, old=None, q=None,
             width=None, kstar=None, ellstar=None, weights=None, normalization=None,
             sink=None, deadline=None, _record_holder=None):
    """Forward only. Coordinates, number of evaluations and steps are unchanged."""
    theta = bt.tensor(np.asarray(coordinates))
    count = len(theta)
    columns = COLS['B2' if model == 'e2' else model]
    physical = torch.exp(theta[:, :len(columns)])
    require(bool(torch.isfinite(physical).all() & (physical > 0).all()),
            'Invalid batched parameters', 'nonfinite')
    p = dict(zip(columns, physical.unbind(1)))
    d0, d = p['D0'], torch.stack([p['D'+str(i)] for i in range(1, 8)], dim=1)
    pn = {k: v.numpy() for k, v in p.items()}
    if old is None:
        state = dict(w=torch.zeros((count, 7), dtype=bt.DTYPE))
        if model != 'B3':
            state['p'] = torch.zeros(count, dtype=bt.DTYPE)
            if model == 'e2':
                state.update(ell=torch.log(p['a_K']), z=torch.zeros(count, dtype=bt.DTYPE))
            else:
                state['K'] = p['a_K']
        if model == 'B1':
            state['r'] = torch.zeros(count, dtype=bt.DTYPE)
    else:
        state = {k: v.expand((count,)+v.shape).clone() for k, v in old.items()}
    reference = (torch.log(p['a_K']) if old is None else bt.tensor(ellstar)) if model == 'e2' else None
    if model == 'e2':
        nets = theta[:, 12:] if theta.shape[1] == 1326 else bt.tensor(weights).expand(count, -1)
        qmean, qstd, rms = (normalization[k] for k in ('q_mean', 'q_std', 'rms'))
    records = Records(count, len(schedule), budget, deadline)
    _record_holder.append(records)
    absent = np.zeros(count, dtype=np.float64)
    left, right = [torch.zeros(count, dtype=bt.DTYPE)], []
    cursor = 0

    def out(qvalue):
        return hvalue(d0, d, state, qvalue)+(state['p'] if model != 'B3' else 0.)

    nodes = table['nodes'] if table is not None else [None, None]
    for node_index, node in enumerate(nodes):
        if table is not None:
            if node.jump:
                before = {k: packed(v.numpy()) for k, v in state.items()}
                state['w'] = state['w']+G2*(node.qright-node.qleft)
                records.events.append(dict(node=node_index, event=node.event, t=node.t,
                                           left=before, right={k: packed(v.numpy()) for k, v in state.items()},
                                           qleft=node.qleft, qright=node.qright, jump_done=True))
            right.append(out(node.qright))
            if node_index == len(nodes)-1:
                break
        elif node_index == 1:
            break
        while cursor < len(schedule) and schedule[cursor][0] == node_index:
            _, qa, qb, dt, decay, increment = schedule[cursor]
            start = hvalue(d0, d, state, qa)
            new = dict(state)
            new['w'] = decay*state['w']+increment
            end = hvalue(d0, d, new, qb)
            vp = np.zeros(count, dtype=np.int8)
            hr = np.zeros(count, dtype=np.int8)
            update = np.zeros(count, dtype=bool)
            trial = np.full(count, np.nan)
            if model != 'B3':
                ko = state['K'] if model != 'e2' else torch.exp(state['ell'])
                a = p['a1']*qb-p['a0']
                trial = (a+ko*torch.expm1(-p['kappa2']*state['p'])).numpy()
                vp = np.where(trial > 0, 3, np.where(trial == 0, 2, 1))
                lanes = np.flatnonzero(trial > 0)
                delta = np.zeros(count)
                if len(lanes):
                    po, k, rate, drive = (v[lanes] for v in
                                         (state['p'].numpy(), ko.numpy(), pn['kappa2'], a.numpy()))
                    def f(x):
                        return x-dt*np.maximum(drive+k*expm1(-rate*(po+x)), 0.)
                    def df(x):
                        z = exp(-rate*(po+x))
                        return np.where(drive-k*(1-z) > 0, 1+dt*k*rate*z, 1.)
                    records.pending = (cursor, 'p', lanes, None)
                    x, rows = root_solve(f, df, np.zeros(len(lanes)), dt*np.maximum(drive, 0.), budget.p)
                    records.pending = (cursor, 'p', lanes, rows)
                    delta[lanes] = x
                    z = exp(-rate*(po+x))
                    den = 1+dt*k*rate*z
                    parts = np.stack((-dt*k*rate*z/den, dt*expm1(-rate*(po+x))/den,
                                      np.full(len(lanes), dt*qb)/den, -dt/den,
                                      -dt*k*(po+x)*z/den), axis=1)
                    parts[(drive+k*expm1(-rate*(po+x))) < 0] = 0.
                    records.root(cursor, 'p', lanes, rows, parts)
                new['p'] = state['p']+torch.from_numpy(delta)
                if model == 'B1':
                    hp, pp = (end-start).numpy(), new['p'].numpy()
                    active = (pp > 0) & (hp < 0)
                    hr = np.where(active, 3, np.where((pp == 0) | (hp == 0), 2, 1))
                    yall = pp-state['r'].numpy()
                    require(bool(np.all(yall[active] >= 0)), 'Negative batched HR drive', 'domain_failure')
                    lanes = np.flatnonzero(active & (yall > 0))
                    delta = np.zeros(count)
                    if len(lanes):
                        y, gamma, s = yall[lanes], pn['Gamma_s'][lanes], pn['S1'][lanes]
                        aa = dt*gamma
                        def f(x):
                            return x-aa*power(y-x, s)
                        def df(x):
                            z = y-x
                            return scalar_math(lambda zz, a, ss: math.inf if zz == 0 and ss < 1 else
                                               (1+a if zz == 0 and ss == 1 else 1.) if zz == 0 else
                                               1+a*ss*zz**(ss-1), z, aa, s)
                        records.pending = (cursor, 'r', lanes, None)
                        x, rows = root_solve(f, df, np.zeros(len(lanes)), y.copy(), budget.r)
                        records.pending = (cursor, 'r', lanes, rows)
                        delta[lanes] = x
                        def partial(yv, xv, av, gv, sv):
                            z = yv-xv
                            if z == 0:
                                return (1. if sv < 1 else av/(1+av) if sv == 1 else 0., 0., 0.)
                            logb = math.log(av)+math.log(sv)+(sv-1)*math.log(z)
                            b = math.exp(logb) if logb < 709. else math.inf
                            den = 1+b
                            return (b/den if math.isfinite(b) else 1., dt*z**sv/den,
                                    av*z**sv*math.log(z)/den)
                        parts = np.asarray([partial(*xs) for xs in zip(y, x, aa, gamma, s)])
                        records.root(cursor, 'r', lanes, rows, parts)
                    new['r'] = state['r']+torch.from_numpy(delta)
                    update = delta > 0
                    lanes = np.flatnonzero(update)
                    knew = ko.numpy().copy()
                    if len(lanes):
                        k, dr, ki, c, s = (v[lanes] for v in
                                           (ko.numpy(), delta, pn['a_K'], pn['c_H'], pn['S3']))
                        def f(x):
                            return x-k+c*dr*power(x/ki, s)
                        def df(x):
                            return scalar_math(lambda xx, cc, dd, kk, ss: math.inf if xx == 0 and ss < 1 and dd > 0
                                               else (1+cc*dd/kk if ss == 1 else 1.) if xx == 0 else
                                               1+cc*dd*ss/kk*(xx/kk)**(ss-1), x, c, dr, ki, s)
                        records.pending = (cursor, 'K', lanes, None)
                        x, rows = root_solve(f, df, np.zeros(len(lanes)), k.copy(), budget.k)
                        records.pending = (cursor, 'K', lanes, rows)
                        knew[lanes] = x
                        require(bool(np.all(x > 0)), 'Accepted batched K=0', 'domain_failure')
                        ratio = x/ki
                        pw = power(ratio, s)
                        den = 1+c*dr*s/ki*power(ratio, s-1)
                        parts = np.stack((1/den, -c*pw/den, c*dr*s*pw/ki/den, -dr*pw/den,
                                          -c*dr*pw*scalar_math(math.log, ratio)/den), axis=1)
                        records.root(cursor, 'K', lanes, rows, parts)
                    new['K'] = torch.from_numpy(knew)
            if model == 'e2':
                require(dt <= .01, 'Batched closure step exceeds .01s', 'representation_failure')
                hdot = (end-start)/dt
                features = torch.stack((torch.full((count,), (qb-qmean)/qstd, dtype=bt.DTYPE),
                                        new['p']/rms, state['ell']-reference, state['z'], hdot/rms), dim=1)
                closure = scalar_networks(nets, features)
                new['ell'] = state['ell']+dt*closure[:, 0]
                new['z'] = state['z']+dt*closure[:, 1]
                records.closures.append(torch.cat((features, closure, hdot[:, None],
                    torch.full((count, 1), dt, dtype=bt.DTYPE), start[:, None], end[:, None]), dim=1).numpy())
            flat = torch.cat([v.reshape(-1) for v in new.values()]+[end.reshape(-1)])
            require(bool(torch.isfinite(flat).all()), 'Non-finite batched state', 'nonfinite')
            if model != 'B3':
                require(bool(((new['p'] >= state['p']) & (state['p'] >= 0)).all()),
                        'Batched VP domain', 'domain_failure')
                kval = torch.exp(new['ell']) if model == 'e2' else new['K']
                require(bool((torch.isfinite(kval) & (kval > 0)).all()), 'Batched K domain', 'domain_failure')
                if model == 'B1':
                    valid = ((new['r'] >= state['r']) & (state['r'] >= 0) &
                             (new['r'] <= new['p']+1e-15) & (new['K'] <= state['K']))
                    if old is None:
                        valid &= state['K'] <= p['a_K']
                    require(bool(valid.all()), 'Batched HR domain', 'domain_failure')
                elif model == 'B2':
                    require(bool((new['K'] == state['K']).all()), 'Batched B2 K changed', 'domain_failure')
            records.branches[cursor] = np.stack((vp, hr, update, trial, start.numpy(), end.numpy(),
                new['p'].numpy() if 'p' in new else absent,
                new['K'].numpy() if 'K' in new else absent), axis=1)
            state = new
            cursor += 1
            records.used = cursor
            if sink and cursor % 512 == 0:
                records.emit(sink)
            if deadline and time.monotonic() > deadline:
                raise G3Failure('budget_truncation', 'Batched FD exceeded cumulative 12h')
        if table is not None:
            left.append(out(nodes[node_index+1].qleft))
    require(cursor == len(schedule), 'Batched step table not consumed')
    if old is None:
        left = torch.stack(left, dim=1)
        losses = torch.stack([torch.mean((v/.01)**2) for v in left])
    else:
        # Preserve the scalar summation order, including all seven w terms.
        losses = torch.stack([bt.single_scalar(model, {k: v[i] for k, v in p.items()},
                    {k: v[i] for k, v in state.items()}, q, kstar, ellstar) for i in range(count)])
        left = torch.empty((count, 0), dtype=bt.DTYPE)
    summaries = records.summaries()
    return dict(loss=losses.numpy(), left=left.numpy(),
                right=torch.stack(right, dim=1).numpy() if right else np.empty((count, 0)),
                state={k: v.numpy() for k, v in state.items()}, summaries=summaries, records=records)


def evaluate(*args, **kwargs):
    holder, sink = [], kwargs.get('sink')
    try:
        result = _evaluate(*args, **kwargs, _record_holder=holder)
    except BaseException as exc:
        if sink:
            if holder:
                holder[0].emit(sink)
                if holder[0].pending is not None:
                    step, kind, lanes, rows = holder[0].pending
                    sink('batch_pending_root', dict(step=step, kind=kind, lanes=lanes,
                         accepted_records=None if rows is None else packed(rows),
                         tangent_status='unavailable at failure'))
            sink('batch_failure', dict(message=str(exc), category=getattr(exc, 'category', 'software_failure'),
                                      details=getattr(exc, 'details', {}), coordinates=packed(np.asarray(args[1]))))
        raise
    if sink:
        holder[0].emit(sink)
    return result
