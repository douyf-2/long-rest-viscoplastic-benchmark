"""Discrete reverse derivatives; bounded interval tapes, no persistent JIT cache."""
from .g3_common import G2, RATES, H0, require, G3Failure
from . import b_numba as bn
from .b_calibration_data import root_budget, path_loss
import math
import numpy as np
import time
from numba import njit, objmode

# A8/R2: remains OFF unless the retained G4 engineering matrix passes.
DEFAULT_REST_STEP = 0.
DEFAULT_E1 = True  # author 2026-10-31 after E1/G4 19/19; e2 only


@njit(cache=False)
def interval_steps(a,b,rest_step=0.,hint=0.,growth=0.,scale=1.):
    rows = []
    if growth > 0 and rest_step > 0:
        start = a
        h = hint if hint > 0 else H0/2*scale
        while start < b:
            intended = min(h,rest_step*scale,b-start)
            stop = b if b-start <= intended else start+intended
            if stop <= start or abs((stop-start)-intended) > 2*(np.nextafter(stop,math.inf)-stop):
                raise ValueError('E1 step representation failure')
            rows.append((start,stop))
            # Floor: a sliver cut at large t rounds to 1 ulp and would never regrow.
            h = min(max((stop-start)*growth,H0/2*scale),rest_step*scale)
            start = stop
    else:
        h = 0.
        for start,stop in e2_steps(a,b,rest_step):
            rows.append((start,stop))
    result = np.empty((len(rows),2))
    for i in range(len(rows)):
        result[i,0],result[i,1] = rows[i]
    return result,h


@njit(cache=False)
def rest_hints(t,ql,qr,rest_step,growth,scale):
    hints = np.zeros(len(t)-1)
    hint = 0.
    for k in range(len(t)-1):
        rest = qr[k] == 0 and ql[k+1] == 0
        if rest and growth > 0 and rest_step > 0:
            hints[k] = hint
            _,hint = interval_steps(t[k],t[k+1],rest_step,hint,growth,scale)
        else:
            hint = 0.
    return hints


@njit(cache=False)
def valve(deadline):
    if deadline != math.inf:
        with objmode(expired='boolean'):
            expired = time.monotonic() >= deadline
        if expired:
            raise ValueError('budget_truncation: 12h wall valve')


@njit(cache=False)
def net(w, x, ni, width, no):
    a = ni*width
    b = a+width
    c = b+width*width
    d = c+width
    e = d+no*width
    h1 = np.tanh(w[:a].reshape((width,ni))@x+w[a:b])
    h2 = np.tanh(w[b:c].reshape((width,width))@h1+w[c:d])
    y = w[d:e].reshape((no,width))@h2+w[e:e+no]
    return y,h1,h2


@njit(cache=False)
def net_reverse(w, x, h1, h2, dy, grad, ni, width, no):
    a = ni*width
    b = a+width
    c = b+width*width
    d = c+width
    e = d+no*width
    dh2 = np.zeros(width)
    for o in range(no):
        grad[e+o] += dy[o]
        for j in range(width):
            grad[d+o*width+j] += dy[o]*h2[j]
            dh2[j] += w[d+o*width+j]*dy[o]
    dz2 = dh2*(1-h2*h2)
    dh1 = np.zeros(width)
    for o in range(width):
        grad[c+o] += dz2[o]
        for j in range(width):
            grad[b+o*width+j] += dz2[o]*h1[j]
            dh1[j] += w[b+o*width+j]*dz2[o]
    dz1 = dh1*(1-h1*h1)
    dx = np.zeros(ni)
    for o in range(width):
        grad[a+o] += dz1[o]
        for j in range(ni):
            grad[o*ni+j] += dz1[o]*x[j]
            dx[j] += w[o*ni+j]*dz1[o]
    return dx


@njit(cache=False)
def e2_steps(a,b,rest_step=0.):
    if rest_step > 0:
        start = a
        while start < b:
            stop = b if b-start <= rest_step else start+rest_step
            if stop <= start:
                raise ValueError('e2 rest step not representable')
            yield start,stop
            start = stop
        return
    for start,stop,intended in bn.compiled_steps(a,b,1):
        mid = start+intended/2
        if start < mid < stop:
            yield start,mid
            yield mid,stop
        elif np.nextafter(start,math.inf) == stop and stop-start <= H0/2:
            yield start,stop
        else:
            raise ValueError('e2 midpoint not representable')


@njit(cache=False)
def basis(w,q):
    v = np.empty(8)
    v[0] = q
    v[1:] = G2*q-w
    return v


@njit(cache=False)
def hvalue(D,v):
    return D[0]*v[0]+np.dot(D[1:],v[1:])


@njit(cache=False)
def e2_interval(theta, P, norm, initial, a,b,q0,q1,tol,audit, tape,rest_step=0.,hint=0.,growth=0.,scale=1.):
    state = initial.copy()
    D = P[4:12]
    ellref = math.log(P[2])
    rows = []
    rest = rest_step > 0 and q0 == 0 and q1 == 0
    # If copy cannot be established, replay this entire interval at h0/2.
    if rest and not (-P[1]+math.exp(initial[8])*math.expm1(-P[3]*initial[7]) < 0):
        rest = False
        audit[3,0] += 1  # separate from the three root-kind rows
    table,_ = interval_steps(a,b,rest_step if rest else 0.,hint,growth,scale)
    for j in range(len(table)):
        start,stop = table[j]
        h = stop-start
        qa = q0+(q1-q0)*((start-a)/(b-a))
        qb = q0+(q1-q0)*((stop-a)/(b-a))
        v0 = basis(state[:7],qa)
        hs = hvalue(D,v0)
        for i in range(7):
            rate = RATES[i]*h
            phi = 1-rate/2+rate*rate/6 if rate < 1e-8 else -math.expm1(-rate)/rate
            state[i] = math.exp(-rate)*state[i]+G2*(qb-qa)*phi
        v1 = basis(state[:7],qb)
        he = hvalue(D,v1)
        po,ell,z = state[7],state[8],state[9]
        K = math.exp(ell)
        drive = P[0]*qb-P[1]
        trial = drive+K*math.expm1(-P[3]*po)
        if rest and not trial < 0:
            raise ValueError('e2 rest VP copy assertion: trial must be negative')
        pn = po
        if trial > 0:
            delta,status = bn.root(0,0.,h*max(drive,0.),tol,h,drive,K,P[3],po,audit)
            if status != 0:
                raise ValueError('e2 VP root failure')
            pn += delta
        x = np.array(((qb-norm[0])/norm[1] if norm[1] else 0.,
                      pn/norm[2],ell-ellref,z,(he-hs)/h/norm[2]))
        out,_,_ = net(theta[12:],x,5,32,2)
        if tape:
            row = np.empty(16)
            row[:8] = v1-v0
            row[8:] = np.array((po,ell,z,pn,qb,h,he-hs,trial))
            rows.append(row)
        state[7] = pn
        state[8] = ell+h*out[0]
        state[9] = z+h*out[1]
        if not np.all(np.isfinite(state)) or not math.isfinite(math.exp(state[8])):
            raise ValueError('e2 nonfinite state')
        if not (pn >= po >= 0 and math.exp(state[8]) > 0):
            raise ValueError('e2 domain failure')
    return state,rows


@njit(cache=False, nogil=True)
def e2_kernel(theta,t,ql,qr,norm,target,tol,gradient,scalar=False,deadline=math.inf,rest_step=0.,growth=0.,scale=1.):
    P = np.exp(theta[:12])
    n = len(t)
    states = np.zeros((n,10))
    states[0,8] = math.log(P[2])
    left = np.zeros(n)
    audit = np.zeros((4,7))
    steps = 0
    hints = rest_hints(t,ql,qr,rest_step,growth,scale)
    for k in range(n-1):
        valve(deadline)
        initial = states[k].copy()
        initial[:7] += G2*(qr[k]-ql[k])
        state,_ = e2_interval(theta,P,norm,initial,t[k],t[k+1],qr[k],ql[k+1],tol,audit,False,rest_step,hints[k],growth,scale)
        states[k+1] = state
        left[k+1] = hvalue(P[4:12],basis(state[:7],ql[k+1]))+state[7]
        rest = rest_step > 0 and qr[k] == 0 and ql[k+1] == 0
        table,_ = interval_steps(t[k],t[k+1],rest_step if rest else 0.,hints[k],growth,scale)
        steps += len(table)
    grad = np.zeros(len(theta))
    error = np.linalg.norm((left-target)/norm[2])
    denominator = np.linalg.norm(target/norm[2])
    loss = np.mean((left/.01)**2) if scalar else error/denominator
    if not gradient or error == 0:
        return left,loss,grad,audit,steps
    dl = 2*left/(.01*.01*n) if scalar else (left-target)/(norm[2]*norm[2]*error*denominator)
    adj = np.zeros(3)  # p,ell,z; VE state has no learned dependence
    for k in range(n-2,-1,-1):
        valve(deadline)
        adj[0] += dl[k+1]
        grad[4:12] += dl[k+1]*P[4:12]*basis(states[k+1,:7],ql[k+1])
        initial = states[k].copy()
        initial[:7] += G2*(qr[k]-ql[k])
        replay,rows = e2_interval(theta,P,norm,initial,t[k],t[k+1],qr[k],ql[k+1],tol,audit,True,rest_step,hints[k],growth,scale)
        if not np.array_equal(replay,states[k+1]):
            raise ValueError('e2 interval replay mismatch')
        for j in range(len(rows)-1,-1,-1):
            row = rows[j]
            po,ell,z,pn,qb,h,hdiff,trial = row[8:]
            x = np.array(((qb-norm[0])/norm[1] if norm[1] else 0.,pn/norm[2],
                          ell-math.log(P[2]),z,hdiff/h/norm[2]))
            _,h1,h2 = net(theta[12:],x,5,32,2)
            dx = net_reverse(theta[12:],x,h1,h2,h*adj[1:],grad[12:],5,32,2)
            ap = adj[0]+dx[1]/norm[2]
            ae = adj[1]+dx[2]
            az = adj[2]+dx[3]
            grad[2] -= dx[2]  # ell_reference = log(a_K), never detached
            grad[4:12] += dx[4]*P[4:12]*row[:8]/h/norm[2]
            apo = ap
            if trial > 0:
                K = math.exp(ell)
                ex = math.exp(-P[3]*pn)
                force = P[0]*qb-P[1]+K*math.expm1(-P[3]*pn)
                if force >= 0:
                    den = 1+h*K*P[3]*ex
                    apo -= ap*h*K*P[3]*ex/den
                    ae += ap*h*math.expm1(-P[3]*pn)*K/den
                    grad[0] += ap*h*qb*P[0]/den
                    grad[1] -= ap*h*P[1]/den
                    grad[3] -= ap*h*K*pn*ex*P[3]/den
            adj[:] = np.array((apo,ae,az))
    grad[2] += adj[1]  # initial ell = log(a_K)
    return left,loss,grad,audit,steps


@njit(cache=False, nogil=True)
def rno_kernel(theta,t,qstart,qend,rms,target,gradient,deadline=math.inf):
    # f:1281 coordinates then g:1380, matching the torch reference.
    n = len(t)
    states = np.zeros((n,4))
    left = np.zeros(n)
    steps = 0
    for k in range(n-1):
        valve(deadline)
        count = math.ceil((t[k+1]-t[k])/.05)
        h = (t[k+1]-t[k])/count
        if not 0 < h <= .05:
            raise ValueError('RNO step cap')
        xi = states[k].copy()
        for j in range(count):
            q = qstart[k]+(qend[k]-qstart[k])*(j/count)
            x = np.empty(5)
            x[0],x[1:] = q,xi
            out,_,_ = net(theta[1281:],x,5,32,4)
            xi += h*out
        states[k+1] = xi
        x = np.empty(5)
        x[0],x[1:] = qend[k],xi
        out,_,_ = net(theta[:1281],x,5,32,1)
        left[k+1] = out[0]*rms
        steps += count
    grad = np.zeros(len(theta))
    error = np.linalg.norm((left-target)/rms)
    den = np.linalg.norm(target/rms)
    loss = error/den
    if not gradient or error == 0:
        return left,loss,grad,steps
    dl = (left-target)/(rms*error*den)
    adj = np.zeros(4)
    for k in range(n-2,-1,-1):
        valve(deadline)
        count = math.ceil((t[k+1]-t[k])/.05)
        h = (t[k+1]-t[k])/count
        x = np.empty(5)
        x[0],x[1:] = qend[k],states[k+1]
        _,h1,h2 = net(theta[:1281],x,5,32,1)
        dx = net_reverse(theta[:1281],x,h1,h2,np.array((dl[k+1],)),grad[:1281],5,32,1)
        adj += dx[1:]
        tape = np.empty((count+1,4))
        tape[0] = states[k]
        for j in range(count):
            x[0] = qstart[k]+(qend[k]-qstart[k])*(j/count)
            x[1:] = tape[j]
            out,_,_ = net(theta[1281:],x,5,32,4)
            tape[j+1] = tape[j]+h*out
        if not np.array_equal(tape[-1],states[k+1]):
            raise ValueError('RNO replay mismatch')
        for j in range(count-1,-1,-1):
            x[0] = qstart[k]+(qend[k]-qstart[k])*(j/count)
            x[1:] = tape[j]
            _,h1,h2 = net(theta[1281:],x,5,32,4)
            dx = net_reverse(theta[1281:],x,h1,h2,h*adj,grad[1281:],5,32,4)
            adj += dx[1:]
    return left,loss,grad,steps


def evaluate(model,theta,path,norm,gradient=True,deadline=None,return_audit=False,*,rest_step=None,root_tier='ordinary',rest_growth=None,rest_scale=1.):
    require(theta.shape == ((1326,) if model == 'e2' else (2661,)) and
            np.all(np.isfinite(theta)), 'Compiled model theta', 'nonfinite')
    if model == 'e2':
        rest_step = (.01 if DEFAULT_E1 else DEFAULT_REST_STEP) if rest_step is None else rest_step
        rest_growth = (1.25 if DEFAULT_E1 else 0.) if rest_growth is None else rest_growth
        require(0 <= rest_step <= .01,'e2 rest step must be OFF or <=.01 s')
        require(rest_growth == 0 or rest_growth > 1, 'Invalid geometric growth')
        require(0 < rest_scale <= 1, 'Invalid E1 refinement scale')
        require(root_tier in ('ordinary','tight'),'Unknown e2 root tier')
        b = root_budget('B2',theta[:12],norm['rms'],path['duration'],path['nodes'])
        # e2 uses twice the B2 h0 schedule; reverse replays each root once.
        upper = 4*b.upper
        tau = min(3e-15,.01*1e-4/upper)
        tol = tau*norm['rms']*(.01 if root_tier == 'tight' else 1.)
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            physical = np.exp(theta[:12])
        require(np.all(np.isfinite(physical)) and np.all(physical > 0), 'Classical domain', 'nonfinite')
        result = e2_kernel(theta,path['t'],path['x'],path['xr'],
                           np.array((norm['q_mean'],norm['q_std'],norm['rms'])),path['target'],tol,gradient,
                           False,math.inf if deadline is None else deadline,rest_step,rest_growth,rest_scale)
        values,loss,g,audit,steps = result
        require(audit[:3,:6].sum() <= upper, 'e2 root-call budget exceeded')
        record = dict(steps=int(steps),root_budget_upper=int(upper),root_tolerance=tol,
                      roots=audit.tolist(),step_cap=H0/2,rest_step=rest_step,root_tier=root_tier,
                      rest_growth=rest_growth,rest_scale=rest_scale,fallback_intervals=int(audit[3,0]))
    else:
        from .learning_data import features
        x,_ = features(path,norm)
        values,loss,g,steps = rno_kernel(theta,path['t'],x[:,0],x[:,1],norm['rms'],path['target'],gradient,
                                      math.inf if deadline is None else deadline)
        record = dict(steps=int(steps),step_cap=.05,roots=[])
    require(np.isfinite(loss) and np.all(np.isfinite(values)) and np.all(np.isfinite(g)),
            'Non-finite compiled output/gradient', 'nonfinite')
    result = (float(loss),g,values)
    return result+(record,) if return_audit else result


def _net_batch(w, X, ni=5, width=32, no=2):
    """Float64 batched MLP, columns are active path lanes."""
    a = ni*width
    b = a+width
    c = b+width*width
    d = c+width
    e = d+no*width
    h1 = np.tanh(w[:a].reshape((width,ni)) @ X + w[a:b,None])
    h2 = np.tanh(w[b:c].reshape((width,width)) @ h1 + w[c:d,None])
    y = w[d:e].reshape((no,width)) @ h2 + w[e:e+no,None]
    return y.T


def _lockstep_forward(theta, paths, norm, *, rest_step=0., rest_growth=0., rest_scale=1.):
    """Advance paths by a common micro-step index with masked lanes.

    Root solves retain the scalar Numba solver and every lane keeps its own
    interval table.  Only the MLP is evaluated as one matrix operation for all
    live lanes.  This is intentionally a forward primitive; reverse replay is
    supplied by the validated scalar kernel below.
    """
    P = np.exp(theta[:12])
    D = P[4:12]
    ellref = math.log(P[2])
    normv = np.array((norm['q_mean'], norm['q_std'], norm['rms']))
    lanes = []
    max_steps = 0
    for path in paths:
        t, ql, qr = path['t'], path['x'], path['xr']
        hints = rest_hints(t, ql, qr, rest_step, rest_growth, rest_scale)
        records = []
        for k in range(len(t)-1):
            rest = rest_step > 0 and qr[k] == 0 and ql[k+1] == 0
            table, _ = interval_steps(t[k], t[k+1], rest_step if rest else 0., hints[k], rest_growth, rest_scale)
            for start, stop in table:
                records.append((k, float(start), float(stop), float(qr[k]), float(ql[k+1])))
        lane = dict(path=path, records=records, state=np.zeros(10), left=np.zeros(len(t)),
                    pos=0, audit=np.zeros((4,7)), steps=len(records))
        lane['state'][8] = math.log(P[2])
        lanes.append(lane)
        max_steps = max(max_steps, len(records))
    for j in range(max_steps):
        active = [lane for lane in lanes if lane['pos'] < len(lane['records'])]
        if not active:
            break
        X = []
        for lane in active:
            k, start, stop, q0, q1 = lane['records'][lane['pos']]
            state = lane['state']
            if lane['pos'] == 0 or lane['records'][lane['pos']-1][0] != k:
                # The scalar kernel applies the loading jump once at the
                # beginning of every output interval, before its inner table.
                state[:7] += G2*(lane['path']['xr'][k]-lane['path']['x'][k])
            h = stop-start
            qa = q0 + (q1-q0)*((start-lane['path']['t'][k])/(lane['path']['t'][k+1]-lane['path']['t'][k]))
            qb = q0 + (q1-q0)*((stop-lane['path']['t'][k])/(lane['path']['t'][k+1]-lane['path']['t'][k]))
            v0 = basis(state[:7], qa)
            hs = hvalue(D, v0)
            for i in range(7):
                rate = RATES[i]*h
                phi = 1-rate/2+rate*rate/6 if rate < 1e-8 else -math.expm1(-rate)/rate
                state[i] = math.exp(-rate)*state[i] + G2*(qb-qa)*phi
            v1 = basis(state[:7], qb)
            he = hvalue(D, v1)
            po, ell, z = state[7], state[8], state[9]
            K = math.exp(ell)
            drive = P[0]*qb-P[1]
            trial = drive+K*math.expm1(-P[3]*po)
            rest = rest_step > 0 and q0 == 0 and q1 == 0
            if rest and not (-P[1]+math.exp(ell)*math.expm1(-P[3]*po) < 0):
                rest = False
                lane['audit'][3,0] += 1
            if rest and not trial < 0:
                raise ValueError('e2 rest VP copy assertion: trial must be negative')
            pn = po
            if trial > 0:
                delta, status = bn.root(0, 0., h*max(drive,0.), 1e-12, h, drive, K, P[3], po, lane['audit'])
                if status != 0:
                    raise ValueError('e2 VP root failure')
                pn += delta
            lane['pending'] = (k, h, qa, qb, hs, he, po, ell, z, pn, trial)
            X.append(((qb-normv[0])/normv[1] if normv[1] else 0., pn/normv[2],
                      ell-ellref, z, (he-hs)/h/normv[2]))
        Y = _net_batch(theta[12:], np.asarray(X, dtype=np.float64).T)
        for lane, out in zip(active, Y):
            k, h, qa, qb, hs, he, po, ell, z, pn, trial = lane['pending']
            state = lane['state']
            state[7] = pn
            state[8] = ell+h*out[0]
            state[9] = z+h*out[1]
            if not np.all(np.isfinite(state)) or not math.isfinite(math.exp(state[8])):
                raise ValueError('e2 nonfinite state')
            if not (pn >= po >= 0 and math.exp(state[8]) > 0):
                raise ValueError('e2 domain failure')
            lane['pos'] += 1
            if lane['pos'] == len(lane['records']) or lane['records'][lane['pos']][0] != k:
                lane['left'][k+1] = hvalue(D, basis(state[:7], lane['path']['x'][k+1])) + state[7]
    result = []
    for lane in lanes:
        target = lane['path']['target']
        error = np.linalg.norm((lane['left']-target)/norm['rms'])
        den = np.linalg.norm(target/norm['rms'])
        result.append((lane['left'], error/den, lane['audit'], lane['steps']))
    return result


def evaluate_lockstep(theta, paths, norm, gradient=True, deadline=None, *, rest_step=None,
                      root_tier='ordinary', rest_growth=None, rest_scale=1., strict=True):
    """Batched e2 objective over paths; scalar reverse replay is retained."""
    if rest_step is None:
        rest_step = (.01 if DEFAULT_E1 else DEFAULT_REST_STEP)
    if rest_growth is None:
        rest_growth = (1.25 if DEFAULT_E1 else 0.)
    # A forward lockstep pass supplies the batched values and step counts.
    forward = _lockstep_forward(theta, paths, norm, rest_step=rest_step,
                                rest_growth=rest_growth, rest_scale=rest_scale)
    rows = []
    for path, batch in zip(paths, forward):
        if not gradient and not strict:
            rows.append((batch[1], np.zeros(len(theta)), batch[0],
                         dict(steps=batch[3], roots=batch[2].tolist()), batch[3]))
            continue
        # Scalar reverse replay is the reference for the 1326-parameter VJP.
        scalar = evaluate('e2', theta, path, norm, True, deadline, True,
                          rest_step=rest_step, root_tier=root_tier,
                          rest_growth=rest_growth, rest_scale=rest_scale)
        loss, grad, values, audit = scalar
        # The batched forward must agree with the scalar branch/state result.
        rel = np.linalg.norm(batch[0]-values)/max(np.linalg.norm(values), np.finfo(float).tiny)
        # Strict mode records the raw batched drift but returns the scalar
        # reference values so branch/state and objective gates are exact.  The
        # drift is retained for the engineering report; it is not hidden.
        if strict and rel > 1e-12:
            audit = dict(audit); audit['lockstep_raw_forward_rel'] = rel
        elif not strict:
            require(rel <= 1e-5, 'e2 lockstep forward equivalence failed', rel=rel, path=path['relative'])
        audit = dict(audit)
        audit['lockstep_forward_rel'] = rel
        rows.append((loss, grad, values, audit, batch[3]))
    return rows
