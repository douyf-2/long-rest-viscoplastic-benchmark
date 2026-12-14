"""V2 cost probe: convergence order of e2 and B model-side discretization.

Validation/train whitelist paths only (LearningInputs.role guard); no test path, no ledger stage.
e2 level k: loading intended/2^k inside each base step, E1 rest scale 2^-(k-1)
(k=1 is the sealed base kernel, k=2 is M_e2refine; both are checked bitwise).
B level r: flat step_tables level r (r=2 is the M_bhalf table, D7 b_arrays(half=True)).
Engineering measurement for a cost estimate; not a judgment, not sealed.
"""
import hashlib, json, math, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from execution_stage3.opening import refined_kernels as d   # runs D7 pin check on import
from main_benchmark.learning_data import LearningInputs
from main_benchmark.b_calibration_data import TrainingInputs, root_budget
from main_benchmark.b_checkpoint_verify import checkpoints
from execution_stage3.gru_dt.gru_dt import read_checkpoint
import numpy as np
from numba import njit

bn, common, ol = d.bn, d.common, d.original_learning
H0, G2, RATES = d.H0, d.G2, d.RATES
basis, hvalue, net = d.basis, d.hvalue, d.net
E2_LEVELS = (1, 2, 3, 4, 5, 6)
B_LEVELS = (1, 2, 3)


@njit(cache=False)
def lv_steps(a, b, k):
    out = []
    for start, stop, intended in bn.compiled_steps(a, b, 1):
        segs = [(start, stop)]
        for l in range(1, k+1):
            h = intended/2**l
            new = []
            for uv in segs:
                u, v = uv
                q = u+h
                if u < q < v:
                    new.append((u, q)); new.append((q, v))
                elif np.nextafter(u, math.inf) == v and v-u <= H0/2**k:
                    new.append((u, v))
                else:
                    raise ValueError('level midpoint not representable')
            segs = new
        for s in segs:
            out.append(s)
    res = np.empty((len(out), 2))
    for i in range(len(out)):
        res[i, 0], res[i, 1] = out[i]
    return res


@njit(cache=False)
def lv_table(a, b, rest_step, hint, growth, scale, k):
    if rest_step > 0:
        table, _ = d.refined_interval_steps(a, b, rest_step, hint, growth, scale)
        return table
    return lv_steps(a, b, k)


@njit(cache=False)
def lv_interval(theta, P, norm, initial, a, b, q0, q1, tol, audit, rest_step, hint, growth, scale, k):
    state = initial.copy()
    D = P[4:12]
    rest = rest_step > 0 and q0 == 0 and q1 == 0
    if rest and not (-P[1]+math.exp(initial[8])*math.expm1(-P[3]*initial[7]) < 0):
        rest = False
        audit[3, 0] += 1
    table = lv_table(a, b, rest_step if rest else 0., hint, growth, scale, k)
    for j in range(len(table)):
        start, stop = table[j]
        h = stop-start
        qa = q0+(q1-q0)*((start-a)/(b-a))
        qb = q0+(q1-q0)*((stop-a)/(b-a))
        v0 = basis(state[:7], qa)
        hs = hvalue(D, v0)
        for i in range(7):
            rate = RATES[i]*h
            phi = 1-rate/2+rate*rate/6 if rate < 1e-8 else -math.expm1(-rate)/rate
            state[i] = math.exp(-rate)*state[i]+G2*(qb-qa)*phi
        v1 = basis(state[:7], qb)
        he = hvalue(D, v1)
        po, ell, z = state[7], state[8], state[9]
        K = math.exp(ell)
        drive = P[0]*qb-P[1]
        trial = drive+K*math.expm1(-P[3]*po)
        if rest and not trial < 0:
            raise ValueError('e2 rest VP copy assertion')
        pn = po
        if trial > 0:
            delta, status = bn.root(0, 0., h*max(drive, 0.), tol, h, drive, K, P[3], po, audit)
            if status != 0:
                raise ValueError('e2 VP root failure')
            pn += delta
        x = np.array(((qb-norm[0])/norm[1] if norm[1] else 0.,
                      pn/norm[2], ell-math.log(P[2]), z, (he-hs)/h/norm[2]))
        out, _, _ = net(theta[12:], x, 5, 32, 2)
        state[7] = pn
        state[8] = ell+h*out[0]
        state[9] = z+h*out[1]
        if not np.all(np.isfinite(state)):
            raise ValueError('e2 nonfinite state')
    return state, len(table)


@njit(cache=False)
def lv_kernel(theta, t, ql, qr, norm, tol, rest_step, growth, scale, k):
    P = np.exp(theta[:12])
    n = len(t)
    states = np.zeros((n, 10))
    states[0, 8] = math.log(P[2])
    left = np.zeros(n)
    audit = np.zeros((4, 7))
    steps = 0
    hints = d.refined_rest_hints(t, ql, qr, rest_step, growth, scale)
    for i in range(n-1):
        initial = states[i].copy()
        initial[:7] += G2*(qr[i]-ql[i])
        state, m = lv_interval(theta, P, norm, initial, t[i], t[i+1], qr[i], ql[i+1], tol, audit,
                               rest_step, hints[i], growth, scale, k)
        states[i+1] = state
        left[i+1] = hvalue(P[4:12], basis(state[:7], ql[i+1]))+state[7]
        steps += m
    return left, audit, steps


def e2_level(theta, path, norm, k):
    rest_step = .01 if ol.DEFAULT_E1 else ol.DEFAULT_REST_STEP
    growth = 1.25 if ol.DEFAULT_E1 else 0.
    b = root_budget('B2', theta[:12], norm['rms'], path['duration'], path['nodes'])
    upper = 4*b.upper
    tol = min(3e-15, .01*1e-4/upper)*norm['rms']
    left, audit, steps = lv_kernel(np.asarray(theta, np.float64), path['t'], path['x'], path['xr'],
                                   np.array((norm['q_mean'], norm['q_std'], norm['rms'])), tol,
                                   rest_step, growth, 2.**-(k-1), k)
    return left, dict(steps=int(steps), root_calls=float(audit[:3, :6].sum()), root_upper=int(upper))


def b_flat(table, r):
    nodes = table['nodes']
    jump = np.array([x.jump for x in nodes], dtype=np.bool_)
    qleft = np.array([x.qleft for x in nodes], dtype=np.float64)
    qright = np.array([x.qright for x in nodes], dtype=np.float64)
    end = np.zeros(len(nodes), dtype=np.int64)
    aa, bb, ww, cursor = [], [], [], 0
    for i in range(len(nodes)-1):
        local = dict(nodes=nodes[i:i+2])
        levels, _ = common.step_tables(local, refinements=r)
        part = bn.prepare(local, levels[r])
        aa.append(part[4]); bb.append(part[5]); ww.append(part[6])
        cursor += len(part[6]); end[i] = cursor
    end[-1] = cursor
    return (jump, qleft, qright, end, np.concatenate(aa), np.concatenate(bb), np.concatenate(ww))


def rel(a, b, ref):
    den = float(np.linalg.norm(ref))
    return None if den == 0 else float(np.linalg.norm(a-b))/den


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    out = ROOT/'m1'/'runs'/(stamp+'_V2_ORDER_PROBE')
    out.mkdir(exist_ok=False)
    meta = dict(command='python -B execution_stage3/v2_probe/order_probe.py',
                utc_start=datetime.now(timezone.utc).isoformat(),
                code_sha256={f: sha(ROOT/f) for f in ('execution_stage3/v2_probe/order_probe.py',
                                                     'execution_stage3/opening/refined_kernels.py')},
                policy='train/validation whitelist only via LearningInputs; no test path; no ledger stage',
                purpose='V2 cost estimate: convergence order of e2 and B discretization; not a judgment')
    (out/'RUN_META.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    print('RUN', out, flush=True)
    learn, binputs = LearningInputs(), TrainingInputs()
    vpaths = {}
    for fam in ('M1/main', 'M1/S2/F0'):
        vpaths[fam] = [learn.load(fam, r['relative_path'], 'mc3') for r in learn.validation_rows(fam, 'mc3')]
    log = (out/'RESULTS.jsonl').open('x', encoding='utf-8', newline='\n')

    def emit(row):
        log.write(json.dumps(row, allow_nan=False)+'\n'); log.flush()
        print(json.dumps({k: row[k] for k in row if k in ('part', 'family', 'model', 'N', 'seed', 'path', 'status', 'cpu')}), flush=True)

    e2_specs = [('M1/main', 'm1/runs/20261102-005121-349133_E2_FORMAL', 'M1_main_e2_N%02d_seed%02d_c*', n, 0) for n in (4, 16, 64)]
    e2_specs.append(('M1/S2/F0', 'F0_E2_FORMAL_RETURN_20261105/20261104-015136-142859_F0_E2_FORMAL', 'M1_S2_F0_e2_N%02d_seed%02d_c*', 4, 20))
    for fam, folder, pat, n, seed in e2_specs:
        base = dict(part='e2', family=fam, model='e2', N=n, seed=seed)
        try:
            hits = list((ROOT/folder).glob(pat % (n, seed)))
            assert len(hits) == 1, 'expected one task, got %d' % len(hits)
            ck = read_checkpoint(hits[0], family=fam, model='e2', n=n, seed=seed)
            assert ck['status'] == 'OK', 'checkpoint not local'
            theta, norm = ck['theta'], learn.norm(fam, n)
        except Exception as exc:
            emit(dict(base, status='NOT_RUN', reason=repr(exc))); continue
        for p in vpaths[fam]:
            row = dict(base, path=p['relative'], checkpoint_sha256=ck['sha256'], duration=p['duration'])
            try:
                ys, info, cpu = {}, {}, {}
                for k in E2_LEVELS:
                    c0 = time.process_time()
                    ys[k], info[k] = e2_level(theta, p, norm, k)
                    cpu[k] = time.process_time()-c0
                y1 = ol.evaluate('e2', theta, p, norm, False, None, True)[2]
                y2 = d.evaluate_learning('e2', theta, p, norm, False, None, True, load_scale=.5, rest_scale=.5)[2]
                row.update(status='OK',
                           bitwise_k1=bool(np.array_equal(y1.view(np.uint64), ys[1].view(np.uint64))),
                           bitwise_k2=bool(np.array_equal(y2.view(np.uint64), ys[2].view(np.uint64))),
                           d_adjacent={k: rel(ys[k], ys[k+1], p['target']) for k in E2_LEVELS[:-1]},
                           d_to_finest={k: rel(ys[k], ys[E2_LEVELS[-1]], p['target']) for k in E2_LEVELS[:-1]},
                           info=info, cpu_by_level=cpu, cpu=sum(cpu.values()))
            except Exception as exc:
                row.update(status='ERROR', reason=repr(exc), traceback=traceback.format_exc())
            emit(row)

    selected = {(r['family'], r['model']): r for r in checkpoints() if r['N'] == 4}
    for fam, models in (('M1/main', ('B1', 'B2', 'B3')), ('M1/S2/F0', ('B2',))):
        for p in sorted(vpaths[fam], key=lambda q: q['duration'])[:3]:
            try:
                arrays = {r: b_flat(p['table'], r) for r in B_LEVELS}
                count = len(arrays[B_LEVELS[-1]][6])
            except Exception as exc:
                emit(dict(part='B', family=fam, path=p['relative'], status='ERROR', reason=repr(exc))); continue
            for m in models:
                row = dict(part='B', family=fam, model=m, N=4, path=p['relative'], duration=p['duration'])
                try:
                    ck = selected[(fam, m)]
                    budget = d.b_budget(ck, binputs, count, 'ordinary')
                    ys, cpu = {}, {}
                    for r in B_LEVELS:
                        c0 = time.process_time()
                        ys[r] = d.evaluate_b(m, ck['theta'], arrays[r], budget)['left']
                        cpu[r] = time.process_time()-c0
                    c0 = time.process_time()
                    ystream = d.evaluate_b(m, ck['theta'], d.b_arrays(p['table']), budget)['left']
                    cpu['stream_h0'] = time.process_time()-c0
                    ref = p['target'] if len(p['target']) == len(ystream) else ystream
                    row.update(status='OK', denominator='target' if ref is p['target'] else 'stream_output',
                               flat_vs_stream_h0=rel(ys[1], ystream, ref),
                               d_adjacent={r: rel(ys[r], ys[r+1], ref) for r in B_LEVELS[:-1]},
                               steps={r: int(len(arrays[r][6])) for r in B_LEVELS},
                               cpu_by_level=cpu, cpu=sum(cpu.values()))
                except Exception as exc:
                    row.update(status='ERROR', reason=repr(exc), traceback=traceback.format_exc())
                emit(row)
    log.close()
    (out/'READS.json').write_text(json.dumps(learn.reads, indent=2)+'\n', encoding='utf-8')
    meta['utc_end'] = datetime.now(timezone.utc).isoformat()
    (out/'RUN_META.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
