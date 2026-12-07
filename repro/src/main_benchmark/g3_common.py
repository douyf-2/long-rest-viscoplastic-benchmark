"""G3 locked inputs, event/step tables, budgets and record formats only."""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'OMP_THREAD_LIMIT'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
import ctypes
import datetime as dt
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
H0 = 2.5e-4
G2 = 2.03
G = 1e-4
NS = (4, 8, 16, 32, 64)
RATES = (10.**6.5, 10.**4.5, 10.**2.5, 10.**1.5,
         10.**.5, 10.**-.5, 10.**-1.5)
COLS = {'B1': ('a1', 'a0', 'a_K', 'kappa2') + tuple('D'+str(i) for i in range(8))
        + ('Gamma_s', 'S1', 'S3', 'c_H'),
        'B2': ('a1', 'a0', 'a_K', 'kappa2') + tuple('D'+str(i) for i in range(8)),
        'B3': tuple('D'+str(i) for i in range(8))}
LOCK_HASH = '1fa01f5c1f240bf1a8ab1aa9441921b66e04065167ff1574a3bbae67b707eb1b'
PARAM_HASH = '9af33d2897ae33d4c35fcc0719555a65f38c5af19eb422784e75f8b613874c8c'
CARD_HASH = 'e26f320f744b1134bc4bb58665be1d2a116c7b0e9476de4c054f9306d2afba30'
AMEND_HASH = '00943ea63cfb1cabd161bec0ad28e887e15aa29feceaf8ec9094ae40d11c7a53'
SCOPE_HASH = '42fce095b4783b9f0c6f7b4f8da20c25b382d10d9104f38492383b760ee041ff'
AMEND2_HASH = 'c5c9b076abf9df8604ebf31f2ce7017ab038b6233ff0b0f7d3e4b971feb03b8c'
SEALS = (
    ('G3_IMPLEMENTATION_CARD.md', '## 0. 实施卡内容',
     '-----8<----- G3 实施卡范围结束 -----8<-----', CARD_HASH),
    ('G3_CARD_AMENDMENT_1.md', '## 0. 修订内容',
     '-----8<----- G3 实施卡修订 1 范围结束 -----8<-----', AMEND_HASH),
    ('G3_SCOPE_AMENDMENT.md', '## 0. 修订内容',
     '-----8<----- G3 范围修订范围结束 -----8<-----', SCOPE_HASH),
    ('G3_CARD_AMENDMENT_2.md', '## 0. 修订内容',
     '-----8<----- G3 实施卡修订 2 范围结束 -----8<-----', AMEND2_HASH),
)


class G3Failure(RuntimeError):
    def __init__(self, category, message, **details):
        super().__init__(message)
        self.category, self.details = category, details


def require(test, message, category='software_failure', **details):
    if not test:
        raise G3Failure(category, message, **details)


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha_bytes(Path(path).read_bytes())


def encode(value):
    """Keep numeric values and exact float64 hex, including diagnostic infinities."""
    if isinstance(value, np.ndarray):
        return encode(value.tolist())
    if isinstance(value, (float, np.floating)):
        x = float(value)
        return {'value': x if math.isfinite(x) else repr(x), 'hex': x.hex()}
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def digest(value):
    return sha_bytes(json.dumps(encode(value), sort_keys=True,
                               ensure_ascii=False).encode('utf-8'))


def dump_new(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(encode(value), stream, indent=2, sort_keys=True, ensure_ascii=False,
                  allow_nan=False)
        stream.write('\n')


def unhex(value):
    if isinstance(value, list):
        return [unhex(v) for v in value]
    return float.fromhex(value)


def sealed_range(path, start, end, expected):
    lines = Path(path).read_text(encoding='utf-8').replace('\r\n', '\n').splitlines()
    require(lines.count(start) == lines.count(end) == 1, 'Non-unique seal delimiter')
    a, b = lines.index(start), lines.index(end)
    require(a < b, 'Reversed seal range')
    data = ('\n'.join(lines[a:b+1])+'\n').encode('utf-8')
    actual = sha_bytes(data)
    require(actual == expected, 'Sealed-range hash mismatch', path=str(path), actual=actual)
    return dict(sha256=actual, bytes=len(data), first_line=a+1, last_line=b+1)


class Inputs:
    """No method opens a dataset file; TEST_LOCK is a rejection index only."""
    def __init__(self):
        self.reads, self.rejections = [], []
        self.seals = {}
        for name, start, end, expected in SEALS:
            self.seals[name+':'+start] = sealed_range(ROOT/name, start, end, expected)
            self.reads.append(name)
        param = ROOT/'m1/params_d12hr_55C.json'
        require(sha_file(param) == PARAM_HASH, 'Parameter hash mismatch')
        self.params = json.loads(param.read_text(encoding='utf-8'))
        self.reads.append('m1/params_d12hr_55C.json')
        lock = ROOT/'execution_stage3/g2_lock'
        manifest = json.loads((lock/'LOCK_MANIFEST.json').read_text(encoding='utf-8'))
        self.reads.append('execution_stage3/g2_lock/LOCK_MANIFEST.json')
        hashes = manifest['files_sha256']
        require(len(hashes) == 9 and all(Path(k).name == k for k in hashes),
                'Invalid lock payload map')
        payload = ''.join(k+'\t'+v+'\n' for k, v in sorted(hashes.items())).encode('utf-8')
        require(sha_bytes(payload) == LOCK_HASH == manifest['lock_sha256'],
                'G2 aggregate hash mismatch')
        self.hashes = dict(hashes)
        content = {}
        for name, expected in hashes.items():
            raw = (lock/name).read_bytes()
            self.reads.append('execution_stage3/g2_lock/'+name)
            require(sha_bytes(raw) == expected, 'G2 payload hash mismatch', payload=name)
            if name in ('LHS.json', 'NORMALIZATION.json', 'TRAIN_WHITELIST.json', 'TEST_LOCK.json'):
                content[name] = json.loads(raw)
        self.lhs = content['LHS.json']['main']['models']
        self.normalization = content['NORMALIZATION.json']['families']['M1/main']
        self.whitelist = {r['relative_path']: r for r in content['TRAIN_WHITELIST.json']['paths']}
        self.tests = frozenset(r['relative_path'] for r in content['TEST_LOCK.json']['paths'])
        require(len(self.tests) == 93 and len(self.whitelist) == 288, 'Unexpected role counts')
        require(not self.tests.intersection(self.whitelist), 'Whitelist/test overlap')
        for n in NS:
            group = self.normalization[str(n)]
            require(group['N'] == n and len(group['paths']) == n, 'Normalization N mismatch')
            for r in group['paths']:
                p = r['relative_path']
                item = self.check_training_role(p, n)
                require(r['truth_sha256'] == item['files_sha256']['truth.npz'],
                        'Normalization provenance hash mismatch')
            require(sorted(r['index'] for r in group['paths']) == list(range(n)),
                    'Normalization prefix mismatch')
            self.norm(n)
        for model, cols in COLS.items():
            block = self.lhs[model]
            require(tuple(block['columns']) == cols, 'Locked column mismatch')
            require(set(block['tables']) == set(map(str, NS)), 'Missing LHS N')
            for n in NS:
                t = block['tables'][str(n)]
                require(t['shape'] == [12, len(cols)], 'LHS shape mismatch')
                values = np.asarray(unhex(t['theta']['hex']), dtype=np.float64)
                require(values.shape == (12, len(cols)) and np.all(np.isfinite(values))
                        and np.all(values > 0), 'Invalid physical LHS theta')
        self.provenance = dict(seals=self.seals, parameter_sha256=PARAM_HASH,
                               lock_sha256=LOCK_HASH, payload_sha256=hashes,
                               reads=self.reads, rejected_roles=['validation', 'test'],
                               opened_dataset_paths=[], test_index_only=True)
        self.provenance['rejections'] = self.rejections

    def check_training_role(self, path, n):
        bits = PurePosixPath(path).parts
        valid = (path not in self.tests and path in self.whitelist and
                 len(bits) == 4 and bits[:3] == ('M1', 'main', 'train') and
                 bits[3].isdigit() and int(bits[3]) < n)
        if not valid:
            self.rejections.append(path)
            raise G3Failure('software_failure', 'Rejected gradient/normalization path', path=path)
        item = self.whitelist[path]
        require(item['role'] == 'train' and item['family'] == 'M1/main'
                and item['material'] == 'M1', 'Invalid whitelist role/family')
        return item

    def norm(self, n=64):
        g = self.normalization[str(n)]
        out = dict(q_mean=unhex(g['input']['mean']['hex']),
                   q_std=unhex(g['input']['std']['hex']),
                   rms=unhex(g['output']['RMS']['hex']), N=n, family='M1/main')
        require(math.isfinite(out['rms']) and out['rms'] > 0 and
                math.isfinite(out['q_std']) and out['q_std'] > 0,
                'No valid nonzero normalization budget', 'precision_insufficient')
        return out

    def points(self):
        result = []
        for model in COLS:
            b = self.lhs[model]
            centre = unhex(b['centres']['hex'])
            result.append(Point(model, 'centre', 64, tuple(centre)))
            for n, k in ((4, 1), (64, 12)):
                rows = unhex(b['tables'][str(n)]['theta']['hex'])
                mapped = dict(zip(b['columns'], rows[k-1]))
                result.append(Point(model, f'N{n}_LHS{k:02d}', n,
                                    tuple(mapped[c] for c in COLS[model])))
        centre = tuple(unhex(self.lhs['B2']['centres']['hex']))
        result += [Point('e2', group, 64, centre, group) for group in ('Z', 'Q')]
        require(len(result) == 11, 'Wrong task count')
        return result


@dataclass(frozen=True)
class Point:
    model: str
    label: str
    n: int
    physical: tuple
    group: str = ''

    @property
    def task(self):
        return self.model+'_'+self.label

    @property
    def columns(self):
        return COLS['B2' if self.model == 'e2' else self.model]

    @property
    def dimension(self):
        return 1326 if self.group in ('Z', 'Q') else len(self.columns)

    def classical(self):
        return dict(zip(self.columns, self.physical))


@dataclass(frozen=True)
class Budget:
    upper: int
    tau: float
    strain: float
    kscale: float
    coupling: float
    p: float
    r: float
    k: float
    tier: str
    source: str


def budget(point, inputs, finest_steps, tier='ordinary', gate=G):
    multiplier = {'B1': 3, 'B2': 1, 'B3': 0, 'e2': 1}[point.model]
    upper = multiplier*finest_steps
    strain = inputs.norm(point.n)['rms']
    p = point.classical()
    k = p.get('a_K', 0.)
    coupling = max(1., p['c_H']*strain/k) if point.model == 'B1' else 1.
    tau = min(3e-15, .01*gate/upper) if upper else 0.
    scale = .01 if tier == 'tight' else 1.
    require(tier in ('ordinary', 'tight'), 'Unknown root tier')
    require(strain > 0 and (upper == 0 or tau*strain/coupling > 0),
            'Cannot form budget', 'precision_insufficient')
    return Budget(upper, tau*scale, strain, k, coupling,
                  tau*strain/coupling*scale, tau*strain/coupling*scale,
                  tau*k*scale, tier, f'G2 NORMALIZATION M1/main N={point.n} output.RMS')


@dataclass(frozen=True)
class Node:
    t: float
    qleft: float
    qright: float
    event: int
    jump: bool


@dataclass(frozen=True)
class Step:
    a: float
    b: float
    intended: float
    interval: int

    @property
    def dt(self):
        return self.b-self.a


def event_output_table(card):
    require(card in ('A', 'B'), 'G3 only admits cards A/B')
    pulses = ([(300., .1, .2)]*5 + [(600., .4, .2)]*5 + [(1000., 1.6, .2)]*5
              if card == 'A' else [(1000., 1.6, .02), (300., .1, .02)]*5)
    phases = [(q, length, kind) for q, lt, ut in pulses
              for q, length, kind in ((q, lt, 'load'), (0., ut, 'rest'))]
    events, raw, t, previous = [], [], 0., 0.
    for q, length, kind in phases:
        events.append((t, previous, q))
        b = t+length
        require(b > t, 'Event time not representable', 'representation_failure')
        raw.append(dict(start=t, end=b, duration=length, q=q, kind=kind))
        t, previous = b, q
    events.append((t, previous, previous))
    nodes = [Node(0., events[0][1], events[0][2], 0, True)]
    for j, phase in enumerate(raw):
        a, b, length = phase['start'], phase['end'], phase['duration']
        local = []
        if phase['kind'] == 'load':
            k = 1
            while k*.01 < length:
                local.append(k*.01)
                k += 1
        else:
            elapsed, width = 0., .01
            while elapsed+width < length:
                elapsed += width
                local.append(elapsed)
                width = min(.5, width*1.25)
        for offset in local:
            nodes.append(Node(a+offset, phase['q'], phase['q'], j, False))
        _, ql, qr = events[j+1]
        nodes.append(Node(b, ql, qr, j+1, True))
    require(all(y.t > x.t for x, y in zip(nodes, nodes[1:])),
            'Output times not strictly increasing', 'representation_failure')
    return dict(card=card, nodes=nodes, events=events, phases=raw,
                loss_side='left; includes t0-', right_side='audit only')


def table_record(table):
    return dict(card=table['card'], nodes=[vars(x) for x in table['nodes']],
                events=table['events'], phases=table['phases'],
                loss_side=table['loss_side'], right_side=table['right_side'])


def step_tables(table, refinements=2):
    coarse = []
    for i, (a, b) in enumerate(zip(table['nodes'], table['nodes'][1:])):
        for t, end, h in integration_steps(a.t, b.t, 0):
            coarse.append(Step(t, end, h, i))
            require(end > t, 'Non-increasing coarse step', 'representation_failure')
    levels = [coarse]
    for refinement in range(refinements):
        fine = []
        for p in levels[-1]:
            half = p.intended/2
            mid = p.a+half
            if p.a < mid < p.b:
                fine += [Step(p.a, mid, half, p.interval), Step(mid, p.b, half, p.interval)]
            else:
                # An adjacent-float remainder already lies below every useful cap.
                require(math.nextafter(p.a, math.inf) == p.b and p.dt <= H0/(2**refinement),
                        'Midpoint not representable', 'representation_failure', step=vars(p))
                fine.append(Step(p.a, p.b, p.dt, p.interval))
        levels.append(fine)
    records = []
    for j, steps in enumerate(levels):
        cap = 2*H0/(2**j)
        max_error, max_excess = (-1., None), (-math.inf, None)
        for k, s in enumerate(steps):
            error = abs(s.dt-s.intended)
            require(0 < s.intended <= cap, 'Intended step exceeds cap',
                    'representation_failure', step=vars(s), cap=cap)
            require(s.dt > 0 and error <= 2*math.ulp(s.b),
                    'Realized step representation failure', 'representation_failure',
                    step=vars(s), error=error)
            location = dict(index=k, interval=s.interval, a=s.a, b=s.b, intended=s.intended)
            if error > max_error[0]:
                max_error = error, location
            if s.dt-cap > max_excess[0]:
                max_excess = s.dt-cap, location
        records.append(dict(level=j, cap=cap, count=len(steps),
                            max_abs_dt_minus_h=max_error,
                            max_dt_minus_cap=max_excess,
                            sha256=digest([vars(s) for s in steps])))
    return levels, records


def integration_steps(a, b, level=1):
    """Shared G3/path step schedule; h0 is the bisection of actual 2*h0 steps."""
    t = a
    while t < b:
        width = min(2*H0, b-t)
        end = b if b-t <= 2*H0 else t+width
        if end <= t:
            raise ValueError('Non-increasing integration step')
        if level == 0:
            yield t, end, width
        else:
            mid = t+width/2
            if t < mid < end:
                yield t, mid, width/2
                yield mid, end, width/2
            elif math.nextafter(t, math.inf) == end and end-t <= H0:
                yield t, end, end-t
            else:
                raise ValueError('Midpoint not representable')
        t = end


def crossing_flags(vp, hr, update):
    return dict(vp='copy' if vp == 'boundary' else vp,
                hr='copy' if hr == 'boundary' and not update else hr, update=bool(update))


class Audit:
    def __init__(self, budget_card, sink=None, deadline=None):
        self.budget = budget_card
        self.sink = sink
        self.deadline = deadline
        self.roots, self.branches, self.sync = 0, {}, 0
        self.root_rows, self.branch_rows = [], []
        self.step_index = -1
        self.sequence = hashlib.sha256()
        self.crossing_sequence = hashlib.sha256()
        self.stops = {}

    def root(self, record):
        self.roots += 1
        require(self.roots <= self.budget.upper, 'Actual root calls exceed U',
                'solver_failure', actual=self.roots, upper=self.budget.upper)
        row = dict(step=self.step_index, **record)
        self.stops[row['kind']+':'+row['stop']] = self.stops.get(row['kind']+':'+row['stop'], 0)+1
        if self.sink:
            self.sink('root', row)
        else:
            self.root_rows.append(row)

    def branch(self, vp, hr, update, **values):
        key = f'{vp}/{hr}/{update}'
        self.branches[key] = self.branches.get(key, 0)+1
        self.sync += int(vp == 'active' and update)
        flags = dict(vp=vp, hr=hr, update=update)
        self.sequence.update(json.dumps(flags, sort_keys=True).encode())
        self.crossing_sequence.update(json.dumps(crossing_flags(vp, hr, update), sort_keys=True).encode())
        row = dict(step=self.step_index, **flags, **values)
        if self.sink:
            self.sink('branch', row)
        else:
            self.branch_rows.append(row)
        if self.deadline and time.monotonic() > self.deadline:
            raise G3Failure('budget_truncation', 'Task exceeded cumulative 12h wall limit')

    def summary(self):
        return dict(actual_root_calls=self.roots, upper=self.budget.upper,
                    branches=self.branches, synchronous_steps=self.sync,
                    branch_sequence_sha256=self.sequence.hexdigest(),
                    crossing_sequence_sha256=self.crossing_sequence.hexdigest(), root_stops=self.stops)


def numpy_threads():
    """Query the loaded numpy OpenBLAS runtime without importing scipy/threadpoolctl."""
    libs = Path(np.__file__).resolve().parent.parent/'numpy.libs'
    found = []
    for path in sorted(libs.glob('*openblas*')):
        library = ctypes.CDLL(str(path))
        for symbol in ('scipy_openblas_get_num_threads64_', 'openblas_get_num_threads64_',
                       'scipy_openblas_get_num_threads', 'openblas_get_num_threads'):
            fn = getattr(library, symbol, None)
            if fn:
                fn.restype = ctypes.c_int
                count = fn()
                require(count == 1, 'Numpy BLAS runtime is not single-threaded')
                found.append(dict(library=path.name, symbol=symbol, threads=count))
                break
    require(bool(found), 'Cannot verify actual numpy BLAS threads')
    return found


def environment():
    platform_info = dict(os=os.name, system=sys.platform, pointer_bits=8*ctypes.sizeof(ctypes.c_void_p),
                         machine=os.environ.get('PROCESSOR_ARCHITECTURE'), cpu_count=os.cpu_count())
    if hasattr(sys, 'getwindowsversion'):
        platform_info['windows_version'] = tuple(sys.getwindowsversion())
    return dict(python=sys.version, executable=sys.executable, platform=platform_info,
                numpy=np.__version__, blas=numpy_threads(),
                threads={k: v for k, v in os.environ.items() if 'THREAD' in k},
                command=[sys.executable, '-B']+sys.argv, pid=os.getpid(), utc=utc())
