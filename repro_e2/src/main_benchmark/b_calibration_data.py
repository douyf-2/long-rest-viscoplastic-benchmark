"""Hash-checked, train-only B calibration inputs and path-relative L2 loss."""
from .g3_common import (ROOT, LOCK_HASH, COLS, NS, Budget, Node, require,
                        sha_bytes, sha_file, sealed_range, unhex)
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
import numpy as np
from . import b_numba as nb

FAMILIES = {'M1/main': ('B1', 'B2', 'B3'),
            'M1/S2/F0': ('B2',), 'M1/S2/Fx': ('B2',)}


class TrainingInputs:
    def __init__(self):
        self.reads = []
        self.dataset = ROOT/'data/main_A1_A2'
        lock = ROOT/'execution_stage3/g2_lock'
        manifest = json.loads((lock/'LOCK_MANIFEST.json').read_bytes())
        self.hashes = manifest['files_sha256']
        payload = ''.join(k+'\t'+v+'\n' for k, v in sorted(self.hashes.items())).encode()
        require(sha_bytes(payload) == LOCK_HASH == manifest['lock_sha256'], 'G2 lock hash')

        def locked(name):
            require(PurePosixPath(name).name == name, 'Unsafe lock payload')
            raw = (lock/name).read_bytes()
            require(sha_bytes(raw) == self.hashes[name], 'Lock payload hash', payload=name)
            return json.loads(raw)

        whitelist = locked('TRAIN_WHITELIST.json')
        self.whitelist = {r['relative_path']: r for r in whitelist['paths']}
        require(len(self.whitelist) == len(whitelist['paths']), 'Duplicate whitelist paths')
        files = {}
        for r in whitelist['paths']:
            p = r['relative_path']
            files[p+'/MANIFEST.json'] = r['manifest_sha256']
            files.update({p+'/'+k: v for k, v in r['files_sha256'].items()})
        payload = ''.join(k+'\t'+v+'\n' for k, v in sorted(files.items())).encode()
        self.whitelist_hash = sha_bytes(payload)
        require(self.whitelist_hash == whitelist['whitelist_sha256'], 'Whitelist subset hash')
        # Rejection index only; never resolve or open any indexed dataset path.
        self.tests = frozenset(r['relative_path'] for r in locked('TEST_LOCK.json')['paths'])
        require(not self.tests.intersection(self.whitelist), 'Train/test overlap')
        self.prefixes = locked('PREFIXES.json')['families']
        self.normalization = locked('NORMALIZATION.json')['families']
        self.lhs = locked('LHS.json')
        self.seals = {}
        for start, end, expected in (
            ('## 0. 预测引用、准入与判定规则', '-----8<----- 第 0 节结束 -----8<-----',
             '85035f94f422993b8e434d2a03b2f5a7ec542561c00b5b905f349f3a186781ac'),
            ('## 1. 协议正文', '-----8<----- 协议节结束 -----8<-----',
             '46857fdd1b8741d936e9bb3094300487d1fa2a42d26534e5d0adaf7ce1b598e7')):
            self.seals[start] = sealed_range(ROOT/'MAIN_PROTOCOL_V1_DRAFT.md', start, end, expected)
        self.seals['A8'] = sealed_range(ROOT/'AMENDMENT_A8_ENGINEERING_TESTS.md',
            '## 0. 修订内容', '-----8<----- 修订 A8 范围结束 -----8<-----',
            'edc76dac2df76105bf2f69176416d5a23088a7e9d7504829ffe0d86a1f31253d')
        self.seals['S2'] = sealed_range(ROOT/'MAIN_SUPPLEMENT_S2_DRAFT.md',
            '## 0. S2 预测、设计、判定与执行依赖', '-----8<----- 补充 S2 范围结束 -----8<-----',
            'bae9bd6dbc8d45412c349beb331e04a57529c6b2bfd3806410c2e5e8102ccc13')
        require(sha_file(ROOT/'MAIN_DESIGN_V0.md') ==
                '2e4345f6f0f3304be1ff6a120356e0d5eeadb06a3a9aa33e58ad0d81d3e21eb0',
                'Training-loss source hash mismatch')
        require(np.__version__ == '2.4.4', 'NumPy must remain 2.4.4')

    def rows(self, family, n, model=None):
        require(family in FAMILIES and n in NS, 'Unsupported B family/N')
        require(model is None or model in FAMILIES[family], 'B model not defined for family')
        rows = self.prefixes[family][str(n)]
        require(len(rows) == n and [r['index'] for r in rows] == list(range(n)), 'Prefix order')
        norm = self.normalization[family][str(n)]
        require([r['relative_path'] for r in rows] ==
                [r['relative_path'] for r in norm['paths']], 'Normalization/prefix mismatch')
        for r, nr in zip(rows, norm['paths']):
            item = self.role(r['relative_path'], family)
            require(r['manifest_sha256'] == item['manifest_sha256'] and
                    nr['truth_sha256'] == item['files_sha256']['truth.npz'], 'Prefix provenance')
        return rows

    def role(self, relative, family):
        require(relative not in self.tests and relative in self.whitelist,
                'Dataset path rejected before opening')
        r = self.whitelist[relative]
        require(r['role'] == 'train' and r['family'] == family and r['material'] == 'M1',
                'Only M1 train paths may be opened')
        parts = PurePosixPath(relative).parts
        require('..' not in parts and not PurePosixPath(relative).is_absolute(), 'Unsafe path')
        return r

    def read(self, relative, family, name):
        r = self.role(relative, family)
        expected = r['manifest_sha256'] if name == 'MANIFEST.json' else r['files_sha256'][name]
        require(PurePosixPath(name).name == name, 'Unsafe file name')
        path = self.dataset/relative/name
        require(path.resolve() == path.absolute(), 'Dataset links are rejected')
        raw = path.read_bytes()
        require(sha_bytes(raw) == expected, 'Dataset SHA256 mismatch', path=relative+'/'+name)
        self.reads.append(dict(path=relative+'/'+name, sha256=expected))
        return raw

    def norm(self, family, n):
        self.rows(family, n)
        g = self.normalization[family][str(n)]
        rms = unhex(g['output']['RMS']['hex'])
        require(math.isfinite(rms) and rms > 0 and unhex(g['output']['offset']['hex']) == 0,
                'Invalid output normalization', 'precision_insufficient')
        return rms

    def starts(self, family, n, model):
        self.rows(family, n, model)
        b = self.lhs['main' if family == 'M1/main' else 'S2']['models'][model]
        require(tuple(b['columns']) == COLS[model], 'LHS columns')
        p = np.asarray(unhex(b['tables'][str(n)]['theta']['hex']))
        require(p.shape == (12, len(COLS[model])) and np.all(np.isfinite(p)) and
                np.all(p > 0), 'Invalid locked starts')
        return np.log(p)

    def load(self, family, relative):
        mf = json.loads(self.read(relative, family, 'MANIFEST.json'))
        require(mf['status'] == 'PASSED' and mf['summary']['use_level'] == 2, 'Truth status/level')
        events = json.loads(self.read(relative, family, 'EVENTS.json'))
        with np.load(io.BytesIO(self.read(relative, family, 'truth.npz')), allow_pickle=False) as z:
            t, ql, qr = (z[k].copy() for k in ('t', 'qL', 'qR'))
            fields = z['state_fields'].tolist()
            require(fields.count('eps_total') == 1, 'Truth output field')
            y = z['left'][:, fields.index('eps_total')].copy()
            event = z['event'].copy()
        for x in (t, ql, qr, y):
            require(x.dtype == np.float64 and x.shape == t.shape and np.all(np.isfinite(x)),
                    'Invalid truth array')
        require(t[0] == 0 and y[0] == 0 and ql[0] == 0 and np.all(np.diff(t) > 0)
                and np.all(ql >= 0) and np.all(qr >= 0), 'Time/input/initial-state domain')
        table = path_table(relative, events, t, ql, qr, event)
        return dict(relative=relative, table=table, arrays=nb.prepare_path(table), target=y,
                    duration=t[-1], nodes=len(t))


def path_table(relative, events, t, ql, qr, event):
    """Use saved float.hex output/event tables, never regenerate or snap times."""
    times = np.asarray([float.fromhex(x) for x in events['output_hex']['t']])
    require(np.array_equal(times, t), 'Saved output time mismatch')
    for key, values in (('qL', ql), ('qR', qr)):
        require(np.array_equal(np.asarray(unhex(events['output_hex'][key])), values),
                'Saved output side mismatch')
    require(np.array_equal(np.asarray(events['event_index']), event), 'Saved event-index mismatch')
    saved_events = [[float.fromhex(x) for x in row] for row in events['event_hex']]
    nodes = [Node(float(a), float(b), float(c), int(e), b != c)
             for a, b, c, e in zip(t, ql, qr, event)]
    bytime = {a: (b, c) for a, b, c in saved_events}
    require(len(bytime) == len(saved_events), 'Duplicate events')
    for node in nodes:
        if node.t in bytime:
            require((node.qleft, node.qright) == bytime[node.t], 'Event sides mismatch')
        else:
            require(not node.jump, 'Unregistered jump')
    require(set(bytime).issubset(set(times)), 'Missing event output')
    return dict(card=relative, nodes=nodes, events=saved_events, phases=events['phases'],
                loss_side='left; includes t0-', right_side='audit only')


def root_budget(model, theta, rms, duration, nodes, gate=1e-4):
    """Conservative finest-step bound; current-parameter HR coupling, §7.1."""
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        physical = np.exp(theta)
    require(np.all(np.isfinite(physical)) and np.all(physical > 0),
            'Invalid log parameters in root budget', 'nonfinite')
    p = dict(zip(COLS[model], physical))
    upper = (3 if model == 'B1' else 1 if model == 'B2' else 0)*(
        math.ceil(duration/(1.25e-4))+8*nodes)
    k = float(p.get('a_K', 0.))
    coupling = max(1., float(p['c_H'])*rms/k) if model == 'B1' else 1.
    tau = min(3e-15, .01*gate/upper) if upper else 0.
    require(math.isfinite(coupling) and (not upper or tau*rms/coupling > 0),
            'Unrepresentable root budget', 'precision_insufficient')
    return Budget(upper, tau, rms, k, coupling, tau*rms/coupling,
                  tau*rms/coupling, tau*k, 'ordinary', 'current-N locked training RMS')


def path_loss(left, jacobian, target, rms):
    # Path-relative L2: MAIN_DESIGN_V0:236 and MAIN_PROTOCOL_V1:124,187.
    residual = (left-target)/rms
    target_norm = np.linalg.norm(target/rms)
    require(target_norm > 0, 'Zero training output norm', 'domain_failure')
    error_norm = np.linalg.norm(residual)
    if error_norm == 0:
        return 0., np.zeros(jacobian.shape[1])
    return error_norm/target_norm, residual @ (jacobian/rms)/(error_norm*target_norm)


class Objective:
    def __init__(self, inputs, family, n, model, paths=None, deadline=None, path_workers=1,rest_exact=True):
        self.inputs, self.family, self.n, self.model = inputs, family, n, model
        inputs.rows(family, n, model)
        self.rms = inputs.norm(family, n)
        self.paths = paths if paths is not None else [inputs.load(family, r['relative_path'])
                                                     for r in inputs.rows(family, n)]
        self.deadline = deadline
        self.rest_exact = rest_exact
        self.last_audit = []
        require(isinstance(path_workers, int) and path_workers >= 1, 'Invalid path workers')
        if path_workers > 1:
            from .b_path_parallel import concurrency
            concurrency(1,path_workers)
        self.path_workers = path_workers
        self.pool = (ThreadPoolExecutor(max_workers=path_workers, thread_name_prefix='B-path')
                     if path_workers > 1 else None)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def _path(self, theta, path):
        import time
        require(self.deadline is None or time.monotonic() < self.deadline,
                '12h per-start valve', 'budget_truncation')
        b = root_budget(self.model, theta, self.rms, path['duration'], path['nodes'])
        result = nb.simulate(self.model, theta, path['arrays'], b,rest_exact=self.rest_exact)
        require(result['root_audit'][:, :6].sum() <= b.upper, 'Root-call budget exceeded')
        loss, gradient = path_loss(result['left'], result['jacobian'], path['target'], self.rms)
        audit = dict(path=path['relative'], budget=vars(b), root_kinds=['p','r','K'],
                     root_columns=result['root_columns'], roots=result['root_audit'].tolist(),
                     rest_exact=self.rest_exact,rest_intervals=result['rest_intervals'],
                     rest_fallback_intervals=result['rest_fallback_intervals'])
        return loss, gradient, audit

    def __call__(self, theta):
        import time
        losses, gradients, self.last_audit = [], [], []
        # Copy shared coordinates once; workers only read input arrays. map yields
        # in fixed input order regardless of completion order. Reduction unchanged.
        theta = np.asarray(theta, dtype=np.float64).copy()
        if self.pool is None:
            rows = (self._path(theta, path) for path in self.paths)
        else:
            rows = self.pool.map(lambda path: self._path(theta, path), self.paths)
        for loss, gradient, audit in rows:
            losses.append(loss)
            gradients.append(gradient)
            self.last_audit.append(audit)
        require(self.deadline is None or time.monotonic() < self.deadline,
                '12h per-start valve', 'budget_truncation')
        return math.fsum(losses)/len(losses), np.array([
            math.fsum(g[i] for g in gradients)/len(gradients) for i in range(len(theta))])
