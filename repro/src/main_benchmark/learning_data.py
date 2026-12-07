"""G2-bound learning inputs; validation is accessible only for MC2/MC3."""
from .b_calibration_data import TrainingInputs, path_table
from .g3_common import ROOT, NS, require, sha_bytes, sha_file, PARAM_HASH, sealed_range, Node
import io
import json
import math
from pathlib import PurePosixPath
import sys
import threading
import numpy as np

_ACCESS = threading.local()


def _dataset_guard(event,args):
    if event != 'open' or not isinstance(args[0],(str,bytes)):
        return
    from pathlib import Path
    p = Path(args[0]).absolute()
    base = ROOT/'data'
    if p.is_relative_to(base):
        require(getattr(_ACCESS,'allowed',None) == p,
                'Dataset open outside hash-checked learning reader rejected')


sys.addaudithook(_dataset_guard)

MODELS = {'M1/main': ('GRU', 'window', 'RNO', 'e2'),
          'M1/S2/F0': ('GRU', 'RNO', 'e2'),
          'M1/S2/Fx': ('GRU', 'RNO', 'e2'),
          'M3/main': ('GRU', 'RNO')}


class LearningInputs(TrainingInputs):
    def __init__(self):
        super().__init__()
        require(sha_file(ROOT/'m1/params_d12hr_55C.json') == PARAM_HASH,'Parameter card hash')
        raw = (ROOT/'execution_stage3/g2_lock/MC2_CANDIDATES.json').read_bytes()
        require(sha_bytes(raw) == self.hashes['MC2_CANDIDATES.json'], 'MC2 hash')
        self.candidates = json.loads(raw)
        for name, start, end, expected in (
            ('AMENDMENT_A9_PATH_PARALLEL.md', '## 0. 修订内容',
             '-----8<----- 修订 A9 范围结束 -----8<-----',
             'a2e4dd6dc92d7b9a98ceba263bfb01fb41663ecf0b758094d534eeccb1a98422'),
            ('AMENDMENT_A7_M3_WALK_GRID.md', '## 0. 修订内容',
             '-----8<----- 修订 A7 范围结束 -----8<-----',
             'f47526518be8d56d03434467a73e7d107fcad4f5d14001c6a7cd46325d4e7b4a'),
            ('M3_PROTOCOL_V1_DRAFT.md', '## 1. 协议正文',
             '-----8<----- 协议节结束 -----8<-----',
             'edae82ef7fc62ed7dcc3e096420d25202535cf1c7bd244ff4e3b143649568a38'),
            ('M3_PROTOCOL_V1_DRAFT.md', '## 0. 预测、核验门与判定规则',
             '-----8<----- 第 0 节结束 -----8<-----',
             '1c75df968e9f329e84b653e028009e818fc71d5375072fdb3ffa4bfb8d4626d6')):
            self.seals[name+':'+start] = sealed_range(ROOT/name, start, end, expected)

    def role(self, relative, family, purpose='train'):
        require(relative not in self.tests and relative in self.whitelist,
                'Dataset path rejected before opening')
        r = self.whitelist[relative]
        parts = PurePosixPath(relative).parts
        require('..' not in parts and not PurePosixPath(relative).is_absolute()
                and r['family'] == family and family in MODELS, 'Unsafe family/path')
        require((r['role'] == 'train' and purpose in ('train', 'timing', 'normalization'))
                or (r['role'] == 'validation' and purpose in ('mc2', 'mc3')),
                'Role/purpose rejected before opening')
        return r

    def rows(self, family, n, model=None):
        require(family in MODELS and n in NS, 'Unsupported learning family/N')
        require(model is None or model in MODELS[family], 'Model not admitted')
        rows = self.prefixes[family][str(n)]
        norm = self.normalization[family][str(n)]
        require(len(rows) == n and [r['index'] for r in rows] == list(range(n)), 'Prefix order')
        require([r['relative_path'] for r in rows] ==
                [r['relative_path'] for r in norm['paths']], 'Normalization/prefix mismatch')
        for r, nr in zip(rows, norm['paths']):
            item = self.role(r['relative_path'], family)
            require(r['manifest_sha256'] == item['manifest_sha256'] and
                    nr['truth_sha256'] == item['files_sha256']['truth.npz'], 'Prefix hash')
        return rows

    def validation_rows(self, family, purpose):
        rows = sorted((r for r in self.whitelist.values()
                       if r['family'] == family and r['role'] == 'validation'),
                      key=lambda r: r['relative_path'])
        require(len(rows) == 8, 'Exactly eight validation paths required')
        for r in rows:
            self.role(r['relative_path'], family, purpose)
        return rows

    def read(self, relative, family, name, purpose='train'):
        r = self.role(relative, family, purpose)
        require(PurePosixPath(name).name == name, 'Unsafe filename')
        expected = r['manifest_sha256'] if name == 'MANIFEST.json' else r['files_sha256'][name]
        path = self.dataset/relative/name
        require(path.resolve() == path.absolute(), 'Dataset links rejected')
        _ACCESS.allowed = path.absolute()
        try:
            raw = path.read_bytes()
        finally:
            _ACCESS.allowed = None
        require(sha_bytes(raw) == expected, 'Dataset hash mismatch')
        self.reads.append(dict(path=relative+'/'+name, sha256=expected,
                               role=r['role'], purpose=purpose))
        return raw

    def norm(self, family, n):
        self.rows(family, n)
        g = self.normalization[family][str(n)]
        result = dict(q_mean=float.fromhex(g['input']['mean']['hex']),
                      q_std=float.fromhex(g['input']['std']['hex']),
                      dt_mean=float.fromhex(g['log10_dt']['mean']['hex']),
                      dt_std=float.fromhex(g['log10_dt']['std']['hex']),
                      rms=float.fromhex(g['output']['RMS']['hex']))
        require(all(math.isfinite(x) for x in result.values()) and result['rms'] > 0,
                'Invalid normalization')
        # Constant features are centered to exact zero, with no epsilon.
        require(result['q_std'] >= 0 and result['dt_std'] >= 0, 'Invalid std')
        return result

    def configs(self, model):
        key = 'GRU/window' if model in ('GRU', 'window') else 'e2_stage2' if model == 'e2' else model
        table = self.candidates['tables'][key]
        require(table['count'] == 12 and [r['id'] for r in table['rows']] ==
                [f'{i:02d}' for i in range(1, 13)], 'Locked candidate order/count')
        return [dict(r) for r in table['rows']]

    def load(self, family, relative, purpose='train'):
        mf = json.loads(self.read(relative, family, 'MANIFEST.json', purpose))
        require(mf['status'] == 'PASSED', 'Truth path not passed')
        keys = self.normalization[family]['64']['paths'][0]['keys']
        with np.load(io.BytesIO(self.read(relative, family, 'truth.npz', purpose)),
                     allow_pickle=False) as z:
            t = z[keys['time']].copy()
            x = z[keys['input']].copy()
            if 'fields' in keys:
                fields = z[keys['fields']].tolist()
                require(fields[keys['output_column']] == keys['output_field'], 'Output mapping')
                y = z[keys['output']][:, keys['output_column']].copy()
            else:
                y = z[keys['output']].copy()
            if family.startswith('M1/'):
                xr, event = z['qR'].copy(), z['event'].copy()
            else:
                xr = x.copy()
        require(all(a.dtype == np.float64 and a.shape == t.shape and
                    np.all(np.isfinite(a)) for a in (t, x, xr, y)), 'Invalid path arrays')
        require(t[0] == y[0] == x[0] == 0 and np.all(np.diff(t) > 0), 'Path initial/time domain')
        if family.startswith('M1/'):
            ev = json.loads(self.read(relative, family, 'EVENTS.json', purpose))
            table = path_table(relative, ev, t, x, xr, event)
        else:
            require(len(t) == 101, 'A7: only 101 native random-walk nodes')
            table = dict(card=relative, nodes=[Node(float(a),float(b),float(b),i,False)
                         for i,(a,b) in enumerate(zip(t,x))])
        require(np.linalg.norm(y) > 0, 'Zero training output norm', 'domain_failure')
        return dict(relative=relative, role=self.whitelist[relative]['role'], family=family,
                    t=t, x=x, xr=xr, target=y, table=table, nodes=len(t), duration=float(t[-1]))


def standardize(x, mean, std):
    return (x-mean)/std if std else np.zeros_like(x)


def features(path, norm):
    dt = np.diff(path['t'])
    start = standardize(path['xr'][:-1], norm['q_mean'], norm['q_std'])
    end = standardize(path['x'][1:], norm['q_mean'], norm['q_std'])
    ld = standardize(np.log10(dt), norm['dt_mean'], norm['dt_std'])
    return np.column_stack((start,end,ld)), dt
