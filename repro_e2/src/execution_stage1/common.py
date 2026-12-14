"""Shared execution bookkeeping; standard library + numpy only."""
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '1'
import numpy as np
from execution_stage1.check_seals import verify

ROOT = Path(__file__).resolve().parents[1]
G = 1e-4


class GateFailure(RuntimeError):
    def __init__(self, message, category='protocol-level'):
        super().__init__(message)
        self.category = category


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + '\n', encoding='utf-8')


def csv_write(path, rows):
    if not rows:
        rows = [{'status': 'not executed'}]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def bit_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def rel(a, b):
    den = float(np.linalg.norm(b))
    if den == 0:
        return 0.0 if np.array_equal(a, b) else float('inf')
    return float(np.linalg.norm(np.asarray(a)-b) / den)


def convergence(diffs, gate=G):
    orders = []
    for a, b in zip(diffs, diffs[1:]):
        if a > 0 and b > 0 and not (a <= gate and b <= gate):
            orders.append(float(np.log2(a/b)))
    if orders:
        p = min(orders)
        ef = diffs[-1]/(2**p-1) if p > 0 else float('inf')
        eu = diffs[-1]/(1-2**(-p)) if p > 0 else float('inf')
        ok = p >= .9 and ef <= gate
    else:
        p = None
        ef = eu = diffs[-1]
        ok = diffs[-2] <= gate and diffs[-1] <= gate
    return dict(diffs=diffs, orders=orders, p_min=p, finest_estimate=ef,
                use_estimate=eu, passed=ok, empirical=p is None)


def geometric(start, end):
    """One-time local geometric grid, with exact stored end."""
    vals, local, step = [], 0.0, .01
    while local + step < end-start:
        local += step
        vals.append(start+local)
        step = min(.5, step*1.25)
    vals.append(end)
    if not all(b > a for a, b in zip([start]+vals[:-1], vals)):
        raise GateFailure('float64节点表示失败')
    return vals


def linear_grid(knots, pieces=20, output_step=None):
    times, eps = [float(knots[0][0])], [float(knots[0][1])]
    for (a, x), (b, y) in zip(knots, knots[1:]):
        n = pieces if output_step is None else int(np.ceil((b-a)/output_step))
        for k in range(1, n+1):
            times.append(b if k == n else a+(b-a)*k/n)
            eps.append(y if k == n else x+(y-x)*k/n)
    if not np.all(np.diff(times) > 0):
        raise GateFailure('float64节点表示失败')
    return np.array(times), np.array(eps)


class Run:
    def __init__(self, material, protocol, source_files, parameter, run_material=None):
        self.wall, self.cpu = time.perf_counter(), time.process_time()
        seals = verify()
        if not all(x['passed'] for x in seals):
            raise GateFailure('封存哈希不一致，停止全部执行')
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        self.path = ROOT/(run_material or material)/'runs'/stamp
        self.path.mkdir(parents=True, exist_ok=False)
        self.active = 'preflight'
        self.gates = {}
        code = sorted(set(source_files + list((ROOT/'execution_stage1').glob('*.py'))))
        self.manifest = dict(material=material, protocol=protocol, seals=seals,
                             code_sha256={str(p.relative_to(ROOT)):sha(p) for p in code},
                             parameter_card=str(parameter.relative_to(ROOT)),
                             parameter_sha256=sha(parameter),
                             parameters=json.loads(parameter.read_text(encoding='utf-8')),
                             command=[sys.executable, '-B']+sys.argv,
                             python=platform.python_version(), numpy=np.__version__,
                             threads=1, thread_environment={k:os.environ[k] for k in os.environ if k.endswith('NUM_THREADS')},
                             numpy_runtime_config=str(np.__config__.CONFIG),
                             start_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                             gates=self.gates, status='RUNNING',
                             run_location_reason='本轮按AGENTS.md置m1/runs' if run_material == 'm1' else '材料目录')
        write_json(self.path/'MANIFEST.json', self.manifest)
        write_json(self.path/'SEAL_CHECK.json', seals)
        self.log('开始；协议与代码指纹已记录')

    def log(self, text):
        msg = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')+' '+text
        print(msg, flush=True)
        with (self.path/'RUN.log').open('a', encoding='utf-8') as f:
            f.write(msg+'\n')

    def gate(self, name, rows, passed=True):
        csv_write(self.path/(name+'.csv'), rows)
        self.gates[name] = dict(passed=bool(passed), rows=len(rows))
        write_json(self.path/'MANIFEST.json', self.manifest)
        self.log(name+(' 通过' if passed else ' 失败'))
        if not passed:
            raise GateFailure(name+'未满足封存门；当前细化/精度预算不足')

    def finish(self, error=None):
        self.manifest.update(end_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                             wall_seconds=time.perf_counter()-self.wall,
                             cpu_seconds=time.process_time()-self.cpu,
                             status='FAILED' if error else 'PASSED')
        if error:
            category = getattr(error, 'category', 'software-defect')
            self.manifest.update(failed_at=self.active, category=category, error=str(error))
            (self.path/'DIAGNOSIS_ZH.md').write_text(
                '# 失败诊断\n\n分类：'+category+'。\n\n停止于 '+self.active+'：'+str(error)+
                '\n\n协议、阈值和失败产物保留；未生成主数据，未训练/标定。\n\n```text\n'+
                traceback.format_exc()+'\n```\n', encoding='utf-8')
        write_json(self.path/'MANIFEST.json', self.manifest)
        lines=['# 核验报告', '', '状态：'+self.manifest['status']+'。', '',
               '| 门 | 结果 |', '|---|---|']
        lines += ['| '+k+' | '+('通过' if v['passed'] else '失败')+' |' for k,v in self.gates.items()]
        if error:
            lines += ['', '停止于 '+self.active+'：'+str(error)+'。分类：'+self.manifest['category']+'。']
        lines += ['', '关键数字见逐门CSV；完整指纹、命令、版本及耗时见MANIFEST。',
                  '本轮无学习/基线误差、训练、标定、安装、下载或GPU。']
        (self.path/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        if error:
            target=self.path.with_name(self.path.name+'_FAILED')
            self.path.rename(target)
            self.path=target
        print(str(self.path), flush=True)

