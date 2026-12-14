"""One locked A6 path. Scientific files are hashed as written, never reopened."""

import csv
import io
import inspect
import json
import os
from pathlib import Path
import textwrap
import time
import traceback

from execution_stage4.study2_run.common import command, digest, sha
from execution_stage4.study2 import parameter_card as entry
from execution_stage4.study2_run import x2_solvers
import generate_datasets as a6
import numpy as np

CODE = (
    'execution_stage4/study2_run/truth_path.py',
    'execution_stage4/study2_run/x2_solvers.py',
    'execution_stage4/study2_run/handoff.py', 'execution_stage4/study2_run/attempts.py',
    'execution_stage4/study2/parameter_card.py', 'generate_datasets.py',
    'execution_stage1/common.py', 'execution_stage1/m1_continuous_reference.py',
    'm1/m1_model.py', 'm1s/m1s_adapter.py', 'm1s/m1s_reference.py',
    'm1s/a2_gates.py', 'm1s/a3_solvers.py',
)


class NumericalPathFailure(a6.old.SolverFailure):
    """Known invalid numerical trajectory, recorded as an absent test path."""


def failure_category(exc):
    if isinstance(exc, a6.old.SolverFailure):
        return 'numerical-solver-failure'
    if isinstance(exc, a6.GateFailure):
        return exc.category
    return 'software-defect'


def install_numeric_types(scope):
    # Compile the pinned methods with typed raises at their exact sites.
    # This leaves the original Study 1 files and all numerical operations intact.
    adapter = a6.Adapter
    step = inspect.getsource(adapter.step)
    step = textwrap.dedent(step)
    for message in ('S3 nonfinite state', 'S3 state domain violation'):
        old = f"raise RuntimeError('{message}')"
        if step.count(old) != 1:
            raise ValueError('M1-S 数值异常绑定位置已变化')
        step = step.replace(old, f"raise NumericalPathFailure('{message}')", 1)
    namespace = dict(adapter.step.__globals__, NumericalPathFailure=NumericalPathFailure)
    line = inspect.getsourcelines(adapter.step)[1]
    exec(compile('\n' * (line-1) + step, inspect.getsourcefile(adapter), 'exec'), namespace)
    scope['Adapter'] = type('Study2Adapter', (adapter,), {'step': namespace['step']})
    source = inspect.getsource(a6.integrate)
    for message in ('非有限数值', '总应变组成不一致'):
        old = f"raise GateFailure('{message}')"
        if source.count(old) != 1:
            raise ValueError('A6 数值异常绑定位置已变化')
        source = source.replace(old, f"raise NumericalPathFailure('{message}')", 1)
    scope['NumericalPathFailure'] = NumericalPathFailure
    line = inspect.getsourcelines(a6.integrate)[1]
    exec(compile('\n' * (line-1) + source, a6.__file__, 'exec'), scope)


class Files:
    def __init__(self):
        self.hashes = {}
        self.failed = []

    def write(self, path, data):
        path = Path(path)
        temp = path.with_name(f'.{path.name}.tmp')
        with temp.open('wb') as stream:
            stream.write(data)
        os.replace(temp, path)
        self.hashes[path.name] = sha(data)

    def json(self, path, records):
        raw = json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        self.write(path, raw.replace('\n', os.linesep).encode('utf-8'))

    def csv(self, path, rows):
        rows = rows or [{'status': 'not executed'}]
        keys = list(dict.fromkeys(key for row in rows for key in row))
        out = io.StringIO(newline='')
        writer = csv.DictWriter(out, keys)
        writer.writeheader()
        writer.writerows(rows)
        if path.name in ('ACCURACY.csv', 'SENSITIVITY.csv'):
            # As in A6, return the CSV representation, including absent columns.
            out.seek(0)
            self.failed.extend(dict(file=path.name, **row) for row in csv.DictReader(out)
                               if row.get('passed') == 'False')
        self.write(path, out.getvalue().encode('utf-8-sig'))

    def savez(self, path, **arrays):
        with io.BytesIO() as stream:
            np.savez(stream, **arrays)
            with stream.getbuffer() as data:
                self.write(path, data)


def designated_for(row, events, grid):
    # A6 applies the y0 precision gates at the rest used to evaluate a
    # prediction. R3 uses the first rest on card A at UT=200 (Study 2 §0.5).
    # The all-rest descriptive t* tables still use the original A6 reduction.
    if row['group'] == 'cardA' and row['spec']['metadata']['UT'] == 200.:
        spec = dict(row['spec'], key='main/axis_UT/11')
        return a6.designated_starts(spec, events, grid)
    return a6.designated_starts(row['spec'], events, grid)


def generate_locked_path(row, parameter_card, out, *, geometry_sha256, code_sha256):
    spec = row['spec']
    if digest(spec) != row['spec_sha256'] or digest(row['events']) != row['event_sha256']:
        raise ValueError('锁定路径规格或事件哈希不符')
    events = a6.event_table(spec['phases'])
    grid = a6.output_table(events, spec['phases'])
    if digest(events) != row['event_sha256'] or len(grid['t']) != row['nodes']:
        raise ValueError('A6 输出网格与锁定几何不符')
    card = entry.ParameterCard.load(parameter_card)
    files = Files()
    out.mkdir(parents=True, exist_ok=False)
    start, cpu = time.monotonic(), time.process_time()
    gate_spec = designated_for(row, events, grid)
    manifest = dict(status='RUNNING', card_sha256=card.sha256, parameter_card=card.manifest(),
                    key=spec['key'], spec=dict(spec, y0_designated_starts=gate_spec),
                    spec_sha256=row['spec_sha256'], event_sha256=row['event_sha256'],
                    geometry_lock_sha256=geometry_sha256, code_sha256=code_sha256,
                    gate=1e-4, time_error_min=None, sample=False, use_level=2,
                    command=command(), start_utc=a6.utc())
    files.json(out / 'MANIFEST.json', manifest)
    truth = entry.truth_engine(card)
    scope = truth.__globals__
    # Isolated helpers retain A6's equations, stepping, tolerances and float
    # serialization. We replace only sinks and the Study 2 rest designation.
    try:
        with x2_solvers.SolverLog(out / x2_solvers.COMPRESSED, files.hashes) as log:
            def dump(path, value):
                if path.name == x2_solvers.LEGACY:
                    log.finish_level(value[-1])
                else:
                    files.json(path, value)

            scope.update(dump=dump, csv_write=files.csv, np=NumpySink(files),
                         designated_starts=lambda *args: gate_spec)
            install_numeric_types(scope)
            adapter = scope['Adapter']

            class StreamingAdapter(adapter):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    log.attach(self.stats['solvers'])

            scope['Adapter'] = StreamingAdapter
            manifest['summary'] = truth(spec, out, 1e-4, None, False, card.values)
        manifest['status'] = 'PASSED'
    except Exception as exc:
        manifest.update(status='FAILED', error=str(exc), category=failure_category(exc),
                        failed_checks=files.failed, exception={
                            'type': type(exc).__name__, 'error': str(exc),
                            'traceback': traceback.format_exc(),
                        })
    hashes = {name: value for name, value in files.hashes.items() if name != 'MANIFEST.json'}
    if manifest['status'] == 'PASSED' and not x2_solvers.valid_files(hashes):
        raise ValueError('缺失 A6 计划文件')
    manifest.update(files_sha256=hashes, end_utc=a6.utc(),
                    wall_seconds=time.monotonic()-start, cpu_seconds=time.process_time()-cpu)
    files.json(out / 'MANIFEST.json', manifest)
    return dict(manifest, manifest_sha256=files.hashes['MANIFEST.json'])


class NumpySink:
    def __init__(self, files):
        self.savez = files.savez

    def __getattr__(self, name):
        return getattr(np, name)
