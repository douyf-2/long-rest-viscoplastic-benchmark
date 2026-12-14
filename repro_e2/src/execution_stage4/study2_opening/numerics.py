"""Study 2's path and checkpoint adapters for the V2 numerical kernels."""
from contextlib import contextmanager
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from execution_stage3.opening_v2 import control, kernels, precision, references
from execution_stage3.opening_v2.runtime import Runtime, same
from execution_stage4.study2 import b2_blocks
from execution_stage4.study2.parameter_card import ParameterCard
from execution_stage4.study2_run.common import ROOT, CARDS
from .rules import SAT, U, NS


MODELS = ('GRU', 'RNO', 'e2')
VARIANTS = ('M_rno025', 'M_bhalf', 'M_btight', 'M_e2refine', 'M_e2tight',
            'T_L3', 'T_tight', 'JOINT')
TRUTH_VARIANTS = ('T_L3', 'T_tight', 'JOINT')
MODEL_VARIANTS = {'GRU': (), 'RNO': ('M_rno025',), 'B2': ('M_bhalf', 'M_btight', 'JOINT'),
                  'e2': ('M_e2refine', 'M_e2tight', 'JOINT')}
UNITS_A = tuple(('main', m, n, s) for m in MODELS for n in NS for s in range(5))
UNITS_A += tuple(('main', 'B2', n, None) for n in NS)
UNITS_A += tuple((f, m, n, s) for f in ('F0', 'Fx') for m in MODELS[:2] for n in NS for s in range(20, 25))
UNITS_B = tuple((f, m, n, s) for f in ('F0_B', 'Fx_B', 'Fx_A') for m in MODELS[:2]
                for n in NS for s in range(30, 35))
UNITS_B += tuple(('F0_B', 'B2', n, None) for n in NS)
STUDY1_FILES = Path(__file__).with_name('STUDY1_FILES.json')


def verify_study1_file(root, path, reads, pins):
    if not path.is_relative_to(root) or '..' in path.parts:
        raise ValueError('研究一输入越出指定根')
    name = path.relative_to(root).as_posix()
    if name not in pins:
        raise ValueError('研究一输入未登记：'+name)
    expected = pins[name]
    if expected is None:
        if path.exists() or path.is_symlink():
            raise ValueError('研究一可选快照与原机不符')
        return
    reads.verify(path, '研究一已登记输入', expected)


def in_decision(card, family, model, ut):
    if model == 'B2' or card == 'A' and family == 'main' and model == 'GRU':
        return ut in SAT[card]
    if card == 'A' and family == 'main':
        return ut == 200
    return ut in U[card]


def in_forward(card, family, model, ut):
    return card == 'B' and model != 'B2' or in_decision(card, family, model, ut)


def check_shape(theta, model):
    from main_benchmark.g3_common import COLS
    from main_benchmark.learning_models import COUNTS

    count = len(COLS[model]) if model == 'B2' else COUNTS[model]
    if theta.dtype != np.float64 or theta.shape != (count,) or not np.isfinite(theta).all():
        raise ValueError('检查点参数形状或类型不符')


def norm_ok(norm):
    if (set(norm) != {'q_mean', 'q_std', 'dt_mean', 'dt_std', 'rms'}
            or not all(math.isfinite(v) for v in norm.values()) or norm['rms'] <= 0
            or min(norm['q_std'], norm['dt_std']) < 0):
        raise ValueError('检查点归一化不符')
    return norm


class Kernels(Runtime):
    """Use V2's spectra bindings and dispatch on Study 2 specs, with no V2 M3 registry."""
    def __init__(self, state, blocked):
        self.state, self.blocked = state, blocked
        self.f = references.load('execution_stage3/opening/test_forward.py')
        self.s = references.load('execution_stage3/opening/spectra.py')
        self.ms = references.clone(self.s.MS)
        self.f.MS = self.s.MS = self.ms
        self.s.replay_e2_states = self.replay_e2
        self.f.kernel_options = self.options
        self.original_kernel = self.f.run_kernel
        self.f.run_kernel = self.run_kernel
        self.modules = self.f.Modules()

    def run_kernel(self, cell, card, variant, modules, inputs, tables=None):
        model = cell['model']
        options = self.options(model, variant)
        if model == 'e2':
            return kernels.e2_level(cell['theta'], card, cell['norm'],
                                    options['e2_k'], root_tier=options['root_tier'])[0]
        if model == 'B2':
            budget = kernels.d.b_budget(cell, inputs, self.root_count(card, options['half']), options['tier'])
            if self.blocked:
                result = b2_blocks.evaluate_b2(cell['theta'], card['table'], budget, options['half'])
            else:
                arrays = kernels.b_flat(card['table'], options['half'])
                result = kernels.d.evaluate_b('B2', cell['theta'], arrays, budget)
            if result['root_audit'][:, :6].sum() > budget.upper:
                raise ValueError('B root-call budget exceeded')
            return result['left']
        return self.original_kernel(cell, card, variant, modules, inputs, tables)

    def root_count(self, card, r):
        return (math.ceil(card['duration']/self.f.FINEST_STEP)+8*card['nodes'])*2**max(0, r-2)

    def forward(self, cell, card, variant, rms):
        y, status, reason, _ = self.f.forward_path(cell, card, variant, self.modules, rms)
        return y, status, reason

    def spectral(self, cell, spec, variant):
        model = cell['model']
        try:
            table = self.ms.card_table(spec['phases'])
            unit = self.spectrum(model, cell['theta'], cell['norm'], table, 'first', variant)
            value = (next(item for item in unit['per_dt'] if item['label'] == '0.5')
                     if model == 'GRU' else unit['formal'])
            return dict(status=value['status'], tau_slow=value['tau_slow'],
                        tau_decay=value['tau_decay'], rest=unit['rest'])
        except (self.s.G3Failure, ValueError, OverflowError, FloatingPointError) as exc:
            return dict(status=self.s.failure_category(exc), tau_slow=None, tau_decay=None)


class Cells:
    def __init__(self, card, kernel, reads, old_root, new_lock=None, train=None):
        self.card, self.kernel, self.reads = card, kernel, reads
        self.old_root, self.train = old_root, train
        self.cache = {}
        if card == 'A':
            self.pins = reads.json(STUDY1_FILES, '研究一逐文件 SHA256 清单')['files']
            self.old = kernel.f.GD.SuppInputs(())
            reads.read(ROOT/'execution_stage3/g2_lock/NORMALIZATION.json', '卡 A 归一化锁',
                       self.old.hashes['NORMALIZATION.json'])
        else:
            self.training_binding = new_lock['binding']
            self.lock = {(r['job']['family'], r['job']['model'], r['job']['N'], r['job']['seed']): r
                         for r in new_lock['learning']}
            self.lock.update({(r['family'], 'B2', r['N'], None): r for r in new_lock['B2']})
            if self.lock.keys() != set(UNITS_B):
                raise ValueError('卡 B 检查点锁单元集合不符')

    def load(self, unit):
        if unit not in self.cache:
            self.cache[unit] = self.study1(unit) if self.card == 'A' else self.study2(unit)
            row = self.cache[unit]
            if row['status'] == 'OK':
                check_shape(row['theta'], unit[1])
        return self.cache[unit]

    def study1(self, unit):
        f = self.kernel.f
        family, model, n, seed = unit
        data = f.FAMILY_DATA[family]
        if model == 'B2':
            filename, expected = f.B_SOURCES[data]
            groups = f.decode(self.reads.json(self.old_root/filename, 'V2 B2 选定检查点', expected))['groups']
            row = f.b_cell_from_record(family, model, n, groups[str((data, model, n))])
            return dict(row, norm=dict(rms=f._Rms(self.old).norm(data, n)), family=data)
        run, pattern = f.TASKS[family, model]
        run = self.old_root/run.relative_to(ROOT)
        retrieve = self.old_root/'m1/retrieved_checkpoints'/run.name

        statuses = []

        def read(task, **kwargs):
            result = task/'RESULT.json'
            journal = task/'checkpoints/JOURNAL.jsonl'
            for file in (result, task/'checkpoints/MANIFEST.json', journal):
                verify_study1_file(self.old_root, file, self.reads, self.pins)
            state = json.loads(result.read_bytes())['state']
            statuses.append(state['status'])
            rows = [json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines() if line.strip()]
            checkpoint_rows = [rows[-1], *(r for r in rows if r['epoch'] == state['best_epoch']
                                and r['event'] in ('epoch', 'epoch0'))]
            local = task/'checkpoints'
            remote = retrieve/task.name/'checkpoints'
            location = remote if (remote/checkpoint_rows[0]['file']).relative_to(self.old_root).as_posix() in self.pins else local
            for item in checkpoint_rows:
                verify_study1_file(self.old_root, location/item['file'], self.reads, self.pins)
            return f.GD.read_checkpoint(task, **dict(kwargs, npz_dir=retrieve if location == remote else None))

        task = run/pattern.format(n=n, s=seed)
        if not task.is_dir():
            verify_study1_file(self.old_root, task.with_name(task.name+'_FAILED')/'RESULT.json',
                               self.reads, self.pins)
        row = f.learning_cell(family, model, n, seed, self.old,
                              tasks={(family, model): (run, pattern)}, read=read,
                              retrieved=retrieve if retrieve.is_dir() else None)
        if row['status'] != 'OK':
            task = run/(pattern.format(n=n, s=seed)+'_FAILED')/'RESULT.json'
            statuses.append(self.reads.json(task, 'V2 失败训练终态')['state']['status'])
        row['training_status'] = statuses[0]
        if statuses[0] == 'budget_truncation':
            row['status'] = 'budget_truncation'
        return row

    def study2(self, unit):
        family, model, n, seed = unit
        record = self.lock[unit]
        checkpoint = record['checkpoint']
        count = record['valid_starts'] if model == 'B2' else None
        row = dict(family=family, model=model, N=n, seed=seed, valid_starts=count,
                   start=record.get('start'), training_status=record['status'], training_label=record.get('label'))
        if model == 'B2':
            if count == 0 and record['status'] == 'no_valid_start' and checkpoint is None:
                return dict(row, status='no_valid_start')
            if type(count) is not int or not 1 <= count <= 12 or record['status'] != 'selected' or checkpoint is None:
                raise ValueError('B2 检查点锁与选定起点不符')
            record = next(start for start in record['starts'] if start['start'] == row['start'])
        elif record['status'] not in ('epoch_cap', 'mc3_early_stop') or checkpoint is None:
            status = ('missing_checkpoint' if record['status'] in
                      ('epoch_cap', 'mc3_early_stop', 'precision_insufficient') else record['status'])
            return dict(row, status=status)
        path = self.train/checkpoint['path']
        if path.parent != self.train/'tasks'/record['id']/record['attempt'] or path.name not in {
                'CHECKPOINT.npz', 'VALVE_CHECKPOINT.npz'}:
            raise ValueError('R7 检查点路径和尝试不符')
        raw = self.reads.read(path, 'R7 锁定检查点', checkpoint['sha256'])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            meta = json.loads(z['metadata'].tobytes())
            job, norm, theta = meta['job'], meta['normalization'], z['theta'].copy()
        if ((job['family'], job['model'], job['N']) != (family, model, n)
                or model == 'B2' and job['start'] != row['start']
                or model != 'B2' and (job['seed'] != seed or job != record['job'])
                or job['id'] != record['id'] or meta['binding'] != self.training_binding):
            raise ValueError('R7 检查点内部任务身份不符')
        return dict(row, status='OK', theta=theta, norm=norm_ok(norm))


def rms_for(cell):
    return SimpleNamespace(norm=lambda family, n: cell['norm']['rms'])


def checkpoint_card(kernel, cell, geometry):
    compute = b2_blocks.compute_b2_checkpoint_card if kernel.blocked else precision.compute_b_card
    return compute(cell, geometry, kernel.state.b_r, 0., rms_for(cell))


def tstar_path(reader, row, parameter, opening, expected):
    rows = opening.read_y0_csv(reader.metadata(row, 'Y0_TSTAR.csv'))
    t, values = reader.rest_state(row, rows)
    events_grid = opening._events_time(reader.metadata(row, 'EVENTS.json'))
    if not same(t, events_grid):
        raise ValueError('t* 网格与锁定事件表不符')
    parameter = ParameterCard.load(parameter)
    if parameter.sha256 != expected:
        raise ValueError('t* 参数卡 SHA256 不符')
    reader.reads.record(parameter.path, parameter.sha256, 't* 参数卡')
    lower, upper = (.45, 56.9) if parameter.sha256 == CARDS['A'][1] else (4.5, 569.)
    out = []
    for i, item in enumerate(rows):
        if not same(t[item['output_index']], item['t']):
            raise ValueError('休止起点与输出网格不符')
        stars = {variant: parameter.tstar(float(state[i, 0]-state[i, 1]))
                 for variant, state in values.items()}
        base = stars['right_L2']
        if not same(base, item['tstar_L1']):
            raise ValueError('t* 未能逐位复现')
        out.append(dict(ordinal=i, output_index=item['output_index'], UT=item['UT'], base=base,
                        T_L3=stars['right_L3'], T_tight=stars['tight_right_L2'], JOINT=stars['tight_right_L3'],
                        ratio=item['UT']/base if base else None,
                        outside_table=not lower <= base <= upper))
    return out
