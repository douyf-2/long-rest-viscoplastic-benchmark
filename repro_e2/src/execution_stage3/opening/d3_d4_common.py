"""D3/D4 common: prediction-index reading, error arithmetic and the F9 cost gate.

README_D1_FIX §2.2: STEP2C is written by D4 (test_errors.py) in one run that calls D3's forward,
so the two programs must not pin each other.  The functions both sides use live here; each side
pins this file by SHA256 and imports it directly (no D3 <-> D4 import edge).

No project data is opened here.  `prediction_arrays` reads only an npz whose SHA the caller has
already bound through PRED_INDEX; `load_index` reads the caller's PRED_INDEX.json.
"""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from execution_stage3.opening import ledger                      # noqa: E402
import numpy as np                                               # noqa: E402

need, sha = ledger.need, ledger.sha

# OPENING_CARD:212 (1.4): undefined values are Chinese strings with a reason, never NaN.
E_ZERO_DENOMINATOR = '分母为零'
UNDEFINED = '不可定义'
# OPENING_CARD:254 names the status vocabulary; the other names are the contract D3 supplies.
PREDICTION_STATUSES = {
    'OK': None,
    'nonfinite': '非有限',
    'solver_failure': '求解失败',
    'optimization_failure': '优化失败',
    'budget_truncated': '预算截断',
    'precision_insufficient': '精度不足',
}
# OPENING_CARD:211 (1.4): axis vocabulary of the locked path keys.
AXES = ('ID', 'UT', 'order', 'amplitude', 'cycles', 'S1', 'S2axis',
        'M3_H_el', 'M3_H_pl', 'M3_ID')
REQUIRED_INDEX_FIELDS = ('family', 'model', 'N', 'seed', 'variant', 'path_key',
                         'relative_path', 'axis', 'value', 'file', 'sha256', 'status')


def l2_terms(y_pred, y_true):
    """||y_pred-y_true||2 and ||y_true||2: squares -> math.fsum -> sqrt (OPENING_CARD:258).

    Every output node is used (t0- included), node relative, no time weight, no epsilon
    (MAIN_PROTOCOL:187, MAIN_PREDICTIONS:21).  No data is read here.
    """
    pred = np.asarray(y_pred, dtype=np.float64)
    true = np.asarray(y_true, dtype=np.float64)
    need(pred.ndim == 1 and pred.shape == true.shape, 'Output arrays differ in shape', 'F4')
    need(pred.size > 0, 'Empty output grid', 'F4')
    need(bool(np.all(np.isfinite(pred))), 'Prediction contains non-finite values', 'F4')
    need(bool(np.all(np.isfinite(true))), 'Truth contains non-finite values', 'F3')
    difference = pred-true
    abs_error = math.sqrt(math.fsum((difference*difference).tolist()))
    true_norm = math.sqrt(math.fsum((true*true).tolist()))
    return abs_error, true_norm


def relative_error(y_pred, y_true):
    """e; a zero truth norm stays undefined and is reported, never patched (line 187)."""
    abs_error, true_norm = l2_terms(y_pred, y_true)
    if true_norm == 0.0:
        return dict(e=E_ZERO_DENOMINATOR, abs_error=abs_error, true_norm=true_norm,
                    reason='真值范数为 0：e 数学未定义，abs_error 照记，不加 epsilon')
    return dict(e=abs_error/true_norm, abs_error=abs_error, true_norm=true_norm, reason='')


def classify(status):
    """PRED_INDEX status -> MAIN_PROTOCOL:46 category; unknown status stops (no invention)."""
    need(status in PREDICTION_STATUSES,
         'Unknown PRED_INDEX status: D4 has no sealed category for it', 'F4',
         status=status, admitted=sorted(PREDICTION_STATUSES))
    return PREDICTION_STATUSES[status]


def load_index(path):
    """PRED_INDEX.json (OPENING_CARD:254); axis/value are required for ERRORS rows (1.4)."""
    raw = Path(path).read_bytes()
    payload = ledger.strict_json(raw)
    rows = payload.get('rows') if isinstance(payload, dict) else payload
    need(isinstance(rows, list) and bool(rows), 'PRED_INDEX rows missing', 'F4')
    for row in rows:
        need(isinstance(row, dict) and all(k in row for k in REQUIRED_INDEX_FIELDS),
             'PRED_INDEX row is missing a locked field', 'F4',
             missing=sorted(set(REQUIRED_INDEX_FIELDS)-set(row)), path_key=row.get('path_key'))
        ledger.hash_value(row['sha256'])
        classify(row['status'])
        need(row['axis'] in AXES, 'PRED_INDEX row has an unknown axis', 'F4',
             axis=row['axis'])
        need(not row['relative_path'].startswith('/') and '..' not in row['relative_path'],
             'Unsafe PRED_INDEX relative_path', 'F10')
    return payload, rows, sha(raw)


def prediction_arrays(folder, row):
    """Arrays of one (unit, path).  Locked key form is '<path_key>/t' + '<path_key>/y_left'
    (OPENING_CARD:254).  A file holding exactly one path may use plain 't'/'y_left'."""
    path = Path(folder)/row['file']
    need(path.is_file(), 'Prediction file missing', 'F3', file=str(path))
    raw = path.read_bytes()
    need(sha(raw) == row['sha256'], 'Prediction file SHA mismatch', 'F3', file=str(path))
    need(row['path_key'] not in ('', '.', '..'), 'Unsafe path_key', 'F10')
    prefix = row['path_key']
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        for names in ((prefix+'/t', prefix+'/y_left'), ('t', 'y_left')):
            if names[0] in data.files and names[1] in data.files:
                t = np.array(data[names[0]], dtype=np.float64)
                y = np.array(data[names[1]], dtype=np.float64)
                break
        else:
            raise ledger.OpeningFailure('F4', 'Prediction NPZ lacks the locked key form',
                                        file=str(path), path_key=prefix,
                                        present=sorted(data.files))
    need(t.ndim == 1 and y.ndim == 1 and t.shape == y.shape and t.size > 0,
         'Prediction arrays must be one-dimensional and of equal length', 'F4',
         file=str(path))
    need(bool(np.all(np.isfinite(t))) and bool(np.all(np.diff(t) > 0)),
         'Prediction time grid is not finite and strictly increasing', 'F4', file=str(path))
    return t, y


def same_grid(first, second):
    """Same physical output nodes means the same float64 bits; no tolerance is used."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    return a.shape == b.shape and a.tobytes() == b.tobytes()


# --------------------------------------------------------------------------------------
# Unified cost record (README_D1_FIX §2.1)
# --------------------------------------------------------------------------------------
def cost_number(value):
    """Exact G3-shaped number: {'value': float, 'hex': float.hex()}."""
    return {'value': value, 'hex': float(value).hex()}


def write_cost(path, payload):
    """Atomic replace, so a killed run leaves the last completed value (README_D1_FIX §2.1)."""
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as stream:
        stream.write(ledger.canonical(payload)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return path


class CostGate:
    """F9 gate shared by D3 and D4: prior from the ledger, unknown prior blocks dispatch.

    Exceeding the limit stops dispatch; exactly at the limit still dispatches (README_D5 约定 2).
    """
    def __init__(self, stage, limit_seconds, *, prior=0., unknown=(), clock=None,
                 estimate_cpu_h=None, factor=1.5, card=None):
        import time
        limit = float(limit_seconds)
        # A2 table limits are exact integer seconds. Preserve that representation when
        # a decimal CPU-hour expression introduces a one-ulp rounding tail.
        if abs(limit-round(limit)) < 1e-9:
            limit = float(round(limit))
        self.stage, self.limit_seconds, self.prior = stage, limit, float(prior)
        self.unknown = list(unknown)
        self.clock = time.process_time if clock is None else clock
        self.started = self.clock()
        self.tasks, self.cost_path = [], None
        self.estimate_cpu_h, self.factor, self.card = estimate_cpu_h, factor, card

    def spent(self):
        return self.prior+self.clock()-self.started

    def blocked(self):
        return bool(self.unknown)

    def may_dispatch(self):
        return not self.blocked() and not self.spent() > self.limit_seconds

    def attach(self, path):
        self.cost_path = Path(path)

    def write(self, status, not_dispatched=0, **extra):
        path = getattr(self, 'cost_path', None)
        if path is None:
            return None
        return write_cost(path, self.record(status, not_dispatched, **extra))

    def run(self, task, function):
        before = self.spent()
        result = function()
        self.tasks.append(dict(task=task, cpu_seconds=cost_number(self.spent()-before)))
        self.write('RUNNING')
        return result

    def check(self, task, remaining):
        need(not self.blocked(), 'F9: earlier cost of this step is unknown; the whole limit counts as used',
             'F9', stage=self.stage, task=task, not_dispatched=remaining, unknown=self.unknown)
        need(self.may_dispatch(), 'F9: cost limit exceeded, no further tasks dispatched', 'F9',
             stage=self.stage, task=task, not_dispatched=remaining, spent_seconds=self.spent(),
             limit_seconds=self.limit_seconds)

    def record(self, status, not_dispatched=0, **extra):
        spent = self.spent()
        payload = dict(schema='OPENING_COST_V1', stage=self.stage, status=status,
                       limit_seconds=cost_number(self.limit_seconds), prior_seconds=cost_number(self.prior),
                       own_seconds=cost_number(spent-self.prior), spent_seconds=cost_number(spent),
                       tasks_completed=len(self.tasks), tasks_not_dispatched=not_dispatched, tasks=self.tasks,
                       **dict(zip(('source', 'cost_amendment'), ledger.cost_provenance(self.stage))))
        if self.estimate_cpu_h is not None:
            payload.update(estimate_cpu_h=self.estimate_cpu_h, factor=self.factor,
                           card=dict(self.card) if self.card is not None else dict(ledger.CARD))
        payload.update(extra)
        return payload
