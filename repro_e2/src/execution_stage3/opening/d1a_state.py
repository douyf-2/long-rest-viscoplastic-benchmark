"""D3 read-only B2 state readout (author authorization 2026-11-10, SCHEME.md item 2).

`main_benchmark/b_numba.py` is not modified.  Its full SHA256 is checked, then the AST is read and
only the top-level definitions are executed in this module's namespace; `_simulate` is copied and
given one extra output array (`record`), filled at the first exact-rest start with p, w_0..w_6 and
the node index.  Every other statement of the copied function is the original node.  The copy is
compiled with the same `@njit(cache=False, nogil=True)` decorator as the original.

`left` of the copy is compared bit for bit with `b_numba.simulate` before anything is returned.
"""
import ast
import copy
import hashlib
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
B_NUMBA = 'main_benchmark/b_numba.py'
B_SHA256 = '42f272df954574c06932304aa1f05fcda04aac33dc94faa2eb6bd3f4349e3463'
from main_benchmark.g3_common import G2, RATES, COLS, G3Failure, require, integration_steps  # noqa: E402
from main_benchmark import b_numba as bn                                                      # noqa: E402

RATE_ARRAY = np.asarray(RATES, dtype=np.float64)
N_W = 7


def _transform(node):
    """Copy `_simulate`: rename, add one output parameter, record p/w at the first exact rest."""
    copy_node = copy.deepcopy(node)
    copy_node.name = '_simulate_record'
    copy_node.args.args.append(ast.arg(arg='record'))
    copy_node.args.defaults.append(ast.Constant(value=None))
    copy_node.body.insert(0, ast.parse('recorded = False').body[0])
    where = None
    for parent in ast.walk(copy_node):
        for field, value in ast.iter_fields(parent):
            if not isinstance(value, list):
                continue
            for i, statement in enumerate(value):
                if (isinstance(statement, ast.For) and isinstance(statement.iter, ast.Call)
                        and getattr(statement.iter.func, 'id', None) == '_schedule'):
                    where = (value, i)
                    break
            if where is not None:
                break
        if where is not None:
            break
    require(where is not None, 'b_numba._simulate schedule loop not found', 'F4')
    block = ast.parse('''
if exact and not recorded:
    record[0] = p
    for i in range(7):
        record[i + 1] = w[i]
    record[8] = index
    recorded = True
''').body
    for item in block:
        for child in ast.walk(item):
            child.lineno = 1
            child.end_lineno = 1
            child.col_offset = 0
            child.end_col_offset = 1
    where[0][where[1]:where[1]] = block
    ast.fix_missing_locations(copy_node)
    return copy_node


def _namespace():
    raw = (ROOT/B_NUMBA).read_bytes()
    if hashlib.sha256(raw).hexdigest() != B_SHA256:
        raise G3Failure('F4', 'b_numba.py differs from the authorized bytes', path=B_NUMBA)
    tree = ast.parse(raw.decode('utf-8'), filename=str(ROOT/B_NUMBA))
    namespace = dict(np=np, math=math, njit=njit, G2=G2, RATES=RATES, COLS=COLS,
                     G3Failure=G3Failure, require=require, integration_steps=integration_steps)
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ROOT/B_NUMBA), 'exec'), namespace)
    record_node = _transform(next(n for n in tree.body
                                  if isinstance(n, ast.FunctionDef) and n.name == '_simulate'))
    exec(compile(ast.Module(body=[record_node], type_ignores=[]), str(ROOT/B_NUMBA), 'exec'), namespace)
    return namespace


_NS = _namespace()


def _setup(theta, model):
    theta = np.asarray(theta, dtype=np.float64)
    require(theta.shape == (len(COLS[model]),), 'Compiled parameter dimension')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        physical = np.exp(theta)
    require(np.all(np.isfinite(physical)) and np.all(physical > 0),
            'Invalid compiled log parameters', 'nonfinite')
    full = np.zeros(16)
    if model == 'B3':
        full[4:12] = theta
    else:
        full[:len(theta)] = theta
    return full


def readout(theta, arrays, budget, model='B2'):
    """-> dict(p, w, A, a, index, left, node_time, width).

    `arrays` is the same tuple b_numba.simulate receives; `budget` its budget object.
    The copy's left must equal b_numba.simulate's left bit for bit, else F4.
    """
    full = _setup(theta, model)
    reference = bn.simulate(model, theta, arrays, budget, record_branches=False, rest_exact=True)
    audit = np.zeros((3, 7))
    times = arrays[7] if len(arrays) == 8 else np.empty(0)
    rest_audit = np.zeros(len(arrays[0])-1, dtype=np.int8)
    record = np.full(9, np.nan)
    result = _NS['_simulate_record'](int(model[1]), full, *arrays[:7], budget.p, budget.r, budget.k,
                                     RATE_ARRAY, times, audit, None, True, rest_audit, record)
    left, _jac, status, _cursor = result
    if status != 0:
        raise G3Failure('F4', 'State-readout copy failed where the original did not', status=int(status))
    if not np.array_equal(np.asarray(left).view(np.uint64), np.asarray(reference['left']).view(np.uint64)):
        raise G3Failure('F4', 'State-readout copy differs from b_numba.simulate bitwise')
    if not np.all(np.isfinite(record[:8])):
        raise G3Failure('F4', 'The first exact rest start was not recorded')
    index = int(record[8])
    P = np.exp(full)
    D = P[4:12]
    p = float(record[0])
    w = record[1:8].copy()
    A = -D[1:]*w
    out = dict(p=p, w=w, A=A, a=RATE_ARRAY.copy(), index=index, left=np.asarray(reference['left']).copy(),
               node_time=float(times[index]) if len(times) else None,
               theta=np.asarray(theta, dtype=np.float64).copy())
    if len(times):
        out['width'] = float(times[index+1]-times[index])
        out['end'] = float(reference['left'][index+1])
        out['recomputed_end'] = extension(out, out['width'])
        if float(out['recomputed_end']) != float(out['end']):
            raise G3Failure('F4', 'Exact-rest output formula differs from left at the first rest end',
                            recomputed=out['recomputed_end'].hex(), stored=out['end'].hex())
    return out


def extension(state, T):
    """B2 exact-rest output at elapsed time T: p + sum_i (-D[i+1] w_i) exp(-lambda_i T).

    Summed in the same order and with the same w update as `_simulate`; q is zero during the rest.
    """
    theta = state.get('theta')
    if theta is None:
        raise G3Failure('F4', 'State readout lacks theta for the output formula')
    P = np.exp(np.asarray(theta, dtype=np.float64))
    D = P[4:12]
    w = np.array(state['w'], dtype=np.float64)
    for i in range(7):
        w[i] = math.exp(-RATE_ARRAY[i]*T)*w[i]
    h = 0.
    for i in range(7):
        h += D[i+1]*(0.-w[i])
    return h+state['p']
