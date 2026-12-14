"""D3: forward of every model on card inputs; prediction files, index and P-Q2.5 drift.

OPENING_CARD_V1_DRAFT.md 1.6 line 281.  Inputs are card parameters (registry) and checkpoints;
this program never opens a dataset file under a test path, in any mode (OPENING_CARD:111).
Conventions the sealed text leaves open are in README_D3.md and await author confirmation.

    python -B execution_stage3/opening/test_forward.py --unit
    python -B execution_stage3/opening/test_forward.py --formal ...   (stops at the ledger gate)

The real-data smoke is execution_stage3/opening/smoke_d3.py.
"""
import ast
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
# Threads fixed before numpy is imported (OPENING_CARD_V1_DRAFT.md:33,311).
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[2]
ENTRY_FILES = ('execution_stage3/opening/test_forward.py',
               'execution_stage3/opening/smoke_d3.py')
# Every project module this program or its smoke can load, full SHA256 (OPENING_CARD:275,280).
PINNED = {
    'execution_stage1/check_seals.py': 'dca248b25fef6417eee8f80964b14a04c21fc76b1fe0c71d46839a93bfdf9364',
    'execution_stage1/common.py': '5494bcc1413d04b065cbd0606002daa863c5553bf71c6c4dbd1013d9f2452081',
    'execution_stage1/dataset_paths.py': '6a4d965458f00dca4dedbd5ae7df9792325364a62e5e91ade7236daa4401823c',
    'execution_stage3/d3/d3_model.py': '9c3ebf7362c34e01eff274c13783d5618ef8c1a512e63e424dc46856610bf584',
    'execution_stage3/gru_dt/gru_dt.py': 'd449d833569dc4ac41a4175569a1e13ed813c6d21c2de5ca5e23b58fee82cd8c',
    'execution_stage3/m3_dt/m3_dt.py': '4c89dec7342056d85b78e6887bbd255269c135bcde642467ca09ffc32b076cf7',
    'execution_stage3/main_spectrum/main_spectrum.py': '3226e9d7bf03d1a76e99d12ac8eea7152069cabce0cde1b46cf5006143689cb5',
    'execution_stage3/opening/ledger.py': '7f0ee3fc0d9790904d16c71b195cd320e45bd0d2629b6174e5a2a39cb4a45c50',
    'execution_stage3/opening/refined_kernels.py': '90917b5b0259ad41d00e7f0508f5e57a9ac161fd9541340753149cf4959d1746',
    'execution_stage3/opening/d3_d4_common.py': '10573f5556f1180aaa273948cf7a0bd1136693ec2f748e0738a4e0b647afba80',
    'execution_stage3/opening/d1a_state.py': '9cdcff452bb7d5ba3019708259934dc46cda38a62ac2365c1a41c736d509c298',
    'execution_stage3/opening/test_reader.py': 'a445995aa611f79fe5064c30b5537c941cf7fbb0a26f6c6d59bd863d069abf02',
    'm1/m1_model.py': '258fd2c3b15b2a1fb98dd33604fb5a2704f4e94909c09732340bf70f51200607',
    'm1/m1_reference.py': 'df727ed9053d2ac3494806ace41034d2ab494fd6af461e45a0c1390a35d0cd31',
    'm1/run_verification.py': '2adfa893b101a78300c40ada5985570e84f7c56bfbb2ae3ab66a54cc1e9f8824',
    'm1s/a2_gates.py': '718e9a91b6dc51f2147f2f4d6e588a92473785937b39b45cb6d0b2431c1f6a76',
    'm1s/a3_solvers.py': '1cd057831064f73505a8f22a5d0c8019dd01b2370e9e9fbff425f20792fdd9c4',
    'm1s/m1s_adapter.py': 'a9e73291e8dd1a19f2e3d9bd6ffffa8d1af93a1b667af8ad34ef256e59b4c20d',
    'm1s/m1s_reference.py': '9f9f831b6cfe766ce742f3fa5d8c1aac9176fa7d45f81a0a0fe95ca0d934d144',
    'm1s/run_verification.py': '603b5fcd635f85954956f4bb4a040017c6e0123bfb4bd51a1c69419da68ed103',
    'm2/verification_paths.py': '90262244187edd7a16a889173f9ea546080e2070fe5894ecc25db6dda63a70c7',
    'main_benchmark/b_batch.py': '6a4fe14f9570a947a29bdcde45af9592c6883910c472169f2fa848414a7e6822',
    'main_benchmark/b_calibrate.py': 'ef4d9dab423631b4c8413ecb96897551650a44751d362b69b6cf1935d5833a1e',
    'main_benchmark/b_calibration_data.py': '301749fd008eb82060505e028fbcd46a318ee70f0d20f95822653380444b1069',
    'main_benchmark/b_checkpoint_verify.py': 'd9368521031955d79d91187fc3a3f4be0f1ea0df43f4486a4d962749ebe29215',
    'main_benchmark/b_numba.py': '42f272df954574c06932304aa1f05fcda04aac33dc94faa2eb6bd3f4349e3463',
    'main_benchmark/b_numpy.py': '3eed2a4c228c68c97cb2c824a35240029a002535bf346e25220e94065f4e8ce4',
    'main_benchmark/b_optimizer.py': 'bdb073abc005cfbfd4d2436948f85f83a44b6196c5188e0c4076fdcc634764b4',
    'main_benchmark/b_path_parallel.py': '583b6901347763f5eb306bec00f605a4934b713f5ee11131fc30e26eb27defa9',
    'main_benchmark/b_torch.py': 'ed2621f0e3a4816beaae6d7d094d90048b236e1658405c5c8d8e1e93f08179be',
    'main_benchmark/engineering_record.py': 'e8bb7a02f7da17949292fa836e6da9468c6749f402b877235a24d9910ba04d63',
    'main_benchmark/g3_common.py': '0a6852a3f100d319f88927340b14f0ece45d72a6a22e41e40496797f2a24d0c3',
    'main_benchmark/g3_timing.py': '56edbf12918209d98c1622757dd1e28b67c06df5a6b4a4380cd7649528798d57',
    'main_benchmark/g3_verify.py': '7d07a800a7af7885e8619b553243cc87bff675b49931664ab146b7c4bb86e0a7',
    'main_benchmark/learning_data.py': '29696ac40197b78cb6b909a14189ac6e92fd45262b409bb47cd2a72f42b2f3b9',
    'main_benchmark/learning_models.py': '29b090bb1c962a1e2184e53b8d2fd19fd9facc7a2540a7989dfd15f9381b1f9b',
    'main_benchmark/learning_numba.py': '3c21b6044a317eabfa0607e7a8a74bb06bdb918e09d2b059ae1754a54149c551',
}


def project_closure():
    """Read actual entry sources and all resolvable local static imports, never import."""
    entries = {ROOT/name for name in ENTRY_FILES if (ROOT/name).is_file()}
    seen, todo = set(), list(entries)

    def enqueue_module(name):
        if not name:
            return
        parts = name.split('.')
        for i in range(1, len(parts)+1):
            init = ROOT.joinpath(*parts[:i], '__init__.py')
            if init.is_file():
                todo.append(init)
        module = ROOT.joinpath(*parts).with_suffix('.py')
        if not ROOT.joinpath(*parts, '__init__.py').is_file() and module.is_file():
            todo.append(module)

    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        relative = p.relative_to(ROOT)
        parts = list(relative.with_suffix('').parts)
        package = parts[:-1]
        enqueue_module('.'.join(package))
        tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    enqueue_module(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    if node.level > len(package):
                        raise RuntimeError('D3 invalid relative project import: '+str(p))
                    prefix = package[:len(package)-node.level+1]
                    mod = '.'.join(prefix+([node.module] if node.module else []))
                else:
                    mod = node.module or ''
                enqueue_module(mod)
                for alias in node.names:
                    if alias.name != '*':
                        enqueue_module((mod+'.'+alias.name).strip('.'))
    return {p.relative_to(ROOT).as_posix() for p in seen-entries}


def _preflight():
    """stdlib only, before any project package is imported (OPENING_CARD:275)."""
    source = Path(__file__).read_bytes()
    tree = ast.parse(source.decode('utf-8'), filename=str(Path(__file__)))

    def literal(name):
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name
                                                    for t in node.targets):
                return ast.literal_eval(node.value)
        raise RuntimeError('D3 missing '+name+' in its own source')

    pins, entries = literal('PINNED'), literal('ENTRY_FILES')
    closure_fn = next(n for n in tree.body
                      if isinstance(n, ast.FunctionDef) and n.name == 'project_closure')
    namespace = dict(ROOT=ROOT, ENTRY_FILES=entries, ast=ast)
    exec(compile(ast.Module(body=[closure_fn], type_ignores=[]), '<d3-preflight>', 'exec'),
         namespace)
    actual = namespace['project_closure']()
    # D2 loads part of its graph through importlib, which static analysis cannot see; the
    # static set must be inside PINNED and audit_loaded() proves the loaded set afterwards.
    missing = sorted(actual-set(pins))
    if missing:
        raise RuntimeError('D3 statically imported project modules are not pinned: '+repr(missing))
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('D3 pinned file changed: '+name)
    return pins


def launch_smoke(inject=None):
    """Entry of the smoke's -c command: stdlib preflight of every pin, d3_d4_common included, before any
    project code runs.  It is compiled out of this source by the command, so no project module object
    exists yet.
    """
    import ast
    import hashlib
    import os
    import sys
    from pathlib import Path
    target = Path(__file__).resolve()
    root = target.parents[2]
    tree = ast.parse(target.read_text(encoding='utf-8'), filename=str(target))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_preflight')
    namespace = dict(__file__=str(target), ROOT=root, Path=Path, ast=ast, hashlib=hashlib)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<d3-launch>', 'exec'), namespace)
    pins = namespace['_preflight']()
    if 'execution_stage3/opening/d3_d4_common.py' not in pins:
        raise RuntimeError('D3 PINNED omits the D3/D4 common module')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ['D3_SMOKE_PREFLIGHT'] = hashlib.sha256(target.read_bytes()).hexdigest()
    from execution_stage3.opening import smoke_d3
    return smoke_d3.main(inject)


SMOKE_LAUNCH_CODE = ("import ast,pathlib,sys;p=pathlib.Path('execution_stage3/opening/test_forward.py').resolve();"
                     "t=ast.parse(p.read_text(encoding='utf-8'));ns=dict(__file__=str(p));"
                     "exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) "
                     "and n.name=='launch_smoke'],type_ignores=[]),'d3-launch','exec'),ns);"
                     "sys.exit(ns['launch_smoke']())")
PINNED = _preflight()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from execution_stage3.opening import test_reader as d2                 # noqa: E402 (hash checked)
from execution_stage3.opening import d3_d4_common as d34              # noqa: E402 (hash checked)
from execution_stage3.opening import d1a_state                         # noqa: E402 (hash checked)
from execution_stage3.opening import refined_kernels as d7             # noqa: E402
from execution_stage3.main_spectrum import main_spectrum as MS         # noqa: E402
from execution_stage3.gru_dt import gru_dt as GD                       # noqa: E402
from execution_stage1.common import geometric, linear_grid             # noqa: E402
from main_benchmark import g3_common as G3                             # noqa: E402
from main_benchmark.b_calibrate import decode                          # noqa: E402
from main_benchmark.b_calibration_data import TrainingInputs           # noqa: E402
from main_benchmark.learning_models import NeuralModel, initialize, torch_evaluate  # noqa: E402

ledger, np = d2.ledger, d2.np
need, sha = ledger.need, ledger.sha
OpeningFailure = ledger.OpeningFailure
CARD = ledger.CARD
G3Failure = G3.G3Failure


def audit_loaded(pins):
    """Every project module actually imported must appear in PINNED (OPENING_CARD:275)."""
    entries = set(ENTRY_FILES)
    loaded = set()
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if not name:
            continue
        path = Path(os.path.abspath(name))
        if path.is_relative_to(ROOT) and path.exists():
            loaded.add(path.relative_to(ROOT).as_posix())
    loaded -= entries
    extra = sorted(loaded-set(pins))
    need(not extra, 'D3 loaded an unpinned project module', 'F4', modules=extra)
    return sorted(loaded)


LOADED_PROJECT_MODULES = audit_loaded(PINNED)

# --------------------------------------------------------------------------------------
# Sealed definitions
# --------------------------------------------------------------------------------------
# OPENING_CARD:207 (1.4): family -> dataset family.
FAMILY_DATA = {'main': 'M1/main', 'S1': 'M1/main', 'F0': 'M1/S2/F0', 'Fx': 'M1/S2/Fx',
               'M3': 'M3/main'}
NS = (4, 8, 16, 32, 64)
# gru_dt.py:70-79, m3_dt.py:71; D3 and Fx task directories use seeds 20-24.
SEEDS = {'main': tuple(range(5)), 'S1': tuple(range(10, 15)), 'F0': tuple(range(20, 25)),
         'Fx': tuple(range(20, 25)), 'M3': tuple(range(5))}
LEARNING = ('GRU', 'window', 'RNO', 'e2', 'D3')
B_MODELS = ('B1', 'B2', 'B3')
# OPENING_CARD:210 (1.4).
VARIANTS = ('base', 'T_L3', 'T_tight', 'M_rno025', 'M_e2refine', 'M_e2tight', 'M_bhalf',
            'M_btight', 'M_d3_025', 'M_d3_0125', 'JOINT')
TRUTH_ONLY = ('T_L3', 'T_tight')
# OPENING_CARD:254 + README_D4 convention 3: the only admitted status strings.
STATUSES = ('OK', 'nonfinite', 'solver_failure', 'optimization_failure', 'budget_truncated',
            'precision_insufficient')
# OPENING_CARD:47,62,64,66 and 0.3 row STEP4: stages at which D3 may compute on a test card.
FORWARD_STAGES = ('STEP0_M3_DRIFT', 'STEP2A_FORWARD', 'STEP2C_REPORT', 'STEP4_STABILITY')
# P-Q2.5 cards: m3_dt.py:72-73,82; generate_datasets.py:547-559 main level.
HOLD_TS = (.1, .2, .5, 1, 2, 5, 10, 20, 50, 200, 1000)
HOLD_PREFIXES = {'H_el': .004, 'H_pl': .02}
PREFIX_PIECES = 20
# b_calibration_data.py:169-170: finest-step bound used for the training root budget.
FINEST_STEP = 1.25e-4
MISSING = 'MISSING'     # m3_dt.py:68, OPENING_CARD:267
# F9 (OPENING_CARD:128,353, author decision Q9): stage estimates of 1.8, CPU hours, for the stages
# D3 dispatches itself.  0d is written ".01", not "< .01" (:339); step 4 is dispatched by D10.
# A2 1.1, protocol SHA256 7c7fdecb5b04fa553bb5c8be9cbe3c7824517775d88ec3f7cb910f5dc57265c0
COST_ESTIMATE_CPU_H = {'STEP0_M3_DRIFT': .1, 'STEP2A_FORWARD': 11.8, 'STEP2C_REPORT': 100000.}   # 2C: A3 1.1
COST_FACTOR = 1.5

RUNS = ROOT/'m1/runs'
# npz checkpoints returned from the new machine (NEW_MACHINE_RETRIEVAL_LIST_V2.json "layout":
# <retrieved_root>/<run>/<task>/checkpoints/<file>).  The run record (RESULT.json, JOURNAL,
# MANIFEST) stays in the run directory; only the npz were moved (README_D3 :73-74).
RETRIEVED = ROOT/'m1/retrieved_checkpoints'
FORMAL = RUNS/'20261031-061224-575372_FORMAL'
E2_MAIN = RUNS/'20261102-005121-349133_E2_FORMAL'
E2_F0 = RUNS/'20261104-015136-142859_F0_E2_FORMAL'
D3_RUN = RUNS/'20261104-140631-590757_D3_FORMAL'
FX_GR = RUNS/'20261106-115522-591186_FX_GR_FORMAL'
S1_P1 = ROOT/'S1_PHASE1_RETURN_20261103/20261103-071511-485516_S1_TRAIN_PHASE1'
S1_P2 = RUNS/'20261104-202959-557642_S1_TRAIN_PHASE2'
# Fx e2 run record package (20261107-194754-099592_FX_E2_FORMAL): bound 2026-11-10 with the
# returned npz, so no TASKS entry is None any more (README_D3 :73-74).
FX_E2 = ROOT/'FX_E2_FORMAL_RETURN_20261109/20261107-194754-099592_FX_E2_FORMAL'
TASKS = {
    ('main', 'GRU'): (FORMAL, 'M1_main_GRU_N{n:02d}_seed{s:02d}_c10'),
    ('main', 'window'): (FORMAL, 'M1_main_window_N{n:02d}_seed{s:02d}_c12'),
    ('main', 'RNO'): (FORMAL, 'M1_main_RNO_N{n:02d}_seed{s:02d}_c02'),
    ('main', 'e2'): (E2_MAIN, 'M1_main_e2_N{n:02d}_seed{s:02d}_c12'),
    ('S1', 'GRU'): (S1_P1, 'M1_main_GRU_S1_N{n:02d}_seed{s:02d}_c10'),
    ('S1', 'RNO'): (S1_P1, 'M1_main_RNO_S1_N{n:02d}_seed{s:02d}_c02'),
    ('S1', 'e2'): (S1_P2, 'M1_main_e2_S1_N{n:02d}_seed{s:02d}_c12'),
    ('F0', 'GRU'): (FORMAL, 'M1_S2_F0_GRU_N{n:02d}_seed{s:02d}_c10'),
    ('F0', 'RNO'): (FORMAL, 'M1_S2_F0_RNO_N{n:02d}_seed{s:02d}_c01'),
    ('F0', 'e2'): (E2_F0, 'M1_S2_F0_e2_N{n:02d}_seed{s:02d}_c12'),
    ('F0', 'D3'): (D3_RUN, 'M1_S2_F0_D3_N{n:02d}_seed{s:02d}_c11'),
    ('Fx', 'GRU'): (FX_GR, 'M1_S2_Fx_GRU_N{n:02d}_seed{s:02d}_c10'),
    ('Fx', 'RNO'): (FX_GR, 'M1_S2_Fx_RNO_N{n:02d}_seed{s:02d}_c04'),
    ('Fx', 'e2'): (FX_E2, 'M1_S2_Fx_e2_N{n:02d}_seed{s:02d}_c10'),
    ('Fx', 'D3'): (D3_RUN, 'M1_S2_Fx_D3_N{n:02d}_seed{s:02d}_c11'),
    ('M3', 'GRU'): (FORMAL, 'M3_main_GRU_N{n:02d}_seed{s:02d}_c09'),
    ('M3', 'RNO'): (FORMAL, 'M3_main_RNO_N{n:02d}_seed{s:02d}_c05'),
}
# Selected B checkpoints: b_checkpoint_verify.py:24 (main, F0); fx_timing/D7 smoke (Fx).
B_SOURCES = {
    'M1/main': ('m1/runs/20261029-153356-780337_B_CALIBRATION_FAILED/SUMMARY.json',
                '1db02874268941be6a9243680226b0ab3cb1fe9b8c6058f8c78dfd1e17f4e3b0'),
    'M1/S2/F0': ('m1/runs/20261029-153356-780337_B_CALIBRATION_FAILED/SUMMARY.json',
                 '1db02874268941be6a9243680226b0ab3cb1fe9b8c6058f8c78dfd1e17f4e3b0'),
    'M1/S2/Fx': ('m1/runs/20261031-050055-523150_B_CALIBRATION_FAILED/SUMMARY.json',
                 '59cdaf32aebcef1cec8a1cbded65ebafbdddd793e357cb808cdb2b6f2daedad8'),
}


# --------------------------------------------------------------------------------------
# Scope: which paths may be run at all
# --------------------------------------------------------------------------------------
class Scope:
    """OPENING_CARD:275: outside formal mode test paths are refused before anything is built."""

    def __init__(self, mode, *, tests=(), whitelist=(), stage=None):
        need(mode in ('constructed', 'smoke', 'formal'), 'Unknown scope', 'F4', mode=mode)
        self.mode, self.tests, self.whitelist, self.stage = mode, set(tests), set(whitelist), stage
        if mode == 'formal':
            need(stage in FORWARD_STAGES, 'D3 not admitted at this stage', 'F10', stage=stage)

    def admit(self, relative):
        if self.mode == 'smoke':
            need(relative not in self.tests and relative in self.whitelist,
                 'Test or unlisted path refused before opening', 'F10', relative=relative)
        elif self.mode == 'formal':
            need(relative in self.tests, 'Formal D3 runs test cards only', 'F10', relative=relative)
        else:
            need(relative.startswith('constructed/'), 'Constructed scope only', 'F10', relative=relative)
        return relative


# --------------------------------------------------------------------------------------
# Card inputs: parameters only (OPENING_CARD:80,111)
# --------------------------------------------------------------------------------------
def hold_grid(spec):
    """Mirror of m3_dt.py:166-176 (generator main level, 20 prefix divisions, geometric hold)."""
    knots = spec['phases']
    T = spec['metadata']['T']
    t, e = linear_grid(knots[:2], pieces=PREFIX_PIECES)
    tail = geometric(1., 1.+T)
    t = np.concatenate([t, tail])
    e = np.concatenate([e, np.full(len(tail), knots[1][1])])
    need(t[PREFIX_PIECES] == 1. and GD.bits(t[-1]) == GD.bits(knots[2][0]), 'Hold start/end', 'F4')
    return t, e


def card_input(spec):
    """Node table of one card: the path dict every kernel takes.

    M1: main_spectrum.card_table (OPENING_CARD:80).  M3 is not covered by card_table, whose
    phases are (duration, qL, qR): the generator branch is mirrored instead (README_D3 约定 3).
    target is a placeholder: outputs do not depend on it (m3_dt.py:318-321; checked in smoke).
    """
    material = spec['material']
    if material == 'M1':
        table = MS.card_table(spec['phases'])
        t, ql, qr, event = table['t'], table['qL'], table['qR'], table['event']
        nodes = [G3.Node(float(a), float(b), float(c), int(e), b != c)
                 for a, b, c, e in zip(t, ql, qr, event)]
        extra = dict(table=dict(nodes=nodes))
    else:
        need(material == 'M3', 'Unknown material', 'F4', material=material)
        if 'prefix' in spec['metadata']:
            t, ql = hold_grid(spec)
            extra = dict(hold_start=PREFIX_PIECES)
        else:
            t, ql = linear_grid(spec['phases'], pieces=1)  # native random-walk nodes
            extra = dict()
        qr = ql.copy()
    need(t.dtype == np.float64 and t[0] == 0. and bool(np.all(np.diff(t) > 0)), 'Card time grid', 'F4')
    n = len(t)
    return dict(t=t, x=ql, xr=qr, nodes=n, duration=float(t[-1]), target=np.ones(n),
                relative=spec['material']+'/'+spec['key'], **extra)


AXIS_OF_ROLE = {('M1', 'ID'): 'ID', ('M1', 'axis_UT'): 'UT', ('M1', 'axis_order'): 'order',
                ('M1', 'axis_amplitude'): 'amplitude', ('M1', 'axis_cycles'): 'cycles',
                ('M1', 'new_prefix'): 'S1', ('M1', 'axis'): 'S2axis', ('M3', 'ID'): 'M3_ID',
                ('M3', 'H_el'): 'M3_H_el', ('M3', 'H_pl'): 'M3_H_pl'}


def rest_seconds(phases):
    """S1: the single UT of the square path, from card parameters (dataset_paths.py:91)."""
    rests = {d for d, a, b in phases if a == 0. and b == 0.}
    need(len(rests) == 1, 'S1 card must have one rest duration', 'F4', rests=sorted(rests))
    rest = rests.pop()
    return int(rest) if float(rest).is_integer() else rest


def axis_value(lock_row, spec):
    """OPENING_CARD:211.  The registry's numeric type is kept: D8/D9 look rows up by == with
    integer UT (d8_d9_common.py:268-272, decide_main.py:92,106,130), and dump_new encodes
    floats but not ints, so an integer UT must stay an int (README_D3 约定 5)."""
    axis = AXIS_OF_ROLE[lock_row['material'], lock_row['test_role']]
    if axis in ('UT', 'S2axis'):
        value = spec['metadata']['UT']
    elif axis == 'S1':
        value = rest_seconds(spec['phases'])
    elif axis in ('M3_H_el', 'M3_H_pl'):
        value = spec['metadata']['T']
    else:
        value = int(lock_row['key'].rsplit('/', 1)[1])
    return axis, value


def path_entry(lock_row, spec):
    axis, value = axis_value(lock_row, spec)
    return dict(path_key=lock_row['key'], relative_path=lock_row['relative_path'], axis=axis, value=value)


# --------------------------------------------------------------------------------------
# Variants (OPENING_CARD:86-107)
# --------------------------------------------------------------------------------------
_OPTIONS = {
    'RNO': {'base': {}, 'M_rno025': dict(rno_cap=.025), 'JOINT': dict(rno_cap=.025)},
    'e2': {'base': {}, 'M_e2refine': dict(load_scale=.5, rest_scale=.5),
           'M_e2tight': dict(root_tier='tight'),
           'JOINT': dict(load_scale=.5, rest_scale=.5, root_tier='tight')},
    'D3': {'base': {}, 'M_d3_025': dict(step_cap=.025), 'M_d3_0125': dict(step_cap=.0125),
           'JOINT': dict(step_cap=.0125)},
    'GRU': {'base': {}},
    'window': {'base': {}},
}
_OPTIONS.update({m: {'base': dict(half=False, tier='ordinary'),
                     'M_bhalf': dict(half=True, tier='ordinary'),
                     'M_btight': dict(half=False, tier='tight'),
                     'JOINT': dict(half=True, tier='tight')} for m in B_MODELS})


def reuses_base(model, variant):
    """True when the variant changes nothing on the model side (OPENING_CARD:89-90,101)."""
    need(variant in VARIANTS, 'Unknown variant', 'F4', variant=variant)
    if variant in TRUTH_ONLY:
        return True
    return model in ('GRU', 'window') and variant == 'JOINT'


def kernel_options(model, variant):
    need(model in _OPTIONS, 'Unknown model', 'F4', model=model)
    need(not reuses_base(model, variant), 'This variant reuses the base predictions', 'F4',
         model=model, variant=variant)
    need(variant in _OPTIONS[model], 'Variant does not apply to this model', 'F4', model=model, variant=variant)
    return _OPTIONS[model][variant]


def relabel_rows(rows, variant):
    """Rows of a reuse variant point at the base files unchanged; nothing is recomputed."""
    out = []
    for row in rows:
        need(row['variant'] == 'base' and reuses_base(row['model'], variant), 'Relabel from base only', 'F4')
        out.append(dict(row, variant=variant))
    return out


# --------------------------------------------------------------------------------------
# Failure classification (MAIN_PROTOCOL_V1_DRAFT.md:46; OPENING_CARD:125)
# --------------------------------------------------------------------------------------
_STATUS_OF_CATEGORY = {
    'nonfinite': 'nonfinite',
    'solver_failure': 'solver_failure',
    'solver_exhaustion_200': 'solver_failure',
    'domain_failure': 'solver_failure',     # README_D3 约定 7
    'budget_truncation': 'budget_truncated',
    'precision_insufficient': 'precision_insufficient',
}


def failure_status(exc):
    """Numerical result -> protocol status; anything else is a program defect (F4, stop).

    The ValueError text rules are those of learning_train.py:78-83.
    """
    if isinstance(exc, G3Failure):
        category = exc.category
    elif isinstance(exc, (OverflowError, FloatingPointError)):
        category = 'nonfinite'
    else:
        text = str(exc)
        category = ('budget_truncation' if 'budget_truncation' in text else
                    'nonfinite' if 'nonfinite' in text or 'overflow' in text else
                    'domain_failure' if 'domain failure' in text else
                    'solver_failure' if 'root' in text else 'software_failure')
    if category not in _STATUS_OF_CATEGORY:
        raise OpeningFailure('F4', 'Forward raised a non-numerical failure', failure_category=category,
                             detail=str(exc))
    return _STATUS_OF_CATEGORY[category]


# --------------------------------------------------------------------------------------
# Cells: which parameters
# --------------------------------------------------------------------------------------
def missing_cell(family, model, n, seed, reason, **extra):
    return dict(family=family, model=model, N=n, seed=seed, start=extra.get('start'),
                valid_starts=extra.get('valid_starts'), status='optimization_failure',
                reason=reason, theta=None, norm=None)


def learning_cell(family, model, n, seed, inputs, *, tasks=None, read=None, retrieved=None):
    """Best-validation checkpoint of one training task, hash-checked (gru_dt.read_checkpoint)."""
    tasks = TASKS if tasks is None else tasks
    read = GD.read_checkpoint if read is None else read
    entry = tasks[family, model]
    need(entry is not None, 'Training run not bound in this D3 version', 'F1', family=family, model=model)
    run, pattern = entry
    task = pattern.format(n=n, s=seed)
    if not (run/task).is_dir():
        failed = run/(task+'_FAILED')
        need(failed.is_dir(), 'Task directory missing', 'F1', task=task)
        state = json.loads((failed/'RESULT.json').read_text(encoding='utf-8'))['state']
        # OPENING_CARD:342: no selectable checkpoint; rows are recorded, no forward is run.
        return missing_cell(family, model, n, seed, 'training %s; no selectable checkpoint' % state['status'])
    npz_dir = retrieved if retrieved is not None else retrieved_dir(run)
    try:
        ck = read(run/task, family=FAMILY_DATA[family], model=model, n=n, seed=seed, npz_dir=npz_dir)
    except G3Failure as exc:
        raise OpeningFailure('F3', 'Checkpoint integrity', task=task, detail=str(exc)) from exc
    need(ck['status'] == 'OK', 'Checkpoint not on this machine', 'F3', task=task, status=ck['status'])
    norm = _binding_norm(inputs, family, n, ck)
    return dict(family=family, model=model, N=n, seed=seed, start=None, valid_starts=None, status='OK',
                reason='', theta=ck['theta'], norm=norm, checkpoint=ck)


def retrieved_dir(run):
    """npz directory of a run whose checkpoints were returned from the new machine.

    Layout is `<RETRIEVED>/<run>/<task>/checkpoints/<file>` (NEW_MACHINE_RETRIEVAL_LIST_V2.json
    "layout"); the run record stays in `run` and gru_dt.read_checkpoint reads the npz from here.
    Runs trained on this machine (main FORMAL, E2_MAIN, D3_RUN) have no copy and read in situ.
    """
    run = Path(run)
    candidate = RETRIEVED/run.name
    return candidate if candidate.is_dir() else None



def _binding_norm(inputs, family, n, ck):
    data = FAMILY_DATA[family]
    need(inputs.normalization[data][str(n)] == ck['binding']['normalization'],
         'Normalization differs from checkpoint binding', 'F3', family=family, n=n)
    return inputs.norm(data, n)


_B_GROUPS = {}


def b_groups(data):
    if data not in _B_GROUPS:
        relative, expected = B_SOURCES[data]
        raw = (ROOT/relative).read_bytes()
        need(sha(raw) == expected, 'B checkpoint summary SHA differs', 'F3', file=relative)
        _B_GROUPS[data] = decode(json.loads(raw))['groups']
    return _B_GROUPS[data]


def b_cell_from_record(family, model, n, record):
    """seed null, start and valid_starts k/12 (OPENING_CARD:208; author decision D3 :43)."""
    k = record.get('valid_starts')
    need(type(k) is int and 0 <= k <= 12, 'valid_starts must be an integer k of k/12', 'F3', valid_starts=k)
    if k == 0 or record.get('best') is None:
        return missing_cell(family, model, n, None, 'no valid B start', valid_starts=k)
    start = record['start']
    need(type(start) is int and 1 <= start <= 12, 'Invalid selected start', 'F3', start=start)
    theta = np.asarray(record['best']['theta'], dtype=np.float64)
    need(theta.shape == (len(G3.COLS[model]),) and bool(np.all(np.isfinite(theta))), 'B theta', 'F3')
    return dict(family=family, model=model, N=n, seed=None, start=start, valid_starts=k, status='OK',
                reason='', theta=theta, norm=None)


def b_cell(family, model, n):
    data = FAMILY_DATA[family]
    return b_cell_from_record(family, model, n, b_groups(data)[str((data, model, n))])


def load_cell(family, model, n, seed, inputs, **kwargs):
    if model in B_MODELS:
        need(seed is None, 'B cells have a null seed', 'F4')
        return b_cell(family, model, n)
    return learning_cell(family, model, n, seed, inputs, **kwargs)


# --------------------------------------------------------------------------------------
# Forward
# --------------------------------------------------------------------------------------
class Modules:
    """One torch module per kind; every parameter is overwritten by set_theta."""
    def __init__(self):
        self.items = {}

    def get(self, kind):
        if kind not in self.items:
            self.items[kind] = NeuralModel(kind)
        return self.items[kind]


class _Rms:
    """checkpoint_budget wants TrainingInputs.norm (float RMS), not LearningInputs.norm (dict)."""
    def __init__(self, inputs):
        self.inputs = inputs

    def norm(self, family, n):
        return TrainingInputs.norm(self.inputs, family, n)


def run_kernel(cell, card, variant, modules, inputs, tables=None):
    """Left outputs at every node.  The dispatch is OPENING_CARD:281."""
    model, theta, norm = cell['model'], cell['theta'], cell['norm']
    options = kernel_options(model, variant)
    if model in ('GRU', 'window'):
        return torch_evaluate(modules.get(model), theta, card, norm, gradient=False)[2]
    if model in ('RNO', 'e2'):
        return d7.evaluate_learning(model, theta, card, norm, False, None, False, **options)[2]
    if model == 'D3':
        return d7.evaluate_d3(theta, card, norm, False, None, False, **options)[2]
    # A5 1.1: `tables` (step 4 only) supplies the same b_arrays result from a per-path cache.
    arrays = (d7.b_arrays if tables is None else tables)(card['table'], options['half'])
    count = math.ceil(card['duration']/FINEST_STEP)+8*card['nodes']
    row = dict(family=FAMILY_DATA[cell['family']], model=model, N=cell['N'], theta=theta)
    budget = d7.b_budget(row, _Rms(inputs), count, options['tier'])
    result = d7.evaluate_b(model, theta, arrays, budget)
    G3.require(result['root_audit'][:, :6].sum() <= budget.upper, 'Root-call budget exceeded')
    return result['left']


def forward_path(cell, card, variant, modules, inputs, tables=None):
    """-> (y or None, status, reason, cpu seconds).  A numerical failure is a result (F5)."""
    started = time.process_time()
    try:
        # A5 1.1: the five-argument call is kept when no table provider is given (default behaviour unchanged).
        y = (run_kernel(cell, card, variant, modules, inputs) if tables is None else
             run_kernel(cell, card, variant, modules, inputs, tables=tables))
    except (G3Failure, ValueError, OverflowError, FloatingPointError) as exc:
        if isinstance(exc, OpeningFailure):
            raise
        status = failure_status(exc)
        return None, status, str(exc), time.process_time()-started
    y = np.asarray(y, dtype=np.float64)
    need(y.shape == card['t'].shape, 'Model output shape differs from the card nodes', 'F4',
         shape=y.shape, nodes=card['t'].shape)
    if not bool(np.all(np.isfinite(y))):
        return None, 'nonfinite', 'non-finite model output', time.process_time()-started
    return y.copy(), 'OK', '', time.process_time()-started


def unit_name(cell, variant):
    seed = 'none' if cell['seed'] is None else '%02d' % cell['seed']
    return '%s_%s_N%02d_s%s_%s.npz' % (cell['family'], cell['model'], cell['N'], seed, variant)


def forward_cell(cell, variant, paths, folder, *, specs, scope, modules, inputs):
    """One npz per (family, model, N, seed, variant) and one index row per path (OPENING_CARD:254)."""
    need(not reuses_base(cell['model'], variant), 'This variant reuses the base predictions', 'F4',
         model=cell['model'], variant=variant)
    if cell['status'] == 'OK':
        kernel_options(cell['model'], variant)
    folder = Path(folder)
    payload, rows = {}, []
    for entry in paths:
        scope.admit(entry['relative_path'])
        need(entry['path_key'] not in ('', '.', '..'), 'Unsafe path_key', 'F10')
        if cell['status'] == 'OK':
            card = card_input(specs[entry['relative_path']])
            y, status, reason, cpu = forward_path(cell, card, variant, modules, inputs)
            if status == 'OK':
                payload[entry['path_key']+'/t'] = card['t']
                payload[entry['path_key']+'/y_left'] = y
        else:
            status, reason, cpu = cell['status'], cell['reason'], 0.
        need(status in STATUSES, 'Status outside the admitted vocabulary', 'F4', status=status)
        rows.append(dict(family=cell['family'], model=cell['model'], N=cell['N'], seed=cell['seed'],
                         start=cell['start'], valid_starts=cell['valid_starts'], variant=variant,
                         path_key=entry['path_key'], relative_path=entry['relative_path'],
                         axis=entry['axis'], value=entry['value'], status=status, reason=reason,
                         cpu_seconds=cpu))
    name = unit_name(cell, variant)
    buffer = io.BytesIO()
    np.savez(buffer, **payload)
    raw = buffer.getvalue()
    with (folder/name).open('xb') as stream:   # write once; a rerun needs a new directory
        stream.write(raw)
    digest = sha((folder/name).read_bytes())
    need(digest == sha(raw) and len(raw) > 0, 'Prediction file differs after write', 'F4', file=name)
    for row in rows:
        row.update(file=name, sha256=digest)
    return rows


def write_index(path, rows, *, stage, mode, extra=None):
    """PRED_INDEX.json; dump_new encodes floats ({"value","hex"}), allow_nan=False (OPENING_CARD:212)."""
    payload = dict(schema='OPENING_PRED_INDEX_V1', stage=stage, mode=mode, card=dict(CARD), rows=rows)
    payload.update(extra or {})
    G3.dump_new(Path(path), payload)
    written = Path(path).read_bytes()
    need(len(written) > 0, 'Empty index after write', 'F4', path=str(path))
    return sha(written)


def d1a_state_row(family, n, specs, inputs, variant='base'):
    """One B2 state row at the first rest of S2/axis/11 (author 2026-11-11, scheme A).

    The B2 state row comes from the read-only `d1a_state` copy of b_numba._simulate; `left` of the
    copy is checked bitwise inside that module.  Only the state row and the Prony readout are kept.
    `variant` selects the B2 kernel options (`_OPTIONS`): M_bhalf half=True, M_btight tier='tight',
    JOINT both; 'base' is half=False, tier='ordinary', so its numbers are unchanged.
    """
    relative = 'M1/S2/axis/11'
    card = card_input(specs[relative])
    options = kernel_options('B2', variant)
    cell = load_cell(family, 'B2', n, None, inputs)
    need(cell['status'] == 'OK', 'D1A needs a selectable B2 checkpoint', 'F3',
         family=family, N=n, status=cell['status'])
    arrays = d7.b_arrays(card['table'], options['half'])
    row = dict(family=FAMILY_DATA[family], model='B2', N=n, theta=cell['theta'])
    count = math.ceil(card['duration']/FINEST_STEP)+8*card['nodes']
    budget = d7.b_budget(row, _Rms(inputs), count, options['tier'])
    readout = d1a_state.readout(cell['theta'], arrays, budget)
    return dict(family=family, model='B2', N=n, seed=None, path_key='S2/axis/11', variant=variant,
                index=readout['index'], p=readout['p'],
                A=[float(x) for x in readout['A']], a=[float(x) for x in readout['a']],
                state=[float(x) for x in readout['w']],
                state_fields=['w%d' % i for i in range(7)], theta=np.asarray(cell['theta']).copy())


def d1a_states(specs, inputs):
    """Ten B2 rows at the first rest of S2/axis/11 (author 2026-11-10, SCHEME.md item 2).

    Base rows only: each is `d1a_state_row(..., 'base')` without the `variant` field, so the 2A
    PRED_INDEX.json `d1a_state` entries keep exactly their previous fields and numbers.
    """
    states = []
    for family in ('F0', 'Fx'):
        for n in NS:
            row = d1a_state_row(family, n, specs, inputs, 'base')
            row.pop('variant')
            row.pop('theta')
            states.append(row)
    need(len(states) == 10, 'D1A state set is not ten B2 rows', 'F4', rows=len(states))
    return states


# --------------------------------------------------------------------------------------
# P-Q2.5 drift (OPENING_CARD:267; MAIN_PROTOCOL §7.4 as in m3_dt.py:337-338)
# --------------------------------------------------------------------------------------
def formal_drift(y, start):
    """max|y(t)-y(start)|/100 MPa over every hold node after the start."""
    y = np.asarray(y, dtype=np.float64)
    need(0 <= start < len(y)-1, 'Hold start index', 'F4', start=start)
    return float(np.max(np.abs(y[start+1:]-y[start])))/100.


def drift_row(cell, label, T, card_name, card, variant, modules, inputs):
    """Row fields are the m3_dt TABLE subset; a non-finite output is recorded (m3_dt.py:828-834)."""
    base = dict(model=cell['model'], N=cell['N'], seed=cell['seed'], prefix=label, T=T, card=card_name)
    try:
        y = run_kernel(cell, card, variant, modules, inputs)
        y = np.asarray(y, dtype=np.float64)
        G3.require(y.shape == card['t'].shape and bool(np.all(np.isfinite(y))),
                   'Non-finite model output', 'nonfinite')
    except G3Failure as exc:
        if exc.category != 'nonfinite':
            raise OpeningFailure('F4', 'Drift forward failed', failure_category=exc.category, detail=str(exc)) from exc
        return dict(base, drift_formal_D=MISSING, failure=str(exc))
    return dict(base, drift_formal_D=formal_drift(y, card['hold_start']))


def hold_cards(specs):
    rows = []
    for label, amplitude in HOLD_PREFIXES.items():
        for i, T in enumerate(HOLD_TS):
            relative = 'M3/main/%s/%02d' % (label, i)
            spec = specs[relative]
            need(spec['material'] == 'M3' and spec['metadata']['T'] == T and spec['metadata']['prefix'] == label
                 and [tuple(p) for p in spec['phases']] == [(0., 0.), (1., amplitude), (1.+T, amplitude)],
                 'Hold card', 'F4', relative=relative)
            rows.append((relative, label, T, spec))
    need(len(rows) == 22, '22 hold cards', 'F4')
    return rows


def drift_table(cells, variant, *, specs, scope, modules, inputs, gate):
    """-> (rows, tasks not dispatched).  The F9 gate is checked before every card x model forward."""
    rows = []
    cards = hold_cards(specs)
    total = len(cards)*len(cells)
    for relative, label, T, spec in cards:
        scope.admit(relative)
        card = card_input(spec)
        for cell in cells:
            need(cell['family'] == 'M3' and cell['model'] in ('GRU', 'RNO') and cell['status'] == 'OK',
                 'Drift needs an M3 GRU/RNO checkpoint', 'F4', cell=(cell['model'], cell['N'], cell['seed']))
            if not gate.may_dispatch():
                return rows, total-len(rows)
            rows.append(gate.run([cell['model'], cell['N'], cell['seed'], relative],
                                 lambda: drift_row(cell, label, T, relative, card, variant, modules, inputs)))
    return rows, 0


# --------------------------------------------------------------------------------------
# Plans (OPENING_CARD:342,344,341)
# --------------------------------------------------------------------------------------
def _keys(lock_rows, material, roles, prefix):
    return [r for r in lock_rows if r['material'] == material and r['test_role'] in roles
            and r['key'].startswith(prefix)]


def _cells(pairs):
    out = []
    for family, model in pairs:
        for n in NS:
            for seed in ((None,) if model in B_MODELS else SEEDS[family]):
                out.append((family, model, n, seed))
    return out


def plan(stage, lock_rows):
    """-> list of ((family, model, N, seed), lock rows)."""
    main_all = _keys(lock_rows, 'M1', ('ID', 'axis_UT', 'axis_order', 'axis_amplitude', 'axis_cycles'), 'main/')
    main_ut = _keys(lock_rows, 'M1', ('axis_UT',), 'main/')
    s1 = _keys(lock_rows, 'M1', ('new_prefix',), 'S1/')
    s2 = _keys(lock_rows, 'M1', ('axis',), 'S2/')
    m3_id = _keys(lock_rows, 'M3', ('ID',), 'main/')
    s2_learning = [(f, m) for f in ('F0', 'Fx') for m in ('GRU', 'RNO', 'e2')]
    s2_d3 = [(f, 'D3') for f in ('F0', 'Fx')]
    s2_b2 = [(f, 'B2') for f in ('F0', 'Fx')]
    m3 = [('M3', m) for m in ('GRU', 'RNO')]
    if stage == 'STEP2A_FORWARD':
        groups = ((_cells([('main', m) for m in ('GRU', 'window', 'RNO', 'e2')]), main_all),
                  (_cells([('main', m) for m in B_MODELS]), main_all),
                  (_cells([('S1', m) for m in ('GRU', 'RNO', 'e2')]), s1),
                  (_cells(s2_learning+s2_d3+s2_b2), s2))
    elif stage == 'STEP2C_REPORT':
        groups = ((_cells(s2_learning+s2_d3+s2_b2), main_ut), (_cells(m3), m3_id))
    else:
        raise OpeningFailure('F4', 'No path plan for this stage', stage=stage)
    return [(cell, paths) for cells, paths in groups for cell in cells]


def drift_plan():
    return _cells([('M3', 'GRU'), ('M3', 'RNO')])


def write_manifest(out, stage, mode, outputs):
    """Run record: both card SHA256, program SHA256, every pin, environment (OPENING_CARD:275)."""
    import datetime as dt
    out = Path(out)
    payload = dict(schema='OPENING_RUN_MANIFEST_V1', stage=stage, mode=mode, card=dict(CARD),
                   program=dict(path='execution_stage3/opening/test_forward.py',
                                sha256=sha(Path(__file__).read_bytes())),
                   pinned=dict(PINNED), loaded_project_modules=audit_loaded(PINNED),
                   command=' '.join([sys.executable, '-B']+sys.argv), cwd=str(Path.cwd()),
                   utc=dt.datetime.now(dt.timezone.utc).isoformat(), python=sys.version,
                   numpy=np.__version__,
                   threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                           'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')},
                   outputs=outputs)
    G3.dump_new(out/'MANIFEST.json', payload)
    need(len((out/'MANIFEST.json').read_bytes()) > 0, 'Empty MANIFEST after write', 'F4')


class CostGate(d34.CostGate):
    """OPENING_CARD:128: over 1.5 x the step estimate no new task is dispatched; running ones finish.
    README_D1_FIX §2.1: unified record, prior from the ledger, unknown prior blocks dispatch."""

    def __init__(self, stage, *, clock=None, prior=0., unknown=()):
        need(stage in COST_ESTIMATE_CPU_H, 'No D3 cost estimate for this stage', 'F4', stage=stage)
        super().__init__(stage, COST_ESTIMATE_CPU_H[stage]*COST_FACTOR*3600., prior=prior,
                         unknown=unknown, clock=clock)

    def record(self, status, not_dispatched):
        return super().record(status, not_dispatched, card=dict(CARD),
                              estimate_cpu_h=COST_ESTIMATE_CPU_H[self.stage], factor=COST_FACTOR)


def _write_cost(path, gate, status, not_dispatched):
    """Atomic replace (README_D1_FIX §2.1), so a killed run leaves the last completed value."""
    path = Path(path)/'COST.json'
    d34.write_cost(path, gate.record(status, not_dispatched))
    need(len(path.read_bytes()) > 0, 'Empty COST.json after write', 'F4')
    return sha(path.read_bytes())


def _finish_cost(out, gate, status, not_dispatched):
    return _write_cost(out, gate, status, not_dispatched)


def _stop_f9(gate, not_dispatched):
    raise OpeningFailure('F9', 'CPU cost over 1.5 x the step estimate: dispatch stopped',
                         stage=gate.stage, spent_seconds=gate.spent(), limit_seconds=gate.limit_seconds,
                         tasks_completed=len(gate.tasks), tasks_not_dispatched=not_dispatched,
                         unknown=gate.unknown)


def run_forward(stage, lock_rows, out, *, specs, scope, modules, inputs, retrieved=None, clock=None,
                prior=0., unknown=()):
    """Write PREDICTIONS/*.npz and PRED_INDEX.json for one base stage (OPENING_CARD:47,48,254).

    Serial, one thread: within the <= 12 worker bound of OPENING_CARD:33.  The F9 gate is checked
    before every cell.  A stopped run keeps its npz files and a PARTIAL index (not PRED_INDEX.json,
    so no later step can take it for a complete table), then raises F9 (README_D3 约定 17).
    """
    out = Path(out)
    folder = out/'PREDICTIONS'
    folder.mkdir(parents=False, exist_ok=False)
    gate = CostGate(stage, clock=clock, prior=prior, unknown=unknown)
    gate.attach(out/'COST.json')
    gate.write('RUNNING')
    tasks = [(key, locks) for key, locks in plan(stage, lock_rows) if locks]
    rows = []
    for position, ((family, model, n, seed), locks) in enumerate(tasks):
        if not gate.may_dispatch():
            remaining = len(tasks)-position
            digest = write_index(out/'PRED_INDEX_PARTIAL.json', rows, stage=stage, mode=scope.mode)
            cost = _finish_cost(out, gate, 'F9_STOPPED', remaining)
            write_manifest(out, stage, scope.mode, {'PRED_INDEX_PARTIAL.json': digest, 'COST.json': cost})
            _stop_f9(gate, remaining)

        def task():
            kwargs = {} if model in B_MODELS else dict(retrieved=retrieved)
            cell = load_cell(family, model, n, seed, inputs, **kwargs)
            entries = [path_entry(lock, specs[lock['relative_path']]) for lock in locks]
            return forward_cell(cell, 'base', entries, folder, specs=specs, scope=scope,
                                modules=modules, inputs=inputs)
        rows.extend(gate.run([family, model, n, seed], task))
    digest = write_index(out/'PRED_INDEX.json', rows, stage=stage, mode=scope.mode,
                         extra=(dict(d1a_state=d1a_states(specs, inputs))
                                if stage == 'STEP2A_FORWARD' and scope.mode == 'formal' else None))
    cost = _finish_cost(out, gate, 'COMPLETE', 0)
    write_manifest(out, stage, scope.mode, {'PRED_INDEX.json': digest, 'COST.json': cost})
    return dict(rows=len(rows), index_sha256=digest, cost_sha256=cost)


def run_drift(out, *, specs, scope, modules, inputs, variant='base', retrieved=None, clock=None,
              prior=0., unknown=()):
    """STEP0_M3_DRIFT (OPENING_CARD:62,267): DRIFT.json, card parameters and checkpoints only."""
    gate = CostGate('STEP0_M3_DRIFT', clock=clock, prior=prior, unknown=unknown)
    gate.attach(Path(out)/'COST.json')
    cells = [load_cell(family, model, n, seed, inputs, retrieved=retrieved)
             for family, model, n, seed in drift_plan()]
    rows, not_dispatched = drift_table(cells, variant, specs=specs, scope=scope, modules=modules,
                                       inputs=inputs, gate=gate)
    name = 'DRIFT.json' if not_dispatched == 0 else 'DRIFT_PARTIAL.json'
    path = Path(out)/name
    G3.dump_new(path, dict(schema='OPENING_DRIFT_V1', variant=variant, card=dict(CARD), rows=rows))
    digest = sha(path.read_bytes())
    cost = _finish_cost(out, gate, 'COMPLETE' if not_dispatched == 0 else 'F9_STOPPED', not_dispatched)
    write_manifest(out, 'STEP0_M3_DRIFT', scope.mode, {name: digest, 'COST.json': cost})
    if not_dispatched:
        _stop_f9(gate, not_dispatched)
    return dict(rows=len(rows), sha256=digest, cost_sha256=cost)


# --------------------------------------------------------------------------------------
# Unit tests: constructed examples only, no dataset, no checkpoint
# --------------------------------------------------------------------------------------
class _Report:
    def __init__(self):
        self.rows = []

    def ok(self, name, passed, **details):
        self.rows.append(dict(name=name, ok=bool(passed), **details))

    @property
    def passed(self):
        return all(r['ok'] for r in self.rows)


def _raises(function, category):
    try:
        function()
    except OpeningFailure as exc:
        return exc.category == category
    return False


def _raises_any(function, kind):
    try:
        function()
    except kind:
        return True
    return False


def _norm():
    return dict(q_mean=0., q_std=1., dt_mean=0., dt_std=1., rms=1.)


def _lock(material, role, key):
    return dict(material=material, test_role=role, key=key, relative_path=material+'/'+key)


def _constructed_lock():
    rows = [_lock('M1', 'ID', 'main/ID/%02d' % i) for i in range(16)]
    rows += [_lock('M1', 'axis_UT', 'main/axis_UT/%02d' % i) for i in range(13)]
    rows += [_lock('M1', 'axis_order', 'main/axis_order/%02d' % i) for i in range(4)]
    rows += [_lock('M1', 'axis_amplitude', 'main/axis_amplitude/%02d' % i) for i in range(5)]
    rows += [_lock('M1', 'axis_cycles', 'main/axis_cycles/%02d' % i) for i in range(3)]
    rows += [_lock('M1', 'new_prefix', 'S1/new_prefix/00')]
    rows += [_lock('M1', 'axis', 'S2/axis/%02d' % i) for i in range(13)]
    rows += [_lock('M3', 'ID', 'main/ID/%02d' % i) for i in range(16)]
    rows += [_lock('M3', 'H_el', 'main/H_el/%02d' % i) for i in range(11)]
    rows += [_lock('M3', 'H_pl', 'main/H_pl/%02d' % i) for i in range(11)]
    return rows


class _StubInputs:
    normalization = {'M1/main': {'4': {'tag': 'bound'}}}

    def norm(self, data, n):
        return dict(_norm())


def _with_stub(kernel):
    """Run forward_cell with an injected kernel; returns (rows, npz names)."""
    global run_kernel
    original = run_kernel
    run_kernel = kernel
    try:
        with tempfile.TemporaryDirectory() as folder:
            specs = {'constructed/a': _m1_spec(), 'constructed/b': _m1_spec()}
            paths = [dict(path_key='k/a', relative_path='constructed/a', axis='ID', value=0),
                     dict(path_key='k/b', relative_path='constructed/b', axis='ID', value=1)]
            cell = dict(family='main', model='GRU', N=4, seed=0, start=None, valid_starts=None,
                        status='OK', reason='', theta=np.zeros(1), norm=_norm())
            rows = forward_cell(cell, 'base', paths, folder, specs=specs, scope=Scope('constructed'),
                                modules=None, inputs=None)
            with np.load(Path(folder)/rows[0]['file'], allow_pickle=False) as z:
                names = sorted(z.files)
            return rows, names
    finally:
        run_kernel = original


def _m1_spec():
    # Two load-rest cycles, constructed values: a jump at every load start and unload.
    return dict(material='M1', key='constructed/m1', metadata=dict(UT=1),
                phases=[(.2, 100., 100.), (1., 0., 0.), (.2, 300., 300.), (1., 0., 0.)])


def unit_tests():
    r = _Report()
    r.ok('N1 card categories', all(_card_category(x) == y for x, y in (('F1', 'F3'), ('F2', 'F2'), ('F3', 'F3'), ('F4', 'F4'), ('F6', 'F6'), ('F7', 'F7'), ('F9', 'F9'), ('F10', 'F10'), ('F11', 'F11'), ('F5', 'F4'), ('X', 'F4'), (None, 'F4'))))
    # ------ card inputs
    spec = _m1_spec()
    card = card_input(spec)
    table = MS.card_table(spec['phases'])
    r.ok('m1_card_equals_card_table', GD.bit_equal(card['t'], table['t']) and GD.bit_equal(card['x'], table['qL'])
         and GD.bit_equal(card['xr'], table['qR']))
    jumps = [n for n in card['table']['nodes'] if n.jump]
    r.ok('m1_jump_nodes_have_two_sides', len(jumps) >= 3 and all(n.qleft != n.qright for n in jumps)
         and card['x'][0] == 0. and card['xr'][0] == 100., jumps=len(jumps))
    r.ok('m1_left_right_not_swapped', not GD.bit_equal(card['x'], card['xr']))
    r.ok('m1_placeholder_target_is_nonzero', bool(np.all(card['target'] == 1.)))
    hold = dict(material='M3', key='constructed/h', metadata=dict(T=7.3, prefix='H_el'),
                phases=[(0., 0.), (1., .01), (8.3, .01)])
    cardh = card_input(hold)
    r.ok('m3_hold_prefix_20_pieces', cardh['hold_start'] == 20 and cardh['t'][20] == 1. and cardh['x'][20] == .01
         and cardh['x'][10] == .005, nodes=int(cardh['nodes']))
    r.ok('m3_hold_tail_is_geometric_from_1', GD.bit_equal(cardh['t'][21:], np.array(geometric(1., 8.3))))
    r.ok('m3_hold_right_equals_left', GD.bit_equal(cardh['x'], cardh['xr']))
    walk = dict(material='M3', key='constructed/w', metadata=dict(seed=1),
                phases=[(0., 0.), (.25, .001), (.75, -.002)])
    cardw = card_input(walk)
    r.ok('m3_walk_nodes_are_the_knots', cardw['t'].tolist() == [0., .25, .75]
         and cardw['x'].tolist() == [0., .001, -.002] and 'hold_start' not in cardw)
    # ------ axis/value
    specs = {'UT': dict(metadata=dict(UT=200)), 'float': dict(metadata=dict(UT=.02)),
             'T': dict(metadata=dict(T=.5, prefix='H_el')),
             'S1': dict(metadata={}, phases=[(.8, 700., 700.), (200., 0., 0.)])}
    a1 = axis_value(_lock('M1', 'axis_UT', 'main/axis_UT/11'), specs['UT'])
    r.ok('axis_ut_int_stays_int', a1 == ('UT', 200) and type(a1[1]) is int, value=a1[1])
    r.ok('axis_ut_int_is_not_encoded', G3.encode(a1[1]) == 200)
    a2 = axis_value(_lock('M1', 'axis', 'S2/axis/00'), specs['float'])
    r.ok('axis_s2_float', a2 == ('S2axis', .02) and type(a2[1]) is float)
    a3 = axis_value(_lock('M1', 'new_prefix', 'S1/new_prefix/00'), specs['S1'])
    r.ok('axis_s1_seconds', a3 == ('S1', 200) and type(a3[1]) is int)
    a4 = axis_value(_lock('M3', 'H_pl', 'main/H_pl/02'), specs['T'])
    r.ok('axis_m3_hold_T', a4 == ('M3_H_pl', .5))
    a5 = axis_value(_lock('M3', 'ID', 'main/ID/07'), dict(metadata={}))
    r.ok('axis_m3_id_ordinal', a5 == ('M3_ID', 7))
    a6 = axis_value(_lock('M1', 'axis_order', 'main/axis_order/03'), dict(metadata={}))
    r.ok('axis_order_ordinal', a6 == ('order', 3))
    r.ok('s1_requires_one_rest', _raises(lambda: rest_seconds([(1., 0., 0.), (2., 0., 0.)]), 'F4'))
    # ------ variants
    r.ok('variant_rno025', kernel_options('RNO', 'M_rno025') == dict(rno_cap=.025))
    r.ok('variant_e2refine', kernel_options('e2', 'M_e2refine') == dict(load_scale=.5, rest_scale=.5))
    r.ok('variant_e2_joint_is_finest', kernel_options('e2', 'JOINT') == dict(load_scale=.5, rest_scale=.5,
                                                                             root_tier='tight'))
    r.ok('variant_b_base_is_h0_ordinary', kernel_options('B2', 'base') == dict(half=False, tier='ordinary'))
    r.ok('variant_b_joint', kernel_options('B3', 'JOINT') == dict(half=True, tier='tight'))
    r.ok('variant_d3_joint', kernel_options('D3', 'JOINT') == dict(step_cap=.0125))
    r.ok('variant_not_applicable_stops', _raises(lambda: kernel_options('GRU', 'M_rno025'), 'F4')
         and _raises(lambda: kernel_options('RNO', 'M_e2tight'), 'F4'))
    r.ok('truth_variant_refuses_forward', _raises(lambda: kernel_options('RNO', 'T_L3'), 'F4'))
    r.ok('gru_joint_reuses_base', reuses_base('GRU', 'JOINT') and reuses_base('window', 'JOINT')
         and not reuses_base('RNO', 'JOINT'))
    base_row = dict(model='RNO', variant='base', file='a.npz', sha256='0'*64)
    r.ok('relabel_keeps_file', relabel_rows([base_row], 'T_tight') == [dict(base_row, variant='T_tight')])
    r.ok('relabel_refuses_model_side', _raises(lambda: relabel_rows([base_row], 'M_rno025'), 'F4'))
    # ------ status
    for category, status in (('nonfinite', 'nonfinite'), ('solver_failure', 'solver_failure'),
                             ('solver_exhaustion_200', 'solver_failure'), ('domain_failure', 'solver_failure'),
                             ('budget_truncation', 'budget_truncated'),
                             ('precision_insufficient', 'precision_insufficient')):
        r.ok('status_'+category, failure_status(G3Failure(category, 'x')) == status)
    r.ok('status_text_rules', failure_status(ValueError('budget_truncation at node 3')) == 'budget_truncated'
         and failure_status(ValueError('math range overflow')) == 'nonfinite'
         and failure_status(ValueError('bracketing root failed')) == 'solver_failure')
    r.ok('status_python_math_range_error',
         failure_status(OverflowError('math range error')) == 'nonfinite'
         and failure_status(FloatingPointError('numeric error')) == 'nonfinite')
    r.ok('status_software_failure_stops', _raises(lambda: failure_status(G3Failure('software_failure', 'x')), 'F4'))
    r.ok('status_unknown_text_stops', _raises(lambda: failure_status(ValueError('bad shape')), 'F4'))
    # ------ forward_cell with injected kernels
    good = lambda cell, card, variant, modules, inputs: card['x']*2.      # noqa: E731

    def mixed(cell, card, variant, modules, inputs):
        if mixed.calls == 0:
            mixed.calls += 1
            raise G3Failure('solver_failure', 'constructed')
        return card['x']*np.inf
    mixed.calls = 0
    rows, names = _with_stub(good)
    r.ok('cell_writes_locked_npz_keys', names == ['k/a/t', 'k/a/y_left', 'k/b/t', 'k/b/y_left'], names=names)
    required = ('family', 'model', 'N', 'seed', 'start', 'variant', 'path_key', 'relative_path', 'axis',
                'value', 'file', 'sha256', 'status', 'reason', 'cpu_seconds', 'valid_starts')
    r.ok('cell_row_fields', all(all(k in row for k in required) for row in rows))
    r.ok('cell_sha_is_64_hex', all(len(row['sha256']) == 64 and int(row['sha256'], 16) >= 0 for row in rows))
    r.ok('cell_status_ok', [row['status'] for row in rows] == ['OK', 'OK'])
    rows2, names2 = _with_stub(mixed)
    r.ok('cell_failures_keep_rows', [row['status'] for row in rows2] == ['solver_failure', 'nonfinite'], rows=len(rows2))
    r.ok('cell_failures_write_no_array', names2 == [])
    r.ok('cell_failure_keeps_reason', rows2[0]['reason'] == 'constructed' and rows2[1]['reason'] != '')
    r.ok('cell_wrong_shape_stops', _raises(lambda: _with_stub(lambda c, d, v, m, i: np.zeros(2)), 'F4'))
    r.ok('cell_program_defect_stops', _raises(lambda: _with_stub(
        lambda c, d, v, m, i: (_ for _ in ()).throw(G3Failure('software_failure', 'x'))), 'F4'))
    # A cell with no checkpoint keeps every row and runs no forward.
    with tempfile.TemporaryDirectory() as folder:
        cell = missing_cell('Fx', 'D3', 64, 20, 'training software_failure; no selectable checkpoint')
        paths = [dict(path_key='k/%d' % i, relative_path='constructed/x', axis='S2axis', value=i) for i in range(13)]
        rows3 = forward_cell(cell, 'base', paths, folder, specs={}, scope=Scope('constructed'),
                             modules=None, inputs=None)
    r.ok('missing_cell_13_rows', len(rows3) == 13 and {row['status'] for row in rows3} == {'optimization_failure'}
         and all(row['cpu_seconds'] == 0. for row in rows3))
    # ------ B annotation
    record = dict(start=11, valid_starts=9, best=dict(theta=[-1.]*12))
    b = b_cell_from_record('main', 'B2', 4, record)
    r.ok('b_annotation', b['seed'] is None and b['start'] == 11 and b['valid_starts'] == 9 and b['status'] == 'OK')
    bz = b_cell_from_record('Fx', 'B2', 4, dict(start=None, valid_starts=0, best=None))
    r.ok('b_zero_valid_starts_is_a_failure_row', bz['status'] == 'optimization_failure' and bz['valid_starts'] == 0)
    r.ok('b_valid_starts_must_be_int', _raises(lambda: b_cell_from_record('main', 'B2', 4, dict(record, valid_starts=9.)), 'F3'))
    r.ok('b_valid_starts_range', _raises(lambda: b_cell_from_record('main', 'B2', 4, dict(record, valid_starts=13)), 'F3'))
    r.ok('b_start_range', _raises(lambda: b_cell_from_record('main', 'B2', 4, dict(record, start=0)), 'F3'))
    r.ok('b_theta_dimension', _raises(lambda: b_cell_from_record('main', 'B2', 4, dict(record, best=dict(theta=[1.]))), 'F3'))
    # ------ checkpoints
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder)
        tasks = {('main', 'GRU'): (run, 'T_N{n:02d}_seed{s:02d}'), ('Fx', 'e2'): None}
        r.ok('unbound_run_is_F1', _raises(lambda: learning_cell('Fx', 'e2', 4, 20, _StubInputs(), tasks=tasks), 'F1'))
        r.ok('absent_task_is_F1', _raises(lambda: learning_cell('main', 'GRU', 4, 0, _StubInputs(), tasks=tasks), 'F1'))
        failed = run/'T_N04_seed00_FAILED'
        failed.mkdir()
        (failed/'RESULT.json').write_text(json.dumps(dict(state=dict(status='software_failure'))), encoding='utf-8')
        fc = learning_cell('main', 'GRU', 4, 0, _StubInputs(), tasks=tasks)
        r.ok('failed_task_is_a_failure_row', fc['status'] == 'optimization_failure' and 'software_failure' in fc['reason'])
        (run/'T_N04_seed01').mkdir()

        def absent(*a, **k):
            return dict(status='MISSING')

        def corrupt(*a, **k):
            raise G3Failure('software_failure', 'Checkpoint SHA256 differs from JOURNAL')
        r.ok('absent_npz_is_F3', _raises(lambda: learning_cell('main', 'GRU', 4, 1, _StubInputs(), tasks=tasks, read=absent), 'F3'))
        r.ok('corrupt_checkpoint_is_F3', _raises(lambda: learning_cell('main', 'GRU', 4, 1, _StubInputs(), tasks=tasks, read=corrupt), 'F3'))

        def good_ck(*a, **k):
            return dict(status='OK', theta=np.zeros(1), binding=dict(normalization={'tag': 'other'}))
        r.ok('normalization_binding_is_F3', _raises(lambda: learning_cell('main', 'GRU', 4, 1, _StubInputs(), tasks=tasks, read=good_ck), 'F3'))
    # ------ returned checkpoints (README_D3 :73-74, 2026-11-10)
    r.ok('fx_e2_is_bound', TASKS['Fx', 'e2'] is not None and TASKS['Fx', 'e2'][0] == FX_E2)
    r.ok('no_task_is_unbound', all(entry is not None for entry in TASKS.values()))
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        (base/'retrieved'/'RUN_A'/'T_N04_seed00'/'checkpoints').mkdir(parents=True)
        (base/'runs'/'RUN_A'/'T_N04_seed00').mkdir(parents=True)
        (base/'runs'/'RUN_B').mkdir()
        saved = globals()['RETRIEVED']
        try:
            globals()['RETRIEVED'] = base/'retrieved'
            r.ok('retrieved_dir_uses_the_returned_copy',
                 retrieved_dir(base/'runs'/'RUN_A') == base/'retrieved'/'RUN_A')
            r.ok('retrieved_dir_absent_reads_in_situ', retrieved_dir(base/'runs'/'RUN_B') is None)
            seen = {}

            def fake_read(task_dir, **kwargs):
                seen.update(kwargs, task_dir=Path(task_dir))
                return dict(status='OK', theta=np.zeros(1), binding=dict(normalization={'tag': 'bound'}))

            cell = learning_cell('main', 'GRU', 4, 0, _StubInputs(), read=fake_read,
                                 tasks={('main', 'GRU'): (base/'runs'/'RUN_A', 'T_N{n:02d}_seed{s:02d}')})
            r.ok('learning_cell_passes_the_retrieved_npz_dir',
                 seen.get('npz_dir') == base/'retrieved'/'RUN_A' and cell['status'] == 'OK',
                 npz_dir=str(seen.get('npz_dir')))
        finally:
            globals()['RETRIEVED'] = saved

    # ------ drift
    r.ok('drift_uses_all_hold_nodes', formal_drift([0., 7., 100., 7., 50.], 1) == .93)
    r.ok('drift_excludes_prefix', formal_drift([1000., 0., 0., 1.], 1) == .01)
    r.ok('drift_is_over_100_mpa', formal_drift([0., 200.], 0) == 2.)
    r.ok('drift_needs_a_hold', _raises(lambda: formal_drift([0., 1.], 1), 'F4'))
    original = run_kernel
    try:
        globals()['run_kernel'] = lambda c, d, v, m, i: np.array([0., 1., np.nan])
        row = drift_row(dict(model='RNO', N=4, seed=0), 'H_el', 1, 'constructed/h', dict(t=np.zeros(3), hold_start=1), 'base', None, None)
    finally:
        globals()['run_kernel'] = original
    r.ok('drift_nonfinite_is_recorded', row['drift_formal_D'] == MISSING and 'failure' in row)
    # ------ constructed forward through the real kernels (untrained parameters)
    modules = Modules()
    GD.thread_setup()
    theta_gru, theta_rno = initialize('GRU', 0, 1.), initialize('RNO', 0, 1.)
    cg = dict(family='M3', model='GRU', N=4, seed=0, theta=theta_gru, norm=_norm())
    cr = dict(family='M3', model='RNO', N=4, seed=0, theta=theta_rno, norm=_norm())
    y_g = run_kernel(cg, cardh, 'base', modules, None)
    y_r = run_kernel(cr, cardh, 'base', modules, None)
    y_r2 = run_kernel(cr, cardh, 'M_rno025', modules, None)
    r.ok('gru_forward_shape', y_g.shape == cardh['t'].shape and bool(np.all(np.isfinite(y_g))))
    r.ok('rno_forward_shape', y_r.shape == cardh['t'].shape and bool(np.all(np.isfinite(y_r))))
    r.ok('rno_variant_changes_output', not GD.bit_equal(y_r, y_r2))
    r.ok('rno_output_ignores_target', GD.bit_equal(y_r, run_kernel(cr, dict(cardh, target=np.ones(cardh['nodes'])*3.), 'base', modules, None)))
    r.ok('gru_prefix_output_starts_at_zero', float(y_g[0]) == 0. and float(y_r[0]) == 0.)
    # ------ scopes
    smoke = Scope('smoke', tests=('M1/main/ID/00',), whitelist=('M1/main/validation/00',))
    r.ok('scope_smoke_admits_validation', smoke.admit('M1/main/validation/00') == 'M1/main/validation/00')
    r.ok('scope_smoke_refuses_test', _raises(lambda: smoke.admit('M1/main/ID/00'), 'F10'))
    r.ok('scope_smoke_refuses_unlisted', _raises(lambda: smoke.admit('M1/other'), 'F10'))
    formal = Scope('formal', tests=('M1/main/ID/00',), stage='STEP2A_FORWARD')
    r.ok('scope_formal_admits_test', formal.admit('M1/main/ID/00') == 'M1/main/ID/00')
    r.ok('scope_formal_refuses_training', _raises(lambda: formal.admit('M1/main/validation/00'), 'F10'))
    r.ok('scope_formal_refuses_other_stage', _raises(lambda: Scope('formal', stage='STEP3_DECIDE'), 'F10'))
    # ------ plans (OPENING_CARD:341,342,344)
    lock = _constructed_lock()
    a = plan('STEP2A_FORWARD', lock)
    rows_a = sum(len(paths) for _, paths in a)
    r.ok('plan_2a_rows', rows_a == 7520, rows=rows_a)
    r.ok('plan_2a_no_training', all(len(paths) in (41, 1, 13) for _, paths in a))
    missing_d3 = sum(len(paths) for c, paths in a if c == ('Fx', 'D3', 64, 20))
    r.ok('plan_2a_failed_unit_13_rows', missing_d3 == 13)
    c = plan('STEP2C_REPORT', lock)
    rows_c = sum(len(paths) for _, paths in c)
    r.ok('plan_2c_rows', rows_c == 3530, rows=rows_c)
    r.ok('plan_2c_failed_unit_13_rows', sum(len(paths) for k, paths in c if k == ('Fx', 'D3', 64, 20)) == 13)
    r.ok('plan_drift_cells', len(drift_plan()) == 50 and len(drift_plan())*22 == 1100)
    r.ok('plan_unknown_stage_stops', _raises(lambda: plan('STEP3_DECIDE', lock), 'F4'))
    r.ok('plan_b_seed_null', all(k[3] is None for k, _ in a if k[1] in B_MODELS)
         and sum(1 for k, _ in a if k[1] in B_MODELS) == 25)
    # ------ runners, with injected checkpoints and kernels
    def stub_cell(family, model, n, seed, inputs, **kwargs):
        return dict(family=family, model=model, N=n, seed=seed, start=None if seed is not None else 1,
                    valid_starts=None if seed is not None else 12, status='OK', reason='',
                    theta=np.zeros(1), norm=_norm())
    saved = load_cell, run_kernel
    try:
        globals()['load_cell'] = stub_cell
        globals()['run_kernel'] = lambda c, d, v, m, i: d['x']*2.+1.
        with tempfile.TemporaryDirectory() as folder:
            s1 = dict(_lock('M1', 'new_prefix', 'S1/new_prefix/00'), relative_path='constructed/s1')
            spec = dict(_m1_spec(), phases=[(.2, 100., 100.), (2., 0., 0.), (.2, 300., 300.), (2., 0., 0.)])
            done = run_forward('STEP2A_FORWARD', [s1], folder, specs={'constructed/s1': spec},
                               scope=Scope('constructed'), modules=None, inputs=None)
            index = json.loads((Path(folder)/'PRED_INDEX.json').read_text(encoding='utf-8'))
            r.ok('run_forward_writes_index', done['rows'] == 75 and len(index['rows']) == 75
                 and index['card'] == CARD and index['rows'][0]['axis'] == 'S1' and index['rows'][0]['value'] == 2,
                 rows=done['rows'])
            r.ok('run_forward_seed_range', {row['seed'] for row in index['rows']} == set(SEEDS['S1']))
            manifest = json.loads((Path(folder)/'MANIFEST.json').read_text(encoding='utf-8'))
            r.ok('run_forward_manifest_has_card', manifest['card'] == CARD and len(manifest['card']['section0_sha256']) == 64
                 and len(manifest['card']['protocol_sha256']) == 64 and manifest['outputs']['PRED_INDEX.json'] == done['index_sha256'])
            r.ok('run_forward_npz_exist', len(list((Path(folder)/'PREDICTIONS').glob('*.npz'))) == 75)
            r.ok('run_forward_refuses_existing_folder', _raises_any(lambda: run_forward(
                'STEP2A_FORWARD', [s1], folder, specs={'constructed/s1': spec}, scope=Scope('constructed'),
                modules=None, inputs=None), FileExistsError))
        hold_specs = {}
        for label, amplitude in HOLD_PREFIXES.items():
            for i, T in enumerate(HOLD_TS):
                hold_specs['M3/main/%s/%02d' % (label, i)] = dict(
                    material='M3', key='main/%s/%02d' % (label, i), metadata=dict(T=T, prefix=label),
                    phases=[(0., 0.), (1., amplitude), (1.+T, amplitude)])
        scope_m3 = Scope('formal', tests=hold_specs, stage='STEP0_M3_DRIFT')
        with tempfile.TemporaryDirectory() as folder:
            done = run_drift(folder, specs=hold_specs, scope=scope_m3, modules=None, inputs=None)
            drift = json.loads((Path(folder)/'DRIFT.json').read_text(encoding='utf-8'))
            first = drift['rows'][0]
            fields = {'model', 'N', 'seed', 'prefix', 'T', 'card', 'drift_formal_D'}
            r.ok('run_drift_1100_rows', done['rows'] == 1100 and set(first) == fields, rows=done['rows'])
            r.ok('run_drift_value_is_encoded', set(first['drift_formal_D']) == {'value', 'hex'})
        r.ok('run_drift_refused_outside_formal', _raises(lambda: run_drift(
            tempfile.gettempdir(), specs=hold_specs, scope=Scope('smoke', whitelist=()), modules=None, inputs=None), 'F10'))
    finally:
        globals()['load_cell'], globals()['run_kernel'] = saved
    # ------ F9 cost gate (OPENING_CARD:128,353); the clock is injected
    gate = CostGate('STEP2A_FORWARD', clock=lambda: 0.)
    r.ok('f9_limit_is_1p5_times_estimate', gate.limit_seconds == 63720.)
    r.ok('f9_drift_estimate_is_point01', CostGate('STEP0_M3_DRIFT', clock=lambda: 0.).limit_seconds == 540.)
    r.ok('f9_unknown_stage_stops', _raises(lambda: CostGate('STEP4_STABILITY'), 'F4'))
    now = [0.]
    edge = CostGate('STEP2C_REPORT', clock=lambda: now[0])
    now[0] = edge.limit_seconds
    r.ok('f9_at_limit_still_dispatches', edge.may_dispatch())
    now[0] = math.nextafter(edge.limit_seconds, math.inf)
    r.ok('f9_over_limit_stops', not edge.may_dispatch())
    saved = load_cell, run_kernel
    calls = [0]
    clock = [0.]

    def costly(c, d, v, m, i):
        calls[0] += 1
        clock[0] += 3000.
        return d['x']*2.+1.
    try:
        globals()['load_cell'] = stub_cell
        globals()['run_kernel'] = costly
        with tempfile.TemporaryDirectory() as folder:
            caught = None
            try:
                run_forward('STEP2A_FORWARD', [s1], folder, specs={'constructed/s1': spec}, scope=Scope('constructed'),
                            modules=None, inputs=None, clock=lambda: clock[0])
            except OpeningFailure as exc:
                caught = exc
            r.ok('f9_forward_raises_f9', caught is not None and caught.category == 'F9')
            r.ok('f9_forward_stops_dispatching', calls[0] == 22, forwards=calls[0])
            f = Path(folder)
            r.ok('f9_forward_keeps_completed_npz', len(list((f/'PREDICTIONS').glob('*.npz'))) == 22)
            partial = json.loads((f/'PRED_INDEX_PARTIAL.json').read_text(encoding='utf-8'))
            r.ok('f9_forward_partial_index', len(partial['rows']) == 22 and not (f/'PRED_INDEX.json').exists())
            cost = json.loads((f/'COST.json').read_text(encoding='utf-8'))
            r.ok('f9_forward_cost_record', cost['status'] == 'F9_STOPPED' and cost['tasks_completed'] == 22
                 and cost['tasks_not_dispatched'] == 53 and len(cost['tasks']) == 22
                 and cost['tasks'][0]['cpu_seconds']['value'] == 3000.)
            r.ok('f9_forward_manifest', 'PRED_INDEX_PARTIAL.json' in json.loads((f/'MANIFEST.json').read_text(encoding='utf-8'))['outputs'])
        calls[0], clock[0] = 0, 0.

        def costly_drift(c, d, v, m, i):
            calls[0] += 1
            clock[0] += 30.
            return np.arange(float(d['nodes']))
        globals()['run_kernel'] = costly_drift
        with tempfile.TemporaryDirectory() as folder:
            caught = None
            try:
                run_drift(folder, specs=hold_specs, scope=scope_m3, modules=None, inputs=None, clock=lambda: clock[0])
            except OpeningFailure as exc:
                caught = exc
            f = Path(folder)
            r.ok('f9_drift_raises_f9', caught is not None and caught.category == 'F9')
            r.ok('f9_drift_stops_dispatching', calls[0] == 19, forwards=calls[0])
            partial = json.loads((f/'DRIFT_PARTIAL.json').read_text(encoding='utf-8'))
            cost = json.loads((f/'COST.json').read_text(encoding='utf-8'))
            r.ok('f9_drift_keeps_partial', len(partial['rows']) == 19 and not (f/'DRIFT.json').exists()
                 and cost['status'] == 'F9_STOPPED' and cost['tasks_not_dispatched'] == 1081)
    finally:
        globals()['load_cell'], globals()['run_kernel'] = saved
    # ------ launcher order: a changed D3/D4 common module must not run (code copies only, no data)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for name in tuple(PINNED)+ENTRY_FILES:
            (copy/name).parent.mkdir(parents=True, exist_ok=True)
            (copy/name).write_bytes((ROOT/name).read_bytes())
        sentinel = copy/'COMMON_RAN'
        common = copy/'execution_stage3/opening/d3_d4_common.py'
        common.write_bytes(('from pathlib import Path\nPath(%r).write_text("x")\nraise SystemExit(7)\n' % str(sentinel)).encode('utf-8')+common.read_bytes())
        launched = subprocess.run([sys.executable, '-B', '-c', SMOKE_LAUNCH_CODE], cwd=folder, capture_output=True, text=True, timeout=120)
        r.ok('launcher_refuses_changed_common', launched.returncode != 0 and 'D3 pinned file changed' in launched.stderr, returncode=launched.returncode)
        r.ok('launcher_common_code_did_not_run', not sentinel.exists())
        old = subprocess.run([sys.executable, '-B', '-c', 'from execution_stage3.opening import d3_d4_common'],
                             cwd=folder, capture_output=True, text=True, timeout=120)
        r.ok('old_order_runs_changed_common_first', old.returncode == 7 and sentinel.exists(), returncode=old.returncode)
    # ------ D1A state rows: the extracted single-cell function keeps the base path bit for bit
    saved = load_cell, d7.b_arrays, d7.b_budget, d1a_state.readout
    seen = []
    fixed = dict(index=7, p=.25, A=np.arange(7.)+1., a=np.arange(7.)+2., w=np.arange(7.)+.5)

    def fake_readout(theta_arg, arrays, budget):
        seen.append((theta_arg, arrays, budget))
        return fixed
    try:
        globals()['load_cell'] = lambda family, model, n, seed, inputs, **k: dict(
            family=family, model=model, N=n, seed=seed, status='OK', theta=np.zeros(12))
        d7.b_arrays = lambda table, half: ('arrays', bool(half))
        d7.b_budget = lambda row, rms, count, tier: dict(tier=tier)
        d1a_state.readout = fake_readout
        base_rows = d1a_states({'M1/S2/axis/11': _m1_spec()}, _StubInputs())
        row_fields = set(base_rows[0])
        base_seen = list(seen)
        seen.clear()
        half = d1a_state_row('F0', 4, {'M1/S2/axis/11': _m1_spec()}, _StubInputs(), 'M_bhalf')
        tight = d1a_state_row('F0', 4, {'M1/S2/axis/11': _m1_spec()}, _StubInputs(), 'M_btight')
        joint = d1a_state_row('F0', 4, {'M1/S2/axis/11': _m1_spec()}, _StubInputs(), 'JOINT')
        base = d1a_state_row('F0', 4, {'M1/S2/axis/11': _m1_spec()}, _StubInputs(), 'base')
        variant_seen = list(seen)
    finally:
        globals()['load_cell'], d7.b_arrays, d7.b_budget, d1a_state.readout = saved
    required = {'family', 'model', 'N', 'seed', 'path_key', 'index', 'p', 'A', 'a', 'state', 'state_fields'}
    r.ok('d1a_states_are_ten_base_rows_without_variant',
         len(base_rows) == 10 and all(set(x) == required for x in base_rows)
         and [x['N'] for x in base_rows] == [4, 8, 16, 32, 64]*2
         and all(x['A'] == fixed['A'].tolist() and x['a'] == fixed['a'].tolist() for x in base_rows))
    r.ok('d1a_states_base_options_are_h0_ordinary',
         all(a[1] == ('arrays', False) and a[2] == dict(tier='ordinary') for a in base_seen))
    def before_extraction():
        """The d1a_states body of the pre-extraction version, on the same stubs and specs."""
        states = []
        for family in ('F0', 'Fx'):
            for n in NS:
                cell = load_cell(family, 'B2', n, None, _StubInputs())
                arrays = d7.b_arrays(card_input(_m1_spec())['table'], False)
                row = dict(family=FAMILY_DATA[family], model='B2', N=n, theta=cell['theta'])
                readout = d1a_state.readout(cell['theta'], arrays, dict(tier='ordinary'))
                states.append(dict(family=family, model='B2', N=n, seed=None, path_key='S2/axis/11',
                                   index=readout['index'], p=readout['p'],
                                   A=[float(x) for x in readout['A']], a=[float(x) for x in readout['a']],
                                   state=[float(x) for x in readout['w']],
                                   state_fields=['w%d' % i for i in range(7)]))
        return states
    saved = load_cell, d7.b_arrays, d7.b_budget, d1a_state.readout
    try:
        globals()['load_cell'] = lambda family, model, n, seed, inputs, **k: dict(
            family=family, model=model, N=n, seed=seed, status='OK', theta=np.zeros(12))
        d7.b_arrays = lambda table, half: ('arrays', bool(half))
        d7.b_budget = lambda row, rms, count, tier: dict(tier=tier)
        d1a_state.readout = fake_readout
        old = before_extraction()
        new = d1a_states({'M1/S2/axis/11': _m1_spec()}, _StubInputs())
    finally:
        globals()['load_cell'], d7.b_arrays, d7.b_budget, d1a_state.readout = saved
    r.ok('d1a_state_row_base_equals_the_pre_extraction_rows',
         json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True) and len(new) == 10,
         fields=sorted(new[0]))
    r.ok('d1a_state_row_variant_options',
         variant_seen[0][1] == ('arrays', True) and variant_seen[0][2] == dict(tier='ordinary')
         and variant_seen[1][1] == ('arrays', False) and variant_seen[1][2] == dict(tier='tight')
         and variant_seen[2][1] == ('arrays', True) and variant_seen[2][2] == dict(tier='tight')
         and [half['variant'], tight['variant'], joint['variant']] == ['M_bhalf', 'M_btight', 'JOINT'],
         seen=variant_seen)
    r.ok('d1a_state_row_refuses_non_b2_variant',
         _raises(lambda: d1a_state_row('F0', 4, {'M1/S2/axis/11': _m1_spec()}, _StubInputs(), 'M_rno025'), 'F4')
         and _raises(lambda: d1a_state_row('F0', 4, {'M1/S2/axis/11': _m1_spec()}, _StubInputs(), 'T_L3'), 'F4'))
    # ------ preflight
    r.ok('pinned_are_64_hex', all(len(v) == 64 for v in PINNED.values()))
    r.ok('entry_files_not_pinned', not set(ENTRY_FILES) & set(PINNED))
    r.ok('statuses_match_d4_contract', set(STATUSES) == {'OK', 'nonfinite', 'solver_failure', 'optimization_failure',
                                                         'budget_truncated', 'precision_insufficient'})
    return r


# --------------------------------------------------------------------------------------
# Formal entry
# --------------------------------------------------------------------------------------
def _card_category(category):
    """Session failures must carry a card category (ledger.py:304, :1241); author 2026-11-11: F1 -> F3."""
    if category in ledger.FAIL_CATEGORIES:
        return category
    return 'F3' if category == 'F1' else 'F4'


def formal_entry(args):
    """Formal D3 entry: STEP0_M3_DRIFT and STEP2A (README_D1_FIX §2; card 0.3).

    No test path is opened: cards come from the registry and checkpoints.  The run is claimed with
    `begin_stage`, the runner writes the tables and COST, and `session.done` writes the row; any
    failure writes FAILURE.json, renames _FAILED and records `session.failed`.
    """
    ledger.card_seals()
    ledger.verify_pins({k: v for k, v in PINNED.items()})
    audit_loaded(PINNED)
    ledger.formal_ready(args.stage)
    built = d2.formal_chain(Path(args.ledger).parent)
    chain, anchor, rows = built['chain'], built['anchor'], built['rows']
    inputs = chain.fixed_inputs(args.stage, rows, chain.void)
    ledger.verify_open_binding(chain, args.record, anchor=anchor, stage=args.stage, inputs=inputs)
    reader = d2.TestReader(formal=True, stage=args.stage, chain=chain, record=args.record,
                           anchor=anchor, inputs=inputs)
    specs = GD.registry()
    lock = list(reader.catalog.tests.values())
    scope = Scope('formal', tests=set(reader.catalog.tests), stage=args.stage)
    modules = Modules()
    cost = chain.stage_cost(rows, args.stage)
    session = ledger.begin_stage(chain, args.stage, anchor=anchor, inputs=inputs, run_dir=Path(args.run_dir),
                                 program=ROOT/'execution_stage3/opening/test_forward.py')
    try:
        if args.stage == 'STEP0_M3_DRIFT':
            result = run_drift(session.run_dir, specs=specs, scope=scope, modules=modules,
                               inputs=reader.training, prior=cost['cpu_seconds'],
                               unknown=cost['unknown_cost_entries'])
        elif args.stage == 'STEP2A_FORWARD':
            result = run_forward(args.stage, lock, session.run_dir, specs=specs, scope=scope, modules=modules,
                                 inputs=reader.training, prior=cost['cpu_seconds'],
                                 unknown=cost['unknown_cost_entries'])
        else:
            raise OpeningFailure('F4', 'D3 does not write this stage', stage=args.stage)
        reader.write_reads(session.run_dir/'READS.json')
        outputs = [(p.name, p) for p in sorted(session.run_dir.iterdir())
                   if p.is_file() and p.name not in ('MANIFEST.json', 'READS.json')]
        session.done(outputs)
        return result
    except BaseException as exc:
        original_category = getattr(exc, 'category', 'F4')
        category = _card_category(original_category)
        details = getattr(exc, 'details', None)
        if category != original_category:
            if isinstance(details, dict):
                details = dict(details, original_category=original_category)
            elif details is None:
                details = dict(original_category=original_category)
            else:
                details = dict(details=details, original_category=original_category)
        ledger.write_new(session.run_dir/'FAILURE.json',
                         dict(stage=args.stage, category=category,
                              message=str(exc), details=details))
        if not (session.run_dir/'READS.json').exists():
            reader.write_reads(session.run_dir/'READS.json')
        if not (session.run_dir/'MANIFEST.json').exists():
            ledger.write_new(session.run_dir/'MANIFEST.json', dict(schema='OPENING_RUN_MANIFEST_V1',
                                                                   stage=args.stage, mode='formal', status='FAILED'))
        target = session.run_dir.with_name(session.run_dir.name+'_FAILED')
        os.rename(session.run_dir, target)
        session.failed()
        raise


def _json_print(payload):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    except (AttributeError, ValueError):
        pass
    print(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='D3 forward on card inputs')
    parser.add_argument('--unit', action='store_true', help='constructed unit tests only')
    parser.add_argument('--formal', action='store_true', help='formal opening entry')
    parser.add_argument('--stage', default='STEP2A_FORWARD')
    parser.add_argument('--run-dir')
    parser.add_argument('--ledger')
    parser.add_argument('--record')
    args = parser.parse_args(argv)
    if args.unit:
        report = unit_tests()
        _json_print(dict(status='PASS' if report.passed else 'FAIL', tests=len(report.rows),
                         failed=[row for row in report.rows if not row['ok']]))
        if not report.passed:
            return 1
    if args.formal:
        need(args.run_dir and args.ledger and args.record, 'Formal D3 needs --run-dir, --ledger and --record', 'F2')
        try:
            formal_entry(args)
        except OpeningFailure as exc:
            print('FORMAL_STOP %s %s %s' % (exc.category, exc, exc.details), file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
