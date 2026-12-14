"""D5: enabled main spectrum program (OPENING_CARD_V1_DRAFT.md 1.6 line 283, 1.5.1 lines 217-220).

Replaces the formal mode of main_spectrum.py, which is not changed.  Binds main, S1, F0, Fx for
GRU/RNO/e2 and the analytic D3 spectra; replays h0 with the D7 kernels for the variant spectra.
Inputs are checkpoints, card parameters and the G2 normalization; no mode opens a dataset file
under a test path (OPENING_CARD:59,63,111).  Open conventions are in README_D5.md.

    python -B execution_stage3/opening/spectra.py --unit
    python -B execution_stage3/opening/spectra.py --smoke [--inject NAME]
    python -B execution_stage3/opening/spectra.py --formal ...       (stops at the ledger gate)
"""
import ast
import contextlib
import datetime as dt
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
# Threads fixed before numpy is imported (OPENING_CARD_V1_DRAFT.md:33,311).
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[2]
ENTRY_FILES = ('execution_stage3/opening/spectra.py',)
# Every project module this program can load, full SHA256 (OPENING_CARD:275,280).
PINNED = {
    'execution_stage1/check_seals.py': 'dca248b25fef6417eee8f80964b14a04c21fc76b1fe0c71d46839a93bfdf9364',
    'execution_stage1/common.py': '5494bcc1413d04b065cbd0606002daa863c5553bf71c6c4dbd1013d9f2452081',
    'execution_stage1/dataset_paths.py': '6a4d965458f00dca4dedbd5ae7df9792325364a62e5e91ade7236daa4401823c',
    'execution_stage3/d3/d3_model.py': '9c3ebf7362c34e01eff274c13783d5618ef8c1a512e63e424dc46856610bf584',
    'execution_stage3/gru_dt/gru_dt.py': 'd449d833569dc4ac41a4175569a1e13ed813c6d21c2de5ca5e23b58fee82cd8c',
    'execution_stage3/main_spectrum/main_spectrum.py': '3226e9d7bf03d1a76e99d12ac8eea7152069cabce0cde1b46cf5006143689cb5',
    'execution_stage3/opening/ledger.py': '7f0ee3fc0d9790904d16c71b195cd320e45bd0d2629b6174e5a2a39cb4a45c50',
    'execution_stage3/opening/refined_kernels.py': '90917b5b0259ad41d00e7f0508f5e57a9ac161fd9541340753149cf4959d1746',
    'execution_stage3/opening/d3_d4_common.py': '10573f5556f1180aaa273948cf7a0bd1136693ec2f748e0738a4e0b647afba80',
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
                        raise RuntimeError('D5 invalid relative project import: '+str(p))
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
        raise RuntimeError('D5 missing '+name+' in its own source')

    pins, entries = literal('PINNED'), literal('ENTRY_FILES')
    closure_fn = next(n for n in tree.body
                      if isinstance(n, ast.FunctionDef) and n.name == 'project_closure')
    namespace = dict(ROOT=ROOT, ENTRY_FILES=entries, ast=ast)
    exec(compile(ast.Module(body=[closure_fn], type_ignores=[]), '<d5-preflight>', 'exec'),
         namespace)
    actual = namespace['project_closure']()
    # D2 loads part of its graph through importlib, which static analysis cannot see; the
    # static set must be inside PINNED and audit_loaded() proves the loaded set afterwards.
    missing = sorted(actual-set(pins))
    if missing:
        raise RuntimeError('D5 statically imported project modules are not pinned: '+repr(missing))
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('D5 pinned file changed: '+name)
    return pins


PINNED = _preflight()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from execution_stage3.opening import test_reader as d2                 # noqa: E402 (hash checked)
from execution_stage3.opening import d3_d4_common as d34              # noqa: E402 (hash checked)
from execution_stage3.opening import refined_kernels as RK             # noqa: E402
from execution_stage3.main_spectrum import main_spectrum as MS         # noqa: E402
from execution_stage3.gru_dt import gru_dt as GD                       # noqa: E402
from execution_stage3.d3 import d3_model                               # noqa: E402
from main_benchmark import g3_common as G3                             # noqa: E402
from main_benchmark.learning_models import initialize                  # noqa: E402

ledger, np = d2.ledger, d2.np
need, sha = ledger.need, ledger.sha
OpeningFailure = ledger.OpeningFailure
CARD = ledger.CARD
G3Failure = G3.G3Failure
LN = MS.LN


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
    need(not extra, 'D5 loaded an unpinned project module', 'F4', modules=extra)
    return sorted(loaded)


LOADED_PROJECT_MODULES = audit_loaded(PINNED)

# --------------------------------------------------------------------------------------
# Sealed definitions
# --------------------------------------------------------------------------------------
# OPENING_CARD:207 (1.4), gru_dt.py:70-79; seeds as test_forward.py:230.
FAMILY_DATA = {'main': 'M1/main', 'S1': 'M1/main', 'F0': 'M1/S2/F0', 'Fx': 'M1/S2/Fx'}
FAMILY_ORDER = ('main', 'S1', 'F0', 'Fx')
NS = (4, 8, 16, 32, 64)
SEEDS = {'main': tuple(range(5)), 'S1': tuple(range(10, 15)), 'F0': tuple(range(20, 25)),
         'Fx': tuple(range(20, 25))}
MODELS = ('GRU', 'RNO', 'e2')     # OPENING_CARD:283; 1.4 cell order (a, c, e2)
# OPENING_CARD:217 (rules); the UT200 cards of gru_dt.py:71-81; OPENING_CARD:238-239 (S1, S2/axis/11).
CARDS = {'main': 'M1/main/axis_UT/11', 'S1': 'M1/S1/new_prefix/00', 'F0': 'M1/S2/axis/11', 'Fx': 'M1/S2/axis/11'}
RULES = {'main': 'first_long', 'S1': 'first', 'F0': 'first_long', 'Fx': 'first_long'}
SPECTRUM_STATUSES = ('OK', '实现失败', '求谱失败')          # main_spectrum.py:69; D6 vocabulary
STAGES = ('STEP0_SPECTRA', 'STEP0_VARIANT_SPECTRA')        # OPENING_CARD:59,63
# OPENING_CARD:92-93, same as test_forward._OPTIONS (checked against its source in the unit tests).
OPTIONS = {
    'RNO': {'base': {}, 'M_rno025': dict(rno_cap=.025), 'JOINT': dict(rno_cap=.025)},
    'e2': {'base': {}, 'M_e2refine': dict(load_scale=.5, rest_scale=.5),
           'M_e2tight': dict(root_tier='tight'),
           'JOINT': dict(load_scale=.5, rest_scale=.5, root_tier='tight')},
}
# 0e, OPENING_CARD:340 (400 units): which model each spectral variant recomputes.  A variant table holds
# only these rows; D6 merges the others by model class (OPENING_CARD:101; author decision 2026-11-09,
# plan A: 0e reads checkpoints and card parameters only, OPENING_CARD:63,80).  README_D5 约定 3.
RECOMPUTED = {'M_rno025': ('RNO',), 'M_e2refine': ('e2',), 'M_e2tight': ('e2',), 'JOINT': ('e2',)}
VARIANT_ORDER = tuple(RECOMPUTED)
# F9 (OPENING_CARD:128,353, author decision Q9): estimates of 1.8 in CPU hours, :336 and :340.
# A2 1.1, protocol SHA256 7c7fdecb5b04fa553bb5c8be9cbe3c7824517775d88ec3f7cb910f5dc57265c0
COST_ESTIMATE_CPU_H = {'STEP0_SPECTRA': 1.3, 'STEP0_VARIANT_SPECTRA': 1.7}
COST_FACTOR = 1.5
D3_LABEL = '分报，不进入 P-Q2.1、S1、S2-X3'                    # OPENING_CARD:220, S3 0.3
# main_benchmark files a spectrum actually runs through (main_spectrum.py:37, gru_dt.PINNED); each
# is compared with the code hashes bound in the training MANIFEST (main_spectrum README 启动核对 3).
BOUND_CODE = ('b_calibrate.py', 'b_calibration_data.py', 'b_numba.py', 'b_path_parallel.py', 'g3_common.py',
              'learning_data.py', 'learning_models.py', 'learning_numba.py')

RUNS = ROOT/'m1/runs'
# npz checkpoints returned from the new machine (NEW_MACHINE_RETRIEVAL_LIST_V2.json "layout":
# <retrieved_root>/<run>/<task>/checkpoints/<file>).  The run record (RESULT.json, JOURNAL,
# MANIFEST) stays in the run directory; only the npz were moved (README_D5 约定 7).
RETRIEVED = ROOT/'m1/retrieved_checkpoints'
FORMAL = RUNS/'20261031-061224-575372_FORMAL'
E2_MAIN = RUNS/'20261102-005121-349133_E2_FORMAL'
E2_F0 = RUNS/'20261104-015136-142859_F0_E2_FORMAL'
D3_RUN = RUNS/'20261104-140631-590757_D3_FORMAL'
FX_GR = RUNS/'20261106-115522-591186_FX_GR_FORMAL'
S1_P1 = ROOT/'S1_PHASE1_RETURN_20261103/20261103-071511-485516_S1_TRAIN_PHASE1'
S1_P2 = RUNS/'20261104-202959-557642_S1_TRAIN_PHASE2'
# Fx e2 run record package (20261107-194754-099592_FX_E2_FORMAL): bound 2026-11-10 with the
# returned npz, so no TASKS entry is None any more (README_D5 约定 7).
FX_E2 = ROOT/'FX_E2_FORMAL_RETURN_20261109/20261107-194754-099592_FX_E2_FORMAL'
TASKS = {
    ('main', 'GRU'): (FORMAL, 'M1_main_GRU_N{n:02d}_seed{s:02d}_c10'),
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
}


# --------------------------------------------------------------------------------------
# Scope and plan
# --------------------------------------------------------------------------------------
class Scope:
    """OPENING_CARD:275: outside formal mode test paths are refused before anything is built."""

    def __init__(self, mode, *, tests=(), whitelist=(), stage=None):
        need(mode in ('constructed', 'smoke', 'formal'), 'Unknown scope', 'F4', mode=mode)
        self.mode, self.tests, self.whitelist, self.stage = mode, set(tests), set(whitelist), stage
        if mode == 'formal':
            need(stage in STAGES, 'D5 not admitted at this stage', 'F10', stage=stage)

    def admit(self, relative):
        if self.mode == 'smoke':
            need(relative not in self.tests and relative in self.whitelist,
                 'Test or unlisted path refused before opening', 'F10', relative=relative)
        elif self.mode == 'formal':
            need(relative in self.tests, 'Formal D5 runs test cards only', 'F10', relative=relative)
        else:
            need(relative.startswith('constructed/'), 'Constructed scope only', 'F10', relative=relative)
        return relative


def base_tasks():
    """0a, OPENING_CARD:336: 300 units; 1.4 order (family, then a, c, e2, N, seed)."""
    return [(family, model, n, seed) for family in FAMILY_ORDER for model in MODELS
            for n in NS for seed in SEEDS[family]]


def variant_tasks():
    """0e, OPENING_CARD:340: 400 units."""
    return [(variant, family, model, n, seed) for variant in VARIANT_ORDER for family in FAMILY_ORDER
            for model in RECOMPUTED[variant] for n in NS for seed in SEEDS[family]]


def replay_options(model, variant):
    need(model in OPTIONS and variant in OPTIONS[model], 'Variant does not apply to this model', 'F4',
         model=model, variant=variant)
    return OPTIONS[model][variant]


def build_card(family, specs, scope):
    """Node table from card parameters only (OPENING_CARD:80).  Both rules must pick one rest (:217)."""
    relative = scope.admit(CARDS[family])
    table = MS.card_table(specs[relative]['phases'])
    first_long, first = MS.select_rest(table, 'first_long'), MS.select_rest(table, 'first')
    need(first_long['node'] == first['node'], 'Rest rules pick different rests', 'F4', family=family,
         first_long=first_long['node'], first=first['node'])
    return dict(id=relative, table=table, rule=RULES[family],
                rest=first_long if RULES[family] == 'first_long' else first)


# --------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------
def check_binding(binding, task):
    """Pinned main_benchmark code = code hashes bound in the training MANIFEST."""
    bound = binding['code_sha256']
    for name in BOUND_CODE:
        need(name in bound, 'File absent from training MANIFEST code_sha256', 'F3', task=task, file=name)
        need(bound[name] == PINNED['main_benchmark/'+name], 'Pinned code differs from training MANIFEST',
             'F3', task=task, file=name)


def load_cell(family, model, n, seed, inputs, *, retrieved=None):
    """Best-validation checkpoint (gru_dt.read_checkpoint); F3 if it is damaged or not retrieved."""
    entry = TASKS[family, model]
    need(entry is not None, 'Training run not bound in this D5 version', 'F1', family=family, model=model)
    run, pattern = entry
    task = pattern.format(n=n, s=seed)
    if not (run/task).is_dir():
        failed = run/(task+'_FAILED')
        need(failed.is_dir(), 'Task directory missing', 'F1', task=task)
        state = json.loads((failed/'RESULT.json').read_text(encoding='utf-8'))['state']
        return dict(family=family, model=model, N=n, seed=seed, status='ABSENT', task=task,
                    reason='training %s; no selectable checkpoint' % state['status'])   # README_D6 缺谱单元
    npz_dir = retrieved if retrieved is not None else retrieved_dir(run)
    try:
        ck = GD.read_checkpoint(run/task, family=FAMILY_DATA[family], model=model, n=n, seed=seed,
                                npz_dir=npz_dir)
    except G3Failure as exc:
        raise OpeningFailure('F3', 'Checkpoint integrity', task=task, detail=str(exc)) from exc
    need(ck['status'] == 'OK', 'Checkpoint not on this machine', 'F3', task=task, status=ck['status'])
    check_binding(ck['binding'], task)
    data = FAMILY_DATA[family]
    need(inputs.normalization[data][str(n)] == ck['binding']['normalization'],
         'Normalization differs from checkpoint binding', 'F3', family=family, n=n)
    return dict(family=family, model=model, N=n, seed=seed, status='OK', theta=ck['theta'],
                norm=inputs.norm(data, n), task=task, file=ck['file'], sha256=ck['sha256'])


def retrieved_dir(run):
    """npz directory of a run whose checkpoints were returned from the new machine.

    Layout is `<RETRIEVED>/<run>/<task>/checkpoints/<file>` (NEW_MACHINE_RETRIEVAL_LIST_V2.json
    "layout"); the run record stays in `run` and gru_dt.read_checkpoint reads the npz from here.
    Runs trained on this machine (main FORMAL, E2_MAIN, D3_RUN) have no copy and read in situ.
    """
    run = Path(run)
    candidate = RETRIEVED/run.name
    return candidate if candidate.is_dir() else None


# --------------------------------------------------------------------------------------
# Replay of h0 with the D7 kernels: only the state replay changes; J, eigen and classes stay in MS
# --------------------------------------------------------------------------------------
def _full_path(path, target):
    t = path['t']
    return dict(t=t, x=path['x'], xr=path['xr'], target=target, duration=float(t[-1]), nodes=len(t))


def replay_rno_states(theta, path, norm, target, options):
    """main_spectrum.py:343-368 with the step cap of the variant; node outputs equal D7 bitwise."""
    x, _ = MS.features(path, norm)
    t = path['t']
    cap = options.get('rno_cap', .05)
    left_k = RK.evaluate_learning('RNO', theta, _full_path(path, target), norm, False, **options)[2]
    n = len(t)
    states, left = np.zeros((n, 4)), np.zeros(n)
    for k in range(n-1):
        count = math.ceil((t[k+1]-t[k])/cap)
        h = (t[k+1]-t[k])/count
        need(0 < h <= cap, 'RNO step cap', 'F4', interval=k)
        xi = states[k].copy()
        for j in range(count):
            q = x[k, 0]+(x[k, 1]-x[k, 0])*(j/count)
            v = np.empty(5)
            v[0], v[1:] = q, xi
            out, _, _ = LN.net(theta[1281:], v, 5, 32, 4)
            xi += h*out
        states[k+1] = xi
        v = np.empty(5)
        v[0], v[1:] = x[k, 1], xi
        out, _, _ = LN.net(theta[:1281], v, 5, 32, 1)
        left[k+1] = out[0]*norm['rms']
    need(GD.bit_equal(left, left_k), 'RNO replay differs from the D7 kernel', 'F4', options=options)
    return states, x


def replay_e2_states(theta, path, norm, target, options):
    """main_spectrum.py:412-434 through the D7 evaluate; a refined loading step needs its interval."""
    t, ql, qr = path['t'], path['x'], path['xr']
    _, _, values, rec = RK.evaluate_learning('e2', theta, _full_path(path, target), norm, False,
                                             None, True, **options)
    refined = options.get('load_scale', 1.) != 1.
    hints_of = RK.refined_rest_hints if refined else LN.rest_hints
    interval = RK.refined_e2_interval if refined else LN.e2_interval
    P = np.exp(theta[:12])
    nv = np.array((norm['q_mean'], norm['q_std'], norm['rms']))
    rs, growth, scale = rec['rest_step'], rec['rest_growth'], rec['rest_scale']
    hints = hints_of(t, ql, qr, rs, growth, scale)
    audit = np.zeros((4, 7))
    n = len(t)
    states, left = np.zeros((n, 10)), np.zeros(n)
    states[0, 8] = math.log(P[2])
    for k in range(n-1):
        init = states[k].copy()
        init[:7] += G3.G2*(qr[k]-ql[k])
        s, _ = interval(theta, P, nv, init, t[k], t[k+1], qr[k], ql[k+1], rec['root_tolerance'], audit,
                        False, rs, hints[k], growth, scale)
        states[k+1] = s
        left[k+1] = LN.hvalue(P[4:12], LN.basis(s[:7], ql[k+1]))+s[7]
    need(GD.bit_equal(left, values), 'e2 replay differs from the D7 kernel', 'F4', options=options)
    return states, rec


@contextlib.contextmanager
def replay_kernels(options):
    """main_spectrum's unit bodies call these two names; they are restored on every exit."""
    saved = MS.rno_states, MS.e2_states
    MS.rno_states = lambda theta, path, norm, target: replay_rno_states(theta, path, norm, target, options)
    MS.e2_states = lambda theta, path, norm, target: replay_e2_states(theta, path, norm, target, options)
    try:
        yield
    finally:
        MS.rno_states, MS.e2_states = saved


def unit_spectrum(model, theta, norm, table, rule, variant):
    """base: main_spectrum.unit_spectrum itself; variants: same body, state replay through D7."""
    dts = MS.gru_dts_with_dt_max()
    if variant == 'base':
        return MS.unit_spectrum(model, theta, norm, table, rule, dts=dts)
    with replay_kernels(replay_options(model, variant)):
        return MS.unit_spectrum(model, theta, norm, table, rule, dts=dts)


# OPENING_CARD:124 F5; numeric categories as test_forward.py:444-451 (README_D3 约定 7).
NUMERIC_CATEGORIES = ('nonfinite', 'solver_failure', 'solver_exhaustion_200', 'domain_failure',
                      'budget_truncation', 'precision_insufficient')


def failure_category(exc):
    """Numerical result -> its category; anything else is a program defect (F4, stop)."""
    if isinstance(exc, G3Failure):
        category = exc.category
    elif isinstance(exc, (OverflowError, FloatingPointError)):
        category = 'nonfinite'          # Python's own text is 'math range error' (main_spectrum.py:453)
    else:
        text = str(exc)
        category = ('budget_truncation' if 'budget_truncation' in text else
                    'nonfinite' if 'nonfinite' in text or 'overflow' in text else
                    'domain_failure' if 'domain failure' in text else
                    'solver_failure' if 'root' in text else 'software_failure')
    if category not in NUMERIC_CATEGORIES:
        raise OpeningFailure('F4', 'Spectrum raised a non-numerical failure', failure_category=category,
                             detail=str(exc))
    return category


def failed_record(model, reason):
    """No h0 could be replayed: README_D5 约定 4.  Same fields the readers take; no state."""
    spec = dict(status=MS.IMPL_FAIL, tau_slow=MS.UNDEF, tau_decay=MS.UNDEF, reasons=[reason], modes=None)
    if model == 'GRU':
        return dict(model=model, state=None, per_dt=[dict(label=label, dt=dt_, **spec)
                                                     for label, dt_ in MS.gru_dts_with_dt_max()])
    return dict(model=model, state=None, formal=spec)


RNO_TAU_LABELS, E2_TAU_LABELS = ('0.01', '0.5'), ('continuous',)      # main_spectrum.tau_summary


def failed_taus(model):
    """Same labels and fields as a successful row (OPENING_CARD:217, main_spectrum.py:543-550)."""
    labels = ([label for label, _ in MS.gru_dts_with_dt_max()] if model == 'GRU'
              else RNO_TAU_LABELS if model == 'RNO' else E2_TAU_LABELS)
    return {label: dict(status=MS.IMPL_FAIL, tau_slow=MS.UNDEF, tau_decay=MS.UNDEF) for label in labels}


def compute_unit(cell, card, variant):
    """One unit row of 1.5.1.  A numeric failure of the model is a row (F5); a defect stops (F4)."""
    model = cell['model']
    try:
        unit = unit_spectrum(model, cell['theta'], cell['norm'], card['table'], card['rule'], variant)
        record, taus = MS.unit_record(unit), MS.tau_summary(unit)
    except (G3Failure, ValueError, FloatingPointError, OverflowError) as exc:
        category = failure_category(exc)
        record = failed_record(model, category+': '+str(exc))
        taus = failed_taus(model)
    check_statuses(model, record)
    return dict(family=cell['family'], model=model, N=cell['N'], seed=cell['seed'], card=card['id'],
                taus=taus, record=record)


def check_statuses(model, record):
    """Author decision 2026-11-09: a status outside the vocabulary is a program defect, F4."""
    specs = record['per_dt'] if model == 'GRU' else [record['formal']]
    for spec in specs:
        need(spec['status'] in SPECTRUM_STATUSES, 'Spectrum status outside the vocabulary', 'F4',
             model=model, status=spec['status'])


# --------------------------------------------------------------------------------------
# D3 analytic spectra (OPENING_CARD:220; S3 0.3)
# --------------------------------------------------------------------------------------
def d3_spectra():
    """Rest Jacobian diag(-1/tau_j, 0): fixed decay spectrum and the full 22-state spectrum.

    Neither depends on theta, so a unit without a selectable checkpoint still has one (约定 5)."""
    rates = tuple(float(x) for x in 1/d3_model.TAU)
    checks = dict(finite=True, passed=True, note='analytic rest Jacobian, S3 0.3')
    decay = MS.analyse(np.zeros((0, 0)), checks, 'continuous', fixed=rates)
    full = MS.analyse(np.zeros((1, 1)), checks, 'continuous', fixed=rates)
    return decay, full


def d3_checkpoint_state(family, n, seed):
    run, pattern = TASKS[family, 'D3']
    task = pattern.format(n=n, s=seed)
    if (run/task).is_dir():
        return dict(task=task, status='OK')
    need((run/(task+'_FAILED')).is_dir(), 'D3 task directory missing', 'F1', task=task)
    return dict(task=task, status='NO_SELECTABLE_CHECKPOINT')


def d3_table(*, state=d3_checkpoint_state):
    decay, full = d3_spectra()
    summary = dict(fixed_decay=dict(status=decay['status'], tau_slow=decay['tau_slow'], tau_decay=decay['tau_decay']),
                   full=dict(status=full['status'], tau_slow=full['tau_slow'], tau_decay=full['tau_decay']))
    record = dict(label=D3_LABEL, fixed_decay=MS.record(decay), full=MS.record(full))
    units = [dict(family=family, model='D3', N=n, seed=seed, card=CARDS[family], taus=summary, record=record,
                  checkpoint=state(family, n, seed))
             for family in ('F0', 'Fx') for n in NS for seed in SEEDS[family]]
    return dict(schema='OPENING_SPECTRA_D3_V1', label=D3_LABEL, variant='base', units=units)


# --------------------------------------------------------------------------------------
# F9 cost gate (OPENING_CARD:128,353)
# --------------------------------------------------------------------------------------
class CostGate(d34.CostGate):
    """Over 1.5 x the step estimate no new task is dispatched; running ones finish.

    README_D1_FIX §2.1: unified record with prior from `chain.stage_cost`; unknown prior blocks.
    """

    def __init__(self, stage, *, clock=None, prior=0., unknown=()):
        need(stage in COST_ESTIMATE_CPU_H, 'No D5 cost estimate for this stage', 'F4', stage=stage)
        super().__init__(stage, COST_ESTIMATE_CPU_H[stage]*COST_FACTOR*3600., prior=prior,
                         unknown=unknown, clock=clock)

    def record(self, status, not_dispatched, **extra):
        return super().record(status, not_dispatched, card=dict(CARD),
                              estimate_cpu_h=COST_ESTIMATE_CPU_H[self.stage], factor=COST_FACTOR, **extra)


def _stop_f9(gate, not_dispatched):
    raise OpeningFailure('F9', 'CPU cost over 1.5 x the step estimate: dispatch stopped',
                         stage=gate.stage, spent_seconds=gate.spent(), limit_seconds=gate.limit_seconds,
                         tasks_completed=len(gate.tasks), tasks_not_dispatched=not_dispatched,
                         unknown=gate.unknown)


# --------------------------------------------------------------------------------------
# Tables (1.5.1)
# --------------------------------------------------------------------------------------
def write_table(path, encoded):
    """An already encoded payload, in the format of g3_common.dump_new; never overwrites; read back."""
    path = Path(path)
    need(not path.exists(), 'Output exists', 'F4', path=str(path))
    text = json.dumps(encoded, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n'
    path.write_text(text, encoding='utf-8', newline='\n')
    need(path.read_text(encoding='utf-8') == text and text.strip() != '', 'Table read back differs', 'F4', path=str(path))
    return sha(path.read_bytes())


def write_manifest(out, stage, mode, outputs):
    """Run record: both card SHA256, program SHA256, every pin, environment (OPENING_CARD:275)."""
    payload = dict(schema='OPENING_RUN_MANIFEST_V1', stage=stage, mode=mode, card=dict(CARD),
                   program=dict(path=ENTRY_FILES[0], sha256=sha(Path(__file__).read_bytes())),
                   pinned=dict(PINNED), loaded_project_modules=audit_loaded(PINNED),
                   command=' '.join([sys.executable, '-B']+sys.argv), cwd=str(Path.cwd()),
                   utc=dt.datetime.now(dt.timezone.utc).isoformat(), python=sys.version, numpy=np.__version__,
                   threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                           'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')},
                   outputs=outputs)
    return write_table(Path(out)/'MANIFEST.json', G3.encode(payload))


def table_payload(family, card, variant, units, checkpoints, absent):
    """1.5.1 top level: units, rest, variant, rule, checkpoints (and the units with no spectrum)."""
    return dict(family=family, card=card['id'], rest=G3.encode(card['rest']), rule=card['rule'], variant=variant,
                units=units, checkpoints=checkpoints, absent=absent)


def table_name(family, variant, *, partial=False):
    stem = 'SPECTRA_%s' % family if variant == 'base' else 'SPECTRA_%s__%s' % (family, variant)
    return stem+('_PARTIAL' if partial else '')+'.json'


def _checkpoint_row(cell):
    return dict(family=cell['family'], model=cell['model'], N=cell['N'], seed=cell['seed'], task=cell['task'],
                file=cell['file'], sha256=cell['sha256'])


def _absent_row(cell):
    return dict(family=cell['family'], model=cell['model'], N=cell['N'], seed=cell['seed'],
                task=cell['task'], reason=cell['reason'])


def _finish(out, gate, stage, mode, status, not_dispatched, outputs, **extra):
    path = gate.write(status, not_dispatched, **extra)
    need(path is not None and len(path.read_bytes()) > 0, 'Empty COST.json after write', 'F4')
    outputs['COST.json'] = sha(path.read_bytes())
    write_manifest(out, stage, mode, outputs)
    return outputs


def run_spectra(out, *, scope, inputs, cards, tasks=None, retrieved=None, clock=None, compute=compute_unit,
                load=load_cell, d3=None, prior=0., unknown=()):
    """STEP0_SPECTRA (0a): SPECTRA_<family>.json and SPECTRA_D3.json.  Serial (OPENING_CARD:33)."""
    out = Path(out)
    gate = CostGate('STEP0_SPECTRA', clock=clock, prior=prior, unknown=unknown)
    gate.attach(out/'COST.json')
    gate.write('RUNNING')
    tasks = base_tasks() if tasks is None else tasks
    built = {}
    analytic = 0 if d3 is False else 1          # the D3 analytic spectra: one gated task (README_D5 约定 2)

    def stop_f9(remaining):
        left = remaining+analytic
        _finish(out, gate, 'STEP0_SPECTRA', scope.mode, 'F9_STOPPED', left, write_all(True),
                d3_analytic='NOT_DISPATCHED' if analytic else 'NOT_PLANNED')
        _stop_f9(gate, left)

    def slot(family):
        return built.setdefault(family, dict(units=[], checkpoints=[], absent=[]))

    def write_all(partial):
        return {table_name(f, 'base', partial=partial):
                write_table(out/table_name(f, 'base', partial=partial),
                            table_payload(f, cards[f], 'base', v['units'], v['checkpoints'], v['absent']))
                for f, v in built.items()}

    for position, (family, model, n, seed) in enumerate(tasks):
        if not gate.may_dispatch():
            stop_f9(len(tasks)-position)

        def task():
            cell = load(family, model, n, seed, inputs, retrieved=retrieved)
            if cell['status'] != 'OK':
                return cell, None
            return cell, G3.encode(compute(cell, cards[family], 'base'))
        cell, row = gate.run([family, model, n, seed], task)
        if row is None:
            slot(family)['absent'].append(_absent_row(cell))
        else:
            slot(family)['units'].append(row)
            slot(family)['checkpoints'].append(_checkpoint_row(cell))
    encoded_d3 = None
    if analytic:
        if not gate.may_dispatch():
            stop_f9(0)                          # before any final table is written
        encoded_d3 = gate.run(['D3_ANALYTIC'], lambda: G3.encode(d3_table() if d3 is None else d3))
    outputs = write_all(False)
    if analytic:
        outputs['SPECTRA_D3.json'] = write_table(out/'SPECTRA_D3.json', encoded_d3)
    _finish(out, gate, 'STEP0_SPECTRA', scope.mode, 'COMPLETE', 0, outputs,
            d3_analytic='DONE' if analytic else 'NOT_PLANNED')
    return outputs


def _unit_key(unit):
    return unit['model'], unit['N'], unit['seed']


def check_variant_counts(variant, family, rows, absent, planned):
    """Rows plus absent units are exactly the planned units, each once, of the recomputed models only."""
    seen = sorted(_unit_key(unit) for unit in rows+absent)
    need(seen == sorted(planned), 'Variant table rows plus absent differ from the planned units', 'F4',
         variant=variant, family=family, rows=len(rows), absent=len(absent), planned=len(planned))
    need({key[0] for key in seen} <= set(RECOMPUTED[variant]), 'Variant table holds a model it does not recompute',
         'F4', variant=variant, family=family)


def run_variants(out, *, scope, inputs, cards, tasks=None, retrieved=None, clock=None,
                 compute=compute_unit, load=load_cell, prior=0., unknown=()):
    """STEP0_VARIANT_SPECTRA (0e): checkpoints and card parameters only (OPENING_CARD:63,80).

    SPECTRA_<family>__<variant>.json holds only the rows this variant recomputes (README_D5 约定 3)."""
    out = Path(out)
    gate = CostGate('STEP0_VARIANT_SPECTRA', clock=clock, prior=prior, unknown=unknown)
    gate.attach(out/'COST.json')
    gate.write('RUNNING')
    tasks = variant_tasks() if tasks is None else tasks
    planned = {}
    for variant, family, model, n, seed in tasks:
        planned.setdefault((variant, family), []).append((model, n, seed))
    rows, absent, checkpoints = {}, {}, {}

    def write_tables(partial):
        keys = sorted(set(rows) | set(absent)) if partial else sorted(planned)
        return {table_name(f, v, partial=partial):
                write_table(out/table_name(f, v, partial=partial),
                            table_payload(f, cards[f], v, rows.get((v, f), []), checkpoints.get((v, f), []),
                                          absent.get((v, f), [])))
                for v, f in keys}

    for position, (variant, family, model, n, seed) in enumerate(tasks):
        if not gate.may_dispatch():
            remaining = len(tasks)-position
            _finish(out, gate, 'STEP0_VARIANT_SPECTRA', scope.mode, 'F9_STOPPED', remaining, write_tables(True))
            _stop_f9(gate, remaining)

        def task():
            cell = load(family, model, n, seed, inputs, retrieved=retrieved)
            if cell['status'] != 'OK':
                return cell, None
            return cell, G3.encode(compute(cell, cards[family], variant))
        cell, row = gate.run([variant, family, model, n, seed], task)
        key = variant, family
        if row is None:
            absent.setdefault(key, []).append(_absent_row(cell))
        else:
            rows.setdefault(key, []).append(row)
            checkpoints.setdefault(key, []).append(_checkpoint_row(cell))
    for (variant, family), units in planned.items():
        check_variant_counts(variant, family, rows.get((variant, family), []), absent.get((variant, family), []), units)
    outputs = write_tables(False)
    _finish(out, gate, 'STEP0_VARIANT_SPECTRA', scope.mode, 'COMPLETE', 0, outputs)
    return outputs


# --------------------------------------------------------------------------------------
# Reading back the way the consumers read (OPENING_CARD:218-219; tstar_masks.py:501-547)
# --------------------------------------------------------------------------------------
def decode_hex(value):
    if isinstance(value, dict):
        return float.fromhex(value['hex'])
    if isinstance(value, list):
        return [decode_hex(v) for v in value]
    return value


def formal_spec(model, record):
    """tstar_masks.py:501-524: GRU label 0.5, RNO/e2 formal; status inside the vocabulary or F4."""
    if model == 'GRU':
        chosen = [item for item in record['per_dt'] if item['label'] == '0.5']
        need(len(chosen) == 1, 'GRU spectrum lacks the 0.5 label', 'F3')
        spec = chosen[0]
    else:
        spec = record['formal']
    need(spec['status'] in SPECTRUM_STATUSES, 'Status outside the vocabulary', 'F4', status=spec['status'])
    return spec


def read_units(path):
    """tau_inv.py:1458 keying; strict JSON as ledger reads every locked table."""
    payload = ledger.strict_json(Path(path).read_bytes())
    need(isinstance(payload.get('units'), list) and payload['units'], 'SPECTRA units missing', 'F3')
    return payload, {_unit_key(unit): unit for unit in payload['units']}


def same_scalar(a, b):
    return (a == b if isinstance(a, str) or isinstance(b, str)
            else math.isnan(a) and math.isnan(b) or (a == b and math.copysign(1., a) == math.copysign(1., b)))


def read_tau(value):
    return float.fromhex(value['hex']) if isinstance(value, dict) else value


def readback_row(unit, computed):
    """h0 as tau_inv.py:1468-1469; Delta t = .5 h0, J, status, taus as gru_dt_tau.py:108-113."""
    model, record = computed['model'], unit['record']
    h0 = np.array([float.fromhex(x['hex']) for x in record['state']])
    spec, reference = formal_spec(model, record), (
        next(x for x in computed['per_dt'] if x['label'] == '0.5') if model == 'GRU' else computed['formal'])
    labels = [x['label'] for x in record['per_dt']] if model == 'GRU' else None
    return dict(h0=GD.bit_equal(h0, computed['state']),
                J=GD.bit_equal(np.array(decode_hex(spec['J'])), reference['J']),
                status=spec['status'] == reference['status'],
                tau_slow=same_scalar(read_tau(spec['tau_slow']), reference['tau_slow']),
                tau_decay=same_scalar(read_tau(spec['tau_decay']), reference['tau_decay']),
                labels=labels in (None, ['0.01', '0.1', '0.5', 'dt_max']))


def branch_read(payload, key):
    """Consumer order (README_D5 下游读取接口): absent, then record.state is None, only then h0, J and tau.

    A failed row carries no h0 and no J and none is made up.  What happens to the unit next is D12's."""
    if key in {_unit_key(row) for row in payload.get('absent', [])}:
        return dict(kind='absent')
    unit = {_unit_key(row): row for row in payload['units']}[key]
    spec = formal_spec(key[0], unit['record'])
    read = dict(status=spec['status'], tau_slow=read_tau(spec['tau_slow']), tau_decay=read_tau(spec['tau_decay']))
    if unit['record']['state'] is None:
        return dict(kind='failed', **read)
    return dict(kind='ok', h0=[float.fromhex(x['hex']) for x in unit['record']['state']], **read)


def failure_readback(folder):
    """Written failed rows and absent units read back: the branched read works, the unbranched one cannot.

    The unbranched reads are tau_inv.py:1458 (keying) and :1467-1468 (rec['state'])."""
    card = _constructed_card()
    saved = MS.unit_spectrum

    def overflow(*args, **kwargs):
        return math.exp(800.)
    MS.unit_spectrum = overflow
    try:
        units = [G3.encode(compute_unit(dict(family='main', model=m, N=4, seed=0, status='OK', theta=None, norm=None),
                                        card, 'base')) for m in MODELS]
    finally:
        MS.unit_spectrum = saved
    absent = [dict(family='main', model=m, N=8, seed=1, task='t', reason='no selectable checkpoint') for m in MODELS]
    path = Path(folder)/'SPECTRA_failed_rows.json'
    write_table(path, table_payload('main', card, 'base', units, [], absent))
    payload = read_units(path)[0]
    saved_units = {_unit_key(row): row for row in payload['units']}
    undefined = dict(status=MS.IMPL_FAIL, tau_slow=MS.UNDEF, tau_decay=MS.UNDEF)

    def raises(kind, call):
        try:
            call()
        except kind:
            return True
        return False
    rows = []
    for m in MODELS:
        unit = saved_units[(m, 4, 0)]
        rows += [
            dict(name='failed_row_branch_read_'+m, model=m, passed=branch_read(payload, (m, 4, 0)) == dict(kind='failed', **undefined)),
            dict(name='failed_row_taus_undefined_'+m, model=m, passed=bool(unit['taus']) and all(v == undefined for v in unit['taus'].values())),
            dict(name='failed_row_invents_no_h0_or_J_'+m, model=m, passed=unit['record']['state'] is None and 'J' not in (
                formal_spec(m, unit['record']))),
            dict(name='failed_row_unbranched_state_raises_'+m, model=m, passed=raises(TypeError, lambda: [
                x['hex'] for x in unit['record']['state']])),
            dict(name='absent_unit_branch_read_'+m, model=m, passed=branch_read(payload, (m, 8, 1)) == dict(kind='absent')),
            dict(name='absent_unit_unbranched_key_raises_'+m, model=m, passed=raises(KeyError, lambda: saved_units[(m, 8, 1)]))]
    return rows


def same_unit(a, b):
    """h0, J, status and taus of two unit_spectrum results, bit for bit."""
    def specs(u):
        return u['per_dt'] if u['model'] == 'GRU' else [u['formal']]
    return (GD.bit_equal(a['state'], b['state']) and a['rest'] == b['rest'] and len(specs(a)) == len(specs(b))
            and all(GD.bit_equal(x['J'], y['J']) and x['status'] == y['status']
                    and same_scalar(x['tau_slow'], y['tau_slow']) and same_scalar(x['tau_decay'], y['tau_decay'])
                    for x, y in zip(specs(a), specs(b))))


# --------------------------------------------------------------------------------------
# Unit tests: constructed only, no data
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


# Constructed classical part: a plausible B2 parameter set, fixed here so no checkpoint is read.
_E2_CLASSICAL = np.array([-10.8, -5.9, -.79, 2.2, -14.06, -17.87, -19.79, -144.9, -14.21, -14.63, -156., -13.64])
_NORM = dict(q_mean=400., q_std=250., dt_mean=-1.9, dt_std=.3, rms=.0036)


def _constructed_card(rule='first_long', relative='constructed/card'):
    table = MS.card_table(GD.square(450., .3, 1., 1)+GD.square(450., .3, 6.3, 2))
    return dict(id=relative, table=table, rule=rule, rest=MS.select_rest(table, rule))


def _thetas():
    return {'GRU': initialize('GRU', 0, 1.), 'RNO': initialize('RNO', 0, 1.),
            'e2': initialize('e2', 0, 1., classical=_E2_CLASSICAL)}


def _source_dumps(tree, name):
    """Per-key ast dumps of a dict assignment in a parsed source (not imported)."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return {ast.literal_eval(k): ast.dump(v) for k, v in zip(node.value.keys, node.value.values)}
    raise RuntimeError(name)


def _assign_dump(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.dump(node.value)
    raise RuntimeError(name)


def _func_dump(tree, name):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.dump(node)
    raise RuntimeError(name)


def _stub_row(cell, card, variant):
    return dict(family=cell['family'], model=cell['model'], N=cell['N'], seed=cell['seed'], card=card['id'],
                taus=dict(tag=variant), record=dict(tag=variant))


def _stub_load(family, model, n, seed, inputs, retrieved=None):
    return dict(family=family, model=model, N=n, seed=seed, status='OK', task='t', file='f', sha256='0'*64)


def unit_tests():
    r = _Report()
    r.ok('N1 card categories', all(_card_category(x) == y for x, y in (('F1', 'F3'), ('F2', 'F2'), ('F3', 'F3'), ('F4', 'F4'), ('F6', 'F6'), ('F7', 'F7'), ('F9', 'F9'), ('F10', 'F10'), ('F11', 'F11'), ('F5', 'F4'), ('X', 'F4'), (None, 'F4'))))
    # ------ main_spectrum's own constructed examples (OPENING_CARD:283)
    r.ok('main_spectrum_constructed_examples', len(MS.unit_tests()) == 54)
    # ------ family tables
    tasks = base_tasks()
    r.ok('plan_base_300_units', len(tasks) == 300 and len(set(tasks)) == 300)
    r.ok('plan_base_order', tasks[0] == ('main', 'GRU', 4, 0) and tasks[25] == ('main', 'RNO', 4, 0)
         and tasks[75] == ('S1', 'GRU', 4, 10) and tasks[-1] == ('Fx', 'e2', 64, 24))
    r.ok('plan_family_counts', [sum(t[0] == f for t in tasks) for f in FAMILY_ORDER] == [75, 75, 75, 75])
    variants = variant_tasks()
    r.ok('plan_variant_400_units', len(variants) == 400 and len(set(variants)) == 400)
    r.ok('plan_variant_25_per_family_and_model',
         all(sum(v[:3] == (variant, family, model) for v in variants) == 25
             for variant in VARIANT_ORDER for family in FAMILY_ORDER for model in RECOMPUTED[variant]))
    r.ok('plan_variant_models', {(v[0], v[2]) for v in variants} == {('M_rno025', 'RNO'), ('M_e2refine', 'e2'),
                                                                     ('M_e2tight', 'e2'), ('JOINT', 'e2')})
    r.ok('rules_s1_first_others_first_long', RULES == {'main': 'first_long', 'S1': 'first', 'F0': 'first_long',
                                                       'Fx': 'first_long'})
    d3_tree = ast.parse((ROOT/'execution_stage3/opening/test_forward.py').read_text(encoding='utf-8'))
    this_tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    theirs, mine = _source_dumps(d3_tree, 'TASKS'), _source_dumps(this_tree, 'TASKS')
    r.ok('tasks_match_d3_source', all(theirs[k] == v for k, v in mine.items()), keys=len(mine))
    r.ok('task_runs_match_d3_source', all(_assign_dump(d3_tree, n) == _assign_dump(this_tree, n)
                                          for n in ('FORMAL', 'E2_MAIN', 'E2_F0', 'D3_RUN', 'FX_E2', 'FX_GR',
                                                    'S1_P1', 'S1_P2')))
    r.ok('retrieved_dir_matches_d3_source',
         _assign_dump(d3_tree, 'RETRIEVED') == _assign_dump(this_tree, 'RETRIEVED')
         and _func_dump(d3_tree, 'retrieved_dir') == _func_dump(this_tree, 'retrieved_dir'))
    their_opts, my_opts = _source_dumps(d3_tree, '_OPTIONS'), _source_dumps(this_tree, 'OPTIONS')
    r.ok('variant_options_match_d3_source', all(their_opts[m].count('rno_cap') == my_opts[m].count('rno_cap')
                                                and their_opts[m] == my_opts[m] for m in ('RNO', 'e2')))
    r.ok('replay_options_wrong_model_stops', _raises(lambda: replay_options('GRU', 'M_rno025'), 'F4')
         and _raises(lambda: replay_options('RNO', 'M_e2tight'), 'F4'))
    # ------ scope
    scope = Scope('smoke', tests={'T/a'}, whitelist={'W/a'})
    r.ok('scope_smoke_refuses_test_path', _raises(lambda: scope.admit('T/a'), 'F10'))
    r.ok('scope_smoke_refuses_unlisted', _raises(lambda: scope.admit('W/b'), 'F10') and scope.admit('W/a') == 'W/a')
    formal = Scope('formal', tests={'T/a'}, stage='STEP0_SPECTRA')
    r.ok('scope_formal_test_cards_only', formal.admit('T/a') == 'T/a' and _raises(lambda: formal.admit('W/a'), 'F10'))
    r.ok('scope_formal_wrong_stage', _raises(lambda: Scope('formal', stage='STEP1_TSTAR_MASKS'), 'F10'))
    # ------ build_card: both rules must pick the same rest (OPENING_CARD:217)
    two = GD.square(450., .3, 1., 1)+GD.square(450., .3, 6.3, 2)
    one = GD.square(450., .3, 200., 1)
    spec_scope = Scope('formal', tests=set(CARDS.values()), stage='STEP0_SPECTRA')
    good = build_card('main', {CARDS['main']: dict(phases=one)}, spec_scope)
    r.ok('build_card_rest_and_rule', good['rule'] == 'first_long' and good['rest']['duration'] == 200.)
    r.ok('build_card_s1_rule_first', build_card('S1', {CARDS['S1']: dict(phases=one)}, spec_scope)['rule'] == 'first')
    r.ok('build_card_rules_differ_stops', _raises(lambda: build_card('main', {CARDS['main']: dict(phases=two)}, spec_scope), 'F4'))
    # ------ default-parameter replay against the base h0, bit for bit (OPENING_CARD:283)
    card = _constructed_card()
    thetas = _thetas()
    base = {m: MS.unit_spectrum(m, thetas[m], _NORM, card['table'], 'first_long', dts=MS.gru_dts_with_dt_max())
            for m in MODELS}
    for model in ('RNO', 'e2'):
        with replay_kernels({}):
            replayed = MS.unit_spectrum(model, thetas[model], _NORM, card['table'], 'first_long', dts=MS.gru_dts_with_dt_max())
        r.ok('default_replay_equals_base_'+model, same_unit(base[model], replayed))
    target = np.ones(len(card['table']['t']))
    path = MS.path_arrays(card['table'])
    r.ok('default_rno_states_equal_main_spectrum',
         GD.bit_equal(replay_rno_states(thetas['RNO'], path, _NORM, target, {})[0],
                      MS.rno_states(thetas['RNO'], path, _NORM, target)[0]))
    r.ok('default_e2_states_equal_main_spectrum',
         GD.bit_equal(replay_e2_states(thetas['e2'], path, _NORM, target, {})[0],
                      MS.e2_states(thetas['e2'], path, _NORM, target)[0]))
    r.ok('replay_kernels_restored', MS.rno_states.__module__ == MS.__name__ and MS.e2_states.__module__ == MS.__name__)
    # A broken kernel must not pass silently, and must be restored.
    original = RK.evaluate_learning

    def wrong(*args, **kwargs):
        result = original(*args, **kwargs)
        values = result[2].copy()
        values[-1] = np.nextafter(values[-1], math.inf)
        return result[:2]+(values,)+result[3:]
    RK.evaluate_learning = wrong
    try:
        r.ok('rno_replay_detects_one_ulp', _raises(lambda: replay_rno_states(thetas['RNO'], path, _NORM, target, {}), 'F4'))
        r.ok('e2_replay_detects_one_ulp', _raises(lambda: replay_e2_states(thetas['e2'], path, _NORM, target, {}), 'F4'))
    finally:
        RK.evaluate_learning = original
    # ------ variants really change the kernel that is replayed
    rno = unit_spectrum('RNO', thetas['RNO'], _NORM, card['table'], 'first_long', 'M_rno025')
    r.ok('variant_rno025_changes_h0', not GD.bit_equal(rno['state'], base['RNO']['state']) and rno['formal']['status'] == 'OK')
    recs = {}
    for variant in ('M_e2refine', 'M_e2tight', 'JOINT'):
        recs[variant] = replay_e2_states(thetas['e2'], path, _NORM, target, OPTIONS['e2'][variant])[1]
        u = unit_spectrum('e2', thetas['e2'], _NORM, card['table'], 'first_long', variant)
        r.ok('variant_%s_ok_and_h0_finite' % variant, u['formal']['status'] == 'OK' and bool(np.all(np.isfinite(u['state']))))
    base_rec = replay_e2_states(thetas['e2'], path, _NORM, target, {})[1]
    r.ok('variant_tight_uses_tight_tolerance', recs['M_e2tight']['root_tolerance'] == base_rec['root_tolerance']*.01)
    r.ok('variant_refine_scales_rest', recs['M_e2refine']['rest_scale'] == .5 and recs['JOINT']['rest_scale'] == .5
         and base_rec['rest_scale'] == 1.)
    r.ok('variant_refine_ordinary_root', recs['M_e2refine']['root_tolerance'] == base_rec['root_tolerance'])
    # ------ numeric failure is a row; a program defect stops
    cell = dict(family='main', model='RNO', N=4, seed=0, status='OK', theta=np.full(len(thetas['RNO'])-1, 0.), norm=_NORM)
    saved = MS.unit_spectrum

    def raiser(exc):
        def inner(*args, **kwargs):
            raise exc
        return inner
    try:
        MS.unit_spectrum = raiser(G3Failure('nonfinite', 'nonfinite here'))
        row = compute_unit(cell, card, 'base')
        r.ok('numeric_failure_is_a_row', row['record']['formal']['status'] == MS.IMPL_FAIL
             and row['record']['formal']['tau_slow'] == MS.UNDEF and row['record']['state'] is None)
        gru = compute_unit(dict(cell, model='GRU'), card, 'base')
        r.ok('numeric_failure_gru_has_all_labels', [x['label'] for x in gru['record']['per_dt']] == ['0.01', '0.1', '0.5', 'dt_max']
             and formal_spec('GRU', gru['record'])['status'] == MS.IMPL_FAIL)
        r.ok('failed_taus_same_labels_as_success', all(set(failed_taus(m)) == set(MS.tau_summary(base[m])) for m in MODELS))
        r.ok('failed_row_taus_fields', row['taus'] == failed_taus('RNO') and gru['taus'] == failed_taus('GRU')
             and all(set(v) == {'status', 'tau_slow', 'tau_decay'} and v['status'] == MS.IMPL_FAIL
                     and v['tau_slow'] == MS.UNDEF and v['tau_decay'] == MS.UNDEF
                     for m in MODELS for v in failed_taus(m).values())
             and row['record']['formal']['reasons'] == ['nonfinite: nonfinite here'])

        def real_overflow(*args, **kwargs):
            return math.exp(800.)
        MS.unit_spectrum = real_overflow
        over = compute_unit(cell, card, 'base')
        r.ok('real_math_overflow_is_a_nonfinite_row', over['record']['formal']['status'] == MS.IMPL_FAIL
             and over['record']['formal']['reasons'][0].startswith('nonfinite: '))
        MS.unit_spectrum = raiser(G3Failure('software_failure', 'replay differs'))
        r.ok('program_defect_stops_f4', _raises(lambda: compute_unit(cell, card, 'base'), 'F4'))
        MS.unit_spectrum = raiser(ValueError('something else'))
        r.ok('unknown_valueerror_stops_f4', _raises(lambda: compute_unit(cell, card, 'base'), 'F4'))
    finally:
        MS.unit_spectrum = saved
    r.ok('status_outside_vocabulary_stops', _raises(lambda: check_statuses('RNO', dict(formal=dict(status='其他'))), 'F4')
         and _raises(lambda: formal_spec('RNO', dict(formal=dict(status='其他'))), 'F4'))
    # ------ D3 analytic spectra
    decay, full = d3_spectra()
    r.ok('d3_fixed_decay_21_modes', len(decay['modes']) == 21 and decay['counts']['decay'] == 21 and decay['status'] == 'OK')
    r.ok('d3_decay_max_tau_1000', decay['tau_decay'] == 1000. and decay['tau_slow'] == 1000.)
    r.ok('d3_tau_grid', d3_model.NZ == 21 and d3_model.NS == 22 and d3_model.TAU[0] == 10.**-7 and d3_model.TAU[20] == 10.**3)
    r.ok('d3_full_22_with_exact_zero', len(full['modes']) == 22 and full['counts']['neutral'] == 1
         and full['modes'][-1]['re'] == 0. and full['counts']['decay'] == 21)
    r.ok('d3_full_tau_slow_inf_decay_1000', full['tau_slow'] == math.inf and full['tau_decay'] == 1000.)
    r.ok('d3_prony_not_flagged_near_neutral', all(row['near_neutral'] is None for row in full['modes'][:21]))
    h = .37
    r.ok('d3_rates_match_rest_decay', GD.bit_equal(d3_model.decay(h)[0], np.exp(-h/d3_model.TAU)))
    table = d3_table(state=lambda f, n, s: dict(status='OK'))
    r.ok('d3_table_50_units_label', len(table['units']) == 50 and table['label'] == D3_LABEL
         and {u['family'] for u in table['units']} == {'F0', 'Fx'} and table['units'][0]['seed'] == 20)
    # ------ table write and read back the way the consumers read
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder)
        units, computed = [], {}
        for m in MODELS:
            row = dict(family='main', model=m, N=4, seed=0, card=card['id'], taus=MS.tau_summary(base[m]),
                       record=MS.unit_record(base[m]))
            units.append(G3.encode(row))
            computed[m] = base[m]
        digest = write_table(f/'SPECTRA_main.json', table_payload('main', card, 'base', units, [], []))
        r.ok('table_sha_returned', digest == sha((f/'SPECTRA_main.json').read_bytes()))
        r.ok('table_never_overwrites', _raises(lambda: write_table(f/'SPECTRA_main.json', {}), 'F4'))
        payload, keyed = read_units(f/'SPECTRA_main.json')
        r.ok('table_top_level_fields', {'units', 'rest', 'variant', 'rule', 'checkpoints'} <= set(payload)
             and payload['variant'] == 'base' and payload['rule'] == 'first_long')
        r.ok('table_unit_fields', {'family', 'model', 'N', 'seed', 'card', 'taus', 'record'} <= set(payload['units'][0]))
        for m in MODELS:
            check = readback_row(keyed[(m, 4, 0)], computed[m])
            r.ok('readback_tau_inv_gru_dt_tau_'+m, all(check.values()), check=check)
        tau_rows = MS.gru_dt_tau_rows([(('main', 4, 0), base['GRU'])])['rows'][0]
        r.ok('gru_dt_tau_row_fields', tau_rows['status'] == {'dt_max': 'OK', '0.5': 'OK'})
        for row in failure_readback(f):
            r.ok(row['name'], row['passed'])
        ok_read = branch_read(payload, ('RNO', 4, 0))
        r.ok('branch_read_ok_row_same_h0', ok_read['kind'] == 'ok' and GD.bit_equal(np.array(ok_read['h0']), base['RNO']['state'])
             and ok_read['status'] == base['RNO']['formal']['status'])
        r.ok('readback_detects_one_ulp_h0', not readback_row(keyed[('RNO', 4, 0)], dict(computed['RNO'],
             state=np.nextafter(computed['RNO']['state'], math.inf)))['h0'])
    # ------ variant tables: only the recomputed rows, from checkpoints and card parameters
    r.ok('run_variants_takes_no_base_tables', 'base_tables' not in inspect.signature(run_variants).parameters)
    one = [('RNO', 4, 20)]
    row_of = lambda m, n, s: dict(model=m, N=n, seed=s)
    r.ok('variant_count_gate_passes', check_variant_counts('M_rno025', 'Fx', [row_of('RNO', 4, 20)], [], one) is None)
    r.ok('variant_count_gate_rows_plus_absent', check_variant_counts('M_rno025', 'Fx', [], [row_of('RNO', 4, 20)], one) is None)
    r.ok('variant_count_gate_missing_stops', _raises(lambda: check_variant_counts('M_rno025', 'Fx', [], [], one), 'F4'))
    r.ok('variant_count_gate_duplicate_stops', _raises(lambda: check_variant_counts(
        'M_rno025', 'Fx', [row_of('RNO', 4, 20)]*2, [], one), 'F4'))
    r.ok('variant_count_gate_wrong_row_stops', _raises(lambda: check_variant_counts(
        'M_rno025', 'Fx', [row_of('RNO', 8, 20)], [], one), 'F4'))
    r.ok('variant_count_gate_other_model_stops', _raises(lambda: check_variant_counts(
        'M_rno025', 'Fx', [row_of('e2', 4, 20)], [], [('e2', 4, 20)]), 'F4'))
    # ------ F9 (OPENING_CARD:128,353); the clock is injected
    r.ok('f9_limit_0a', CostGate('STEP0_SPECTRA', clock=lambda: 0.).limit_seconds == 7020.)
    r.ok('f9_limit_0e', CostGate('STEP0_VARIANT_SPECTRA', clock=lambda: 0.).limit_seconds == 9180.)
    r.ok('f9_unknown_stage_stops', _raises(lambda: CostGate('STEP4_STABILITY'), 'F4'))
    now = [0.]
    edge = CostGate('STEP0_SPECTRA', clock=lambda: now[0])
    now[0] = edge.limit_seconds
    r.ok('f9_at_limit_still_dispatches', edge.may_dispatch())
    now[0] = math.nextafter(edge.limit_seconds, math.inf)
    r.ok('f9_over_limit_stops', not edge.may_dispatch())
    cards = {f: _constructed_card(relative='constructed/'+f) for f in FAMILY_ORDER}
    clock, calls = [0.], [0]

    def costly(cell, card_, variant):
        calls[0] += 1
        clock[0] += 300.
        return _stub_row(cell, card_, variant)
    scope_c = Scope('constructed')
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder)
        caught = None
        try:
            run_spectra(f, scope=scope_c, inputs=None, cards=cards, clock=lambda: clock[0], compute=costly, load=_stub_load, d3=False)
        except OpeningFailure as exc:
            caught = exc
        r.ok('f9_base_raises_f9', caught is not None and caught.category == 'F9')
        r.ok('f9_base_stops_dispatching', calls[0] == 24, forwards=calls[0])
        partial = json.loads((f/'SPECTRA_main_PARTIAL.json').read_text(encoding='utf-8'))
        r.ok('f9_base_keeps_partial_table', len(partial['units']) == 24 and not (f/'SPECTRA_main.json').exists())
        cost = json.loads((f/'COST.json').read_text(encoding='utf-8'))
        r.ok('f9_base_cost_record', cost['status'] == 'F9_STOPPED' and cost['tasks_completed'] == 24
             and cost['tasks_not_dispatched'] == 276 and cost['tasks'][0]['cpu_seconds']['value'] == 300.)
        r.ok('f9_base_manifest', 'SPECTRA_main_PARTIAL.json' in json.loads((f/'MANIFEST.json').read_text(encoding='utf-8'))['outputs'])
    # F9 also gates the analytic D3 task, which comes after the last learning unit.
    last_unit, started, saved_d3 = [('main', 'GRU', 4, 0)], [0], globals()['d3_table']

    def fake_d3(*args, **kwargs):
        started[0] += 1
        clock[0] += 5.
        return dict(schema='constructed', units=[])

    def crossing(cell, card_, variant):
        clock[0] = 7020.5
        return _stub_row(cell, card_, variant)

    def at_limit(cell, card_, variant):
        clock[0] = 7020.
        return _stub_row(cell, card_, variant)

    def d3_run(folder_, compute_, tasks_=last_unit, d3_=None):
        return run_spectra(folder_, scope=scope_c, inputs=None, cards=cards, tasks=tasks_, clock=lambda: clock[0],
                           compute=compute_, load=_stub_load, d3=d3_)

    def cost_of(folder_):
        return json.loads((folder_/'COST.json').read_text(encoding='utf-8'))
    globals()['d3_table'] = fake_d3
    try:
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            clock[0], caught = 0., None
            try:
                d3_run(f, crossing)
            except OpeningFailure as exc:
                caught = exc
            cost = cost_of(f)
            r.ok('f9_d3_not_started_after_crossing', caught is not None and caught.category == 'F9' and started[0] == 0)
            r.ok('f9_d3_cost_record', cost['status'] == 'F9_STOPPED' and cost['d3_analytic'] == 'NOT_DISPATCHED'
                 and cost['tasks_not_dispatched'] == 1 and cost['tasks_completed'] == 1)
            r.ok('f9_d3_partial_kept_no_final_table', (f/'SPECTRA_main_PARTIAL.json').exists()
                 and not (f/'SPECTRA_main.json').exists() and not (f/'SPECTRA_D3.json').exists())
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            clock[0], started[0] = 0., 0
            outputs = d3_run(f, _stub_row)
            cost = cost_of(f)
            r.ok('f9_d3_runs_under_limit', started[0] == 1 and 'SPECTRA_D3.json' in outputs and (f/'SPECTRA_main.json').exists())
            r.ok('f9_d3_cpu_counted', cost['status'] == 'COMPLETE' and cost['d3_analytic'] == 'DONE' and cost['tasks_completed'] == 2
                 and cost['tasks'][-1]['task'] == ['D3_ANALYTIC'] and cost['tasks'][-1]['cpu_seconds']['value'] == 5.)
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            clock[0], started[0] = 0., 0
            d3_run(f, at_limit)
            r.ok('f9_d3_at_limit_still_dispatches', started[0] == 1 and cost_of(f)['status'] == 'COMPLETE')
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            clock[0], started[0], caught = 0., 0, None
            try:
                run_spectra(f, scope=scope_c, inputs=None, cards=cards, clock=lambda: clock[0], compute=costly, load=_stub_load)
            except OpeningFailure as exc:
                caught = exc
            r.ok('f9_loop_stop_counts_d3_not_dispatched', caught is not None and caught.category == 'F9' and started[0] == 0
                 and cost_of(f)['tasks_not_dispatched'] == 277 and cost_of(f)['d3_analytic'] == 'NOT_DISPATCHED')
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            clock[0], started[0] = 0., 0
            outputs = d3_run(f, crossing, d3_=False)
            r.ok('f9_d3_false_unchanged', started[0] == 0 and cost_of(f)['status'] == 'COMPLETE' and cost_of(f)['d3_analytic'] == 'NOT_PLANNED'
                 and (f/'SPECTRA_main.json').exists() and 'SPECTRA_D3.json' not in outputs)
    finally:
        globals()['d3_table'] = saved_d3
    clock[0], calls[0] = 0., 0
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder)
        caught = None
        try:
            run_variants(f, scope=scope_c, inputs=None, cards=cards, clock=lambda: clock[0], compute=costly, load=_stub_load)
        except OpeningFailure as exc:
            caught = exc
        r.ok('f9_variant_raises_f9', caught is not None and caught.category == 'F9')
        r.ok('f9_variant_stops_dispatching', calls[0] == 31, forwards=calls[0])
        cost = json.loads((f/'COST.json').read_text(encoding='utf-8'))
        partial = json.loads((f/'SPECTRA_main__M_rno025_PARTIAL.json').read_text(encoding='utf-8'))
        r.ok('f9_variant_cost_and_partial', cost['status'] == 'F9_STOPPED'
             and isinstance(partial.get('units'), list) and partial['units']
             and cost['tasks_not_dispatched'] > 0 and not (f/'SPECTRA_main__M_rno025.json').exists())
    # ------ a complete constructed run writes the formal names; a missing unit becomes `absent`
    clock[0] = 0.

    def one_absent(family, model, n, seed, inputs, retrieved=None):
        if (family, model, n, seed) == ('main', 'GRU', 8, 1):
            return dict(family=family, model=model, N=n, seed=seed, status='ABSENT', task='t', reason='none')
        return _stub_load(family, model, n, seed, inputs)
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder)
        outputs = run_spectra(f, scope=scope_c, inputs=None, cards=cards, clock=lambda: 0., compute=_stub_row, load=one_absent, d3=False)
        main_t = json.loads((f/'SPECTRA_main.json').read_text(encoding='utf-8'))
        r.ok('run_base_writes_four_tables', {'SPECTRA_main.json', 'SPECTRA_S1.json', 'SPECTRA_F0.json', 'SPECTRA_Fx.json'} <= set(outputs))
        r.ok('run_base_absent_unit_listed_not_a_row', len(main_t['units']) == 74 and len(main_t['absent']) == 1)
        cost = json.loads((f/'COST.json').read_text(encoding='utf-8'))
        r.ok('run_base_cost_complete', cost['status'] == 'COMPLETE' and cost['tasks_completed'] == 300)

    def rno_absent(family, model, n, seed, inputs, retrieved=None):
        if (family, model, n) == ('main', 'RNO', 8):
            return dict(family=family, model=model, N=n, seed=seed, status='ABSENT', task='t', reason='none')
        return _stub_load(family, model, n, seed, inputs)

    def all_absent(family, model, n, seed, inputs, retrieved=None):
        return dict(family=family, model=model, N=n, seed=seed, status='ABSENT', task='t', reason='none')

    def table_of(folder_, family, variant):
        return json.loads((folder_/table_name(family, variant)).read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as folder2:
        g = Path(folder2)
        done = run_variants(g, scope=scope_c, inputs=None, cards=cards, clock=lambda: 0., compute=_stub_row, load=rno_absent)
        names = [(f_, v) for f_ in FAMILY_ORDER for v in VARIANT_ORDER]
        r.ok('run_variant_writes_16_tables', sum(n.startswith('SPECTRA_') for n in done) == 16)
        r.ok('run_variant_only_recomputed_models', all({u['model'] for u in table_of(g, f_, v)['units']} <= set(RECOMPUTED[v])
                                                       for f_, v in names))
        joint = table_of(g, 'S1', 'JOINT')
        r.ok('run_variant_joint_has_no_rno_rows', {u['model'] for u in joint['units']} == {'e2'} and len(joint['units']) == 25)
        rno_t = table_of(g, 'main', 'M_rno025')
        r.ok('run_variant_absent_is_own', len(rno_t['units']) == 20 and len(rno_t['absent']) == 5 and len(rno_t['checkpoints']) == 20
             and {c['model'] for c in rno_t['checkpoints']} == {'RNO'})
        r.ok('run_variant_rows_plus_absent_400', sum(len(table_of(g, f_, v)['units'])+len(table_of(g, f_, v)['absent']) for f_, v in names) == 400)
        r.ok('run_variant_tag_is_own_variant', all(u['taus']['tag'] == v for f_, v in names for u in table_of(g, f_, v)['units']))
    with tempfile.TemporaryDirectory() as folder2:
        g = Path(folder2)
        run_variants(g, scope=scope_c, inputs=None, cards=cards, clock=lambda: 0., compute=_stub_row, load=all_absent)
        empty = table_of(g, 'Fx', 'M_e2tight')
        r.ok('run_variant_all_absent_table_written', empty['units'] == [] and len(empty['absent']) == 25 and empty['checkpoints'] == [])
    # ------ checkpoints
    bound = {name: PINNED['main_benchmark/'+name] for name in BOUND_CODE}
    check_binding(dict(code_sha256=bound), 't')
    r.ok('binding_changed_code_stops', _raises(lambda: check_binding(dict(code_sha256=dict(bound, **{'g3_common.py': '0'*64})), 't'), 'F3'))
    r.ok('binding_absent_file_stops', _raises(lambda: check_binding(dict(code_sha256={}), 't'), 'F3'))
    r.ok('fx_e2_is_bound', TASKS['Fx', 'e2'] is not None and TASKS['Fx', 'e2'][0] == FX_E2)
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        (base/'retrieved'/'RUN_A'/'T_N04_seed00'/'checkpoints').mkdir(parents=True)
        (base/'runs'/'RUN_A'/'T_N04_seed00').mkdir(parents=True)
        (base/'runs'/'RUN_B').mkdir()
        saved = globals()['RETRIEVED'], globals()['TASKS'], GD.read_checkpoint
        try:
            globals()['RETRIEVED'] = base/'retrieved'
            r.ok('retrieved_dir_uses_the_returned_copy',
                 retrieved_dir(base/'runs'/'RUN_A') == base/'retrieved'/'RUN_A')
            r.ok('retrieved_dir_absent_reads_in_situ', retrieved_dir(base/'runs'/'RUN_B') is None)
            seen = {}

            def fake_read(task_dir, **kwargs):
                seen.update(kwargs, task_dir=Path(task_dir))
                return dict(status='OK', theta=np.zeros(1), file='f.npz', sha256='0'*64,
                            binding=dict(code_sha256=bound, normalization={'tag': 'bound'}))

            class Inputs:
                normalization = {'M1/main': {'4': {'tag': 'bound'}}}

                def norm(self, data, n):
                    return dict(tag='norm')

            globals()['TASKS'] = {('main', 'GRU'): (base/'runs'/'RUN_A', 'T_N{n:02d}_seed{s:02d}')}
            GD.read_checkpoint = fake_read
            cell = load_cell('main', 'GRU', 4, 0, Inputs())
            r.ok('load_cell_passes_the_retrieved_npz_dir',
                 seen.get('npz_dir') == base/'retrieved'/'RUN_A' and cell['status'] == 'OK',
                 npz_dir=str(seen.get('npz_dir')))
        finally:
            globals()['RETRIEVED'], globals()['TASKS'], GD.read_checkpoint = saved
    # ------ pins
    r.ok('pinned_are_64_hex', all(len(v) == 64 and set(v) <= set('0123456789abcdef') for v in PINNED.values()))
    r.ok('static_closure_inside_pinned', project_closure() <= set(PINNED))
    r.ok('loaded_modules_inside_pinned', set(LOADED_PROJECT_MODULES) <= set(PINNED))
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for name in tuple(PINNED)+ENTRY_FILES:
            (copy/name).parent.mkdir(parents=True, exist_ok=True)
            (copy/name).write_bytes((ROOT/name).read_bytes())
        sentinel = copy/'PROJECT_CODE_RAN'
        target_file = copy/'main_benchmark/learning_numba.py'
        target_file.write_bytes(('from pathlib import Path\nPath(%r).write_text("x")\n' % str(sentinel)).encode('utf-8')+target_file.read_bytes())
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
        run = subprocess.run([sys.executable, '-B', ENTRY_FILES[0], '--unit'], cwd=folder, capture_output=True,
                             text=True, encoding='utf-8', errors='replace', timeout=120, env=env)
        r.ok('preflight_refuses_changed_pin', run.returncode != 0 and 'D5 pinned file changed' in run.stderr, returncode=run.returncode)
        r.ok('preflight_changed_code_did_not_run', not sentinel.exists())
    return r


# --------------------------------------------------------------------------------------
# Formal entry: stops at the ledger gate, as D3, D4, D6
# --------------------------------------------------------------------------------------
def _card_category(category):
    """Session failures must carry a card category (ledger.py:304, :1241); author 2026-11-11: F1 -> F3."""
    if category in ledger.FAIL_CATEGORIES:
        return category
    return 'F3' if category == 'F1' else 'F4'


def formal_entry(args):
    """Formal STEP0 entry.  Stops before any record, ledger or checkpoint read while blocked.

    README_D1_FIX §2: chain from `trusted_registry`, inputs from `fixed_inputs`, OPEN binding, then
    `begin_stage` claims the directory; the table runners write it and `session.done` writes the row.
    No test path is opened: cards come from the registry and checkpoints (OPENING_CARD:111).
    """
    ledger.card_seals()
    ledger.verify_pins(dict(PINNED))
    audit_loaded(PINNED)
    need(args.ledger and Path(args.ledger).is_file(), 'Formal D5 ledger missing', 'F1', ledger=args.ledger)
    need(getattr(args, 'test_open_record', None), 'Formal D5 OPEN record missing', 'F1')
    ledger.formal_ready(args.stage)
    built = d2.formal_chain(Path(args.ledger).parent)
    chain, anchor, rows = built['chain'], built['anchor'], built['rows']
    inputs = chain.fixed_inputs(args.stage, rows, chain.void)
    ledger.verify_open_binding(chain, args.test_open_record, anchor=anchor, stage=args.stage, inputs=inputs)
    reader = d2.TestReader(formal=True, stage=args.stage, chain=chain, record=args.test_open_record,
                           anchor=anchor, inputs=inputs)
    specs = GD.registry()
    scope = Scope('formal', tests=set(reader.catalog.tests), stage=args.stage)
    cards = {family: build_card(family, specs, scope) for family in FAMILY_ORDER}
    cost = chain.stage_cost(rows, args.stage)
    session = ledger.begin_stage(chain, args.stage, anchor=anchor, inputs=inputs, run_dir=Path(args.run_dir),
                                 program=ROOT/'execution_stage3/opening/spectra.py')
    try:
        if args.stage == 'STEP0_SPECTRA':
            outputs = run_spectra(session.run_dir, scope=scope, inputs=reader.training, cards=cards,
                                  prior=cost['cpu_seconds'], unknown=cost['unknown_cost_entries'])
        else:
            outputs = run_variants(session.run_dir, scope=scope, inputs=reader.training, cards=cards,
                                   prior=cost['cpu_seconds'], unknown=cost['unknown_cost_entries'])
        reader.write_reads(session.run_dir/'READS.json')
        session.done([(name, session.run_dir/name) for name in outputs])
        return outputs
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


# --------------------------------------------------------------------------------------
# Smoke on real training/validation files (OPENING_CARD:283)
# --------------------------------------------------------------------------------------
P = d2.SMOKE_PURPOSE
LOCAL_PAIRS = (('main', 'GRU'), ('main', 'RNO'), ('main', 'e2'), ('F0', 'GRU'), ('F0', 'RNO'))
NOT_LOCAL = (('S1', 'GRU'), ('S1', 'RNO'), ('S1', 'e2'), ('F0', 'e2'), ('Fx', 'GRU'), ('Fx', 'RNO'), ('Fx', 'e2'))
REFUSED = (('M1/main/axis_UT/11', 'M1/main'), ('M1/S1/new_prefix/00', 'M1/main'), ('M1/S2/axis/11', 'M1/S2/F0'),
           ('M1/main/ID/00', 'M1/main'))
REPLAY_SAMPLES = (('main', 'RNO'), ('main', 'e2'), ('F0', 'RNO'))


def path_card(reader, specs, scope, data, relative, rule='first'):
    """Stored train/validation path; the card table from registry parameters must match it bit for bit."""
    scope.admit(relative)
    stored = reader.training.load(data, relative, P)
    table = MS.card_table(specs[relative]['phases'])
    equal = all(GD.bit_equal(table[a], stored[b]) for a, b in (('t', 't'), ('qL', 'x'), ('qR', 'xr')))
    return dict(id=relative, table=table, rule=rule, rest=MS.select_rest(table, rule)), equal


def smoke_rejection(reader, specs, scope):
    rows = []
    for relative, family in REFUSED:
        row = dict(relative=relative, scope=None, reader=None, runner=None)
        for key, call in (('scope', lambda: scope.admit(relative)),
                          ('reader', lambda: reader.read_training(relative, family, 'MANIFEST.json')),
                          ('runner', lambda: path_card(reader, specs, scope, family, relative))):
            try:
                call()
                row[key] = 'NOT_REFUSED'
            except OpeningFailure as exc:
                row[key] = exc.category
        rows.append(row)
    return rows


def smoke_test_cards(specs, tests):
    """Card parameters only; no model is run on a test card and no test file is opened."""
    rows = []
    for family in FAMILY_ORDER:
        relative = CARDS[family]
        table = MS.card_table(specs[relative]['phases'])
        a, b = MS.select_rest(table, 'first_long'), MS.select_rest(table, 'first')
        rows.append(dict(family=family, card=relative, in_test_lock=relative in tests, rule=RULES[family],
                         first_long_node=a['node'], first_node=b['node'], same_rest=a['node'] == b['node'],
                         duration=a['duration'], nodes=len(table['t']),
                         max_dt_before_rest=float(np.max(np.diff(table['t'][:a['node']+1])))))
    return rows


def smoke_paths(reader, data, n):
    return (reader.training.rows(data, n)[0]['relative_path'],
            reader.training.validation_rows(data, 'mc3')[0]['relative_path'])


def smoke_stored(reader, specs, scope):
    """F0 and main GRU/RNO/e2, N4 and N64, one training and one validation path, rule first."""
    rows = []
    for family, model in LOCAL_PAIRS:
        data = FAMILY_DATA[family]
        for n in (4, 64):
            seed = SEEDS[family][0]
            cell = load_cell(family, model, n, seed, reader.training)
            for relative in smoke_paths(reader, data, n):
                card, equal = path_card(reader, specs, scope, data, relative)
                c0 = time.process_time()
                unit = unit_spectrum(model, cell['theta'], cell['norm'], card['table'], 'first', 'base')
                cpu = time.process_time()-c0
                specs_ = unit['per_dt'] if model == 'GRU' else [unit['formal']]
                rows.append(dict(family=family, model=model, N=n, seed=seed, path=relative, card_equal=equal,
                                 nodes=len(card['table']['t']), statuses=[s['status'] for s in specs_],
                                 statuses_ok=all(s['status'] == 'OK' for s in specs_),
                                 taus=MS.tau_summary(unit), sha256=cell['sha256'], cpu_seconds=cpu))
                print('STORED', family, model, n, relative, equal, flush=True)
    return rows


def max_dt_before_rest(card):
    """Largest interval replayed before the rest starts: the RNO cap acts only above .025."""
    node = card['rest']['node']
    return float(np.max(np.diff(card['table']['t'][:node+1]))) if node > 0 else 0.


def smoke_replay(reader, specs, scope):
    """Default-parameter replay against base on real checkpoints; variants on both paths."""
    default_rows, variant_rows = [], []
    for family, model in REPLAY_SAMPLES:
        data = FAMILY_DATA[family]
        n, seed = 4, SEEDS[family][0]
        cell = load_cell(family, model, n, seed, reader.training)
        for relative in smoke_paths(reader, data, n):
            card, _ = path_card(reader, specs, scope, data, relative)
            base = unit_spectrum(model, cell['theta'], cell['norm'], card['table'], 'first', 'base')
            with replay_kernels({}):
                again = MS.unit_spectrum(model, cell['theta'], cell['norm'], card['table'], 'first',
                                         dts=MS.gru_dts_with_dt_max())
            default_rows.append(dict(family=family, model=model, N=n, seed=seed, path=relative,
                                     bitwise=same_unit(base, again)))
            max_dt = max_dt_before_rest(card)
            for variant in OPTIONS[model]:
                if variant == 'base':
                    continue
                c0 = time.process_time()
                unit = unit_spectrum(model, cell['theta'], cell['norm'], card['table'], 'first', variant)
                cpu = time.process_time()-c0
                variant_rows.append(dict(
                    family=family, model=model, variant=variant, path=relative, status=unit['formal']['status'],
                    status_ok=unit['formal']['status'] == 'OK' and bool(np.all(np.isfinite(unit['state']))),
                    h0_changed=not GD.bit_equal(unit['state'], base['state']),
                    h0_max_abs_change=float(np.max(np.abs(unit['state']-base['state']))),
                    tau_slow=unit['formal']['tau_slow'], base_tau_slow=base['formal']['tau_slow'],
                    max_dt_before_rest=max_dt, rno_cap_bites=max_dt > .025, nodes=len(card['table']['t']),
                    cpu_seconds=cpu))
                print('VARIANT', family, model, variant, relative, variant_rows[-1]['status'], flush=True)
    return default_rows, variant_rows


def smoke_tables(reader, specs, scope, out):
    """The runners on a training card (rule first): real checkpoints, written tables, read back."""
    data, n, seed = 'M1/main', 4, 0
    relative = reader.training.rows(data, n)[0]['relative_path']
    card, _ = path_card(reader, specs, scope, data, relative)
    cards = dict(main=card)
    base_dir, variant_dir = out/'tables_base', out/'tables_variant'
    base_dir.mkdir()
    variant_dir.mkdir()
    tasks = [('main', m, n, seed) for m in MODELS]
    run_spectra(base_dir, scope=scope, inputs=reader.training, cards=cards, tasks=tasks, d3=False)
    _, keyed = read_units(base_dir/'SPECTRA_main.json')
    rows = []
    for model in MODELS:
        cell = load_cell('main', model, n, seed, reader.training)
        unit = unit_spectrum(model, cell['theta'], cell['norm'], card['table'], 'first', 'base')
        check = readback_row(keyed[(model, n, seed)], unit)
        rows.append(dict(table='SPECTRA_main.json', model=model, passed=all(check.values()), check=check))
    v_tasks = [(variant, 'main', m, n, seed) for variant in VARIANT_ORDER for m in RECOMPUTED[variant]]
    outputs = run_variants(variant_dir, scope=scope, inputs=reader.training, cards=cards, tasks=v_tasks)
    for variant in VARIANT_ORDER:
        payload, keyed_v = read_units(variant_dir/table_name('main', variant))
        models_ok = sorted(key[0] for key in keyed_v) == sorted(RECOMPUTED[variant])
        own = payload['variant'] == variant and len(payload['checkpoints']) == len(RECOMPUTED[variant])
        for model in RECOMPUTED[variant]:
            cell = load_cell('main', model, n, seed, reader.training)
            unit = unit_spectrum(model, cell['theta'], cell['norm'], card['table'], 'first', variant)
            check = readback_row(keyed_v[(model, n, seed)], unit)
            rows.append(dict(table=table_name('main', variant), model=model, models_ok=models_ok, own=own, check=check,
                             passed=bool(all(check.values()) and models_ok and own)))
    failed_dir = out/'tables_failed'
    failed_dir.mkdir()
    rows += [dict(table=row['name'], model=row['model'], passed=row['passed']) for row in failure_readback(failed_dir)]
    return rows, sorted(outputs)


def smoke_d3(out):
    table = d3_table()
    digest = write_table(out/'SPECTRA_D3.json', G3.encode(table))
    payload = ledger.strict_json((out/'SPECTRA_D3.json').read_bytes())
    states = [u['checkpoint']['status'] for u in payload['units']]
    first = payload['units'][0]['record']
    no_ckpt = [(u['family'], u['N'], u['seed']) for u in payload['units'] if u['checkpoint']['status'] != 'OK']
    passed = (len(payload['units']) == 50 and read_tau(first['fixed_decay']['tau_decay']) == 1000.
              and read_tau(first['full']['tau_slow']) == math.inf and read_tau(first['full']['tau_decay']) == 1000.
              and no_ckpt == [('Fx', 64, 20)] and payload['label'] == D3_LABEL)
    return dict(units=len(states), no_selectable_checkpoint=no_ckpt, sha256=digest, passed=bool(passed))


def smoke_not_local():
    rows = []
    for family, model in NOT_LOCAL:
        entry = TASKS[family, model]
        if entry is None:
            rows.append(dict(family=family, model=model, status='未完成，待训练并取回（运行目录未绑定）'))
            continue
        counts = {}
        for n in NS:
            for seed in SEEDS[family]:
                ck = GD.read_checkpoint(entry[0]/entry[1].format(n=n, s=seed), family=FAMILY_DATA[family],
                                        model=model, n=n, seed=seed, npz_dir=retrieved_dir(entry[0]))
                counts[ck['status']] = counts.get(ck['status'], 0)+1
        rows.append(dict(family=family, model=model, status=('未完成，待取回' if 'OK' not in counts else
                                                         '全部在本机' if set(counts) == {'OK'} else '部分在本机'), counts=counts))
    return rows


def _bad(rows, predicate):
    return [r for r in rows if predicate(r)]


FAILURES = {
    'rejection': lambda v: _bad(v, lambda r: {r['scope'], r['reader'], r['runner']} != {'F10'}),
    'test_cards': lambda v: _bad(v, lambda r: not (r['same_rest'] and r['in_test_lock'] and r['duration'] == 200.)),
    'formal_gate': lambda v: [] if v['category'] == 'F1' else [v],
    'stored': lambda v: _bad(v, lambda r: not (r['card_equal'] and r['statuses_ok'])),
    'default_replay': lambda v: _bad(v, lambda r: not r['bitwise']),
    # RNO: the .025 cap must change h0 exactly when an interval before the rest exceeds it.
    'variants': lambda v: _bad(v, lambda r: not r['status_ok']
                               or (r.get('model') == 'RNO' and r['h0_changed'] != r['rno_cap_bites'])),
    'tables': lambda v: _bad(v, lambda r: not r['passed']),
    'd3': lambda v: [] if v['passed'] else [v],
}
INJECT = {
    'rejection': lambda v: v[0].update(scope=None),
    'test_cards': lambda v: v[0].update(same_rest=False),
    'formal_gate': lambda v: v.update(category='F4'),
    'stored': lambda v: v[0].update(card_equal=False),
    'default_replay': lambda v: v[0].update(bitwise=False),
    'variants': lambda v: v[0].update(status_ok=False),
    'tables': lambda v: v[0].update(passed=False),
    'd3': lambda v: v.update(passed=False),
}


def gate(report, name, inject):
    """Save the failing items, then stop with F4; the caller's handler writes them to the run."""
    value = report[name]
    if inject == name:
        INJECT[name](value)
        report['injected'] = name
    failures = FAILURES[name](value)
    report.setdefault('gates', {})[name] = dict(passed=not failures, failures=failures)
    need(not failures, 'Smoke check failed: '+name, 'F4', section=name, failures=failures)


def gate_selftest():
    """Each gate passes a good payload and stops on a bad one."""
    good = dict(rejection=[dict(scope='F10', reader='F10', runner='F10')],
                test_cards=[dict(same_rest=True, in_test_lock=True, duration=200.)], formal_gate=dict(category='F1'),
                stored=[dict(card_equal=True, statuses_ok=True)], default_replay=[dict(bitwise=True)],
                variants=[dict(status_ok=True)], tables=[dict(passed=True)], d3=dict(passed=True))
    rows = []
    for name in FAILURES:
        passes = not FAILURES[name](json.loads(json.dumps(good[name])))
        bad = json.loads(json.dumps(good[name]))
        INJECT[name](bad)
        stopped = _raises(lambda: gate({name: bad}, name, None), 'F4')
        rows.append(dict(name=name, passes_good=passes, stops_bad=stopped))
    need(all(r['passes_good'] and r['stops_bad'] for r in rows), 'Gate self-test failed', 'F4', rows=rows)
    return rows


def smoke(inject=None):
    need(inject is None or inject in INJECT, 'Unknown injection', 'F4', inject=inject)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    out = ROOT/'m1/runs'/(stamp+'_D5_SPECTRA_SMOKE'+('' if inject is None else '_INJECT_'+inject))
    out.mkdir(parents=False, exist_ok=False)
    started = time.process_time()
    report, failure, reader = dict(), None, None
    print('RUN', out, flush=True)
    seals = {}
    try:
        reader = d2.TestReader(stage='SMOKE')
        ledger.card_seals()
        seals.update(GD.verify_seals(MS.PROTOCOL, MS.SEALS))
        seals.update(GD.verify_seals(MS.PREDICTIONS, MS.PREDICTION_SEALS))
        unit = unit_tests()
        report['unit'] = dict(passed=unit.passed, tests=len(unit.rows), failed=[r for r in unit.rows if not r['ok']])
        write_table(out/'UNIT.json', G3.encode(dict(rows=unit.rows)))
        need(unit.passed, 'Unit tests failed', 'F4')
        report['gate_selftest'] = gate_selftest()
        specs = GD.registry()
        scope = Scope('smoke', tests=reader.catalog.tests, whitelist=reader.catalog.whitelist)
        report['rejection'] = smoke_rejection(reader, specs, scope)
        gate(report, 'rejection', inject)
        report['test_cards'] = smoke_test_cards(specs, reader.catalog.tests)
        gate(report, 'test_cards', inject)
        report['formal_gate'] = _formal_stop()
        gate(report, 'formal_gate', inject)
        report['stored'] = smoke_stored(reader, specs, scope)
        gate(report, 'stored', inject)
        report['default_replay'], report['variants'] = smoke_replay(reader, specs, scope)
        gate(report, 'default_replay', inject)
        gate(report, 'variants', inject)
        report['tables'], report['variant_tables'] = smoke_tables(reader, specs, scope, out)
        gate(report, 'tables', inject)
        report['d3'] = smoke_d3(out)
        gate(report, 'd3', inject)
        report['not_local'] = smoke_not_local()
    except Exception as exc:          # kept: the failure belongs in the run directory (OPENING_CARD:123)
        failure = dict(type=type(exc).__name__, category=getattr(exc, 'category', None), message=str(exc),
                       details=getattr(exc, 'details', None), traceback=traceback.format_exc())
        print('FAILED', failure['message'], flush=True)
    reads = [] if reader is None else reader.reads+reader.training.reads
    locked = () if reader is None else reader.catalog.tests
    test_entries = [r for r in reads if r.get('path', '').rsplit('/', 1)[0] in locked]
    if test_entries and failure is None:
        failure = dict(type='OpeningFailure', category='F10', message='Test path in READS',
                       details=dict(entries=test_entries), traceback='')
    report['reads'] = None if reader is None else reader.summary()
    report['failure'] = failure
    report['cpu_seconds'] = time.process_time()-started
    write_table(out/'READS.json', G3.encode(reads))
    write_table(out/'SMOKE.json', G3.encode(report))
    write_table(out/'MANIFEST_SMOKE.json', G3.encode(dict(
        schema='OPENING_RUN_MANIFEST_V1', stage='SMOKE', mode='TRAIN_VALIDATION_SMOKE', card=dict(CARD), seals=seals,
        program=dict(path=ENTRY_FILES[0], sha256=sha(Path(__file__).read_bytes())), pinned=dict(PINNED),
        loaded_project_modules=audit_loaded(PINNED), command=' '.join([sys.executable, '-B']+sys.argv), cwd=str(Path.cwd()),
        utc=dt.datetime.now(dt.timezone.utc).isoformat(), python=sys.version, numpy=np.__version__,
        test_read_entries=len(test_entries))))
    if failure:
        target = out.with_name(out.name+'_FAILED')     # kept, OPENING_CARD:135
        out.rename(target)
        print('STOPPED', target, failure['category'], failure['message'], flush=True)
        return 1
    print('DONE', out, 'ok', flush=True)
    return 0


def _formal_stop():
    """Where --formal stops now (recorded in the smoke; nothing is read past the gate)."""
    import argparse
    try:
        formal_entry(argparse.Namespace(stage='STEP0_SPECTRA', ledger='<none>', record='<none>'))
    except OpeningFailure as exc:
        return dict(category=exc.category, message=str(exc))
    raise OpeningFailure('F4', 'Formal D5 passed the gate without a ledger')


def _json_print(payload):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    except (AttributeError, ValueError):
        pass
    print(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='D5 main spectra')
    parser.add_argument('--unit', action='store_true', help='constructed unit tests only')
    parser.add_argument('--smoke', action='store_true', help='real train/validation files')
    parser.add_argument('--inject', help='smoke only: inject one gate failure')
    parser.add_argument('--formal', action='store_true', help='formal opening entry')
    parser.add_argument('--stage', default='STEP0_SPECTRA', choices=STAGES)
    parser.add_argument('--run-dir')
    parser.add_argument('--ledger')
    parser.add_argument('--test-open-record')
    args = parser.parse_args(argv)
    if args.unit:
        report = unit_tests()
        _json_print(dict(status='PASS' if report.passed else 'FAIL', tests=len(report.rows),
                         failed=[row for row in report.rows if not row['ok']]))
        return 0 if report.passed else 1
    if args.smoke:
        return smoke(args.inject)
    if args.formal:
        need(args.run_dir and args.ledger and args.test_open_record,
             'Formal D5 needs --run-dir, --ledger and --test-open-record', 'F2')
        try:
            formal_entry(args)
        except OpeningFailure as exc:
            print('FORMAL_STOP %s %s %s' % (exc.category, exc, exc.details), file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
