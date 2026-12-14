"""D4 (OPENING_CARD_V1 1.6): error tables and medians.

Every definition below cites the line it is transcribed from:
  OPENING_CARD_V1_DRAFT.md:67 (2B inputs), :205-213 (1.4 keys/number encoding),
  :254 (1.5.5 PRED_INDEX), :256-260 (1.5.6 ERRORS/VARIANT_ERRORS/MEDIANS), :282 (D4 row),
  :43 (author D3: valid_starts is reported, never used to drop a cell), :391 (author Q14);
  MAIN_PROTOCOL_V1_DRAFT.md:46 (five failure categories counted separately),
  :187 (node-relative L2, no time weight, no epsilon, zero denominator undefined);
  MAIN_PREDICTIONS_V1.md:21 (e = ||y_pred-y_true||2 / ||y_true||2).

Details the sealed text does not fix are listed in README_D4.md as 实现约定 (待作者确认);
none of them is turned into a rule here. Test truth is read only through
execution_stage3/opening/test_reader.py (D2). Formal mode stops before any dataset read
while the deferred contracts (C2/C4/C5) keep OPEN blocked.
"""
import sys
sys.dont_write_bytecode = True
import ast
import datetime as dt
import hashlib
import io
import json
import math
import os
import tempfile
import types
from pathlib import Path

# Threads fixed before numpy is imported (OPENING_CARD_V1_DRAFT.md:33,311).
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[2]
ENTRY_FILES = ('execution_stage3/opening/test_errors.py',
               'execution_stage3/opening/test_reader.py')
# Every project module this program can load, full 64-digit SHA256 (OPENING_CARD:275,280).
# D2 installs a meta-path finder that refuses project imports outside its own PINNED set,
# so this table must be a superset of D2's; audit_loaded() proves it after the import.
PINNED = {
    'execution_stage3/opening/test_reader.py': 'a445995aa611f79fe5064c30b5537c941cf7fbb0a26f6c6d59bd863d069abf02',
    'execution_stage3/opening/ledger.py': '7f0ee3fc0d9790904d16c71b195cd320e45bd0d2629b6174e5a2a39cb4a45c50',
    'execution_stage3/opening/d3_d4_common.py': '10573f5556f1180aaa273948cf7a0bd1136693ec2f748e0738a4e0b647afba80',
    'execution_stage3/gru_dt/gru_dt.py': 'd449d833569dc4ac41a4175569a1e13ed813c6d21c2de5ca5e23b58fee82cd8c',
    'execution_stage1/check_seals.py': 'dca248b25fef6417eee8f80964b14a04c21fc76b1fe0c71d46839a93bfdf9364',
    'execution_stage1/common.py': '5494bcc1413d04b065cbd0606002daa863c5553bf71c6c4dbd1013d9f2452081',
    'execution_stage1/dataset_paths.py': '6a4d965458f00dca4dedbd5ae7df9792325364a62e5e91ade7236daa4401823c',
    'm1/m1_model.py': '258fd2c3b15b2a1fb98dd33604fb5a2704f4e94909c09732340bf70f51200607',
    'm1/m1_reference.py': 'df727ed9053d2ac3494806ace41034d2ab494fd6af461e45a0c1390a35d0cd31',
    'm1/run_verification.py': '2adfa893b101a78300c40ada5985570e84f7c56bfbb2ae3ab66a54cc1e9f8824',
    'm1s/a2_gates.py': '718e9a91b6dc51f2147f2f4d6e588a92473785937b39b45cb6d0b2431c1f6a76',
    'm1s/a3_solvers.py': '1cd057831064f73505a8f22a5d0c8019dd01b2370e9e9fbff425f20792fdd9c4',
    'm1s/m1s_adapter.py': 'a9e73291e8dd1a19f2e3d9bd6ffffa8d1af93a1b667af8ad34ef256e59b4c20d',
    'm1s/m1s_reference.py': '9f9f831b6cfe766ce742f3fa5d8c1aac9176fa7d45f81a0a0fe95ca0d934d144',
    'm1s/run_verification.py': '603b5fcd635f85954956f4bb4a040017c6e0123bfb4bd51a1c69419da68ed103',
    'main_benchmark/b_calibration_data.py': '301749fd008eb82060505e028fbcd46a318ee70f0d20f95822653380444b1069',
    'main_benchmark/b_numba.py': '42f272df954574c06932304aa1f05fcda04aac33dc94faa2eb6bd3f4349e3463',
    # b_calibration_data.py:203 imports it when path_workers > 1; its only project import is g3_common.
    'main_benchmark/b_path_parallel.py': '583b6901347763f5eb306bec00f605a4934b713f5ee11131fc30e26eb27defa9',
    'main_benchmark/g3_common.py': '0a6852a3f100d319f88927340b14f0ece45d72a6a22e41e40496797f2a24d0c3',
    'main_benchmark/learning_data.py': '29696ac40197b78cb6b909a14189ac6e92fd45262b409bb47cd2a72f42b2f3b9',
    'main_benchmark/learning_models.py': '29b090bb1c962a1e2184e53b8d2fd19fd9facc7a2540a7989dfd15f9381b1f9b',
    'm2/verification_paths.py': '90262244187edd7a16a889173f9ea546080e2070fe5894ecc25db6dda63a70c7',
    # D3 (test_forward.py) and the modules it loads.  STEP2C is written by D4 in one run that
    # calls D3's forward (author 2026-11-10; README_D1_FIX §2.2), so D4 pins D3 one way and
    # D3 must never pin D4.  These are D3's own pins, verified to be current on 2026-11-10.
    'execution_stage3/opening/test_forward.py': 'c77bdc49b84d0518ea88b367bbdbd0ec626c8b9241e4089984341e10d6483a36',
    'execution_stage3/opening/d1a_state.py': '9cdcff452bb7d5ba3019708259934dc46cda38a62ac2365c1a41c736d509c298',
    'execution_stage3/opening/refined_kernels.py': '90917b5b0259ad41d00e7f0508f5e57a9ac161fd9541340753149cf4959d1746',
    'execution_stage3/d3/d3_model.py': '9c3ebf7362c34e01eff274c13783d5618ef8c1a512e63e424dc46856610bf584',
    'execution_stage3/m3_dt/m3_dt.py': '4c89dec7342056d85b78e6887bbd255269c135bcde642467ca09ffc32b076cf7',
    'execution_stage3/main_spectrum/main_spectrum.py': '3226e9d7bf03d1a76e99d12ac8eea7152069cabce0cde1b46cf5006143689cb5',
    'main_benchmark/b_batch.py': '6a4fe14f9570a947a29bdcde45af9592c6883910c472169f2fa848414a7e6822',
    'main_benchmark/b_calibrate.py': 'ef4d9dab423631b4c8413ecb96897551650a44751d362b69b6cf1935d5833a1e',
    'main_benchmark/b_checkpoint_verify.py': 'd9368521031955d79d91187fc3a3f4be0f1ea0df43f4486a4d962749ebe29215',
    'main_benchmark/b_numpy.py': '3eed2a4c228c68c97cb2c824a35240029a002535bf346e25220e94065f4e8ce4',
    'main_benchmark/b_optimizer.py': 'bdb073abc005cfbfd4d2436948f85f83a44b6196c5188e0c4076fdcc634764b4',
    'main_benchmark/b_torch.py': 'ed2621f0e3a4816beaae6d7d094d90048b236e1658405c5c8d8e1e93f08179be',
    'main_benchmark/engineering_record.py': 'e8bb7a02f7da17949292fa836e6da9468c6749f402b877235a24d9910ba04d63',
    'main_benchmark/g3_timing.py': '56edbf12918209d98c1622757dd1e28b67c06df5a6b4a4380cd7649528798d57',
    'main_benchmark/g3_verify.py': '7d07a800a7af7885e8619b553243cc87bff675b49931664ab146b7c4bb86e0a7',
    'main_benchmark/learning_numba.py': '3c21b6044a317eabfa0607e7a8a74bb06bdb918e09d2b059ae1754a54149c551',
}


def project_closure():
    """Read actual entry sources and all resolvable local static imports, never import."""
    entries = {ROOT/name for name in ENTRY_FILES}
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
                        raise RuntimeError('D4 invalid relative project import: '+str(p))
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
        raise RuntimeError('D4 missing '+name+' in its own source')

    pins, entries = literal('PINNED'), literal('ENTRY_FILES')
    closure_fn = next(n for n in tree.body
                      if isinstance(n, ast.FunctionDef) and n.name == 'project_closure')
    namespace = dict(ROOT=ROOT, ENTRY_FILES=entries, ast=ast)
    exec(compile(ast.Module(body=[closure_fn], type_ignores=[]), '<d4-preflight>', 'exec'),
         namespace)
    actual = namespace['project_closure']()
    for parent in ('execution_stage3/__init__.py', 'execution_stage3/opening/__init__.py'):
        if (ROOT/parent).is_file() and parent not in pins:
            raise RuntimeError('D4 unlisted parent package initializer: '+parent)
    # D2 loads most of its dependency graph through importlib.import_module, which static
    # analysis cannot see; the static set must be a subset of PINNED and audit_loaded()
    # proves the dynamically imported set afterwards.  D2's own finder refuses unpinned
    # project imports, so the two checks together cover every project module.
    missing = sorted(actual-set(pins))
    if missing:
        raise RuntimeError('D4 statically imported project modules are not pinned: '+repr(missing))
    for required in ('execution_stage3/opening/test_reader.py',
                     'execution_stage3/opening/ledger.py'):
        if required not in pins:
            raise RuntimeError('D4 PINNED omits a required module: '+required)
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('D4 pinned file changed: '+name)
    return pins


PINNED = _preflight()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from execution_stage3.opening import test_reader as d2          # noqa: E402 (hash checked)
from execution_stage3.opening import d3_d4_common as d34       # noqa: E402 (hash checked)
from m1 import m1_model                                          # noqa: E402 (pinned)
from main_benchmark import g3_common as GD                      # noqa: E402 (inside D2 pins)

ledger, np = d2.ledger, d2.np
need, sha = ledger.need, ledger.sha
CARD = ledger.CARD
# README_D1_FIX §2.2: the arithmetic D3 and D4 share lives in d3_d4_common.py, not in either driver.
E_ZERO_DENOMINATOR, UNDEFINED = d34.E_ZERO_DENOMINATOR, d34.UNDEFINED
PREDICTION_STATUSES, AXES = d34.PREDICTION_STATUSES, d34.AXES
REQUIRED_INDEX_FIELDS = d34.REQUIRED_INDEX_FIELDS
l2_terms, relative_error = d34.l2_terms, d34.relative_error
classify, load_index = d34.classify, d34.load_index
prediction_arrays, same_grid = d34.prediction_arrays, d34.same_grid
CostGate = d34.CostGate
write_cost = d34.write_cost


def audit_loaded(pins):
    """Every project module actually imported must appear in PINNED (OPENING_CARD:275).

    The entry files themselves are not imports and are excluded, exactly as in
    project_closure(); their bytes are the source of this check.
    """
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
    need(not extra, 'D4 loaded an unpinned project module', 'F4', modules=extra)
    return sorted(loaded)


LOADED_PROJECT_MODULES = audit_loaded(PINNED)

# --------------------------------------------------------------------------------------
# D3 for STEP2C (author 2026-11-10): a one-way pin, loaded privately
# --------------------------------------------------------------------------------------
D3_RELATIVE = 'execution_stage3/opening/test_forward.py'


def load_d3():
    """Hash-checked private load of test_forward.py; the module stays out of sys.modules.

    D3 audits sys.modules against its own PINNED at import.  This entry file is deliberately
    absent from that table (D3 must not pin D4), so `__main__` is hidden while D3 executes, the
    same arrangement README_D1_FIX §2.2 uses for D10's private D4.  Afterwards the loaded set is
    audited against this program's PINNED, which is a superset of D3's.
    """
    path = ROOT/D3_RELATIVE
    raw = path.read_bytes()
    need(sha(raw) == PINNED[D3_RELATIVE], 'D3 source differs from the D4 pin', 'F4', file=D3_RELATIVE)
    module = types.ModuleType('opening_d4_test_forward')
    module.__file__ = str(path)
    # Hide this entry file under every alias it may hold (__main__, __mp_main__ when a runner
    # registered it); D3 must not see an unpinned project module while it audits sys.modules.
    entry_path = Path(__file__).resolve()
    hidden = {name: item for name, item in list(sys.modules.items())
              if name in ('__main__', '__mp_main__')
              or (getattr(item, '__file__', None)
                  and Path(item.__file__).resolve() == entry_path)}
    for name in hidden:
        del sys.modules[name]
    try:
        exec(compile(raw, str(path), 'exec'), module.__dict__)
    finally:
        sys.modules.update(hidden)
    audit_loaded(PINNED)
    return module


# --------------------------------------------------------------------------------------
# Sealed definitions
# --------------------------------------------------------------------------------------
# OPENING_CARD:212 / :211 / :254: undefined values, the axis vocabulary, the status mapping and the
# index schema are shared with D3 and live in d3_d4_common.py (imported above).
# MAIN_PROTOCOL:46: five failure categories are counted separately and never merged.
PROTOCOL_CATEGORIES = ('优化失败', '非有限', '求解失败', '预算截断', '精度不足')
# OPENING_CARD:207 (1.4): the locked family key maps to the dataset family used by D2.
DATA_FAMILY = {'main': 'M1/main', 'S1': 'M1/main', 'F0': 'M1/S2/F0', 'Fx': 'M1/S2/Fx',
               'M3': 'M3/main'}
# OPENING_CARD:210 and 0.4 with author Q1: T_tight is tight_L2, JOINT is tight_L3.
TRUTH_LEVEL = {'base': 'L2', 'T_L3': 'L3', 'T_tight': 'tight_L2', 'JOINT': 'tight_L3'}
# Author 2026-11-11 (scheme A, base t*): D1A truth-side variant -> (state row, D1 array, level index).
TRUTH_VARIANT_LEVEL = {'T_L3': 'D1_truth_levels[2]', 'T_tight': 'D1_tight_use', 'JOINT': 'D1_tight_finest'}
MODEL_VARIANTS = ('M_rno025', 'M_e2refine', 'M_e2tight', 'M_bhalf', 'M_btight',
                  'M_d3_025', 'M_d3_0125')
VARIANTS = ('base', 'T_L3', 'T_tight', 'JOINT')+MODEL_VARIANTS
# D2 V2 truth_output at STEP4_STABILITY admits 'base' ('left') and the truth variants
# T_L3/T_tight/JOINT (test_reader.py truth_output).
D2_TRUTH_VARIANTS = ('base', 'T_L3', 'T_tight', 'JOINT')
# STEP4: a model-side variant is scored against the base truth (D2 V2 STEP4 'base').
STEP4_TRUTH_VARIANT = dict({v: v for v in D2_TRUTH_VARIANTS}, **{m: 'base' for m in MODEL_VARIANTS})
STAGE_PURPOSE = {'STEP2B_ERRORS': 'opening:STEP2B:truth_output',
                 'STEP2C_REPORT': 'opening:STEP2C:truth_output_report',
                 'STEP4_STABILITY': 'opening:STEP4:truth_variant'}
MEDIAN_RULE = ('偶数取中间两个的平均，奇数取中间；先按路径取中位数，再按种子取中位数与全距；'
               '不把路径与种子值合池')
SOURCE = {
    'error': 'MAIN_PREDICTIONS_V1.md:21; MAIN_PROTOCOL_V1_DRAFT.md:187; '
             'OPENING_CARD_V1_DRAFT.md:258',
    'rows': 'OPENING_CARD_V1_DRAFT.md:256-260,282',
    'median': 'MAIN_PREDICTIONS_V1.md:21; MAIN_PROTOCOL_V1_DRAFT.md:187; '
              'OPENING_CARD_V1_DRAFT.md:259',
    'failure': 'MAIN_PROTOCOL_V1_DRAFT.md:46; OPENING_CARD_V1_DRAFT.md:124,282',
    'valid_starts': 'OPENING_CARD_V1_DRAFT.md:43,209,282',
}


# --------------------------------------------------------------------------------------
# Error arithmetic (l2_terms/relative_error moved to d3_d4_common.py; median/rank stay here)
# --------------------------------------------------------------------------------------
def median(values):
    """Median of numbers; an even count averages the two middle values (OPENING_CARD:259)."""
    items = [float(v) for v in values]
    need(bool(items), 'Median of an empty set is undefined', 'F4')
    need(all(math.isfinite(v) for v in items), 'Median input must be finite', 'F4')
    ordered = sorted(items)
    n = len(ordered)
    return ordered[n//2] if n % 2 else (ordered[n//2-1]+ordered[n//2])/2.0


def seed_median_range(per_seed):
    """Seed median and range over per-seed path medians (MAIN_PROTOCOL:187).

    Order is fixed: path median first, seed median second.  Pooling path and seed values
    is a different quantity and is never substituted.
    """
    values = list(per_seed)
    need(all(v is not None for v in values), 'Seed summary requires every seed value', 'F4')
    numbers = [float(v) for v in values]
    need(bool(numbers), 'Seed summary of an empty set is undefined', 'F4')
    need(all(math.isfinite(v) for v in numbers), 'Seed summary input must be finite', 'F4')
    return dict(median=median(numbers), minimum=min(numbers), maximum=max(numbers),
                count=len(numbers), rule=MEDIAN_RULE)


def rank(values):
    """Average rank with +inf ties at the maximum rank (MAIN_PROTOCOL:193-195, PREDICTIONS:29)."""
    need(all(v is not None and not math.isnan(v) for v in values), 'Invalid rank input', 'F4')
    out = [0.0]*len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank_value = float(len(values)) if values[order[i]] == math.inf else (i+1+j)/2
        for k in range(i, j):
            out[order[k]] = rank_value
        i = j
    return out


# --------------------------------------------------------------------------------------
# Prediction index and truth sources (index/array helpers moved to d3_d4_common.py)
# --------------------------------------------------------------------------------------


class ConstructedTruth:
    """Fixture-only truth.  Mirrors D2.truth_output's mapping; never reads real data."""

    def __init__(self, root, *, outside_project):
        self.root = Path(root).resolve()
        need(not self.root.is_relative_to(ROOT/'data'),
             'Fixture root cannot be a dataset path', 'F10')
        if outside_project:
            need(not self.root.is_relative_to(ROOT),
                 'Constructed fixtures given on the command line must be outside the project',
                 'F4')
        self.index = ledger.strict_json((self.root/'TRUTH_INDEX.json').read_bytes())
        self.paths = {item['relative_path']: item for item in self.index['paths']}
        self.normalization = self.index.get('normalization', {})

    def output(self, relative_path, family, variant='base'):
        """Same projection as D2: M1 uses left[:,6] ('eps_total'), M3 uses NORMALIZATION keys."""
        need(relative_path in self.paths, 'Fixture truth path missing', 'F4',
             path=relative_path)
        entry = self.paths[relative_path]
        need(entry['family'] == family, 'Fixture family mismatch', 'F4', path=relative_path)
        raw = (self.root/entry['file']).read_bytes()
        need(sha(raw) == entry['sha256'], 'Fixture truth SHA mismatch', 'F4', path=relative_path)
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if family.startswith('M1/'):
                key = d2.VARIANTS[variant] if variant in d2.VARIANTS else 'left'
                array = np.array(data[key], dtype=np.float64)
                fields = data['state_fields'].tolist()
                need(len(fields) > 6 and fields[6] == 'eps_total' and array.ndim == 2
                     and array.shape[1] > 6, 'Fixture M1 output mapping mismatch', 'F4')
                t = np.array(data['t'], dtype=np.float64)
                y = array[:, 6]
            else:
                keys = self.normalization[family]['64']['paths'][0]['keys']
                t = np.array(data[keys['time']], dtype=np.float64)
                y = np.array(data[keys['output']], dtype=np.float64)
        need(t.ndim == 1 and y.shape == t.shape and bool(np.all(np.diff(t) > 0)),
             'Fixture output grid invalid', 'F4', path=relative_path)
        return dict(t=t, y=y, sha256=entry['sha256'])


class ReaderTruth:
    """Formal truth through D2 only; this module never opens a dataset file itself."""

    def __init__(self, reader, stage):
        self.reader, self.stage = reader, stage

    def output(self, relative_path, family, variant='base'):
        result = self.reader.truth_output(relative_path, family,
                                          purpose=STAGE_PURPOSE[self.stage], variant=variant)
        row = self.reader.catalog.tests[relative_path]
        return dict(t=result['t'], y=result['y'],
                    sha256=row['files_sha256']['truth.npz'])


class CachedTruth:
    """A3 1.2: each (relative_path, family, variant) read once through D2, as stability.CachedTruth."""

    def __init__(self, inner):
        self.inner, self.store = inner, {}

    def output(self, relative_path, family, variant='base'):
        key = (relative_path, family, variant)
        if key not in self.store:
            self.store[key] = self.inner.output(relative_path, family, variant)
        return self.store[key]


# --------------------------------------------------------------------------------------
# Error rows and tables
# --------------------------------------------------------------------------------------
def build_errors(index_rows, truth, *, stage, variant, folder, arrays=None):
    """ERRORS rows (OPENING_CARD:257-258).  Every cell keeps a row; nothing is deleted.

    `arrays(index_row) -> (t, y)` is injectable so unit tests need no files at all.
    """
    need(stage in STAGE_PURPOSE, 'Unsupported stage for error computation', 'F10', stage=stage)
    need(variant in VARIANTS, 'Unknown variant', 'F10', variant=variant)
    # Before D2 V2 a model-side variant at STEP4 stopped with AUTHOR_REQUIRED; it now reads the
    # base truth through D2 STEP4 variant='base'.  Other stages pass the variant unchanged.
    truth_variant = STEP4_TRUTH_VARIANT[variant] if stage == 'STEP4_STABILITY' else variant
    need(truth_variant in D2_TRUTH_VARIANTS, 'Truth variant not admitted by D2', 'F10',
         variant=variant, truth_variant=truth_variant)
    arrays = (lambda row: prediction_arrays(folder, row)) if arrays is None else arrays
    rows = []
    counts = dict(total=0, ok=0, valid_e=0, zero_denominator=0, missing_truth=0,
                  by_status={}, by_category={})
    for index_row in index_rows:
        if index_row['variant'] != variant:
            continue
        counts['total'] += 1
        need(index_row['family'] in DATA_FAMILY, 'Unknown locked family key', 'F4',
             family=index_row['family'])
        data_family = DATA_FAMILY[index_row['family']]
        row = dict(family=index_row['family'], model=index_row['model'], N=index_row['N'],
                   seed=index_row['seed'], start=index_row.get('start'),
                   valid_starts=index_row.get('valid_starts'), variant=variant,
                   path_key=index_row['path_key'],
                   relative_path=index_row['relative_path'],
                   axis=index_row['axis'], value=_decode(index_row['value']),
                   truth_level=(TRUTH_LEVEL.get(truth_variant)
                                if data_family.startswith('M1/') else None),
                   e=UNDEFINED, abs_error=UNDEFINED, true_norm=UNDEFINED, node_count=None,
                   status=index_row['status'], reason=index_row.get('reason', ''),
                   prediction_sha256=index_row['sha256'], truth_npz_sha256=None)
        final_status, final_category = index_row['status'], classify(index_row['status'])
        if final_status == 'OK':
            t_pred, y_pred = arrays(index_row)
            row['node_count'] = int(t_pred.size)
            if not bool(np.all(np.isfinite(y_pred))):
                # A numeric result, not a program failure: counted, row retained (F5, line 46).
                final_status, final_category = 'nonfinite', '非有限'
                row['reason'] = '预测数组非有限（PRED_INDEX 记 OK）'
            else:
                # Astra B1 fix: an OpeningFailure from D2 (F3 data/MANIFEST, F4 program, F10
                # policy) is a stop (OPENING_CARD:122-123,129) and propagates unchanged; it is
                # never recorded as a missing-truth cell.  `missing_truth` stays in `counts`
                # for schema stability and is always 0.
                truth_row = truth.output(index_row['relative_path'], data_family, truth_variant)
                row['truth_npz_sha256'] = truth_row['sha256']
                need(same_grid(t_pred, truth_row['t']),
                     'Prediction and truth output grids differ', 'F4',
                     path=index_row['relative_path'])
                result = relative_error(y_pred, truth_row['y'])
                row.update(e=result['e'], abs_error=result['abs_error'],
                           true_norm=result['true_norm'], reason=result['reason'])
                counts['ok'] += 1
                if isinstance(result['e'], float):
                    counts['valid_e'] += 1
                else:
                    counts['zero_denominator'] += 1
        row['status'] = final_status
        counts['by_status'][final_status] = counts['by_status'].get(final_status, 0)+1
        if final_category is not None:
            counts['by_category'][final_category] = (
                counts['by_category'].get(final_category, 0)+1)
        rows.append(row)
    return rows, counts


MEDIAN_AXIS = {'main': 'ID', 'S1': 'ID', 'F0': 'ID', 'Fx': 'ID', 'M3': 'M3_ID'}


def build_medians(error_rows, *, variant):
    """MEDIANS rows over the ID path sets (OPENING_CARD:259; MAIN_PREDICTIONS:26,31).

    Astra M1 fix: the M3 ID set uses the 1.4 axis `M3_ID` (OPENING_CARD:211,259).  A family
    whose ID-type axis disagrees with 1.4 (M3 with `ID`, or a M1 family with `M3_ID`) stops
    F4 instead of being silently left out (derived from 1.4; no other axis is a median set).
    """
    groups = {}
    for row in error_rows:
        if row['variant'] != variant or row['axis'] not in ('ID', 'M3_ID'):
            continue
        need(row['axis'] == MEDIAN_AXIS.get(row['family']),
             'ID-type axis does not match the family (OPENING_CARD:211)', 'F4',
             family=row['family'], axis=row['axis'], path_key=row['path_key'])
        groups.setdefault((row['family'], row['model'], row['N'], row['seed'],
                           row.get('start')), []).append(row)
    medians = []
    for (family, model, n, seed, start), rows in sorted(
            groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2],
                                              item[0][3] is not None, item[0][3] or 0)):
        paths = sorted({row['path_key'] for row in rows})
        values = [row['e'] for row in rows if isinstance(row['e'], float)]
        missing = len(paths)-len(values)
        entry = dict(family=family, model=model, N=n, seed=seed, start=start,
                     valid_starts=rows[0].get('valid_starts'), axis=MEDIAN_AXIS[family],
                     variant=variant,
                     path_count=len(paths), missing_count=missing, median_rule=MEDIAN_RULE,
                     paths=paths)
        if missing == len(paths):
            entry.update(e=UNDEFINED, reason='无可用 e：全部路径失败或缺失')
        else:
            entry.update(e=median(values), reason='')
        medians.append(entry)
    return medians


def _rule_block():
    return dict(source=SOURCE['error'], rows=SOURCE['rows'], median=SOURCE['median'],
                failure=SOURCE['failure'], valid_starts=SOURCE['valid_starts'])


def error_table(stage, variant, index_sha256, rows, counts, medians):
    """ERRORS.json payload; per-category counts are mandatory (MAIN_PROTOCOL:46)."""
    return dict(schema='OPENING_ERRORS_V1', stage=stage, variant=variant, card=dict(CARD),
                pred_index_sha256=index_sha256, rule=_rule_block(), counts=counts,
                median_rows=len(medians), rows=rows)


def variant_table(variant, stage, index_sha256, rows, counts, medians):
    """VARIANT_ERRORS_<variant>.json (OPENING_CARD:256; 0.3 step 4)."""
    return dict(schema='OPENING_VARIANT_ERRORS_V1', stage=stage, variant=variant,
                card=dict(CARD), pred_index_sha256=index_sha256, rule=_rule_block(),
                counts=counts, rows=rows, medians=medians)


def medians_table(variant, rows):
    """MEDIANS.json payload (OPENING_CARD:259)."""
    return dict(schema='OPENING_MEDIANS_V1', variant=variant, card=dict(CARD),
                rule=dict(source=SOURCE['median'], text=MEDIAN_RULE), rows=rows)


def write_table(path, payload):
    """Write-once JSON through g3_common encoding, then re-read to prove it is non-empty."""
    path = Path(path)
    GD.dump_new(path, payload)
    raw = path.read_bytes()
    need(len(raw) > 0, 'Empty table after write', 'F4', path=str(path))
    ledger.strict_json(raw)
    return dict(path=str(path), sha256=sha(raw), bytes=len(raw))


# --------------------------------------------------------------------------------------
# Constructed fixtures (unit tests and smoke only)
# --------------------------------------------------------------------------------------
GRID_T = np.array([-1e-3, 0.0, 1e-2, 2e-1], dtype=np.float64)
STATE_FIELDS = np.array(['h', 'p', 'qvp', 'k1', 'evp', 'kappa', 'eps_total'])
BASE_Y = np.array([1.0, 0.0, 0.0, 0.0])
ALT_Y = np.array([2.0, 0.0, 0.0, 0.0])


def _m1_truth(y, variant_y):
    left = np.zeros((GRID_T.size, 7), dtype=np.float64)
    left[:, 6] = np.asarray(y, dtype=np.float64)
    alt = np.zeros((GRID_T.size, 7), dtype=np.float64)
    alt[:, 6] = np.asarray(variant_y, dtype=np.float64)
    return dict(t=GRID_T.copy(), left=left, state_fields=STATE_FIELDS,
                left_L3=alt, tight_left_L2=left.copy(), tight_left_L3=alt.copy())


def build_fixture(root, *, variant='base', variants=('base', 'T_L3')):
    """Constructed PRED_INDEX + truth; every value is a literal in this function."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root/'predictions').mkdir()
    (root/'truth').mkdir()
    rows = []

    def add(family, model, n, seed, start, valid_starts, axis, value, path_key, relative,
            offset=0.0, status='OK', reason=''):
        y_pred = BASE_Y.copy()
        y_pred[0] = BASE_Y[0]+offset
        rows.append(dict(family=family, model=model, N=n, seed=seed, start=start,
                         valid_starts=valid_starts, variant=variant, path_key=path_key,
                         relative_path=relative, axis=axis, value=value, status=status,
                         reason=reason, cpu_seconds=0.0, _y_pred=y_pred))

    # main GRU N4 seed0: 16 ID paths, even count, median exactly .25.
    offsets = [0.0]*4+[0.25]*4+[0.5]*4+[0.75]*4
    for index, offset in enumerate(offsets):
        add('main', 'GRU', 4, 0, None, 0, 'ID', index, 'main/ID/%02d' % index,
            'M1/main/ID/%02d' % index, offset)
    # main e2 N8 seed1: even 16-path set, median exactly .5 (0 eight times, 1 eight times).
    for index in range(16):
        add('main', 'e2', 8, 1, None, 0, 'ID', index, 'main/ID/%02d' % index,
            'M1/main/ID/%02d' % index, 0.0 if index < 8 else 1.0)
    # main B2 N4 start3: one non-finite cell keeps its row, so missing_count is 1.
    for index in range(16):
        add('main', 'B2', 4, None, 3, 11, 'ID', index, 'main/ID/%02d' % index,
            'M1/main/ID/%02d' % index, 0.25,
            status='nonfinite' if index == 15 else 'OK',
            reason='构造的非有限单元' if index == 15 else '')
    # main GRU UT axis: two UT values exercise axis/value keys.
    for index, (ut, offset) in enumerate(((200.0, 0.125), (50.0, 0.0625))):
        add('main', 'GRU', 4, 0, None, 0, 'UT', ut, 'main/axis_UT/%02d' % (11+index),
            'M1/main/axis_UT/%02d' % (11+index), offset)
    # M3 ID: NORMALIZATION keys, no hierarchy level; 1.4 family key is 'M3'.
    for index in range(16):
        add('M3', 'GRU', 4, 0, None, 0, 'M3_ID', index, 'M3/main/ID/%02d' % index,
            'M3/main/ID/%02d' % index, 0.5)
    # Cloned rows for a truth variant: the pipeline, not the physics, is under test here.
    for extra in variants:
        if extra == variant:
            continue
        for row in list(rows):
            clone = dict(row)
            clone['variant'] = extra
            clone['_y_pred'] = np.array(row['_y_pred'])
            rows.append(clone)
    # One NPZ per (family, model, N, seed, variant), keyed '<path_key>/t' and '<path_key>/y_left'.
    units = {}
    for row in rows:
        units.setdefault((row['family'], row['model'], row['N'], row['seed'],
                          row['variant']), []).append(row)
    for (family, model, n, seed, unit_variant), items in units.items():
        name = '%s_%s_N%02d_s%s_%s.npz' % (family.replace('/', '_'), model, n,
                                          'none' if seed is None else seed, unit_variant)
        payload = {}
        for item in items:
            payload[item['path_key']+'/t'] = GRID_T.copy()
            payload[item['path_key']+'/y_left'] = item.pop('_y_pred')
        np.savez(root/'predictions'/name, **payload)
        for item in items:
            item['file'] = name
            item['sha256'] = sha((root/'predictions'/name).read_bytes())
    # Constructed truth: one file per relative path.
    truth_rows = []
    for item in rows:
        relative = item['relative_path']
        if relative in [entry['relative_path'] for entry in truth_rows]:
            continue
        name = 'truth/'+relative.replace('/', '_')+'.npz'
        target = root/name
        if DATA_FAMILY[item['family']].startswith('M3/'):
            np.savez(target, t=GRID_T.copy(), sigma=np.array([1.0, 0.0, 0.0, 0.0]))
        else:
            np.savez(target, **_m1_truth(BASE_Y, ALT_Y))
        truth_rows.append(dict(relative_path=relative, family=DATA_FAMILY[item['family']],
                               file=name, sha256=sha(target.read_bytes())))
    keep = ('family', 'model', 'N', 'seed', 'start', 'valid_starts', 'variant', 'path_key',
            'relative_path', 'axis', 'value', 'status', 'reason', 'cpu_seconds', 'file',
            'sha256')
    index = dict(schema='OPENING_PRED_INDEX_V1', mode='CONSTRUCTED',
                 rows=[{k: row[k] for k in keep} for row in rows])
    (root/'PRED_INDEX.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    truth_index = dict(schema='OPENING_TRUTH_INDEX_V1', mode='CONSTRUCTED',
                       normalization={'M3/main': {'64': {'paths': [
                           {'keys': {'time': 't', 'output': 'sigma'}}]}}},
                       paths=truth_rows)
    (root/'TRUTH_INDEX.json').write_text(
        json.dumps(truth_index, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    return root


# --------------------------------------------------------------------------------------
# Unit tests: constructed examples only, no project data, no fixture files
# --------------------------------------------------------------------------------------
def unit_tests():
    class Report:
        def __init__(self):
            self.rows = []

        def ok(self, name, condition, detail=''):
            self.rows.append(dict(name=name, ok=bool(condition), detail=str(detail)))

        @property
        def passed(self):
            return all(row['ok'] for row in self.rows)

    report = Report()
    report.ok('N1 card categories', all(_card_category(x) == y for x, y in (('F1', 'F3'), ('F2', 'F2'), ('F3', 'F3'), ('F4', 'F4'), ('F6', 'F6'), ('F7', 'F7'), ('F9', 'F9'), ('F10', 'F10'), ('F11', 'F11'), ('F5', 'F4'), ('X', 'F4'), (None, 'F4'))))
    truth = np.array([1.0, 2.0, 2.0, 4.0])
    pred = np.array([1.0, 2.0, 3.0, 4.0])
    result = relative_error(pred, truth)
    report.ok('known L2: abs_error=1, true_norm=5, e=.2',
              result['abs_error'] == 1.0 and result['true_norm'] == 5.0
              and result['e'] == 0.2, result)
    repeated = np.array([.1]*9+[1000.0])
    expected = math.sqrt(math.fsum((repeated*repeated).tolist()))
    report.ok('squares -> math.fsum -> sqrt, not naive accumulation',
              l2_terms(np.zeros_like(repeated), repeated)[1] == expected, expected)
    zero = relative_error(np.array([1.0, 2.0]), np.array([0.0, 0.0]))
    report.ok('zero truth norm: e is 分母为零, abs_error still recorded',
              zero['e'] == E_ZERO_DENOMINATOR and zero['abs_error'] == math.sqrt(5.0)
              and zero['true_norm'] == 0.0, zero)
    try:
        l2_terms(np.array([np.nan, 0.0]), np.array([1.0, 0.0]))
        report.ok('non-finite prediction refused by l2_terms', False)
    except ledger.OpeningFailure as exc:
        report.ok('non-finite prediction refused by l2_terms', exc.category == 'F4', exc)
    try:
        l2_terms(np.zeros(3), np.zeros(4))
        report.ok('shape mismatch refused', False)
    except ledger.OpeningFailure:
        report.ok('shape mismatch refused', True)
    # Median rules: odd, even, order invariance, ties, refusal of an empty set.
    report.ok('odd count median', median([3.0, 1.0, 2.0]) == 2.0)
    report.ok('even count averages the two middle values', median([1.0, 2.0, 3.0, 4.0]) == 2.5)
    report.ok('prompt example [0,0,0,10,10]: median 0', median([0, 0, 0, 10, 10]) == 0.0)
    report.ok('same multiset, other order, same median',
              median([10, 10, 0, 0, 0]) == median([0, 0, 0, 10, 10]) == 0.0)
    report.ok('ties do not shift the middle window', median([5.0, 5.0, 5.0, 9.0]) == 5.0)
    report.ok('even ties average', median([5.0, 5.0, 5.0, 5.0]) == 5.0)
    try:
        median([])
        report.ok('empty median refused', False)
    except ledger.OpeningFailure:
        report.ok('empty median refused', True)
    # Aggregation order: path median first, seed median second (MAIN_PROTOCOL:187).
    seed_a, seed_b = [0.0, 0.0, 0.0, 0.0, 100.0], [100.0]*5
    per_seed = seed_median_range([median(seed_a), median(seed_b)])
    pooled = median(seed_a+seed_b)
    report.ok('path median then seed median gives 50', per_seed['median'] == 50.0, per_seed)
    report.ok('pooling paths and seeds gives 100, so the order is observable',
              pooled == 100.0 and pooled != per_seed['median'], pooled)
    report.ok('seed range is min/max of the per-seed medians',
              per_seed['minimum'] == 0.0 and per_seed['maximum'] == 100.0)
    try:
        seed_median_range([0.0, None])
        report.ok('missing seed value refused', False)
    except ledger.OpeningFailure:
        report.ok('missing seed value refused', True)
    # §0.3 line 46 categories.
    for status, category in (('nonfinite', '非有限'), ('solver_failure', '求解失败'),
                             ('optimization_failure', '优化失败'),
                             ('budget_truncated', '预算截断'),
                             ('precision_insufficient', '精度不足')):
        report.ok('status %s -> %s' % (status, category), classify(status) == category)
    report.ok('five protocol categories are fixed',
              PROTOCOL_CATEGORIES == ('优化失败', '非有限', '求解失败', '预算截断', '精度不足'))
    try:
        classify('an_unknown_status')
        report.ok('unknown status stops instead of inventing a category', False)
    except ledger.OpeningFailure as exc:
        report.ok('unknown status stops instead of inventing a category', exc.category == 'F4',
                  exc)
    # Ranks with ties and the +inf rule (PREDICTIONS:29, MAIN_PROTOCOL:193-195).
    report.ok('finite ties take the average rank',
              rank([1.0, 1.0, 3.0]) == [1.5, 1.5, 3.0], rank([1.0, 1.0, 3.0]))
    report.ok('inf ties take the maximum rank',
              rank([1.0, math.inf, math.inf, 2.0]) == [1.0, 4.0, 4.0, 2.0],
              rank([1.0, math.inf, math.inf, 2.0]))
    # build_errors keeps non-OK rows and counts them by category (constructed arrays).
    index_rows = [
        dict(family='main', model='GRU', N=4, seed=0, start=None, valid_starts=0,
             variant='base', path_key='main/ID/00', relative_path='M1/main/ID/00',
             axis='ID', value=0, file='a.npz', sha256='0'*64, status='OK', reason=''),
        dict(family='main', model='GRU', N=4, seed=0, start=None, valid_starts=0,
             variant='base', path_key='main/ID/01', relative_path='M1/main/ID/01',
             axis='ID', value=1, file='a.npz', sha256='0'*64, status='solver_failure',
             reason='构造的求解失败'),
        dict(family='main', model='GRU', N=4, seed=0, start=None, valid_starts=0,
             variant='base', path_key='main/ID/02', relative_path='M1/main/ID/02',
             axis='ID', value=2, file='a.npz', sha256='0'*64, status='OK', reason=''),
    ]

    class Truth:
        def output(self, relative_path, family, variant='base'):
            return dict(t=GRID_T, y=np.array([1.0, 0.0, 0.0, 0.0]), sha256='1'*64)

    def arrays(row):
        return GRID_T, np.array([1.5, 0.0, 0.0, 0.0])

    rows, counts = build_errors(index_rows, Truth(), stage='STEP2B_ERRORS', variant='base',
                                folder=Path('.'), arrays=arrays)
    decimal_index = dict(index_rows[0], axis='UT', value=GD.encode(.02))
    decimal_rows, _ = build_errors([decimal_index], Truth(), stage='STEP2B_ERRORS',
                                   variant='base', folder=Path('.'), arrays=arrays)
    decimal_written = ledger.strict_json(json.dumps(GD.encode(decimal_rows)).encode('utf-8'))
    report.ok('encoded decimal UT is decoded and written with exactly one scalar layer',
              type(decimal_rows[0]['value']) is float and decimal_rows[0]['value'] == .02
              and decimal_written[0]['value'] == dict(value=.02, hex=(.02).hex())
              and type(decimal_written[0]['value']['value']) is float, decimal_written)
    report.ok('a failed cell keeps its row and its protocol category',
              len(rows) == 3 and counts['by_category'].get('求解失败') == 1
              and rows[1]['status'] == 'solver_failure' and rows[1]['e'] == UNDEFINED, counts)
    # Astra B1: D2 stops propagate; none becomes a missing_truth cell.
    for category in ('F3', 'F4', 'F10'):
        class Failing:
            def output(self, relative_path, family, variant='base', _c=category):
                if relative_path.endswith('02'):
                    raise ledger.OpeningFailure(_c, 'constructed D2 stop')
                return dict(t=GRID_T, y=np.array([1.0, 0.0, 0.0, 0.0]), sha256='1'*64)
        try:
            build_errors(index_rows, Failing(), stage='STEP2B_ERRORS', variant='base',
                         folder=Path('.'), arrays=arrays)
        except ledger.OpeningFailure as exc:
            report.ok('B1: D2 %s from truth.output stops build_errors (no missing_truth)'
                      % category, exc.category == category, exc)
        else:
            report.ok('B1: D2 %s from truth.output stops build_errors (no missing_truth)'
                      % category, False, 'no stop')
    report.ok('B1: missing_truth counter stays 0 on a normal table',
              counts['missing_truth'] == 0 and 'missing_truth' not in counts['by_status'],
              counts)
    report.ok('a valid cell records e, abs_error, true_norm, node_count',
              rows[0]['status'] == 'OK' and rows[0]['e'] == 0.5
              and rows[0]['abs_error'] == 0.5 and rows[0]['true_norm'] == 1.0
              and rows[0]['node_count'] == GRID_T.size, rows[0])
    # Node grid: bitwise identity only.
    report.ok('identical grids compare equal', same_grid(GRID_T, GRID_T.copy()))
    perturbed = GRID_T.copy()
    perturbed[1] = np.nextafter(perturbed[1], np.inf)
    report.ok('one-ulp grid difference is rejected', not same_grid(GRID_T, perturbed))
    # Medians over the constructed ID set: even count and a missing cell.
    medians = build_medians(rows, variant='base')
    report.ok('median rows report path_count and missing_count',
              len(medians) == 1 and medians[0]['path_count'] == 3
              and medians[0]['missing_count'] == 1 and medians[0]['e'] == 0.5, medians)
    # valid_starts is carried into ERRORS and MEDIANS, never used as a filter (author D3).
    b_rows = [dict(row, model='B2', seed=None, start=3, valid_starts=k)
              for row, k in zip(index_rows, (11, 11, 11))]
    b_rows[1] = dict(b_rows[1], status='OK', reason='')
    b_out, _ = build_errors(b_rows, Truth(), stage='STEP2B_ERRORS', variant='base',
                            folder=Path('.'), arrays=arrays)
    b_med = build_medians(b_out, variant='base')
    zero_out, _ = build_errors([dict(b_rows[0], valid_starts=0)], Truth(),
                               stage='STEP2B_ERRORS', variant='base', folder=Path('.'),
                               arrays=arrays)
    report.ok('valid_starts k=11 is carried to ERRORS and MEDIANS; k=0 keeps its row',
              [r['valid_starts'] for r in b_out] == [11, 11, 11]
              and len(b_med) == 1 and b_med[0]['valid_starts'] == 11
              and b_med[0]['start'] == 3 and b_med[0]['path_count'] == 3
              and len(zero_out) == 1 and zero_out[0]['valid_starts'] == 0
              and zero_out[0]['e'] == 0.5, (b_med, zero_out))
    # Astra M1: 16 M3 rows with axis M3_ID give one median row; axis/family mismatch stops.
    m3_rows = [dict(family='M3', model='GRU', N=4, seed=0, start=None, valid_starts=None,
                    variant='base', path_key='M3/main/ID/%02d' % i, axis='M3_ID', value=i,
                    e=0.25 if i < 8 else 0.75) for i in range(16)]
    m3_med = build_medians(m3_rows, variant='base')
    report.ok('M1: 16 M3 rows with axis M3_ID give one M3 median row (axis M3_ID, e=.5)',
              len(m3_med) == 1 and m3_med[0]['family'] == 'M3'
              and m3_med[0]['axis'] == 'M3_ID' and m3_med[0]['path_count'] == 16
              and m3_med[0]['e'] == 0.5, m3_med)
    for label, bad in (('M3 row with axis ID', dict(m3_rows[0], axis='ID')),
                       ('main row with axis M3_ID',
                        dict(m3_rows[0], family='main', axis='M3_ID'))):
        try:
            build_medians([bad], variant='base')
        except ledger.OpeningFailure as exc:
            report.ok('M1: %s stops F4' % label, exc.category == 'F4', exc)
        else:
            report.ok('M1: %s stops F4' % label, False, 'no stop')
    # D2 V2 sync: STEP4 model-side variants read the base truth; truth variants pass through.
    class RecordingTruth:
        def __init__(self):
            self.calls = []

        def output(self, relative_path, family, variant='base'):
            self.calls.append(variant)
            return dict(t=GRID_T, y=np.array([1.0, 0.0, 0.0, 0.0]), sha256='1'*64)

    def variant_rows(variant):
        return [dict(row, variant=variant) for row in index_rows[:1]]

    model_ok, model_detail = True, {}
    for variant in MODEL_VARIANTS:
        rec = RecordingTruth()
        rows_v, counts_v = build_errors(variant_rows(variant), rec, stage='STEP4_STABILITY',
                                        variant=variant, folder=Path('.'), arrays=arrays)
        good = (rec.calls == ['base'] and rows_v[0]['variant'] == variant
                and rows_v[0]['truth_level'] == 'L2' and rows_v[0]['e'] == 0.5
                and counts_v['valid_e'] == 1)
        model_ok &= good
        model_detail[variant] = dict(calls=rec.calls, truth_level=rows_v[0]['truth_level'],
                                     e=rows_v[0]['e'])
    report.ok('STEP4 model-side variants read D2 base truth (L2), no AUTHOR_REQUIRED stop',
              model_ok, model_detail)
    passed, detail = True, {}
    for variant, level in (('base', 'L2'), ('T_L3', 'L3'), ('T_tight', 'tight_L2'),
                           ('JOINT', 'tight_L3')):
        rec = RecordingTruth()
        rows_v, _ = build_errors(variant_rows(variant), rec, stage='STEP4_STABILITY',
                                 variant=variant, folder=Path('.'), arrays=arrays)
        passed &= rec.calls == [variant] and rows_v[0]['truth_level'] == level
        detail[variant] = dict(calls=rec.calls, truth_level=rows_v[0]['truth_level'])
    report.ok('STEP4 truth variants pass through unchanged with their truth_level', passed, detail)

    class FakeReader:
        def __init__(self):
            self.calls = []
            self.catalog = type('C', (), {'tests': {'M1/main/ID/00': dict(
                files_sha256={'truth.npz': '2'*64})}})()

        def truth_output(self, relative, family, *, purpose, variant):
            self.calls.append((relative, family, purpose, variant))
            return dict(t=GRID_T, y=np.array([1.0, 0.0, 0.0, 0.0]))

    fake = FakeReader()
    rows_v, _ = build_errors(variant_rows('M_bhalf'), ReaderTruth(fake, 'STEP4_STABILITY'),
                             stage='STEP4_STABILITY', variant='M_bhalf', folder=Path('.'),
                             arrays=arrays)
    report.ok('ReaderTruth calls D2 truth_output(variant=base) with the STEP4 purpose',
              fake.calls == [('M1/main/ID/00', 'M1/main', 'opening:STEP4:truth_variant', 'base')]
              and rows_v[0]['truth_npz_sha256'] == '2'*64, fake.calls)
    # A3 1.2: CachedTruth reads each (path, family, variant) once; rows are identical to the uncached ones.
    fake_once, fake_each = FakeReader(), FakeReader()
    twice = variant_rows('M_bhalf')+variant_rows('M_bhalf')
    cached, _ = build_errors(twice, CachedTruth(ReaderTruth(fake_once, 'STEP4_STABILITY')),
                             stage='STEP4_STABILITY', variant='M_bhalf', folder=Path('.'), arrays=arrays)
    plain, _ = build_errors(twice, ReaderTruth(fake_each, 'STEP4_STABILITY'),
                            stage='STEP4_STABILITY', variant='M_bhalf', folder=Path('.'), arrays=arrays)
    report.ok('A3 1.2: CachedTruth reads once per key, rows equal the uncached rows',
              len(fake_once.calls) == 1 and len(fake_each.calls) == 2
              and ledger.canonical(cached) == ledger.canonical(plain),
              dict(once=fake_once.calls, each=fake_each.calls))
    rec = RecordingTruth()
    build_errors(variant_rows('T_L3'), rec, stage='STEP2B_ERRORS', variant='T_L3',
                 folder=Path('.'), arrays=arrays)
    report.ok('outside STEP4 the variant is passed to D2 unchanged (D2 refuses non-base)',
              rec.calls == ['T_L3'], rec.calls)
    # Astra M6: outside STEP4 a model-side variant is refused by D4 itself (F10), D2 not called.
    rec = RecordingTruth()
    try:
        build_errors(variant_rows('M_bhalf'), rec, stage='STEP2B_ERRORS', variant='M_bhalf',
                     folder=Path('.'), arrays=arrays)
    except ledger.OpeningFailure as exc:
        report.ok('outside STEP4 a model-side variant stops F10 in D4 before any D2 call',
                  exc.category == 'F10' and rec.calls == [], (exc, rec.calls))
    else:
        report.ok('outside STEP4 a model-side variant stops F10 in D4 before any D2 call',
                  False, 'no stop')
    # ------ STEP2C: private D3 load and the in-run report composition (author 2026-11-10)
    d3 = load_d3()
    report.ok('d3_private_load_is_hash_checked_and_kept_out_of_sys_modules',
              d3.__name__ == 'opening_d4_test_forward'
              and sha(Path(d3.__file__).read_bytes()) == PINNED[D3_RELATIVE]
              and d3.__name__ not in sys.modules and '__main__' in sys.modules, d3.__name__)
    report.ok('d3_pins_fx_e2_and_every_task', d3.TASKS['Fx', 'e2'] is not None
              and all(entry is not None for entry in d3.TASKS.values()))

    def _lock(material, role, key):
        return dict(material=material, test_role=role, key=key,
                    relative_path=material+'/'+key)

    lock83 = ([_lock('M1', 'ID', 'main/ID/%02d' % i) for i in range(16)]
              + [_lock('M1', 'axis_UT', 'main/axis_UT/%02d' % i) for i in range(13)]
              + [_lock('M1', 'axis_order', 'main/axis_order/%02d' % i) for i in range(4)]
              + [_lock('M1', 'axis_amplitude', 'main/axis_amplitude/%02d' % i) for i in range(5)]
              + [_lock('M1', 'axis_cycles', 'main/axis_cycles/%02d' % i) for i in range(3)]
              + [_lock('M1', 'new_prefix', 'S1/new_prefix/00')]
              + [_lock('M1', 'axis', 'S2/axis/%02d' % i) for i in range(13)]
              + [_lock('M3', 'ID', 'main/ID/%02d' % i) for i in range(16)]
              + [_lock('M3', 'H_el', 'main/H_el/%02d' % i) for i in range(11)]
              + [_lock('M3', 'H_pl', 'main/H_pl/%02d' % i) for i in range(11)])
    planned = d3.plan('STEP2C_REPORT', lock83)
    report.ok('d3_2c_plan_is_the_card_object_list',
              len(planned) == 260 and sum(len(p) for _, p in planned) == 3530,
              dict(cells=len(planned), rows=sum(len(p) for _, p in planned)))

    grid = np.array([0., 1., 2., 3.])

    class StubD3:
        @staticmethod
        def path_entry(lock, spec):
            return dict(path_key=lock['key'], relative_path=lock['relative_path'],
                        axis='UT', value=spec['ut'])

        @staticmethod
        def card_input(spec):
            return dict(t=grid.copy(), nodes=4)

        @staticmethod
        def Scope(mode, *, tests=(), whitelist=(), stage=None):
            need(mode == 'formal' and stage == 'STEP2C_REPORT', 'constructed scope', 'F4')
            return type('S', (), {'admit': lambda self, relative: relative})()

        @staticmethod
        def Modules():
            return None

        @staticmethod
        def load_cell(family, model, n, seed, inputs):
            return dict(model=model, status='OK', reason='', start=None, valid_starts=None)

        @staticmethod
        def forward_path(cell, card, variant, modules, inputs):
            return np.array([0., 2., 4., 6.]), 'OK', '', 0.

    stub_scope = type('S', (), {'admit': lambda self, relative: relative})()

    def stub_cells(family, model, n, seed):
        if model == 'D3':
            return dict(model=model, status='optimization_failure', reason='training software_failure',
                        start=None, valid_starts=None)
        return dict(model=model, status='OK', reason='', start=None, valid_starts=None)

    forwarded = []

    def stub_forward(cell, card):
        forwarded.append(cell['model'])
        if cell['model'] == 'GRU':
            return np.array([0., np.nan, 0., 0.]), 'nonfinite', 'constructed non-finite', .25
        return np.array([0., 2., 4., 6.]), 'OK', '', .25

    stub_tasks = [(('F0', 'RNO', 4, 20), [_lock('M1', 'axis_UT', 'main/axis_UT/11')]),
                  (('F0', 'D3', 4, 20), [_lock('M1', 'axis_UT', 'main/axis_UT/11')]),
                  (('M3', 'GRU', 4, 0), [_lock('M3', 'ID', 'main/ID/00')])]
    specs_stub = {'M1/main/axis_UT/11': dict(ut=200), 'M3/main/ID/00': dict(ut=0)}
    rows_r, arrays_r, left_r = report_predictions(
        stub_tasks, d3=StubD3, specs=specs_stub, scope=stub_scope, cells=stub_cells,
        forward=stub_forward)
    key_r = ('F0', 'RNO', 4, 20, 'main/axis_UT/11')
    report.ok('2C rows are in-memory with array digests and the no-checkpoint row is kept',
              len(rows_r) == 3 and left_r == 0 and set(arrays_r) == {key_r}
              and rows_r[0]['sha256'] == sha(np.array([0., 2., 4., 6.]).tobytes())
              and rows_r[1]['status'] == 'optimization_failure' and 'D3' not in forwarded
              and rows_r[2]['sha256'] == sha(b'NO_PREDICTION:nonfinite:constructed non-finite')
              and all(row['file'] == '' for row in rows_r), [r['status'] for r in rows_r])
    gate0 = CostGate('STEP2C_REPORT', -1.)
    rows_none, arrays_none, left_none = report_predictions(
        stub_tasks, d3=StubD3, specs=specs_stub, scope=stub_scope, cells=stub_cells,
        forward=stub_forward, gate=gate0)
    report.ok('2C F9 stops before dispatch and reports the remainder',
              rows_none == [] and arrays_none == {} and left_none == 3, left_none)
    table_r = report_table([], dict(total=0), predictions_sha256='0'*64, cells=0)
    report.ok('report_table_is_report_only_without_a_decision_use',
              table_r['report_only'] is True and table_r['decision_use'] is False
              and table_r['partial'] is False and table_r['stage'] == 'STEP2C_REPORT')

    class ReportReader:
        """Constructed stand-in for the formal TestReader used by run_report."""

        def __init__(self):
            self.catalog = type('C', (), {'tests': {
                'M1/main/axis_UT/11': dict(material='M1', test_role='axis_UT', key='main/axis_UT/11',
                                           relative_path='M1/main/axis_UT/11',
                                           files_sha256={'truth.npz': '2'*64}),
                'M3/main/ID/00': dict(material='M3', test_role='ID', key='main/ID/00',
                                      relative_path='M3/main/ID/00',
                                      files_sha256={'truth.npz': '2'*64})}})()
            self.training = None
            self.calls = []

        def truth_output(self, relative, family, *, purpose, variant='base'):
            self.calls.append((relative, family, purpose))
            return dict(t=grid.copy(), y=np.array([0., 1., 2., 3.]))

    class PlanD3(StubD3):
        @staticmethod
        def plan(stage, lock_rows):
            need(stage == 'STEP2C_REPORT', 'constructed plan stage', 'F4')
            return [(('F0', 'RNO', 4, None), [lock_rows[0]]),
                    (('M3', 'GRU', 4, 0), [lock_rows[1]])]

    with tempfile.TemporaryDirectory() as folder:
        rreader = ReportReader()
        got = run_report(rreader, run_dir=folder, gate=CostGate('STEP2C_REPORT', 1e9),
                         d3=PlanD3, specs=specs_stub)
        written = json.loads((Path(folder)/'ERRORS_REPORT.json').read_text(encoding='utf-8'))
        report.ok('2C body_writes_one_report_only_table',
                  got['name'] == 'ERRORS_REPORT.json' and got['rows'] == 2
                  and written['report_only'] is True and written['decision_use'] is False
                  and len(written['rows']) == 2 and written['counts']['ok'] == 2
                  and {c[2] for c in rreader.calls} == {'opening:STEP2C:truth_output_report'},
                  dict(got=got['name'], rows=got['rows'], calls=rreader.calls))

    # D1A: the twelve other S2-axis cards are compared bit for bit with S2/axis/11 (Q10).
    t_star = 2.0
    times = np.array(UT_GRID+(.2, 2., 4.), dtype=np.float64)
    epsilon = np.linspace(1., 2., 16)
    levels = np.vstack([epsilon-.5, epsilon, epsilon+.5, epsilon+1.])
    w_d1a = np.arange(1., 8.)
    variant_w = {'T_L3': w_d1a+.5, 'T_tight': w_d1a-.5, 'JOINT': w_d1a*2.}
    d1a_params = m1_model.load_params(ROOT/'m1/params_d12hr_55C.json')
    d1a_decay = np.exp(-np.outer(times, np.asarray(d1a_params['lambda'], dtype=np.float64)))
    d1a_D = np.asarray(d1a_params['D'], dtype=np.float64)

    def extension(w, p=.5, shift=0.):
        return p+d1a_decay @ (-d1a_params['g1']*d1a_D*np.asarray(w, dtype=np.float64))+shift

    variant_level = {name: extension(variant_w[name], .5+i*.1)
                     for i, name in enumerate(TRUTH_VARIANT_LEVEL)}
    states_d1a = [dict(family=f, model='B2', N=n, seed=None, path_key='S2/axis/11', index=10,
                       p=.5, A=[.1]*7, a=[1.]*7, state=[0.]*7,
                       state_fields=['w%d' % i for i in range(7)])
                  for f in ('F0', 'Fx') for n in (4, 8, 16, 32, 64)]

    def levels_of(shift=0.):
        return dict(times=times.copy(), truth_levels=levels+shift)

    def truth_variants_stub():
        return {name: dict(p=.5+i*.1, w=variant_w[name].copy(), level=variant_level[name].copy())
                for i, name in enumerate(TRUTH_VARIANT_LEVEL)}

    class LevelReader:
        def __init__(self, others, *, variant_truth=None):
            self.others = others
            self.variant_truth = truth_variants_stub() if variant_truth is None else variant_truth
            self.catalog = type('C', (), {'tests': dict({'M1/S2/axis/11': {}}, **others)})()

        def d1a_state(self, relative, *, purpose=None):
            return dict(p=.5, w=w_d1a, times=times.copy(), truth_levels=levels.copy(),
                        use_level=epsilon.copy(), truth_variants=self.variant_truth)

        def d1a_levels(self, relative, *, purpose=None):
            return dict(self.others[relative])

    def other_cards(mismatch=None):
        cards = {'M1/S2/axis/%02d' % i: levels_of() for i in range(13) if i != 11}
        if mismatch is not None:
            cards[mismatch] = levels_of(shift=.25)
        return cards

    tstar_ref = dict(rows=[dict(path_key='S2/axis/11', rest_ordinal=0, tstar_ref=t_star)])
    # D2 refuses importing tstar_masks; read only its literal path contract via AST.
    paths_ast = ast.parse(Path(__file__).with_name('tstar_masks.py').read_bytes())
    tstar_paths = next(ast.literal_eval(node.value) for node in paths_ast.body
                       if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                       and t.id == 'TSTAR_PATHS' for t in node.targets))
    path_key = next(key for key, _ in tstar_paths if key.startswith('S2/') and key.endswith('/11'))
    real_ref = dict(rows=[dict(path_key=path_key, relative_path='M1/'+path_key,
                              rest_ordinal=0, output_index=10, t=1., UT=200.,
                              tstar_ref=t_star, y0_L2=1., tstar_recomputed=t_star,
                              bitwise_equal=True, variants={}, uses=[],
                              y0_tstar_sha256='1'*64, truth_npz_sha256='2'*64)])
    real_input = ledger.strict_json(json.dumps(GD.encode(real_ref)).encode('utf-8'))
    real_rows = d1a_inputs(dict(d1a_state=states_d1a), LevelReader(other_cards()), real_input)
    report.ok('real TSTAR_PATHS row structure reaches d1a_inputs',
              len(real_rows['rows']) == 10 and all(row['path_key'] == path_key
              and row['t_star_ref'] == t_star for row in real_rows['rows']), path_key)
    matched = d1a_inputs(dict(d1a_state=states_d1a), LevelReader(other_cards()), tstar_ref)
    report.ok('d1a_consistency_records_twelve_bitwise_matches',
              matched['consistency']['all_match'] is True
              and matched['consistency']['mismatch_count'] == 0
              and len(matched['consistency']['cards']) == 12
              and matched['consistency']['reference']['times_sha256'] == sha(times.tobytes())
              and matched['consistency']['reference']['levels_sha256'] == sha(levels.tobytes()),
              matched['consistency']['mismatch_count'])
    shifted = d1a_inputs(dict(d1a_state=states_d1a),
                         LevelReader(other_cards('M1/S2/axis/03')), tstar_ref)
    report.ok('d1a_consistency_reports_a_mismatch_without_stopping',
              shifted['consistency']['all_match'] is False
              and shifted['consistency']['mismatch_count'] == 1
              and shifted['consistency']['mismatches'][0]['relative_path'] == 'M1/S2/axis/03'
              and shifted['consistency']['mismatches'][0]['times_match'] is True
              and shifted['consistency']['mismatches'][0]['levels_match'] is False
              and shifted['consistency']['mismatches'][0]['use_level_match'] is False,
              shifted['consistency']['mismatches'])
    # Author 2026-11-11 (scheme A): per point truth-side variant values and per row variant
    # parameters replace the old empty `variants` list.
    point0, row0 = matched['rows'][0]['points'][0], matched['rows'][0]
    report.ok('d1a_points_carry_three_truth_variants_not_a_variants_list',
              'variants' not in point0 and set(point0['truth_variants']) == set(TRUTH_VARIANT_LEVEL)
              and all(point0['truth_variants'][v]['epsilon'] == float(variant_level[v][0])
                      for v in TRUTH_VARIANT_LEVEL)
              and all(set(point['truth_variants']) == set(TRUTH_VARIANT_LEVEL)
                      for row in matched['rows'] for point in row['points']),
              point0['truth_variants'])
    report.ok('d1a_rows_carry_truth_variant_params',
              set(row0['truth_variant_params']) == set(TRUTH_VARIANT_LEVEL)
              and all(len(row0['truth_variant_params'][v]['A']) == 7
                      and len(row0['truth_variant_params'][v]['a']) == 7
                      for v in TRUTH_VARIANT_LEVEL)
              and row0['truth_variant_params']['T_L3']['p'] == .5
              and all(a == float(d1a_params['lambda'][i])
                      for v in TRUTH_VARIANT_LEVEL
                      for i, a in enumerate(row0['truth_variant_params'][v]['a'])),
              row0['truth_variant_params'])
    for name in TRUTH_VARIANT_LEVEL:
        bad = truth_variants_stub()
        bad[name] = dict(bad[name], level=bad[name]['level'].copy())
        bad[name]['level'][3] = np.nextafter(bad[name]['level'][3], np.inf)
        stuck = None
        try:
            d1a_inputs(dict(d1a_state=states_d1a), LevelReader(other_cards(), variant_truth=bad), tstar_ref)
        except ledger.OpeningFailure as exc:
            stuck = exc
        report.ok('d1a_variant_point_mismatch_stops_%s' % name.lower(),
                  stuck is not None and stuck.category == 'F4' and stuck.details.get('variant') == name,
                  None if stuck is None else dict(category=stuck.category, details=stuck.details.get('variant')))
    missing = truth_variants_stub()
    missing.pop('T_tight')
    no_variant = None
    try:
        d1a_inputs(dict(d1a_state=states_d1a), LevelReader(other_cards(), variant_truth=missing), tstar_ref)
    except ledger.OpeningFailure as exc:
        no_variant = exc
    report.ok('d1a_missing_truth_variant_array_stops',
              no_variant is not None and no_variant.category == 'F4',
              None if no_variant is None else no_variant.category)
    # B1 (author 2026-11-11): PRED_INDEX.json and TSTAR_REF.json are written through G3.encode and
    # read back through ledger.strict_json, which leaves every float as {'value','hex'}; d1a_inputs
    # must produce exactly the rows it produces for plain floats.
    encoded_payload = ledger.strict_json(
        json.dumps(GD.encode(dict(d1a_state=states_d1a)), allow_nan=False).encode('utf-8'))
    encoded_tstar = ledger.strict_json(json.dumps(GD.encode(tstar_ref), allow_nan=False).encode('utf-8'))
    decoded = d1a_inputs(encoded_payload, LevelReader(other_cards()), encoded_tstar)
    report.ok('d1a_encoded_index_and_tstar_give_the_same_rows',
              json.dumps(GD.encode(decoded), sort_keys=True, allow_nan=False).encode('utf-8')
              == json.dumps(GD.encode(matched), sort_keys=True, allow_nan=False).encode('utf-8'),
              len(decoded['rows']))
    sample = (0.1, -0.0, 2.0**-1074, float('inf'), float('-inf'))
    two_keys = [{'value': 1.0}, {'hex': '0x1.8p+1'}, {'low': 1.0, 'high': 2.0},
                {'value': 1.0, 'hex': 'x', 'note': 2}]
    report.ok('decode_undoes_encoded_floats_bitwise_and_leaves_other_objects_alone',
              all(_decode(GD.encode(x)) == x and _decode(GD.encode(x)).hex() == x.hex()
                  for x in (0.1, -0.0, 2.0**-1074, float('inf'), float('-inf')))
              and math.isnan(_decode(GD.encode(float('nan'))))
              and _decode(two_keys[:3]) == two_keys[:3]
              and isinstance(_decode(two_keys[3]), dict) and _decode(two_keys[3])['note'] == 2
              and _decode(['a', GD.encode(3.0)])[1] == 3.0,
              [x.hex() for x in sample])
    return report


# --------------------------------------------------------------------------------------
# Smoke: constructed PRED_INDEX end to end, plus pre-open rejection
# --------------------------------------------------------------------------------------
def rejection_check(reader, pairs, *, stage):
    """At least four locked test paths must be refused before opening (OPENING_CARD:275)."""
    refused = []
    for relative, family in pairs:
        try:
            if stage == 'STEP1_TSTAR_MASKS':
                reader.tstar_state(relative, purpose=STAGE_PURPOSE[stage])
            else:
                reader.truth_output(relative, family, purpose=STAGE_PURPOSE[stage])
        except ledger.OpeningFailure as exc:
            refused.append(dict(path=relative, category=exc.category, message=str(exc)))
        else:
            need(False, 'Test path was not rejected before opening', 'F10', path=relative)
    need(len(refused) >= 4, 'Fewer than four test paths were refused', 'F10', refused=refused)
    need(all(item['category'] == 'F10' for item in refused),
         'Pre-open refusal did not use F10', 'F10', refused=refused)
    return refused


def smoke(out):
    """Constructed full flow: PRED_INDEX -> arrays -> truth -> tables -> re-read."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    fixture = build_fixture(out/'fixture')
    _, index_rows, index_sha = load_index(fixture/'PRED_INDEX.json')
    truth = ConstructedTruth(fixture, outside_project=False)
    tables = {}
    for stage, variant, filename in (('STEP2B_ERRORS', 'base', 'ERRORS.json'),
                                     ('STEP4_STABILITY', 'T_L3', 'VARIANT_ERRORS_T_L3.json')):
        rows, counts = build_errors(index_rows, truth, stage=stage, variant=variant,
                                    folder=fixture/'predictions')
        medians = build_medians(rows, variant=variant)
        table = (error_table(stage, variant, index_sha, rows, counts, medians)
                 if variant == 'base'
                 else variant_table(variant, stage, index_sha, rows, counts, medians))
        written = write_table(out/filename, table)
        reread = ledger.strict_json(Path(written['path']).read_bytes())
        need(len(reread['rows']) == len(rows), 'Reread row count differs', 'F4')
        tables[filename] = dict(rows=len(reread['rows']), counts=counts,
                                medians=len(medians), sha256=written['sha256'])
        if variant == 'base':
            medians_written = write_table(out/'MEDIANS.json', medians_table(variant, medians))
            tables['MEDIANS.json'] = dict(rows=len(medians), sha256=medians_written['sha256'])
    reader = d2.TestReader(stage='STEP2B_ERRORS')
    refused = rejection_check(reader, (('M1/main/ID/00', 'M1/main'),
                                      ('M1/main/axis_UT/11', 'M1/main'),
                                      ('M1/S1/new_prefix/00', 'M1/main'),
                                      ('M3/main/ID/00', 'M3/main')),
                              stage='STEP2B_ERRORS')
    need(not reader.reads, 'A refusal recorded a test read', 'F10', reads=reader.reads)
    result = dict(status='PASS', run_dir=str(out), fixture=str(fixture), tables=tables,
                  rejected_test_paths=refused, reads=reader.summary(),
                  mode='CONSTRUCTED_SMOKE',
                  note='构造真值/构造预测；不是测试集结果，不进入任何判定')
    write_table(out/'READS.json', reader.reads)
    write_table(out/'SMOKE.json', result)
    manifest = dict(
        schema='OPENING_RUN_MANIFEST_V1', stage='STEP2B_ERRORS', mode='CONSTRUCTED_SMOKE',
        card=dict(CARD), program=dict(path='execution_stage3/opening/test_errors.py',
                                      sha256=sha(Path(__file__).read_bytes())),
        pinned=dict(PINNED), loaded_project_modules=LOADED_PROJECT_MODULES,
        command='python -B execution_stage3/opening/test_errors.py --unit --smoke --out <dir>',
        cwd=str(Path.cwd()), utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        python=sys.version, numpy=np.__version__,
        threads={name: os.environ.get(name) for name in
                 ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                  'NUMBA_NUM_THREADS')},
        outputs={name: dict(sha256=sha((out/name).read_bytes()),
                            bytes=(out/name).stat().st_size)
                 for name in ('ERRORS.json', 'MEDIANS.json', 'VARIANT_ERRORS_T_L3.json',
                              'SMOKE.json', 'READS.json')},
        warning='CONSTRUCTED_SMOKE: no test data was opened; READS must have test_files=0')
    write_table(out/'MANIFEST.json', manifest)
    return result


# --------------------------------------------------------------------------------------
# Formal entry
# --------------------------------------------------------------------------------------
D1A_PURPOSE = 'opening:STEP2B:d1a_state'
UT_GRID = (0.02, 0.05, 0.1, 0.2, 0.5, 1., 2., 5., 10., 20., 50., 200., 1000.)


def _bitwise(a, b):
    return np.asarray(a, dtype=np.float64).tobytes() == np.asarray(b, dtype=np.float64).tobytes()


def _decode(value):
    """Undo G3's float encoding (`main_benchmark/b_calibrate.py:220-227`, same semantics).

    `main_benchmark.g3_common.encode` (g3_common.py:72-85) writes every float as
    `{'value': x, 'hex': x.hex()}` and `dump_new` stores that document; `ledger.strict_json`
    (ledger.py:151-167) only parses the text, so a table read back from disk still carries those
    dicts.  A dict is decoded only when it holds exactly the keys `value` and `hex`, so ordinary
    JSON objects pass through untouched.
    """
    if isinstance(value, dict) and set(value) == {'value', 'hex'}:
        return float.fromhex(value['hex'])
    if isinstance(value, dict):
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def d1a_inputs(index_payload, reader, tstar_ref):
    """D1A_INPUTS.json rows (README_D8_D9:27; SCHEME.md item 3; author 2026-11-10, 2026-11-11).

    Truth side from D2's minimal projection, model side from the 2A state rows; t_star_ref from
    TSTAR_REF and its .1t*/t*/2t* entries in D1_times checked bit for bit.  Author 2026-11-11
    (scheme A, base t*): the truth-side variants T_L3/T_tight/JOINT carry their point value in
    `truth_variants[v]['epsilon']` and their parameters in `truth_variant_params[v]`; there is no
    `variants` key any more (D10 recomputes every bound per variant bundle).
    Author 2026-11-11 (decode fix): `d1a_state` (PRED_INDEX.json) and `tstar_ref` (TSTAR_REF.json)
    both come back from `ledger.strict_json`, which does not decode G3's `{'value','hex'}` floats,
    so the two are decoded once here (`_decode`) and every later line stays as it was.
    """
    tstar_ref = _decode(tstar_ref)
    states = _decode(index_payload.get('d1a_state'))
    need(isinstance(states, list) and len(states) == 10, 'PRED_INDEX lacks the ten D1A state rows', 'F4')
    need({(r['family'], r['N']) for r in states} == {(f, n) for f in ('F0', 'Fx') for n in (4, 8, 16, 32, 64)},
         'D1A state rows are not the ten F0/Fx B2 sets', 'F4')
    truth = reader.d1a_state('M1/S2/axis/11', purpose=D1A_PURPOSE)
    params = m1_model.load_params(ROOT/'m1/params_d12hr_55C.json')
    p = float(truth['p'])
    w = np.asarray(truth['w'], dtype=np.float64)
    A = -params['g1']*np.asarray(params['D'], dtype=np.float64)*w
    a = np.asarray(params['lambda'], dtype=np.float64)
    times = np.asarray(truth['times'], dtype=np.float64)
    decay = np.exp(-np.outer(times, a))
    levels = np.asarray(truth['truth_levels'], dtype=np.float64)
    epsilon = np.asarray(truth['use_level'], dtype=np.float64)
    need(times.shape == epsilon.shape and times.size == 16 and levels.shape[1:] == times.shape,
         'D1_times/D1_truth_levels shape', 'F4')
    variant_truth = truth.get('truth_variants')
    need(isinstance(variant_truth, dict) and set(variant_truth) == set(TRUTH_VARIANT_LEVEL),
         'D2 lacks the three truth-side variant point arrays', 'F4', found=sorted(variant_truth or {}))
    variant_params, variant_level = {}, {}
    for name in TRUTH_VARIANT_LEVEL:
        item = variant_truth[name]
        vw = np.asarray(item['w'], dtype=np.float64)
        vp = float(item['p'])
        A_v = -params['g1']*np.asarray(params['D'], dtype=np.float64)*vw
        variant_params[name] = dict(p=vp, A=[float(x) for x in A_v],
                                    a=[float(x) for x in np.asarray(params['lambda'], dtype=np.float64)])
        variant_level[name] = np.asarray(item['level'], dtype=np.float64)
        need(variant_level[name].shape == times.shape, 'D1 variant point array shape', 'F4', variant=name)
        # Contract (author 2026-11-11): the point values must be the same formula at the same t*
        # (generate_datasets.py:484-486 `extend`) evaluated on that variant's own state row.
        have = vp+decay @ A_v
        need(have.shape == variant_level[name].shape
             and np.array_equal(have.view(np.uint64), variant_level[name].view(np.uint64)),
             'D1 variant point values differ from the recomputed extension bitwise', 'F4',
             variant=name, recomputed=[float(x).hex() for x in have],
             stored=[float(x).hex() for x in variant_level[name]])
    row = [r for r in tstar_ref['rows']
           if r.get('path_key') == 'S2/axis/11' and r.get('rest_ordinal') == 0]
    need(len(row) == 1, 'TSTAR_REF lacks the S2/axis/11 first rest', 'F3')
    t_star = float(row[0]['tstar_ref'])
    for factor in (.1, 1., 2.):
        target = factor*t_star
        need(any(_bitwise(x, target) for x in times),
             'D1_times lacks .1t*/t*/2t* of t_star_ref bitwise', 'F4',
             factor=factor, t_star=t_star.hex())
    reference = dict(times_sha256=sha(times.tobytes()), levels_sha256=sha(levels.tobytes()),
                     levels_shape=list(levels.shape), use_level_sha256=sha(epsilon.tobytes()))
    cards, mismatches = {}, []
    for relative in sorted(reader.catalog.tests):
        if not relative.startswith('M1/S2/axis/') or relative == 'M1/S2/axis/11':
            continue
        level = reader.d1a_levels(relative, purpose=D1A_PURPOSE)
        other_times = np.asarray(level['times'], dtype=np.float64)
        other_levels = np.asarray(level['truth_levels'], dtype=np.float64)
        other_use = np.asarray(other_levels[1], dtype=np.float64)
        # Author 2026-11-10 (Q10): the twelve other S2-axis cards are compared bit for bit with
        # S2/axis/11's D1_times and the whole D1_truth_levels; a mismatch is reported, never a stop.
        times_match = other_times.shape == times.shape and other_times.tobytes() == times.tobytes()
        levels_match = (other_levels.shape == levels.shape
                        and other_levels.tobytes() == levels.tobytes())
        use_match = other_use.shape == epsilon.shape and other_use.tobytes() == epsilon.tobytes()
        cards[relative] = dict(times_sha256=sha(other_times.tobytes()),
                               levels_sha256=sha(other_levels.tobytes()),
                               levels_shape=list(other_levels.shape),
                               use_level_sha256=sha(other_use.tobytes()),
                               times_len=int(other_times.size), use_level_len=int(other_use.size),
                               times_match=times_match, levels_match=levels_match,
                               use_level_match=use_match)
        if not (times_match and levels_match and use_match):
            mismatches.append(dict(relative_path=relative, times_match=times_match,
                                   levels_match=levels_match, use_level_match=use_match,
                                   times_hex=[float(x).hex() for x in other_times]
                                   if not times_match else None))
    need(len(cards) == 12, 'Expected twelve other S2-axis cards', 'F3', found=len(cards))
    consistency = dict(
        reference=dict(path_key='S2/axis/11', times_len=int(times.size), **reference),
        cards=cards, all_match=not mismatches, mismatch_count=len(mismatches),
        mismatches=mismatches,
        rule='作者决定 Q10（2026-11-10）：13 张 S2-axis 卡的首休止起点状态相同；其余 12 张的 D1_times 与 '
             'D1_truth_levels 使用级只作逐位一致性核对，不一致只报告、不停')
    rows = []
    for state in states:
        p_hat = float(state['p'])
        A_hat = np.asarray(state['A'], dtype=np.float64)
        a_hat = np.asarray(state['a'], dtype=np.float64)
        decay = np.exp(-np.outer(times, a_hat))
        epsilon_hat = p_hat+decay @ A_hat
        points = [dict(T=float(times[i]), epsilon=float(epsilon[i]), epsilon_hat=float(epsilon_hat[i]),
                       source=dict(epsilon='truth_D1_extension', epsilon_hat='B2_prony_extension'),
                       truth_variants={v: dict(epsilon=float(variant_level[v][i]))
                                       for v in TRUTH_VARIANT_LEVEL})
                  for i in range(times.size)]
        rows.append(dict(family=state['family'], model='B2', N=state['N'], seed=None,
                         path_key='S2/axis/11', p=p, A=[float(x) for x in A], a=[float(x) for x in a],
                         p_hat=p_hat, A_hat=[float(x) for x in A_hat], a_hat=[float(x) for x in a_hat],
                         t_star_ref=t_star, points=points, truth_variant_params=variant_params))
    return dict(rows=rows, consistency=consistency, t_star_ref=t_star,
                ut_grid=[float(x) for x in UT_GRID])


# --------------------------------------------------------------------------------------
# STEP2C: report-only forward and errors, written by D4 from D3's forward (OPENING_CARD:68)
# --------------------------------------------------------------------------------------
STEP2C_LOCKS = ('M1/main/axis_UT/', 'M3/main/ID/')
STEP2C_NOTE = ('只报告：不写 PREDICTIONS/*.npz，不生成 PRED_INDEX，不进入任何判定'
               '（OPENING_CARD_V1_DRAFT.md:68；作者决定 Q4、Q11）')


def report_predictions(tasks, *, d3, specs, scope, cells, forward, gate=None):
    """One in-memory prediction row per (cell, card) of the report-only objects (OPENING_CARD:347).

    `tasks` is D3's own `plan('STEP2C_REPORT', lock)`, so the object list is D3's, not a copy.
    No npz is written: `sha256` digests the float64 `t`+`y` bytes of an OK forward and is the
    digest of `NO_PREDICTION:<status>:<reason>` otherwise; `file` stays empty so this table can
    never be mistaken for a 2A index.  `forward(cell, card)` is injectable for constructed tests.
    """
    rows, arrays, not_dispatched = [], {}, 0

    def one_cell(family, model, n, seed, locks):
        cell = cells(family, model, n, seed)
        out = []
        for lock in locks:
            entry = d3.path_entry(lock, specs[lock['relative_path']])
            scope.admit(entry['relative_path'])
            if cell['status'] == 'OK':
                card = d3.card_input(specs[entry['relative_path']])
                y, status, reason, cpu = forward(cell, card)
            else:
                # OPENING_CARD:342: no selectable checkpoint, rows recorded, no forward.
                card, y, status, reason, cpu = None, None, cell['status'], cell['reason'], 0.
            if status == 'OK':
                t = np.asarray(card['t'], dtype=np.float64)
                y = np.asarray(y, dtype=np.float64)
                need(t.shape == y.shape, 'Forward output differs from the card nodes', 'F4',
                     relative_path=entry['relative_path'])
                digest = sha(y.tobytes())
                arrays[(family, model, n, seed, entry['path_key'])] = (t, y.copy())
            else:
                digest = sha(('NO_PREDICTION:%s:%s' % (status, reason)).encode('utf-8'))
            out.append(dict(family=family, model=model, N=n, seed=seed, start=cell.get('start'),
                            valid_starts=cell.get('valid_starts'), variant='base',
                            path_key=entry['path_key'], relative_path=entry['relative_path'],
                            axis=entry['axis'], value=entry['value'], status=status,
                            reason=reason, cpu_seconds=cpu, file='', sha256=digest))
        return out

    for position, ((family, model, n, seed), locks) in enumerate(tasks):
        if gate is not None and not gate.may_dispatch():
            not_dispatched = len(tasks)-position
            break
        call = (lambda f=family, m=model, k=n, s=seed, l=locks: one_cell(f, m, k, s, l))
        rows.extend(call() if gate is None else gate.run([family, model, n, seed], call))
    return rows, arrays, not_dispatched


def report_table(rows, counts, *, predictions_sha256, cells, not_dispatched=0):
    """ERRORS_REPORT.json (OPENING_CARD:68).  Row fields are 1.5.6's; no medians are defined."""
    payload = dict(schema='OPENING_ERRORS_REPORT_V1', stage='STEP2C_REPORT', variant='base',
                   card=dict(CARD), report_only=True, decision_use=False, note=STEP2C_NOTE,
                   source=dict(step='OPENING_CARD_V1_DRAFT.md:68',
                               objects='OPENING_CARD_V1_DRAFT.md:347 (1.8 第 2C 行)',
                               writer='作者 2026-11-10：D4 是 STEP2C 唯一写者，本轮内调用 D3 前向'),
                   rule=_rule_block(), counts=counts, rows=rows,
                   predictions=dict(stored=False, cells=cells, rows=len(rows),
                                    sha256=predictions_sha256,
                                    digest_rule='OK: sha256(y_left.tobytes()); else sha256("NO_PREDICTION:<status>:<reason>")'),
                   partial=bool(not_dispatched), cells_not_dispatched=not_dispatched)
    return payload


def run_report(reader, *, run_dir, gate, d3=None, specs=None):
    """STEP2C body: D3's forward on the 1.8 objects, errors through D2, one table (OPENING_CARD:68).

    Objects (OPENING_CARD:347): F0/Fx learning models, D3 and B2 on the 13 main UT cards, and the
    M3 GRU/RNO models on the 16 M3 ID cards.  Test truth is read only through D2.  `d3` and
    `specs` are injectable so the constructed unit test can exercise this body without a
    checkpoint or the card registry.
    """
    d3 = load_d3() if d3 is None else d3
    specs = d3.GD.registry() if specs is None else specs   # card registry from D3 (gru_dt), as STEP2A
    lock = list(reader.catalog.tests.values())
    scope = d3.Scope('formal', tests=set(reader.catalog.tests), stage='STEP2C_REPORT')
    modules = d3.Modules()
    tasks = d3.plan('STEP2C_REPORT', lock)
    need(tasks, 'D3 planned no STEP2C task', 'F4')
    for _, locks in tasks:
        for lock_row in locks:
            need(lock_row['relative_path'].startswith(STEP2C_LOCKS),
                 'STEP2C object outside the 1.8 report-only list', 'F4',
                 relative=lock_row['relative_path'])
    gate.check('report', len(tasks))

    def cells(family, model, n, seed):
        return d3.load_cell(family, model, n, seed, reader.training)

    def forward(cell, card):
        return d3.forward_path(cell, card, 'base', modules, reader.training)

    rows, arrays, not_dispatched = report_predictions(
        tasks, d3=d3, specs=specs, scope=scope, cells=cells, forward=forward, gate=gate)

    def lookup(index_row):
        key = (index_row['family'], index_row['model'], index_row['N'], index_row['seed'],
               index_row['path_key'])
        need(key in arrays, 'Missing in-run prediction for an OK row', 'F4', key=repr(key))
        return arrays[key]

    errors, counts = build_errors(rows, CachedTruth(ReaderTruth(reader, 'STEP2C_REPORT')), stage='STEP2C_REPORT',
                                  variant='base', folder=None, arrays=lookup)
    predictions_sha256 = sha(ledger.canonical(rows))
    payload = report_table(errors, counts, predictions_sha256=predictions_sha256,
                           cells=len(tasks), not_dispatched=not_dispatched)
    name = 'ERRORS_REPORT.json' if not_dispatched == 0 else 'ERRORS_REPORT_PARTIAL.json'
    written = write_table(Path(run_dir)/name, payload)
    gate.write('COMPLETE' if not_dispatched == 0 else 'F9_STOPPED', not_dispatched)
    if not_dispatched:
        raise OpeningFailure('F9', 'CPU cost over 1.5 x the STEP2C estimate: dispatch stopped',
                             stage='STEP2C_REPORT', tasks_not_dispatched=not_dispatched,
                             rows=len(rows), cells=len(tasks), table=written)
    return dict(name=name, rows=len(rows), cells=len(tasks), counts=counts, sha256=written)


# --------------------------------------------------------------------------------------
# Formal cost gate and entry
# --------------------------------------------------------------------------------------
# A3 1.1, protocol SHA256 93224ef0875697771636126de5a688ddf294fd6b4e32b9ef66af54ca42935fb8: base 100000 CPU h
STEP2B_ESTIMATE_CPU_H, STEP2C_ESTIMATE_CPU_H, COST_FACTOR = 100000., 100000., 1.5


def cost_gate(stage, chain, rows):
    """STEP2B/STEP2C F9 gate (README_D1_FIX §2.1): prior and unknown cost from `chain.stage_cost`."""
    estimate = {'STEP2B_ERRORS': STEP2B_ESTIMATE_CPU_H, 'STEP2C_REPORT': STEP2C_ESTIMATE_CPU_H}[stage]
    cost = chain.stage_cost(rows, stage)
    return CostGate(stage, estimate*COST_FACTOR*3600., prior=cost['cpu_seconds'],
                    unknown=cost['unknown_cost_entries'], estimate_cpu_h=estimate,
                    factor=COST_FACTOR, card=CARD)


def _card_category(category):
    """Session failures must carry a card category (ledger.py:304, :1241); author 2026-11-11: F1 -> F3."""
    if category in ledger.FAIL_CATEGORIES:
        return category
    return 'F3' if category == 'F1' else 'F4'


def formal_entry(args):
    """Formal 2B/2C entry (README_D1_FIX §2).  2B assembles ERRORS/MEDIANS/D1A_INPUTS in one run."""
    ledger.card_seals()
    ledger.verify_pins(PINNED)
    audit_loaded(PINNED)
    ledger.formal_ready(args.stage)
    built = d2.formal_chain(Path(args.ledger).parent)
    chain, anchor, rows = built['chain'], built['anchor'], built['rows']
    inputs = chain.fixed_inputs(args.stage, rows, chain.void)
    checked = ledger.verify_open_binding(chain, args.record, anchor=anchor, stage=args.stage, inputs=inputs)
    gate = cost_gate(args.stage, chain, rows)
    session = ledger.begin_stage(chain, args.stage, anchor=anchor, inputs=inputs, run_dir=Path(args.run_dir),
                                 program=ROOT/'execution_stage3/opening/test_errors.py')
    gate.attach(session.run_dir/'COST.json')
    gate.write('RUNNING')
    reader = d2.TestReader(formal=True, stage=args.stage, chain=chain, record=args.record,
                           anchor=anchor, inputs=inputs, run_dir=session.run_dir)
    outputs = {}
    try:
        if args.stage == 'STEP2B_ERRORS':
            by_role = {item['role']: item for item in inputs}
            need('PRED_INDEX.json' in by_role and 'TSTAR_REF.json' in by_role, '2B fixed inputs missing', 'F2')
            index_path = Path(by_role['PRED_INDEX.json']['path'])
            payload, index_rows, index_sha = load_index(index_path)
            tstar_ref = ledger.strict_json(Path(by_role['TSTAR_REF.json']['path']).read_bytes())
            truth = CachedTruth(ReaderTruth(reader, 'STEP2B_ERRORS'))
            error_rows, counts = build_errors(index_rows, truth, stage='STEP2B_ERRORS', variant='base',
                                              folder=index_path.parent/'PREDICTIONS')
            medians = build_medians(error_rows, variant='base')
            gate.check('errors', 2)
            outputs['ERRORS.json'] = write_table(session.run_dir/'ERRORS.json',
                                                 error_table('STEP2B_ERRORS', 'base', index_sha, error_rows, counts, medians))
            outputs['MEDIANS.json'] = write_table(session.run_dir/'MEDIANS.json', medians_table('base', medians))
            gate.check('d1a_inputs', 1)
            d1a = d1a_inputs(payload, reader, tstar_ref)
            outputs['D1A_INPUTS.json'] = write_table(session.run_dir/'D1A_INPUTS.json', d1a)
            done = ('ERRORS.json', 'MEDIANS.json', 'D1A_INPUTS.json')
        elif args.stage == 'STEP2C_REPORT':
            # Author 2026-11-10: D4 is the only writer of 2C and calls D3's forward in this run.
            report = run_report(reader, run_dir=session.run_dir, gate=gate)
            outputs[report['name']] = report['sha256']
            done = (report['name'],)
        else:
            raise OpeningFailure('F4', 'D4 does not write this stage', stage=args.stage)
        reader.write_reads(session.run_dir/'READS.json')
        if args.stage != 'STEP2C_REPORT':
            gate.write('COMPLETE')
        manifest = dict(schema='OPENING_RUN_MANIFEST_V1', stage=args.stage, mode='formal', card=dict(CARD),
                        program=dict(path='execution_stage3/opening/test_errors.py',
                                     sha256=sha(Path(__file__).read_bytes())),
                        pinned=dict(PINNED), inputs=inputs, outputs=outputs)
        write_table(session.run_dir/'MANIFEST.json', manifest)
        session.done([(name, session.run_dir/name) for name in done])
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
        for name, payload in (('FAILURE.json', dict(stage=args.stage, category=category,
                                                     message=str(exc), details=details)),
                               ('MANIFEST.json', dict(schema='OPENING_RUN_MANIFEST_V1', stage=args.stage,
                                                      mode='formal', status='FAILED')),
                               ('READS.json', list(getattr(reader, 'reads', [])))):
            if not (session.run_dir/name).exists():
                write_table(session.run_dir/name, payload)
        os.rename(session.run_dir, session.run_dir.with_name(session.run_dir.name+'_FAILED'))
        session.failed()
        raise


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
def _json_print(payload):
    """UTF-8 JSON on stdout; Chinese category names are part of the formal vocabulary."""
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    except (AttributeError, ValueError):
        pass
    print(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='D4 error tables and medians')
    parser.add_argument('--unit', action='store_true', help='constructed unit tests only')
    parser.add_argument('--smoke', action='store_true', help='constructed end-to-end smoke')
    parser.add_argument('--formal', action='store_true', help='formal opening entry')
    parser.add_argument('--stage', default='STEP2B_ERRORS')
    parser.add_argument('--variant', default='base')
    parser.add_argument('--run-dir')
    parser.add_argument('--ledger')
    parser.add_argument('--record')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    target = None
    if args.smoke:
        target = Path(args.out) if args.out else (
            ROOT/'m1/runs'/(dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
                            + '_D4_ERRORS_SMOKE'))
        _json_print(smoke(target))
    if args.unit:
        report = unit_tests()
        payload = dict(status='PASS' if report.passed else 'FAIL', mode='CONSTRUCTED_UNIT',
                       tests=report.rows)
        if target is not None:
            written = write_table(target/'UNIT.json', payload)
            payload = dict(status=payload['status'], tests=len(report.rows),
                           failed=[row['name'] for row in report.rows if not row['ok']],
                           unit_json=written)
        _json_print(payload)
        if not report.passed:
            return 1
    if args.formal:
        need(args.run_dir and args.ledger and args.record,
             'Formal D4 needs --run-dir, --ledger and --record', 'F2')
        try:
            formal_entry(args)
        except ledger.OpeningFailure as exc:
            print('FORMAL_STOP %s %s %s' % (exc.category, exc, exc.details), file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
