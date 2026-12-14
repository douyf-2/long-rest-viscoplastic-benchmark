"""D6 (OPENING_CARD_V1 1.6): t*_ref and mask tables.

Rules are transcribed from the sealed text; every definition below cites its line:
  OPENING_CARD_V1_DRAFT.md:65,81 (step 1 reads and F3), :125 (F6), :205-213 (1.4 keys),
  :224-241 (1.5.3 TSTAR_REF), :243-252 (1.5.4 MASKS), :284 (D6 row), :392 (author Q15);
  MAIN_PREDICTIONS_V1.md:28-30 (t*, tau_slow, D), :50-52 (P-Q2.1/Q2.2);
  MAIN_PROTOCOL_V1_DRAFT.md:187,193-195 (zero denominators, tau, ranks);
  MAIN_SUPPLEMENT_S1_DRAFT.md:44-56 (tau_decay, S1 0.5 categories);
  MAIN_SUPPLEMENT_S2_DRAFT.md:67 (D strictly as P-Q2.1), :101-108 (D1b proxy);
  MAIN_SUPPLEMENT_S3_DRAFT.md:65,69,89 (P-S3.3 rests and band);
  generate_datasets.py:431-433 (local L0/L1/L2 are hierarchy L1/L2/L3).

t* is always a2_gates.tstar; nothing here re-implements it. Details the sealed text does
not fix are listed in README_D6.md as 实现约定 (待作者确认). Test truth is read only through
execution_stage3/opening/test_reader.py (D2). Formal mode stops before any dataset read while
the deferred contracts (C2/C4/C5) keep OPEN blocked.
"""
import sys
sys.dont_write_bytecode = True
import ast
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path

# Threads fixed before numpy is imported (OPENING_CARD_V1_DRAFT.md:33,311).
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[2]
ENTRY_FILES = ('execution_stage3/opening/tstar_masks.py',
               'execution_stage3/opening/test_reader.py')
# Every project module this program can load, full 64-digit SHA256 (OPENING_CARD:275,284).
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
                        raise RuntimeError('D6 invalid relative project import: '+str(p))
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
    """stdlib only, before any project package is imported (OPENING_CARD:275,284)."""
    source = Path(__file__).read_bytes()
    tree = ast.parse(source.decode('utf-8'), filename=str(Path(__file__)))

    def literal(name):
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name
                                                    for t in node.targets):
                return ast.literal_eval(node.value)
        raise RuntimeError('D6 missing '+name+' in its own source')

    pins, entries = literal('PINNED'), literal('ENTRY_FILES')
    closure_fn = next(n for n in tree.body
                      if isinstance(n, ast.FunctionDef) and n.name == 'project_closure')
    namespace = dict(ROOT=ROOT, ENTRY_FILES=entries, ast=ast)
    exec(compile(ast.Module(body=[closure_fn], type_ignores=[]), '<d6-preflight>', 'exec'),
         namespace)
    actual = namespace['project_closure']()
    for parent in ('execution_stage3/__init__.py', 'execution_stage3/opening/__init__.py'):
        if (ROOT/parent).is_file() and parent not in pins:
            raise RuntimeError('D6 unlisted parent package initializer: '+parent)
    # D2 loads most of its dependency graph through importlib.import_module, which static
    # analysis cannot see; the static set must be a subset of PINNED and audit_loaded()
    # proves the dynamically imported set afterwards.
    missing = sorted(actual-set(pins))
    if missing:
        raise RuntimeError('D6 statically imported project modules are not pinned: '+repr(missing))
    for required in ('execution_stage3/opening/test_reader.py',
                     'execution_stage3/opening/ledger.py',
                     'm1s/a2_gates.py'):
        if required not in pins:
            raise RuntimeError('D6 PINNED omits a required module: '+required)
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('D6 pinned file changed: '+name)
    return pins


PINNED = _preflight()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from execution_stage3.opening import test_reader as d2          # noqa: E402 (hash checked)
from execution_stage3.opening import d3_d4_common as d34       # noqa: E402 (hash checked)
from m1s import a2_gates                                        # noqa: E402 (hash checked)
from main_benchmark import g3_common as GD                      # noqa: E402 (inside D2 pins)

ledger, np = d2.ledger, d2.np
need, sha = ledger.need, ledger.sha
CARD = ledger.CARD


def audit_loaded(pins):
    """Every project module actually imported must appear in PINNED (OPENING_CARD:275,284)."""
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
    need(not extra, 'D6 loaded an unpinned project module', 'F4', modules=extra)
    return sorted(loaded)


LOADED_PROJECT_MODULES = audit_loaded(PINNED)

# --------------------------------------------------------------------------------------
# Sealed definitions
# --------------------------------------------------------------------------------------
UNDEFINED = '不可定义'
NO_DECAY = '数学未定义（无衰减模态）'
KIND_MATHEMATICAL, KIND_ACTUAL, KIND_FAILURE, KIND_NUMERICAL = (
    'mathematical', 'actual', 'failure', 'numerical')
BAND = (1e-7, 1e3)                      # S3:36-38,89 / P-S3.3 fixed band
NS = (4, 8, 16, 32, 64)                 # MAIN_PROTOCOL:70-72, OPENING_CARD:210
MODELS = ('GRU', 'RNO', 'e2')           # 1.4 model order (a), (c), (e2)
SEEDS = {'main': tuple(range(5)), 'S1': tuple(range(10, 15)),
         'F0': tuple(range(20, 25)), 'Fx': tuple(range(20, 25))}
# OPENING_CARD:236-241: the t* rows step 1 must lock.  'first' = rest 0, 'all' = every rest.
TSTAR_PATHS = (('main/axis_UT/11', 'first'), ('S1/new_prefix/00', 'first'),
               ('S2/axis/09', 'all'), ('S2/axis/10', 'all'),
               ('S2/axis/11', 'all'), ('S2/axis/12', 'all'))
MAIN_REST = ('main/axis_UT/11', 0)      # P-Q2.1 / P-Q2.2 / SUPP_TAU_INV / 0.8 (main)
S1_REST = ('S1/new_prefix/00', 0)       # S-Q2.1-decay / 0.8 (S1)
S2_REST = ('S2/axis/11', 0)             # S2-X3 / S2-D1b / 0.8 (F0) / S2-D1a .1t*, t*, 2t*
USES = {
    MAIN_REST: ['P-Q2.1', 'P-Q2.2', 'SUPP_TAU_INV', 'SUPP_GRU_DT 0.8 (main)'],
    S1_REST: ['S-Q2.1-decay', 'SUPP_GRU_DT 0.8 (S1)'],
    S2_REST: ['S2-X3', 'S2-D1b', 'SUPP_GRU_DT 0.8 (F0 GRU)', 'S2-D1a .1t*', 'S2-D1a t*',
              'S2-D1a 2t*'],
}
PS33_USES = ['P-S3.3']
# OPENING_CARD:210, 0.4 rules 1-2 (author Q1): truth variant feeding t* per mask variant.
# A model-side variant keeps the base (use-level) truth; only truth variants move t*.
TRUTH_VARIANT = {'base': 'base', 'T_L3': 'T_L3', 'T_tight': 'T_tight', 'JOINT': 'JOINT',
                 'M_rno025': 'base', 'M_e2refine': 'base', 'M_e2tight': 'base',
                 'M_bhalf': 'base', 'M_btight': 'base', 'M_d3_025': 'base',
                 'M_d3_0125': 'base'}
# OPENING_CARD:0.4 rules 1-2 and 1.5.1: model-side variant selects a replayed spectrum table.
# B has no spectral table (no Jacobian) and D3 is excluded from P-Q2.1/S1/S2-X3
# (OPENING_CARD:220), so those four variants reuse the base spectrum and base t* unchanged.
SPECTRA_VARIANT = {'base': 'base', 'T_L3': 'base', 'T_tight': 'base',
                   'M_rno025': 'M_rno025', 'M_e2refine': 'M_e2refine',
                   'M_e2tight': 'M_e2tight', 'M_bhalf': 'base', 'M_btight': 'base',
                   'M_d3_025': 'base', 'M_d3_0125': 'base', 'JOINT': 'JOINT'}
VARIANT_ORDER = ('base', 'T_L3', 'T_tight', 'M_rno025', 'M_e2refine', 'M_e2tight',
                 'M_bhalf', 'M_btight', 'M_d3_025', 'M_d3_0125', 'JOINT')
SECTION_FIELDS = {
    'PQ21': ('family', 'model', 'N', 'seed', 'variant', 'tau_slow', 't_star_ref', 'D',
             'D_rank', 'spectral_valid', 'missing_kind', 'reason'),
    'PQ22': ('family', 'model', 'N', 'seed', 'variant', 'tau_decay', 't_star_ref', 'ratio',
             'group', 'spectral_valid', 'missing_kind', 'reason'),
    'S1': ('family', 'model', 'N', 'seed', 'variant', 'tau_decay', 't_star_ref', 'D_decay',
           'category', 'D_decay_rank', 'spectral_valid', 'missing_kind', 'reason'),
    'S2X3': ('family', 'model', 'N', 'seed', 'variant', 'tau_slow', 'D', 'D_decay',
             'growth_modes', 'neutral_modes', 'spectral_valid', 'missing_kind', 'reason'),
    'D1b': ('family', 'model', 'N', 'seed', 'variant', 'tau_decay', 't_star_ref', 'q_tau',
            'group', 'E_0p1', 'E_1', 'log_tail', 'atomic', 'passed', 'failure', 'reason'),
    'PS33': ('path_key', 'rest_ordinal', 'variant', 't_star_ref', 'positive_finite',
             'covered', 'no_active_recovery'),
}
SOURCE = {
    'tstar': 'MAIN_PREDICTIONS_V1.md:28; OPENING_CARD_V1_DRAFT.md:229-231,284',
    'masks': 'OPENING_CARD_V1_DRAFT.md:243-252,284',
    'D': 'MAIN_PREDICTIONS_V1.md:29-30; MAIN_PROTOCOL_V1_DRAFT.md:193-195',
    'ranks': 'MAIN_PREDICTIONS_V1.md:29; MAIN_PROTOCOL_V1_DRAFT.md:193-195',
    'groups': 'MAIN_PREDICTIONS_V1.md:51; OPENING_CARD_V1_DRAFT.md:248',
    'd1b': 'MAIN_SUPPLEMENT_S2_DRAFT.md:101-108',
    'ps33': 'MAIN_SUPPLEMENT_S3_DRAFT.md:36-38,65,69,89',
    'f6': 'OPENING_CARD_V1_DRAFT.md:125,392 (author Q15: identical means bitwise identical)',
}


# --------------------------------------------------------------------------------------
# Small shared helpers
# --------------------------------------------------------------------------------------
def number(value):
    """Decode a 1.4 scalar: {'value','hex'}, float, 'inf', or an undefined marker -> None."""
    if isinstance(value, dict):
        if 'hex' in value:
            text = value['hex']
            return float(text) if text in ('inf', '-inf') else float.fromhex(text)
        value = value.get('value')
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if not math.isnan(float(value)) else None
    return math.inf if value == 'inf' else None


def finite_positive(value):
    decoded = number(value)
    return decoded if decoded is not None and math.isfinite(decoded) and decoded > 0 else None


def bitwise_same(first, second):
    """Author Q15: '一致性' means identical float64 bits, not a tolerance."""
    return float(first).hex() == float(second).hex()


def tstar_of(y0):
    """t* strictly through a2_gates.tstar (MAIN_PREDICTIONS:28); never reimplemented."""
    need(isinstance(y0, float) and math.isfinite(y0) and y0 >= 0,
         'y0 outside the a2_gates.tstar domain', 'F4', y0=y0)
    return float(a2_gates.tstar(y0))


def rank(values):
    """Average rank; +inf ties take the maximum rank (MAIN_PROTOCOL:193-195, PREDICTIONS:29)."""
    need(all(v is not None and not math.isnan(v) for v in values), 'Invalid rank input', 'F4')
    out = [0.0]*len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        value = float(len(values)) if values[order[i]] == math.inf else (i+1+j)/2
        for k in range(i, j):
            out[order[k]] = value
        i = j
    return out


# --------------------------------------------------------------------------------------
# 1.5.3 TSTAR_REF
# --------------------------------------------------------------------------------------
CSV_COLUMNS = ('card', 'output_index', 't', 'UT', 'y_L0', 'y_L1', 'y_L2',
               'tstar_L0', 'tstar_L1', 'tstar_L2')


def read_y0_csv(raw):
    """Y0_TSTAR.csv, utf-8-sig because csv_write wrote a BOM (OPENING_CARD:241).

    The generator writes the a2_gates.refinement `starts` rows (generate_datasets.py:427,505);
    those rows carry no path_key/relative_path/rest_ordinal column, so identity and rest order
    are supplied here from the locked path key and the ascending output_index (README 约定 2).
    """
    need(isinstance(raw, (bytes, bytearray)), 'CSV bytes required', 'F4')
    text = raw.decode('utf-8-sig')
    rows = list(csv.DictReader(io.StringIO(text)))
    need(bool(rows), 'Y0_TSTAR.csv has no data rows', 'F3')
    missing = [c for c in CSV_COLUMNS if c not in rows[0]]
    need(not missing, 'Y0_TSTAR.csv is missing a required column', 'F3', missing=missing)
    parsed = []
    for row in rows:
        item = dict(row)
        for column in ('output_index',):
            item[column] = int(row[column])
        for column in ('t', 'UT', 'y_L0', 'y_L1', 'y_L2', 'tstar_L0', 'tstar_L1', 'tstar_L2'):
            text_value = row[column]
            try:
                item[column] = float(text_value)
            except ValueError as exc:
                raise ledger.OpeningFailure('F3', 'Y0_TSTAR.csv holds a non-numeric value',
                                            column=column, value=text_value) from exc
        parsed.append(item)
    parsed.sort(key=lambda item: item['output_index'])
    indices = [item['output_index'] for item in parsed]
    need(len(set(indices)) == len(indices), 'Y0_TSTAR.csv repeats an output_index', 'F3')
    return parsed


def select_rests(rows, mode, indices):
    """1.5.3 row selection (D6 V2): D2 chooses the rows, D6 cross-checks them against the CSV.

    `indices` are the output_index values D2 tstar_state returned: for main/S1 the first rest
    by the generator definition (MANIFEST y0_designated_starts ordinal 0, D2 V2), for the four
    U3 paths every CSV rest.  D6 no longer picks the first rest itself (V1 required the whole
    CSV to have one row, which stops on any real multi-rest file).
    """
    need(mode in ('first', 'all'), 'Unknown rest selection mode', 'F4', mode=mode)
    by_index = {item['output_index']: item for item in rows}
    need(len(indices) == len(set(indices)) and all(i in by_index for i in indices),
         'D2 selected a rest absent from Y0_TSTAR.csv', 'F3', indices=list(indices))
    if mode == 'first':
        need(len(indices) == 1, 'D2 did not return exactly one first rest', 'F3',
             indices=list(indices))
    else:
        need(list(indices) == [item['output_index'] for item in rows],
             'D2 did not return every rest of a U3 path', 'F3', indices=list(indices))
    return [by_index[i] for i in indices]


def _events_time(events_raw):
    """Card-output t from EVENTS.json (output_hex) for the F3 node-table check (0.3 step 1)."""
    payload = ledger.strict_json(events_raw)
    need(isinstance(payload, dict) and 'output_hex' in payload, 'EVENTS.json shape', 'F3')
    time_hex = payload['output_hex'].get('t')
    need(isinstance(time_hex, list) and bool(time_hex), 'EVENTS.json lacks output_hex.t', 'F3')
    return np.array([float.fromhex(x) for x in time_hex], dtype=np.float64)


def relative_for(path_key):
    """1.4: path_key is the TEST_LOCK key; the dataset relative path prefixes the material.

    All 1.5.3 rows are M1 paths, whose relative_path is 'M1/' + key (TEST_LOCK rows carry both;
    build_tstar_ref verifies the pair against the locked catalog row).
    """
    return 'M1/'+path_key


def build_tstar_ref(source, entries):
    """Rows of TSTAR_REF.json (OPENING_CARD:229-234).

    `source` must expose D2's STEP1 interface: read_metadata(relative, name, purpose=...)
    and tstar_state(relative, output_indices=..., purpose=...).  D2 keys its catalog by
    relative_path (test_reader.py:130-143), so the locked row is looked up that way and its
    TEST_LOCK key is checked against path_key.  Only the selected rest rows and the p, q^vp
    columns leave it.  Any mismatch is F6 and no table is written.
    """
    purpose = d2.STAGE_PURPOSE['STEP1_TSTAR_MASKS']
    rows, failures = [], []
    for path_key, mode in entries:
        relative = relative_for(path_key)
        test_row = source.catalog.tests.get(relative)
        need(test_row is not None, 'Not a locked test path', 'F10', path=relative,
             path_key=path_key)
        if 'key' in test_row:
            need(test_row['key'] == path_key, 'Locked TEST_LOCK key mismatch', 'F3',
                 path=relative, path_key=path_key, locked_key=test_row['key'])
        csv_rows = read_y0_csv(source.read_metadata(relative, 'Y0_TSTAR.csv', purpose=purpose))
        events_time = _events_time(source.read_metadata(relative, 'EVENTS.json', purpose=purpose))
        try:
            # D6 V2: no output_indices; D2 selects the 1.5.3 rows (first rest from MANIFEST).
            state = source.tstar_state(relative, purpose=purpose)
        except ledger.OpeningFailure:
            raise
        except Exception as exc:                       # noqa: BLE001 - defect must be named
            raise ledger.OpeningFailure(
                'F4', 'D2 tstar_state unusable on the locked CSV: '+type(exc).__name__,
                path=relative,
                detail=str(exc),
                finding='non-OpeningFailure from D2 tstar_state (D2 V2 no longer reads '
                        'a rest_ordinal column)',
                pending='README_D6.md 约定 1') from exc
        indices = [int(i) for i in state['output_indices']]
        selected = select_rests(csv_rows, mode, indices)
        truth_time = np.asarray(state['t'], dtype=np.float64)
        need(truth_time.shape == events_time.shape
             and truth_time.tobytes() == events_time.tobytes(),
             'Card node table, EVENTS.json and truth.npz t differ', 'F3', path=relative)
        for position, item in enumerate(selected):
            rest_ordinal = position
            index = item['output_index']
            need(index < truth_time.size, 'Rest index outside the truth grid', 'F3', path=relative)
            need(bitwise_same(item['t'], float(truth_time[index])),
                 'Y0_TSTAR.csv t differs from truth.npz t', 'F3', path=relative,
                 output_index=index)
            right_l2 = np.asarray(state['right_L2'][position], dtype=np.float64)
            y0_l2 = float(right_l2[0]-right_l2[1])
            try:
                recomputed = tstar_of(y0_l2)
            except (ValueError, ledger.OpeningFailure) as exc:
                failures.append(dict(path_key=path_key, rest_ordinal=rest_ordinal,
                                     output_index=index, reason='y0 不在 t* 定义域：'+str(exc)))
                continue
            row = dict(path_key=path_key, relative_path=relative,
                       rest_ordinal=rest_ordinal, output_index=index,
                       t=float(item['t']), UT=float(item['UT']),
                       tstar_ref=float(item['tstar_L1']),
                       y0_L2=y0_l2, tstar_recomputed=recomputed,
                       bitwise_equal=bitwise_same(item['tstar_L1'], recomputed),
                       variants={}, uses=list(USES.get((path_key, rest_ordinal), PS33_USES)),
                       y0_tstar_sha256=test_row['files_sha256']['Y0_TSTAR.csv'],
                       truth_npz_sha256=test_row['files_sha256']['truth.npz'])
            for name, key in (('T_L3', 'right_L3'), ('T_tight', 'tight_right_L2'),
                              ('JOINT', 'tight_right_L3')):
                columns = np.asarray(state[key][position], dtype=np.float64)
                y0 = float(columns[0]-columns[1])
                row['variants'][name] = dict(y0=y0, tstar=tstar_of(y0))
            if not row['bitwise_equal']:
                failures.append(dict(path_key=path_key, rest_ordinal=rest_ordinal,
                                     output_index=index,
                                     tstar_ref=float(item['tstar_L1']).hex(),
                                     tstar_recomputed=recomputed.hex()))
            rows.append(row)
    need(not failures, 't*_ref does not reproduce bitwise; F6 stop, no table written', 'F6',
         failures=failures)
    table = dict(schema='OPENING_TSTAR_REF_V1', card=dict(CARD), rule=dict(SOURCE),
                 rows=rows, row_count=len(rows))
    return table


def tstar_index(table):
    """{(path_key, rest_ordinal): row}; accepts the written payload or an existing index."""
    if isinstance(table, dict) and 'rows' in table:
        return {(row['path_key'], row['rest_ordinal']): row for row in table['rows']}
    return table


def tstar_ref(table, path_key, rest_ordinal, variant='base'):
    """Reader function required by 1.5.3; base reads tstar_L1, variants read their own state."""
    row = tstar_index(table).get((path_key, rest_ordinal))
    need(row is not None, 'No locked t* row', 'F4', path_key=path_key,
         rest_ordinal=rest_ordinal)
    if variant == 'base':
        return row['tstar_ref']
    need(variant in row['variants'], 'Unknown t* variant', 'F4', variant=variant)
    return row['variants'][variant]['tstar']


# --------------------------------------------------------------------------------------
# Spectra (OPENING_CARD 1.5.1)
# --------------------------------------------------------------------------------------
SPECTRA_FILE = 'SPECTRA_%s.json'
SPECTRA_VARIANT_FILE = 'SPECTRA_%s__%s.json'


# main_spectrum.py:69 status vocabulary: IMPL_FAIL, SPEC_FAIL, OK.
SPECTRUM_STATUSES = ('OK', '实现失败', '求谱失败')


def plain(value):
    """Astra M4: decode a 1.4 {'value','hex'} scalar to a float so the write encodes it once.

    Undefined markers (Chinese strings) and plain numbers are returned unchanged.
    """
    if isinstance(value, dict) and 'hex' in value:
        return number(value)
    return value


def spectra_record(model, record):
    """Formal decay summary of one unit: GRU label '0.5', RNO/e2 'formal' (OPENING_CARD:218).

    Astra M2: a status outside main_spectrum.py:69 is a program defect upstream and stops F4;
    it is never mapped to a valid row or to a missing_kind.
    """
    need(isinstance(record, dict), 'Spectrum record missing', 'F3', model=model)
    if model == 'GRU':
        per_dt = record.get('per_dt')
        need(isinstance(per_dt, list) and per_dt, 'GRU spectrum lacks per_dt', 'F3')
        chosen = [item for item in per_dt if item.get('label') == '0.5']
        need(len(chosen) == 1, 'GRU spectrum lacks the 0.5 label', 'F3', labels=[
            item.get('label') for item in per_dt])
        spec = chosen[0]
    else:
        spec = record.get('formal')
        need(isinstance(spec, dict), 'RNO/e2 spectrum lacks formal', 'F3', model=model)
    need(spec.get('status') in SPECTRUM_STATUSES,
         'Spectrum status outside main_spectrum.py:69 vocabulary', 'F4', model=model,
         status=spec.get('status'))
    counts = spec.get('counts') or {}
    return dict(status=spec.get('status'), tau_slow=plain(spec.get('tau_slow')),
                tau_decay=plain(spec.get('tau_decay')), decay=counts.get('decay'),
                neutral=counts.get('neutral'), growth=counts.get('growth'),
                near_neutral=counts.get('near_neutral'))


def load_spectra(path):
    """{family: {(model, N, seed): summary}} from one SPECTRA table (OPENING_CARD:217).

    D3 units live in SPECTRA_D3.json and are explicitly outside P-Q2.1/S1/S2-X3
    (OPENING_CARD:220, S3 0.3); if one is present anyway it is counted and ignored, never
    silently mixed into these sections.
    """
    raw = Path(path).read_bytes()
    payload = ledger.strict_json(raw)
    need(isinstance(payload.get('units'), list) and (payload['units'] or payload.get('absent')),
         'SPECTRA units missing', 'F3', path=str(path))    # empty only if every unit is absent
    units, ignored = {}, 0
    for unit in payload['units']:
        if unit.get('model') == 'D3':
            ignored += 1
            continue
        need(unit.get('model') in MODELS, 'Unknown spectrum model', 'F3', unit=unit.get('model'))
        key = (unit['model'], unit['N'], unit['seed'])
        need(key not in units, 'Duplicate spectral unit', 'F3', key=key)
        units[key] = spectra_record(unit['model'], unit['record'])
    return dict(payload=payload, units=units, sha256=sha(raw), ignored_d3_units=ignored)


# --------------------------------------------------------------------------------------
# 1.5.4 MASKS
# --------------------------------------------------------------------------------------
def d_value(tau_slow, t_star):
    """D = |log10(tau_slow / t*_ref)| (MAIN_PREDICTIONS:30) with the sealed edge rules.

    tau_slow = +inf is P-Q2.1's explicit state (PREDICTIONS:29) and gives D = +inf with the
    maximum-rank tie rule.  tau_slow = 0, a non-positive t*, or a missing spectrum are
    registered as mathematical missing (MAIN_PROTOCOL:187, S2:67), never patched to +inf.
    """
    tau = number(tau_slow)
    star = number(t_star)
    if tau is None:
        return dict(D=UNDEFINED, valid=False, kind=KIND_MATHEMATICAL,
                    reason='τ_slow 不可定义：无可用谱')
    # Astra B2: t* is checked before the +inf branch, so inf/0 and inf/inf are registered as
    # undefined (MAIN_PROTOCOL:193), not D=+inf.
    if star is None or not math.isfinite(star) or star <= 0:
        return dict(D=UNDEFINED, valid=False, kind=KIND_MATHEMATICAL,
                    reason='t*_ref 非正有限：比值与对数未定义')
    if tau == math.inf:
        return dict(D=math.inf, valid=True, kind=None, reason='')
    if not math.isfinite(tau) or tau <= 0:
        return dict(D=UNDEFINED, valid=False, kind=KIND_MATHEMATICAL,
                    reason='τ_slow 非正有限：比值与对数未定义，不置 +∞')
    return dict(D=abs(math.log10(tau/star)), valid=True, kind=None, reason='')


def group_of(tau, t_star):
    """P-Q2.2 groups with strict thresholds (PREDICTIONS:51; OPENING_CARD:248)."""
    value, star = number(tau), number(t_star)
    if value is None or star is None or not math.isfinite(value) or not math.isfinite(star):
        return 'undefined'
    if value <= 0 or star <= 0:
        return 'undefined'
    ratio = value/star
    if ratio > 10:
        return 'slow'
    if ratio < .1:
        return 'fast'
    return 'middle'


def s1_category(summary, t_star):
    """S1 0.5 table rows: 纳入 / 无衰减 / 数学缺失 / 实际失败 (MAIN_SUPPLEMENT_S1:52-58)."""
    if summary is None:
        return '不完整'
    status = summary.get('status')
    need(status in SPECTRUM_STATUSES, 'Spectrum status outside main_spectrum.py:69 vocabulary',
         'F4', status=status)
    if status in ('实现失败', '求谱失败'):
        return '实际失败'
    decay = summary.get('tau_decay')
    if isinstance(decay, str):
        return '无衰减' if decay == NO_DECAY else '数学缺失'
    value = number(decay)
    star = number(t_star)
    if value is None or star is None or not math.isfinite(value) or not math.isfinite(star):
        return '数学缺失'
    if value <= 0 or star <= 0:
        return '数学缺失'
    return '纳入'


def missing_kind_of(summary):
    """Spectrum status -> D9's source flag (decide_main.py:168-183, decide_supp.py:179-198)."""
    if summary is None:
        return KIND_MATHEMATICAL
    status = summary.get('status')
    need(status in SPECTRUM_STATUSES, 'Spectrum status outside main_spectrum.py:69 vocabulary',
         'F4', status=status)
    if status == '实现失败':
        return KIND_ACTUAL
    if status == '求谱失败':
        return KIND_FAILURE
    return None


def spectrum_flag(summary, outcome):
    """A failed spectrum keeps its own source flag; a defined spectrum follows D's rule."""
    status = None if summary is None else summary.get('status')
    if status not in (None, 'OK'):
        return missing_kind_of(summary), '谱状态：%s' % status
    return outcome['kind'], outcome['reason']


def unit_spectra(spectra, family, model, n, seed):
    return spectra.get(family, {}).get((model, n, seed))


def _sections_for(tstar, spectra, *, variant, truth_variant):
    """All 1.5.4 sections for one variant.  Only spectra, t* and written rules enter."""
    family_main_star = tstar_ref(tstar, MAIN_REST[0], MAIN_REST[1], truth_variant)
    family_s1_star = tstar_ref(tstar, S1_REST[0], S1_REST[1], truth_variant)
    family_s2_star = tstar_ref(tstar, S2_REST[0], S2_REST[1], truth_variant)
    missing = []

    family_star = {'main': family_main_star, 'S1': family_s1_star,
                   'F0': family_s2_star, 'Fx': family_s2_star}

    # ---- PQ21 (75 rows: main GRU/RNO/e2 x 5 N x seeds 0-4) -------------------------------
    pq21 = []
    for model in MODELS:
        for n in NS:
            for seed in SEEDS['main']:
                summary = unit_spectra(spectra, 'main', model, n, seed)
                row = dict(family='main', model=model, N=n, seed=seed, variant=variant)
                if summary is None:
                    missing.append(dict(section='PQ21', family='main', model=model, N=n,
                                        seed=seed, reason='缺谱单元'))
                    continue
                star_value = family_main_star
                outcome = d_value(summary.get('tau_slow'), star_value)
                kind, reason = spectrum_flag(summary, outcome)
                row.update(tau_slow=summary.get('tau_slow'), t_star_ref=star_value,
                           D=outcome['D'], D_rank=None,
                           spectral_valid=outcome['valid'],
                           missing_kind=kind, reason=reason)
                pq21.append(row)
    ranks = rank([row['D'] for row in pq21 if row['spectral_valid']])
    position = 0
    for row in pq21:
        if row['spectral_valid']:
            row['D_rank'] = ranks[position]
            position += 1

    # ---- PQ22 (75 rows, decay subspace) -------------------------------------------------
    pq22 = []
    for model in MODELS:
        for n in NS:
            for seed in SEEDS['main']:
                summary = unit_spectra(spectra, 'main', model, n, seed)
                row = dict(family='main', model=model, N=n, seed=seed, variant=variant)
                if summary is None:
                    missing.append(dict(section='PQ22', family='main', model=model, N=n,
                                        seed=seed, reason='缺谱单元'))
                    continue
                star_value = family_main_star
                decay = summary.get('tau_decay')
                group = group_of(decay, star_value)
                valid, kind, reason = True, None, ''
                if summary.get('status') != 'OK':
                    valid, kind = False, missing_kind_of(summary)
                    reason = '谱状态：%s' % summary.get('status')
                elif isinstance(decay, str) or number(decay) is None:
                    valid, kind, reason = False, KIND_MATHEMATICAL, '无衰减子谱：τ_decay 数学未定义'
                elif group == 'undefined':
                    valid, kind, reason = False, KIND_MATHEMATICAL, 'τ_decay 或 t* 非正有限'
                ratio = (number(decay)/number(star_value)
                         if number(decay) is not None and number(star_value) is not None else
                         UNDEFINED)
                row.update(tau_decay=decay, t_star_ref=star_value, ratio=ratio, group=group,
                           spectral_valid=valid, missing_kind=kind, reason=reason)
                pq22.append(row)

    # ---- S1 (75 rows, family S1, seeds 10-14) -------------------------------------------
    s1_rows = []
    for model in MODELS:
        for n in NS:
            for seed in SEEDS['S1']:
                summary = unit_spectra(spectra, 'S1', model, n, seed)
                row = dict(family='S1', model=model, N=n, seed=seed, variant=variant)
                if summary is None:
                    missing.append(dict(section='S1', family='S1', model=model, N=n, seed=seed,
                                        reason='缺谱单元'))
                    continue
                category = s1_category(summary, family_s1_star)
                valid = category == '纳入'
                if valid:
                    d_decay = abs(math.log10(number(summary['tau_decay'])/family_s1_star))
                    kind, reason = None, ''
                else:
                    d_decay = UNDEFINED
                    kind = (KIND_MATHEMATICAL if category in ('无衰减', '数学缺失')
                            else missing_kind_of(summary) or KIND_MATHEMATICAL)
                    reason = 'S1 0.5 类别：'+category
                row.update(tau_decay=summary.get('tau_decay'), t_star_ref=family_s1_star,
                           D_decay=d_decay, category=category, D_decay_rank=None,
                           spectral_valid=valid, missing_kind=kind, reason=reason)
                s1_rows.append(row)
    ranks = rank([row['D_decay'] for row in s1_rows if row['spectral_valid']])
    position = 0
    for row in s1_rows:
        if row['spectral_valid']:
            row['D_decay_rank'] = ranks[position]
            position += 1

    # ---- S2X3 and D1b (150 rows each: family F0, Fx x 3 models x 5 N x seeds 20-24) ------
    s2x3, d1b = [], []
    for family in ('F0', 'Fx'):
        star_value = family_star[family]
        for model in MODELS:
            for n in NS:
                for seed in SEEDS[family]:
                    summary = unit_spectra(spectra, family, model, n, seed)
                    if summary is None:
                        missing.append(dict(section='S2X3', family=family, model=model, N=n,
                                            seed=seed, reason='缺谱单元'))
                        missing.append(dict(section='D1b', family=family, model=model, N=n,
                                            seed=seed, reason='缺谱单元'))
                        continue
                    outcome = d_value(summary.get('tau_slow'), star_value)
                    kind, reason = spectrum_flag(summary, outcome)
                    s2x3.append(dict(
                        family=family, model=model, N=n, seed=seed, variant=variant,
                        tau_slow=summary.get('tau_slow'), D=outcome['D'],
                        D_decay=decay_d(summary.get('tau_decay'), star_value),
                        growth_modes=summary.get('growth'),
                        neutral_modes=summary.get('neutral'),
                        spectral_valid=outcome['valid'], missing_kind=kind,
                        reason=reason))
                    d1b.append(d1b_row(family, model, n, seed, variant, summary, star_value))

    sections = dict(PQ21=pq21, PQ22=pq22, S1=s1_rows, S2X3=s2x3, D1b=d1b,
                    PS33=ps33_rows(tstar, truth_variant))
    return sections, missing


def decay_d(tau_decay, t_star):
    """Descriptive D_decay = |log10(tau_decay/t*)| for the decay subspace (S2:67)."""
    value, star = number(tau_decay), number(t_star)
    if value is None or star is None or not math.isfinite(value) or not math.isfinite(star):
        return UNDEFINED
    if value <= 0 or star <= 0:
        return UNDEFINED
    return abs(math.log10(value/star))


def d1b_atom(name, lhs, relation, rhs):
    """Signed comparison, same convention as d8_d9_common.atom (margin > 0 on the true side)."""
    result = {'>': lhs > rhs, '<': lhs < rhs}[relation]
    margin = lhs-rhs if relation == '>' else rhs-lhs
    return dict(name=name, value=lhs, threshold=rhs, relation=relation, margin=margin,
                result=bool(result))


def all3(values):
    return False if False in values else None if None in values else True


def d1b_row(family, model, n, seed, variant, summary, t_star):
    """S2-D1b proxy values (MAIN_SUPPLEMENT_S2:101-108); D9 recomputes from tau/t*.

    Astra M3 fix: every inequality of the S2:105-106 table is computed, not written as true.
    The tail ratio m(2)/m(1) is checked through log(m(2)/m(1)) = -1/q (S2:108); its lower
    bound 0 in the fast group follows from q > 0 (log is finite), as in D9 d1b_proxy.  The
    atom set matches decide_supp.d1b_proxy, plus the two constant bounds of S2:105-106.
    """
    row = dict(family=family, model=model, N=n, seed=seed, variant=variant,
               tau_decay=summary.get('tau_decay'), t_star_ref=t_star, q_tau=UNDEFINED,
               group='undefined', E_0p1=UNDEFINED, E_1=UNDEFINED, log_tail=UNDEFINED,
               atomic=[], passed=None, failure=False, reason='')
    decay = number(summary.get('tau_decay'))
    star = number(t_star)
    if summary.get('status') != 'OK':
        row.update(failure=True, reason='谱状态：%s' % summary.get('status'))
        return row
    if decay is None or star is None or not math.isfinite(decay) or not math.isfinite(star) \
            or decay <= 0 or star <= 0:
        row.update(reason='有限正尺度条件不成立：qτ 未定义')
        return row
    try:
        q = decay/star
    except (OverflowError, ZeroDivisionError):
        q = None
    if q is None or not math.isfinite(q) or q == 0:
        row.update(failure=True, reason='比值上溢/下溢，不裁剪')
        return row
    nu = 1/(1-.3)                      # S2:101 g(x)=(1-x)_+^nu with nu=1/(1-.3)
    log_01, log_1 = -.1/q, -1/q
    e_01 = math.exp(log_01)-.9**nu
    e_1 = math.exp(log_1)
    group = group_of(decay, star)
    atomic = []
    if group == 'slow':
        # E(.1)-[exp(-.01)-.9^nu] = exp(-.1/q)-exp(-.01), computed through expm1.
        atomic = [d1b_atom('E(.1)-[exp(-.01)-.9^nu]>0',
                           math.exp(-.01)*math.expm1(log_01+.01), '>', 0.),
                  d1b_atom('exp(-.01)-.9^nu>0', math.exp(-.01)-.9**nu, '>', 0.),
                  d1b_atom('log E(1)>-.1', log_1, '>', -.1),
                  d1b_atom('log tail>-.1', log_1, '>', -.1),
                  d1b_atom('log tail<0', log_1, '<', 0.)]
    elif group == 'fast':
        atomic = [d1b_atom('E(.1)-[exp(-1)-.9^nu]<0',
                           math.exp(-1)*math.expm1(log_01+1), '<', 0.),
                  d1b_atom('exp(-1)-.9^nu<0', math.exp(-1)-.9**nu, '<', 0.),
                  d1b_atom('q>0 implies E(1)>0', q, '>', 0.),
                  d1b_atom('log E(1)<-10', log_1, '<', -10.),
                  d1b_atom('q>0 implies tail>0', q, '>', 0.),
                  d1b_atom('log tail<-10', log_1, '<', -10.)]
    row.update(q_tau=q, group=group, E_0p1=e_01, E_1=e_1, log_tail=log_1, atomic=atomic,
               passed=all3([a['result'] for a in atomic]) if atomic else None)
    return row


def ps33_rows(tstar, variant):
    """P-S3.3: every rest of the four U3 paths, use-level t* (OPENING_CARD:240,252)."""
    rows = []
    index = tstar_index(tstar)
    for path_key in ('S2/axis/09', 'S2/axis/10', 'S2/axis/11', 'S2/axis/12'):
        rests = sorted(rest for (key, rest) in index if key == path_key)
        need(rests == list(range(len(rests))) and bool(rests),
             'P-S3.3 rests are not contiguous from 0', 'F3', path=path_key)
        for rest in rests:
            value = tstar_ref(tstar, path_key, rest, variant)
            decoded = number(value)
            positive = decoded is not None and math.isfinite(decoded) and decoded > 0
            rows.append(dict(path_key=path_key, rest_ordinal=rest, variant=variant,
                             t_star_ref=value, positive_finite=positive,
                             covered=bool(positive and BAND[0] <= decoded <= BAND[1]),
                             no_active_recovery=decoded == 0))
    return rows


def masks_table(tstar_payload, spectra, *, tstar_sha256):
    """MASKS.json payload: one section set per variant (OPENING_CARD:243-252).

    `spectra` maps the locked spectral variant name ('base', 'M_rno025', 'M_e2refine',
    'M_e2tight', 'JOINT') to {family: {(model, N, seed): summary}} (0.4 rules 1-2).
    """
    index = tstar_index(tstar_payload)
    variants, missing = {}, []
    for variant in VARIANT_ORDER:
        spectral_variant = SPECTRA_VARIANT[variant]
        need(spectral_variant in spectra, 'Locked spectrum table missing for variant', 'F2',
             variant=variant, spectra_variant=spectral_variant)
        sections, absent = _sections_for(index, spectra[spectral_variant], variant=variant,
                                         truth_variant=TRUTH_VARIANT[variant])
        for item in absent:
            missing.append(dict(item, variant=variant))
        counts = {name: len(value) for name, value in sections.items()}
        counts['valid'] = {name: sum(1 for row in value
                                     if row.get('spectral_valid') is True)
                           for name, value in sections.items()
                           if name in ('PQ21', 'PQ22', 'S1', 'S2X3')}
        counts['PS33_positive_finite'] = sum(1 for row in sections['PS33']
                                             if row['positive_finite'])
        counts['PS33_covered'] = sum(1 for row in sections['PS33'] if row['covered'])
        counts['PS33_zero'] = sum(1 for row in sections['PS33'] if row['no_active_recovery'])
        sections['counts'] = counts
        sections['spectra_variant'] = spectral_variant
        sections['truth_variant'] = TRUTH_VARIANT[variant]
        variants[variant] = sections
    return dict(schema='OPENING_MASKS_V1', card=dict(CARD), rule=dict(SOURCE),
                tstar_ref_sha256=tstar_sha256, variant_order=list(VARIANT_ORDER),
                variants=variants, missing_units=missing)


# Models each spectral variant recomputes (OPENING_CARD:101-102,340).  0e tables hold only these
# rows (author decision 2026-11-09, plan A; README_D5 约定 3); D6 merges the rest by model class.
RECOMPUTED_MODELS = {'M_rno025': ('RNO',), 'M_e2refine': ('e2',), 'M_e2tight': ('e2',),
                     'JOINT': ('e2',)}


def merge_variant_spectra(tables):
    """{variant: {family: {(model, N, seed): summary}}} for masks_table (OPENING_CARD:101).

    `tables` holds load_spectra results.  Rows are chosen by model class, never key by key: a
    recomputed model comes only from its variant table, so a unit missing there stays missing
    (README_D6 约定 11) and never falls back to the base row.  JOINT RNO is the M_rno025 table.
    A variant table holding any other model is a D5 defect against 1.5.1, F4 (OPENING_CARD:123).
    """
    need(set(tables) == {'base', *RECOMPUTED_MODELS}, 'Spectrum table set incomplete', 'F2',
         variants=sorted(tables))
    families = tuple(tables['base'])
    merged = {'base': {family: dict(tables['base'][family]['units']) for family in families}}
    for variant, recomputed in RECOMPUTED_MODELS.items():
        merged[variant] = {}
        for family in families:
            loaded = tables[variant][family]
            stray = sorted({key[0] for key in loaded['units']}-set(recomputed))
            need(not stray and not loaded['ignored_d3_units'],
                 'Variant table holds a model the variant does not recompute', 'F4',
                 variant=variant, family=family, stray=stray,
                 d3_units=loaded['ignored_d3_units'])
            units = {}
            for model in MODELS:
                if model in recomputed:
                    source = loaded
                elif variant == 'JOINT' and model == 'RNO':
                    source = tables['M_rno025'][family]
                else:
                    source = tables['base'][family]
                units.update({key: value for key, value in source['units'].items()
                              if key[0] == model})
            merged[variant][family] = units
    return merged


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
STATE_COLUMNS = 9


def _state_row(h, p, qvp, k1=0.0, evp=0.0, kappa=0.0, eps=0.0, rest=0.0, extra=0.0):
    return [h, p, qvp, k1, evp, kappa, eps, rest, extra]


def _truth_payload(times, y0_values, y0_l3=None, y0_tight=None, y0_joint=None):
    """Constructed truth arrays; column 1 is p and column 2 is q^vp, as the real files."""
    n = len(times)
    payload = {key: np.tile(np.array([0.0]*STATE_COLUMNS), (n, 1)).astype(np.float64)
               for key in ('right_L2', 'right_L3', 'tight_right_L2', 'tight_right_L3')}
    for position, y0 in enumerate(y0_values):
        payload['right_L2'][position, 1] = 1.0+y0
        payload['right_L2'][position, 2] = 1.0
        payload['right_L3'][position, 1] = 1.0+(y0 if y0_l3 is None else y0_l3[position])
        payload['right_L3'][position, 2] = 1.0
        tight = y0 if y0_tight is None else y0_tight[position]
        payload['tight_right_L2'][position, 1] = 1.0+tight
        payload['tight_right_L2'][position, 2] = 1.0
        joint = y0 if y0_joint is None else y0_joint[position]
        payload['tight_right_L3'][position, 1] = 1.0+joint
        payload['tight_right_L3'][position, 2] = 1.0
    payload['t'] = np.asarray(times, dtype=np.float64)
    return payload


def _csv_bytes(rows):
    """Y0_TSTAR.csv with a BOM and str(float) cells, exactly like csv_write (Q15)."""
    columns = list(CSV_COLUMNS)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row[column] for column in columns})
    return b'\xef\xbb\xbf'+buffer.getvalue().encode('utf-8')


def build_fixture(root):
    """Constructed TSTAR_REF + spectra fixture; every number is a literal here."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root/'states').mkdir()
    entries = []
    for path_key, mode in TSTAR_PATHS:
        relative = ('M1/'+path_key) if path_key.startswith('main/') or \
            path_key.startswith('S1/') else 'M1/'+path_key
        count = 1 if mode == 'first' else 20
        times = np.array([0.5+0.25*i for i in range(count)], dtype=np.float64)
        y0 = [0.002*(i+1) for i in range(count)]
        payload = _truth_payload(times, y0,
                                 y0_l3=[0.003*(i+1) for i in range(count)],
                                 y0_tight=[0.0025*(i+1) for i in range(count)],
                                 y0_joint=[0.004*(i+1) for i in range(count)])
        name = 'states/'+relative.replace('/', '_')+'.npz'
        np.savez(root/name, **payload)
        events = dict(output_hex={'t': [float(x).hex() for x in times]})
        (root/(name+'.EVENTS.json')).write_text(json.dumps(events), encoding='utf-8')
        rows = []
        for position, value in enumerate(y0):
            y0_value = float(payload['right_L2'][position, 1]-payload['right_L2'][position, 2])
            rows.append(dict(card=path_key, output_index=position,
                             t=float(times[position]), UT=200.0,
                             y_L0=y0_value, y_L1=y0_value, y_L2=y0_value,
                             tstar_L0=tstar_of(y0_value), tstar_L1=tstar_of(y0_value),
                             tstar_L2=tstar_of(y0_value), rest_ordinal=position))
        (root/(name+'.csv')).write_bytes(_csv_bytes(rows))
        entries.append(dict(path_key=path_key, relative_path=relative, mode=mode,
                            state=name, csv=name+'.csv', events=name+'.EVENTS.json',
                            rest_count=count))
    fixture_index = dict(schema='OPENING_FIXTURE_V1', mode='CONSTRUCTED')
    # A D2-shaped catalog row set so build_tstar_ref can run unchanged.
    fixture_index['tests'] = [dict(key=entry['path_key'],
                                   relative_path=entry['relative_path'],
                                   files_sha256={
                                       'Y0_TSTAR.csv': sha((root/entry['csv']).read_bytes()),
                                       'EVENTS.json': sha((root/entry['events']).read_bytes()),
                                       'truth.npz': sha((root/entry['state']).read_bytes()),
                                       'MANIFEST.json': '0'*64})
                              for entry in entries]
    fixture_index['entries'] = entries
    (root/'FIXTURE.json').write_text(json.dumps(fixture_index, ensure_ascii=False, indent=1)+'\n',
                                     encoding='utf-8')
    _write_spectra(root)
    return root


def _spectrum_unit(family, model, n, seed, position):
    """Constructed spectral record; a few positions exercise the sealed edge branches."""
    if position % 23 == 5:
        spec = dict(status='实现失败', tau_slow=UNDEFINED, tau_decay=UNDEFINED,
                    counts=dict(decay=0, neutral=0, growth=0, near_neutral=0))
    elif position % 23 == 7:
        spec = dict(status='OK', tau_slow=math.inf, tau_decay=10.0**(0.4+position/30),
                    counts=dict(decay=3, neutral=1, growth=0, near_neutral=0))
    elif position % 23 == 11:
        spec = dict(status='OK', tau_slow=0.0, tau_decay=0.0,
                    counts=dict(decay=4, neutral=0, growth=0, near_neutral=0))
    elif position % 23 == 15:
        spec = dict(status='OK', tau_slow=10.0**(0.4+position/30), tau_decay=NO_DECAY,
                    counts=dict(decay=0, neutral=2, growth=0, near_neutral=0))
    else:
        spec = dict(status='OK', tau_slow=10.0**(0.4+position/30),
                    tau_decay=10.0**(0.3+position/40),
                    counts=dict(decay=5, neutral=0, growth=0, near_neutral=0))
    if model == 'GRU':
        record = dict(per_dt=[dict(label=label, **spec) for label in ('0.01', '0.1', '0.5')])
    else:
        record = dict(formal=spec)
    return dict(family=family, model=model, N=n, seed=seed, card='constructed',
                record=record)


def _write_spectra(root):
    """One SPECTRA table per family and per spectral variant (1.5.1, 1.5.1 变体)."""
    families = (('main', SEEDS['main']), ('S1', SEEDS['S1']),
                ('F0', SEEDS['F0']), ('Fx', SEEDS['Fx']))
    for variant in ('base', 'M_rno025', 'M_e2refine', 'M_e2tight', 'JOINT'):
        variant_offset = ('base', 'M_rno025', 'M_e2refine', 'M_e2tight',
                          'JOINT').index(variant)*5
        for family, seeds in families:
            units, position = [], 0
            for model in MODELS:
                for n in NS:
                    for seed in seeds:
                        position += 1
                        if variant != 'base' and model not in RECOMPUTED_MODELS[variant]:
                            continue          # 0e tables hold only the recomputed rows
                        if family == 'main' and (model, n, seed) == ('e2', 32, 3):
                            continue          # one constructed missing unit
                        units.append(_spectrum_unit(family, model, n, seed,
                                                    position+variant_offset))
            # D3 spectrum is a separate, report-only table (OPENING_CARD:220); if it shows up
            # in a family table it must be ignored explicitly, never mixed into these sections.
            if variant == 'base':
                units.append(dict(family=family, model='D3', N=4, seed=0, card='constructed',
                                  record=dict(formal=dict(status='OK', tau_slow=1000.0,
                                                          tau_decay=1000.0,
                                                          counts=dict(decay=21, neutral=0, growth=0,
                                                                      near_neutral=0)))))
            name = (SPECTRA_FILE % family if variant == 'base'
                    else SPECTRA_VARIANT_FILE % (family, variant))
            payload = dict(units=units, rest=dict(rule='constructed', variant=variant),
                           variant=variant, family=family)
            (root/name).write_text(json.dumps(GD.encode(payload), ensure_ascii=False, indent=1)
                                   + '\n', encoding='utf-8')


class FixtureReader:
    """D2-shaped fixture reader: same STEP1 interface, no policy, no real data."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        need(not self.root.is_relative_to(ROOT/'data'), 'Fixture root cannot be a dataset path',
             'F10')
        payload = ledger.strict_json((self.root/'FIXTURE.json').read_bytes())
        need(payload.get('mode') == 'CONSTRUCTED', 'Fixture must be marked constructed', 'F4')
        # Same shape as D2: the catalog is keyed by relative_path, rows keep the TEST_LOCK key.
        self.entries = {row['relative_path']: row for row in payload['tests']}
        self.catalog = type('Catalog', (), {'tests': self.entries})()
        self.meta = {row['path_key']: row for row in payload['entries']}

    def read_metadata(self, relative, name, *, purpose):
        need(purpose == d2.STAGE_PURPOSE['STEP1_TSTAR_MASKS'], 'Fixture purpose', 'F10')
        entry = next((row for row in self.meta.values() if row['relative_path'] == relative),
                     None)
        need(entry is not None, 'Fixture path missing', 'F4', path=relative)
        mapping = {'Y0_TSTAR.csv': entry['csv'], 'EVENTS.json': entry['events']}
        need(name in mapping, 'Fixture metadata file not admitted', 'F10', name=name)
        raw = (self.root/mapping[name]).read_bytes()
        need(sha(raw) == self.entries[relative]['files_sha256'][name],
             'Fixture file SHA mismatch', 'F3', path=relative)
        return raw

    def tstar_state(self, relative, output_indices=None, *, purpose):
        need(purpose == d2.STAGE_PURPOSE['STEP1_TSTAR_MASKS'], 'Fixture purpose', 'F10')
        entry = next((row for row in self.meta.values() if row['relative_path'] == relative),
                     None)
        need(entry is not None, 'Fixture path missing', 'F4', path=relative)
        with np.load(self.root/entry['state'], allow_pickle=False) as data:
            t = np.array(data['t'], dtype=np.float64)
            payload = dict(t=t, output_indices=np.asarray(
                list(range(t.size)), dtype=np.int64))
            for key in d2.STATE_KEYS:
                payload[key] = np.array(data[key][:, [1, 2]], dtype=np.float64)
        if output_indices is not None:
            need([int(i) for i in output_indices] == payload['output_indices'].tolist(),
                 'Fixture rest request differs from the stored rows', 'F3')
        return payload


# --------------------------------------------------------------------------------------
# Unit tests: constructed examples only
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
    # --- t* recompute: the a2_gates formula, not a copy of it ---------------------------
    for y0 in (0.0, 0.002, 1.0, 0.0004922913707605975):
        report.ok('t* uses a2_gates.tstar for y0=%r' % y0,
                  tstar_of(y0) == a2_gates.tstar(y0), tstar_of(y0).hex())
    report.ok('t* is positive for a positive y0', tstar_of(0.002) > 0)
    report.ok('t*(0) is exactly 0', tstar_of(0.0) == 0.0)
    try:
        tstar_of(-1.0)
        report.ok('negative y0 refused', False)
    except ledger.OpeningFailure:
        report.ok('negative y0 refused', True)
    # --- BOM CSV and str(float) round-trip (author Q15) ----------------------------------
    values = [6.9096733395594985, 0.0, 1.0]
    rows = [dict(card='c', output_index=10+i, t=float(i), UT=200.0, y_L0=values[i],
                 y_L1=values[i], y_L2=values[i], tstar_L0=values[i], tstar_L1=values[i],
                 tstar_L2=values[i]) for i in range(len(values))]
    parsed = read_y0_csv(_csv_bytes(rows))
    report.ok('BOM CSV parses and keeps str(float) bits exactly',
              all(bitwise_same(item['tstar_L1'], values[i]) for i, item in enumerate(parsed)),
              [item['tstar_L1'].hex() for item in parsed])
    report.ok('rows are ordered by output_index',
              [item['output_index'] for item in parsed] == [10, 11, 12])
    shuffled = dict(rows[0])
    broken = _csv_bytes([shuffled]).decode('utf-8-sig').replace('tstar_L1', 'nope')
    try:
        read_y0_csv(broken.encode('utf-8'))
        report.ok('missing CSV column refused', False)
    except ledger.OpeningFailure as exc:
        report.ok('missing CSV column refused', exc.category == 'F3')
    # --- D rules: +inf, 0, undefined, zero t* -------------------------------------------
    outcome = d_value(math.inf, 1.0)
    report.ok('tau_slow +inf: D = +inf, still spectral_valid',
              outcome['D'] == math.inf and outcome['valid'] is True, outcome)
    outcome = d_value(100.0, 1.0)
    report.ok('D = |log10(tau/t*)| exactly', outcome['D'] == 2.0, outcome)
    outcome = d_value(0.0, 1.0)
    report.ok('tau_slow 0: D数学未定义, not +inf',
              outcome['D'] == UNDEFINED and outcome['valid'] is False
              and outcome['kind'] == KIND_MATHEMATICAL, outcome)
    outcome = d_value(10.0, 0.0)
    report.ok('t* = 0: D数学未定义', outcome['D'] == UNDEFINED
              and outcome['kind'] == KIND_MATHEMATICAL, outcome)
    outcome = d_value(UNDEFINED, 1.0)
    report.ok('unavailable spectrum: D数学未定义', outcome['D'] == UNDEFINED
              and outcome['valid'] is False)
    # --- groups: strict thresholds -------------------------------------------------------
    report.ok('tau > 10 t* is slow', group_of(10.0000001, 1.0) == 'slow')
    report.ok('tau = 10 t* stays middle (strict)', group_of(10.0, 1.0) == 'middle')
    report.ok('tau < .1 t* is fast', group_of(0.0999, 1.0) == 'fast')
    report.ok('tau = .1 t* stays middle (strict)', group_of(0.1, 1.0) == 'middle')
    report.ok('zero tau is undefined, not fast', group_of(0.0, 1.0) == 'undefined')
    report.ok('no decay mode is undefined', group_of(NO_DECAY, 1.0) == 'undefined')
    # --- ranks --------------------------------------------------------------------------
    report.ok('finite ties take the average rank', rank([1.0, 1.0, 3.0]) == [1.5, 1.5, 3.0])
    report.ok('inf ties take the maximum rank',
              rank([1.0, math.inf, math.inf, 2.0]) == [1.0, 4.0, 4.0, 2.0])
    report.ok('single value has rank 1', rank([5.0]) == [1.0])
    # --- S1 categories ------------------------------------------------------------------
    report.ok('decaying finite spectrum is 纳入',
              s1_category(dict(status='OK', tau_decay=10.0), 1.0) == '纳入')
    report.ok('no decay mode is 无衰减',
              s1_category(dict(status='OK', tau_decay=NO_DECAY), 1.0) == '无衰减')
    report.ok('tau 0 is 数学缺失',
              s1_category(dict(status='OK', tau_decay=0.0), 1.0) == '数学缺失')
    report.ok('failed spectrum is 实际失败',
              s1_category(dict(status='求谱失败', tau_decay=UNDEFINED), 1.0) == '实际失败')
    report.ok('missing spectrum is 不完整', s1_category(None, 1.0) == '不完整')
    # --- D1b proxy formulas -------------------------------------------------------------
    row = d1b_row('F0', 'RNO', 4, 20, 'base', dict(status='OK', tau_decay=31.0), 1.0)
    q = 31.0
    report.ok('D1b q_tau = tau/t*', row['q_tau'] == q)
    report.ok('D1b E(.1) = exp(-.1/q) - .9^(1/.7)',
              row['E_0p1'] == math.exp(-.1/q)-.9**(1/.7))
    report.ok('D1b E(1) = exp(-1/q)', row['E_1'] == math.exp(-1/q))
    report.ok('D1b log tail = -1/q', row['log_tail'] == -1/q)
    report.ok('D1b slow group above 10 t*', row['group'] == 'slow')
    fast = d1b_row('F0', 'RNO', 4, 20, 'base', dict(status='OK', tau_decay=0.05), 1.0)
    report.ok('D1b fast group below .1 t*', fast['group'] == 'fast')
    undefined = d1b_row('F0', 'RNO', 4, 20, 'base', dict(status='OK', tau_decay=NO_DECAY), 1.0)
    report.ok('D1b no-decay row is undefined with no failure flag',
              undefined['group'] == 'undefined' and undefined['failure'] is False)
    # --- field sets and row counts exactly as 1.5.4 -------------------------------------
    tstar_payload = constructed_tstar()
    spectra = {name: constructed_spectra()
               for name in ('base', 'M_rno025', 'M_e2refine', 'M_e2tight', 'JOINT')}
    sections, missing = _sections_for(tstar_index(tstar_payload), spectra['base'],
                                      variant='base', truth_variant='base')
    # --- 0e tables hold only recomputed rows; merged by model class (OPENING_CARD:101) ------
    import tempfile
    base_rows = constructed_spectra()

    def _variant_rows(variant, models):
        return {family: dict(ignored_d3_units=0, units={
            key: dict(value, source=variant) for key, value in rows.items() if key[0] in models})
                for family, rows in base_rows.items()}

    def _tables():
        made = {variant: _variant_rows(variant, models)
                for variant, models in RECOMPUTED_MODELS.items()}
        made['base'] = _variant_rows('base', MODELS)
        return made

    def _sources(variant, model, merged):
        return {value['source'] for key, value in merged[variant]['main'].items()
                if key[0] == model}

    def _stops(category, call):
        try:
            call()
        except ledger.OpeningFailure as exc:
            return exc.category == category
        return False
    merged = merge_variant_spectra(_tables())
    report.ok('merge: a recomputed model comes only from its variant table',
              _sources('M_rno025', 'RNO', merged) == {'M_rno025'}
              and _sources('M_e2refine', 'e2', merged) == {'M_e2refine'}
              and _sources('M_e2tight', 'e2', merged) == {'M_e2tight'})
    report.ok('merge: models the variant does not recompute keep the base row',
              _sources('M_rno025', 'GRU', merged) == {'base'}
              and _sources('M_rno025', 'e2', merged) == {'base'}
              and _sources('M_e2tight', 'RNO', merged) == {'base'})
    report.ok('merge: JOINT takes RNO from M_rno025, e2 from JOINT, GRU from base',
              _sources('JOINT', 'RNO', merged) == {'M_rno025'}
              and _sources('JOINT', 'e2', merged) == {'JOINT'}
              and _sources('JOINT', 'GRU', merged) == {'base'})
    report.ok('merge: the base spectra are the base tables',
              all(value['source'] == 'base' for rows in merged['base'].values()
                  for value in rows.values()))
    gapped = _tables()
    del gapped['M_rno025']['main']['units'][('RNO', 4, 0)]
    del gapped['M_e2tight']['main']['units'][('e2', 4, 0)]
    merged_gap = merge_variant_spectra(gapped)
    index_gap = tstar_index(tstar_payload)
    gap_rows, gap_missing = _sections_for(index_gap, merged_gap['M_rno025'], variant='M_rno025',
                                          truth_variant='base')
    report.ok('merge: variant lacks a unit the base has -> no fallback to the base row',
              ('RNO', 4, 0) not in merged_gap['M_rno025']['main']
              and ('RNO', 4, 0) in merged_gap['base']['main']
              and ('e2', 4, 0) not in merged_gap['M_e2tight']['main'])
    report.ok('merge: that unit is recorded in missing_units and has no PQ21 row',
              any(item['section'] == 'PQ21' and item['model'] == 'RNO' and item['N'] == 4
                  and item['seed'] == 0 for item in gap_missing)
              and not any(row['model'] == 'RNO' and row['N'] == 4 and row['seed'] == 0
                          for row in gap_rows['PQ21']))
    report.ok('merge: JOINT RNO missing in M_rno025 is missing too, not the base row',
              ('RNO', 4, 0) not in merged_gap['JOINT']['main'])
    stray_rno = _tables()
    stray_rno['M_rno025']['main']['units'][('e2', 4, 0)] = base_rows['main'][('e2', 4, 0)]
    report.ok('merge: a variant table holding another model stops F4',
              _stops('F4', lambda: merge_variant_spectra(stray_rno)))
    stray_joint = _tables()
    stray_joint['JOINT']['S1']['units'][('RNO', 4, 10)] = base_rows['S1'][('RNO', 4, 10)]
    report.ok('merge: a JOINT table holding RNO stops F4',
              _stops('F4', lambda: merge_variant_spectra(stray_joint)))
    stray_d3 = _tables()
    stray_d3['M_e2refine']['F0']['ignored_d3_units'] = 1
    report.ok('merge: a variant table holding D3 stops F4',
              _stops('F4', lambda: merge_variant_spectra(stray_d3)))
    partial_set = _tables()
    del partial_set['JOINT']
    report.ok('merge: a missing table set stops F2',
              _stops('F2', lambda: merge_variant_spectra(partial_set)))
    with tempfile.TemporaryDirectory() as folder:
        empty = Path(folder)/'all_absent.json'
        empty.write_text(json.dumps(dict(units=[], absent=[dict(
            family='S1', model='RNO', N=4, seed=10, task='t', reason='no checkpoint')])),
                         encoding='utf-8')
        none = Path(folder)/'none.json'
        none.write_text(json.dumps(dict(units=[], absent=[])), encoding='utf-8')
        loaded_empty = load_spectra(empty)
        report.ok('empty variant table with absent units loads as no units',
                  loaded_empty['units'] == {} and loaded_empty['ignored_d3_units'] == 0)
        report.ok('empty table without absent units stops F3',
                  _stops('F3', lambda: load_spectra(none)))
    all_absent = _tables()
    all_absent['M_rno025']['S1'] = dict(units={}, ignored_d3_units=0)
    merged_absent = merge_variant_spectra(all_absent)
    report.ok('all recomputed units absent: that model has no rows, other models stay base',
              not any(key[0] == 'RNO' for key in merged_absent['M_rno025']['S1'])
              and sum(key[0] == 'GRU' for key in merged_absent['M_rno025']['S1']) == 25)
    # The constructed set drops one main unit on purpose, so PQ21/PQ22 hold 74 of 75 rows
    # and the absence is recorded in missing_units (a missing row is never invented).
    expected_counts = dict(PQ21=74, PQ22=74, S1=75, S2X3=150, D1b=150, PS33=80)
    report.ok('section row counts are 74/74/75/150/150/80 with one reported missing unit',
              {name: len(sections[name]) for name in expected_counts} == expected_counts,
              {name: len(sections[name]) for name in expected_counts})
    field_ok = {}
    for name, fields in SECTION_FIELDS.items():
        field_ok[name] = all(tuple(row.keys()) == tuple(fields) for row in sections[name])
    report.ok('每节字段与 1.5.4 完全一致（顺序与集合）', all(field_ok.values()), field_ok)
    report.ok('one constructed missing unit is reported, not silently dropped',
              any(item['section'] == 'PQ21' and item['model'] == 'e2' and item['N'] == 32
                  and item['seed'] == 3 for item in missing),
              [item for item in missing if item['section'] == 'PQ21'][:3])
    report.ok('D1b field list carries booleans and margins',
              all(isinstance(row['atomic'], list) for row in sections['D1b']))
    report.ok('PQ21 carries the +inf D with a numeric rank',
              any(row['D'] == math.inf and row['spectral_valid'] is True
                  and isinstance(row['D_rank'], float) for row in sections['PQ21']))
    report.ok('tau=0 unit is mathematical missing in PQ21',
              any(row['D'] == UNDEFINED and row['missing_kind'] == KIND_MATHEMATICAL
                  for row in sections['PQ21']))
    report.ok('failed-spectrum unit keeps its source flag in PQ21',
              any(row['spectral_valid'] is False and row['missing_kind'] == KIND_ACTUAL
                  for row in sections['PQ21']))
    report.ok('no-decay unit is mathematical missing in PQ22',
              any(row['spectral_valid'] is False and row['missing_kind'] == KIND_MATHEMATICAL
                  and row['group'] == 'undefined' for row in sections['PQ22']))
    report.ok('S2X3 reports growth/neutral counts',
              all('growth_modes' in row and 'neutral_modes' in row
                  for row in sections['S2X3']))
    report.ok('PS33 carries positive_finite and the fixed band',
              all(row['positive_finite'] is False for row in sections['PS33']
                  if number(row['t_star_ref']) is None)
              and all(row['covered'] is False for row in sections['PS33']
                      if row['positive_finite'] is False))
    # --- per-variant spectra mapping and per-variant t* ---------------------------------
    variant_sets = {name: constructed_spectra()
                    for name in ('base', 'M_rno025', 'M_e2refine', 'M_e2tight', 'JOINT')}
    before = masks_table(tstar_payload, variant_sets, tstar_sha256='0'*64)
    scaled = {}
    for family, units in variant_sets['M_rno025'].items():
        scaled[family] = {}
        for key, summary in units.items():
            item = dict(summary)
            value = summary.get('tau_slow')
            if isinstance(value, float) and math.isfinite(value) and value > 0:
                item['tau_slow'] = value*10.0
            scaled[family][key] = item
    variant_sets['M_rno025'] = scaled
    after = masks_table(tstar_payload, variant_sets, tstar_sha256='0'*64)
    changed = [row for row, old in zip(after['variants']['M_rno025']['PQ21'],
                                       before['variants']['M_rno025']['PQ21'])
               if row['spectral_valid'] and old['spectral_valid'] and row['D'] != old['D']]
    report.ok('M_rno025 masks come from the M_rno025 spectrum table',
              len(changed) > 0, len(changed))
    report.ok('base masks do not change when another variant table changes',
              before['variants']['base']['PQ21'] == after['variants']['base']['PQ21'])
    t_l3 = after['variants']['T_L3']['PQ21'][0]
    base = after['variants']['base']['PQ21'][0]
    report.ok('truth variant moves t* (T_L3 uses right_L3)',
              t_l3['t_star_ref'] != base['t_star_ref'])
    report.ok('model variants keep the base t*',
              after['variants']['M_rno025']['PQ21'][0]['t_star_ref'] == base['t_star_ref'])
    # --- D6 V2: first rest comes from D2, multi-row CSV ----------------------------------
    class Broken:
        catalog = type('C', (), {'tests': {'M1/main/axis_UT/11': dict(key='main/axis_UT/11',
                       files_sha256={'Y0_TSTAR.csv': '0'*64, 'truth.npz': '1'*64})}})()

        def read_metadata(self, relative, name, *, purpose):
            return MultiRestSource([1]).csv if name == 'Y0_TSTAR.csv' else MultiRestSource([1]).events

        def tstar_state(self, relative, output_indices=None, *, purpose):
            raise KeyError('constructed defect')

    times = np.array([0.5, 0.75, 1.0, 1.25], dtype=np.float64)
    y0s = [0.002, 0.003, 0.004]

    class MultiRestSource:
        """Stub of D2 STEP1: three CSV rests on output_index 1..3; D2 returns `pick`."""

        def __init__(self, pick):
            self.pick = pick
            rows = [dict(card='main/axis_UT/11', output_index=i+1, t=float(times[i+1]),
                         UT=200.0, y_L0=y, y_L1=y, y_L2=y, tstar_L0=tstar_of(y),
                         tstar_L1=tstar_of(y), tstar_L2=tstar_of(y))
                    for i, y in enumerate([(1.0+v)-1.0 for v in y0s])]
            self.csv = _csv_bytes(rows)
            self.events = json.dumps(dict(output_hex={'t': [float(x).hex() for x in times]})).encode()
            self.catalog = type('C', (), {'tests': {'M1/main/axis_UT/11': dict(
                key='main/axis_UT/11', relative_path='M1/main/axis_UT/11',
                files_sha256={'Y0_TSTAR.csv': '0'*64, 'truth.npz': '1'*64})}})()
            self.requests = []

        def read_metadata(self, relative, name, *, purpose):
            return self.csv if name == 'Y0_TSTAR.csv' else self.events

        def tstar_state(self, relative, output_indices=None, *, purpose):
            self.requests.append(output_indices)
            out = dict(t=times.copy(), output_indices=np.array(self.pick, dtype=np.int64))
            for key in d2.STATE_KEYS:
                out[key] = np.array([[1.0+(y0s[i-1] if 1 <= i <= 3 else .001), 1.0]
                                     for i in self.pick], dtype=np.float64)
            return out

    src = MultiRestSource([2])
    table = build_tstar_ref(src, [('main/axis_UT/11', 'first')])
    row = table['rows'][0]
    report.ok('D6 V2: multi-row CSV, first rest = the row D2 returns (not CSV row count)',
              table['row_count'] == 1 and row['output_index'] == 2 and row['rest_ordinal'] == 0
              and row['bitwise_equal'] and src.requests == [None], (row['output_index'], src.requests))
    for label, pick, mode, message in (
            ('index absent from CSV', [7], 'first', 'D2 selected a rest absent from Y0_TSTAR.csv'),
            ('two first rests', [1, 2], 'first', 'D2 did not return exactly one first rest'),
            ('U3 subset', [1, 3], 'all', 'D2 did not return every rest of a U3 path')):
        stub = MultiRestSource(pick)
        try:
            build_tstar_ref(stub, [('main/axis_UT/11', mode)])
        except ledger.OpeningFailure as exc:
            # The stop must come from the D6 V2 cross-check after one D2 call without indices.
            report.ok('D6 V2: '+label+' is F3', exc.category == 'F3' and str(exc) == message
                      and stub.requests == [None], (str(exc), stub.requests))
        else:
            report.ok('D6 V2: '+label+' is F3', False, 'no stop')
    try:
        build_tstar_ref(Broken(), [('main/axis_UT/11', 'first')])
    except ledger.OpeningFailure as exc:
        report.ok('D6 V2: a non-OpeningFailure from D2 becomes an F4 stop (V1 raised TypeError)',
                  exc.category == 'F4' and 'KeyError' in str(exc), str(exc))
    else:
        report.ok('D6 V2: a non-OpeningFailure from D2 becomes an F4 stop (V1 raised TypeError)', False)
    table = build_tstar_ref(MultiRestSource([1, 2, 3]), [('main/axis_UT/11', 'all')])
    report.ok('D6 V2: U3 mode keeps every CSV rest in order with rest_ordinal 0..n-1',
              [r['output_index'] for r in table['rows']] == [1, 2, 3]
              and [r['rest_ordinal'] for r in table['rows']] == [0, 1, 2], table['row_count'])
    # --- Astra B2: tau=+inf with an undefined t* ----------------------------------------
    for label, star in (('t*=0', 0.0), ('t*=+inf', math.inf), ('t* missing', UNDEFINED),
                        ('t*<0', -1.0)):
        outcome = d_value(math.inf, star)
        report.ok('B2: tau_slow=+inf with %s is mathematical missing, not D=+inf' % label,
                  outcome['D'] == UNDEFINED and outcome['valid'] is False
                  and outcome['kind'] == KIND_MATHEMATICAL, outcome)
    # --- Astra M2: unknown spectrum status stops F4 -------------------------------------
    for label, call in (
            ('spectra_record', lambda: spectra_record('RNO', dict(formal=dict(
                status='未知', tau_slow=5.0, tau_decay=5.0, counts={})))),
            ('s1_category', lambda: s1_category(dict(status='未知', tau_decay=5.0), 1.0)),
            ('missing_kind_of', lambda: missing_kind_of(dict(status=None)))):
        try:
            call()
        except ledger.OpeningFailure as exc:
            report.ok('M2: unknown spectrum status stops F4 in '+label, exc.category == 'F4',
                      str(exc))
        else:
            report.ok('M2: unknown spectrum status stops F4 in '+label, False, 'no stop')
    # --- Astra M3: D1b atoms computed with signed margins -------------------------------
    slow = d1b_row('F0', 'RNO', 4, 20, 'base', dict(status='OK', tau_decay=31.0), 1.0)
    by = {a['name']: a for a in slow['atomic']}
    report.ok('M3: slow q=31 tail atoms are two one-sided margins (l+.1, -l), all true',
              by['log tail>-.1']['margin'] == -1/31+.1 and by['log tail<0']['margin'] == 1/31
              and all(a['result'] is True and a['margin'] > 0 for a in slow['atomic'])
              and slow['passed'] is True, slow['atomic'])
    fast = d1b_row('F0', 'RNO', 4, 20, 'base', dict(status='OK', tau_decay=0.05), 1.0)
    names = [a['name'] for a in fast['atomic']]
    report.ok('M3: fast q=.05 has no "0<log tail" atom; log tail<-10 margin 10; all true',
              not any(n.startswith('0<log') for n in names)
              and dict((a['name'], a['margin']) for a in fast['atomic'])['log tail<-10'] == 10.0
              and fast['log_tail'] < 0 and fast['passed'] is True, fast['atomic'])
    report.ok('M3: atom result equals sign of its margin (no hard-coded true)',
              all(a['result'] == (a['margin'] > 0) for a in slow['atomic']+fast['atomic'])
              and d1b_atom('x', -1.0, '>', 0.)['result'] is False
              and all3([True, False]) is False and all3([True, None]) is None)
    tiny = d1b_row('F0', 'RNO', 4, 20, 'base', dict(status='OK', tau_decay=1e-4), 1.0)
    report.ok('M3: fast E(1) underflows to 0 but positivity still holds from q>0',
              tiny['E_1'] == 0.0 and tiny['passed'] is True,
              tiny['atomic'])
    # --- Astra M4: encoded spectra are decoded once on load -----------------------------
    rec = spectra_record('RNO', dict(formal=dict(status='OK', tau_slow=GD.encode(2.5),
                                                 tau_decay=GD.encode(math.inf), counts={})))
    rec_s = spectra_record('RNO', dict(formal=dict(status='OK', tau_slow=UNDEFINED,
                                                   tau_decay=NO_DECAY, counts={})))
    encoded = GD.encode(dict(tau_slow=rec['tau_slow'], tau_decay=rec['tau_decay']))
    report.ok('M4: {value,hex} spectra decode to floats; strings kept; written once',
              rec['tau_slow'] == 2.5 and rec['tau_decay'] == math.inf
              and rec_s['tau_slow'] == UNDEFINED and rec_s['tau_decay'] == NO_DECAY
              and encoded['tau_slow'] == {'value': 2.5, 'hex': (2.5).hex()}
              and encoded['tau_decay'] == {'value': 'inf', 'hex': 'inf'}, encoded)
    return report


def constructed_tstar():
    """In-memory TSTAR_REF payload for unit tests; no file and no data."""
    rows = []
    for path_key, mode in TSTAR_PATHS:
        count = 1 if mode == 'first' else 20
        for rest in range(count):
            y0 = 0.002*(rest+1)
            rows.append(dict(
                path_key=path_key, relative_path='M1/'+path_key, rest_ordinal=rest,
                output_index=10+rest, t=0.5+0.25*rest, UT=200.0,
                tstar_ref=tstar_of(y0), y0_L2=y0, tstar_recomputed=tstar_of(y0),
                bitwise_equal=True,
                variants={'T_L3': dict(y0=1.5*y0, tstar=tstar_of(1.5*y0)),
                          'T_tight': dict(y0=1.25*y0, tstar=tstar_of(1.25*y0)),
                          'JOINT': dict(y0=2.0*y0, tstar=tstar_of(2.0*y0))},
                uses=list(USES.get((path_key, rest), PS33_USES)),
                y0_tstar_sha256='0'*64, truth_npz_sha256='1'*64))
    return dict(schema='OPENING_TSTAR_REF_V1', rows=rows, row_count=len(rows))


def constructed_spectra():
    """In-memory {family: {(model, N, seed): summary}} with every sealed edge branch."""
    spectra, position = {}, 0
    for family, seeds in (('main', SEEDS['main']), ('S1', SEEDS['S1']),
                          ('F0', SEEDS['F0']), ('Fx', SEEDS['Fx'])):
        units = {}
        for model in MODELS:
            for n in NS:
                for seed in seeds:
                    position += 1
                    if family == 'main' and (model, n, seed) == ('e2', 32, 3):
                        continue
                    units[(model, n, seed)] = spectra_record(
                        model, _spectrum_unit(family, model, n, seed, position)['record'])
        spectra[family] = units
    return spectra


# --------------------------------------------------------------------------------------
# Smoke: every training/validation Y0_TSTAR.csv start, plus pre-open rejection
# --------------------------------------------------------------------------------------
def rejection_check(reader, paths, *, stage='STEP1_TSTAR_MASKS'):
    """At least four locked test paths must be refused before opening (OPENING_CARD:284)."""
    refused = []
    for relative in paths:
        try:
            reader.tstar_state(relative, purpose=d2.STAGE_PURPOSE[stage])
        except ledger.OpeningFailure as exc:
            refused.append(dict(path=relative, category=exc.category, message=str(exc)))
        else:
            need(False, 'Test path was not rejected before opening', 'F10', path=relative)
    need(len(refused) >= 4, 'Fewer than four test paths were refused', 'F10', refused=refused)
    need(all(item['category'] == 'F10' for item in refused),
         'Pre-open refusal did not use F10', 'F10')
    return refused


def tstar_smoke(out):
    """Decision D6 on every training/validation Y0_TSTAR.csv start (OPENING_CARD:284).

    Only G2-whitelisted training/validation paths are read, through D2.  Nothing here
    touches a test path.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    reader = d2.TestReader(stage='SMOKE')
    purpose = d2.SMOKE_PURPOSE
    paths = sorted(reader.catalog.whitelist.values(), key=lambda row: row['relative_path'])
    per_family, failures, skipped = {}, [], {}
    total_starts, equal = 0, 0
    for row in paths:
        relative, family = row['relative_path'], row['family']
        if 'Y0_TSTAR.csv' not in row['files_sha256']:
            item = skipped.setdefault(family, dict(paths=0, reason='lock lists no Y0_TSTAR.csv'
                                                  '（M3 无休止真解）', example=relative))
            item['paths'] += 1
            continue
        csv_rows = read_y0_csv(reader.read_training(relative, family, 'Y0_TSTAR.csv',
                                                   purpose=purpose))
        raw_truth = reader.read_training(relative, family, 'truth.npz', purpose=purpose)
        with np.load(io.BytesIO(raw_truth), allow_pickle=False) as data:
            times = np.array(data['t'], dtype=np.float64)
            right = np.array(data['right_L2'], dtype=np.float64)
        state = per_family.setdefault(family, dict(paths=0, starts=0, equal=0, unequal=0))
        state['paths'] += 1
        for item in csv_rows:
            total_starts += 1
            state['starts'] += 1
            index = item['output_index']
            if index >= times.size:
                failures.append(dict(path=relative, output_index=index,
                                     reason='output_index 超出 t 数组'))
                continue
            y0 = float(right[index, 1]-right[index, 2])
            try:
                recomputed = tstar_of(y0)
            except ValueError:
                failures.append(dict(path=relative, output_index=index, reason='y0 为负'))
                continue
            same = bitwise_same(item['tstar_L1'], recomputed)
            if same:
                state['equal'] += 1
                equal += 1
            else:
                state['unequal'] += 1
                failures.append(dict(path=relative, output_index=index,
                                     tstar_ref=float(item['tstar_L1']).hex(),
                                     tstar_recomputed=recomputed.hex()))
            if not bitwise_same(item['t'], float(times[index])):
                failures.append(dict(path=relative, output_index=index,
                                     reason='Y0_TSTAR.csv t 与 truth.npz t 不逐位相同'))
    need(not failures, 't* recompute does not reproduce Y0_TSTAR.csv bitwise', 'F6',
         failures=failures[:10], failure_count=len(failures))
    # Constructed end-to-end write of TSTAR_REF and MASKS, one spectra set per variant.
    fixture = build_fixture(out/'fixture')
    source = FixtureReader(fixture)
    tstar_payload = build_tstar_ref(source, TSTAR_PATHS)
    tstar_written = write_table(out/'CONSTRUCTED_TSTAR_REF.json', tstar_payload)
    tables = {}
    for spectral_variant in ('base', 'M_rno025', 'M_e2refine', 'M_e2tight', 'JOINT'):
        tables[spectral_variant] = {}
        for family in ('main', 'S1', 'F0', 'Fx'):
            name = (SPECTRA_FILE % family if spectral_variant == 'base'
                    else SPECTRA_VARIANT_FILE % (family, spectral_variant))
            tables[spectral_variant][family] = load_spectra(fixture/name)
    spectra = merge_variant_spectra(tables)
    masks_payload = masks_table(tstar_payload, spectra, tstar_sha256=tstar_written['sha256'])
    masks_written = write_table(out/'CONSTRUCTED_MASKS.json', masks_payload)
    sized = {name: len(masks_payload['variants']['base'][name]) for name in SECTION_FIELDS}
    # Rejection before opening, from the real D2 policy, on four locked test paths.
    guard = d2.TestReader(stage='STEP1_TSTAR_MASKS')
    refused = rejection_check(guard, ('M1/main/axis_UT/11', 'M1/S1/new_prefix/00',
                                      'M1/S2/axis/09', 'M1/S2/axis/12'))
    need(not guard.reads, 'A refusal recorded a test read', 'F10', reads=guard.reads)
    result = dict(
        status='PASS', mode='SMOKE', run_dir=str(out), fixture=str(fixture),
        decision_d6=dict(paths=len(paths)-sum(item['paths'] for item in skipped.values()),
                         starts=total_starts, bitwise_equal=equal, failures=0,
                         per_family=per_family, skipped_no_y0_tstar=skipped),
        constructed=dict(tstar_ref=tstar_written, masks=masks_written,
                         tstar_rows=len(tstar_payload['rows']), sections=sized,
                         ignored_d3_units={name: load_spectra(
                             fixture/(SPECTRA_FILE % name))['ignored_d3_units']
                             for name in ('main', 'S1', 'F0', 'Fx')}),
        rejected_test_paths=refused, reads=reader.summary(),
        note='决策 D6 冒烟只用训练/验证路径；构造的 TSTAR_REF/MASKS 不是第 1 步正式表')
    writes = list(reader.reads)+list(guard.reads)
    write_table(out/'READS.json', writes)
    write_table(out/'SMOKE.json', result)
    manifest = dict(
        schema='OPENING_RUN_MANIFEST_V1', stage='STEP1_TSTAR_MASKS', mode='SMOKE',
        card=dict(CARD), program=dict(path='execution_stage3/opening/tstar_masks.py',
                                      sha256=sha(Path(__file__).read_bytes())),
        pinned=dict(PINNED), loaded_project_modules=LOADED_PROJECT_MODULES,
        command='python -B execution_stage3/opening/tstar_masks.py --unit --smoke --out <dir>',
        cwd=str(Path.cwd()), utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        python=sys.version, numpy=np.__version__,
        threads={name: os.environ.get(name) for name in
                 ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                  'NUMBA_NUM_THREADS')},
        outputs={name: dict(sha256=sha((out/name).read_bytes()),
                            bytes=(out/name).stat().st_size)
                 for name in ('SMOKE.json', 'READS.json', 'CONSTRUCTED_TSTAR_REF.json',
                              'CONSTRUCTED_MASKS.json')},
        warning='SMOKE: training/validation only; READS test_files=0; constructed tables '
                'are not the formal STEP1 outputs')
    write_table(out/'MANIFEST.json', manifest)
    return result


# --------------------------------------------------------------------------------------
# Formal entry
# --------------------------------------------------------------------------------------
def _locked_output(live, stage, role):
    """Path/SHA of one live DONE stage output (README_D1_FIX §2: live_done, not a raw status scan)."""
    need(stage in live, 'Locked stage has no live DONE row', 'F2', stage=stage, role=role)
    found = [output for output in live[stage]['outputs'] if output['role'] == role]
    need(len(found) == 1, 'Locked input missing from the ledger', 'F2', stage=stage, role=role)
    return Path(found[0]['path']), found[0]


def _card_category(category):
    """Session failures must carry a card category (ledger.py:304, :1241); author 2026-11-11: F1 -> F3."""
    if category in ledger.FAIL_CATEGORIES:
        return category
    return 'F3' if category == 'F1' else 'F4'


def formal_entry(args):
    """Formal STEP1 entry.  Stops before any record, ledger or dataset read while blocked.

    README_D1_FIX §2: chain from `trusted_registry`, inputs from `fixed_inputs`/`live_done`, the run
    claimed with `begin_stage`, the row written by `session.done`; COST is the unified shape.
    """
    ledger.card_seals()
    ledger.verify_pins(PINNED)
    audit_loaded(PINNED)
    ledger.formal_ready(args.stage)
    if getattr(args, 'inputs', None):        # README_D6: the locked input file is read after the gate only
        args.inputs = ledger.strict_json(Path(args.inputs).read_bytes())
    built = d2.formal_chain(Path(args.ledger).parent)
    chain, anchor, rows = built['chain'], built['anchor'], built['rows']
    # 1.5.1 / 0.3 step 1: base spectra are FIXED_INPUTS; variant spectra are live DONE outputs.
    inputs = chain.fixed_inputs(args.stage, rows, chain.void)
    live = chain.live_done(rows, chain.void)
    tables = dict(base={})
    by_role = {item['role']: item for item in inputs}
    for family in ('main', 'S1', 'F0', 'Fx'):
        role = SPECTRA_FILE % family
        need(role in by_role, 'Fixed base spectrum input missing', 'F2', role=role)
        tables['base'][family] = load_spectra(Path(by_role[role]['path']))
    for spectral_variant in ('M_rno025', 'M_e2refine', 'M_e2tight', 'JOINT'):
        tables[spectral_variant] = {}
        for family in ('main', 'S1', 'F0', 'Fx'):
            path, output = _locked_output(live, 'STEP0_VARIANT_SPECTRA',
                                          SPECTRA_VARIANT_FILE % (family, spectral_variant))
            tables[spectral_variant][family] = load_spectra(path)
            inputs.append(dict(role=output['role'], path=output['path'], sha256=output['sha256']))
    spectra = merge_variant_spectra(tables)
    need(set(args.variants or ()) <= set(VARIANT_ORDER), 'Unknown mask variant', 'F4')
    run_dir = Path(args.run_dir)
    # A2 1.1, protocol SHA256 7c7fdecb5b04fa553bb5c8be9cbe3c7824517775d88ec3f7cb910f5dc57265c0
    cost = chain.stage_cost(rows, args.stage)
    gate = d34.CostGate(args.stage, 1.0*1.5*3600., prior=cost['cpu_seconds'],
                        unknown=cost['unknown_cost_entries'], estimate_cpu_h=1.0,
                        factor=1.5, card=CARD)
    session = ledger.begin_stage(chain, args.stage, anchor=anchor, inputs=inputs, run_dir=run_dir,
                                 program=ROOT/'execution_stage3/opening/tstar_masks.py')
    reader = None
    try:
        gate.attach(session.run_dir/'COST.json')
        gate.write('RUNNING')
        gate.check('tstar', 2)
        reader = d2.TestReader(formal=True, stage=args.stage, chain=chain, record=args.record,
                               anchor=anchor, inputs=inputs, run_dir=session.run_dir)
        tstar_payload = build_tstar_ref(reader, TSTAR_PATHS)
        tstar_written = write_table(session.run_dir/'TSTAR_REF.json', tstar_payload)
        gate.check('masks', 1)
        masks = masks_table(tstar_payload, spectra, tstar_sha256=tstar_written['sha256'])
        masks_written = write_table(session.run_dir/'MASKS.json', masks)
        reader.write_reads(session.run_dir/'READS.json')
        gate.write('COMPLETE')
        manifest = dict(schema='OPENING_RUN_MANIFEST_V1', stage=args.stage, mode='formal', card=dict(CARD),
                        program=dict(path='execution_stage3/opening/tstar_masks.py',
                                     sha256=sha(Path(__file__).read_bytes())),
                        pinned=dict(PINNED), inputs=inputs, outputs=dict(tstar=tstar_written, masks=masks_written))
        write_table(session.run_dir/'MANIFEST.json', manifest)
        session.done([('TSTAR_REF.json', session.run_dir/'TSTAR_REF.json'),
                      ('MASKS.json', session.run_dir/'MASKS.json')])
        return tstar_written, masks_written
    except BaseException as exc:
        if not (session.run_dir/'FAILURE.json').exists():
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
        if reader is not None and not (session.run_dir/'READS.json').exists():
            reader.write_reads(session.run_dir/'READS.json')     # real reads; never replaced by []
        if not (session.run_dir/'MANIFEST.json').exists():
            ledger.write_new(session.run_dir/'MANIFEST.json', dict(schema='OPENING_RUN_MANIFEST_V1',
                                                                   stage=args.stage, mode='formal', status='FAILED'))
        if reader is None and not (session.run_dir/'READS.json').exists():
            ledger.write_new(session.run_dir/'READS.json', [])  # reader never built: no test file was read
        os.rename(session.run_dir, session.run_dir.with_name(session.run_dir.name+'_FAILED'))
        session.failed()
        raise


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------
def _json_print(payload):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    except (AttributeError, ValueError):
        pass
    print(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='D6 t*_ref and mask tables')
    parser.add_argument('--unit', action='store_true', help='constructed unit tests only')
    parser.add_argument('--smoke', action='store_true', help='t* smoke on train/validation')
    parser.add_argument('--formal', action='store_true', help='formal opening entry')
    parser.add_argument('--stage', default='STEP1_TSTAR_MASKS')
    parser.add_argument('--run-dir')
    parser.add_argument('--ledger')
    parser.add_argument('--record')
    parser.add_argument('--inputs', help='JSON file holding the locked input rows')
    parser.add_argument('--variants', help='comma separated mask variants to build')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    if args.variants:
        args.variants = [name.strip() for name in args.variants.split(',') if name.strip()]
    target = None
    if args.smoke:
        target = Path(args.out) if args.out else (
            ROOT/'m1/runs'/(dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
                            + '_D6_TSTAR_MASKS_SMOKE'))
        _json_print(tstar_smoke(target))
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
             'Formal D6 needs --run-dir, --ledger and --record', 'F2')
        try:
            formal_entry(args)
        except ledger.OpeningFailure as exc:
            print('FORMAL_STOP %s %s %s' % (exc.category, exc, exc.details), file=sys.stderr)
            return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
