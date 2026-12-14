"""D13: step 7 figures and tables (OPENING_CARD_V1_DRAFT.md:77, :113, :136, :291; paper/RESULT_SHELLS.md).

    python -I -B execution_stage3/opening/figures.py --unit
    python -I -B execution_stage3/opening/figures.py --smoke
    python -I -B execution_stage3/opening/figures.py --formal      (stops at the ledger gate)

Reads only ledger-registered locked tables, each checked against the SHA256 the ledger recorded
(card 1.2), never truth, checkpoints, training records or any path under data/ (card 0.5, :113, :136).
Table R5/R6 are generated before the opening by r5r6_tables.py and only cited by SHA (review M5 (b)).
Interface of RESULT_SHELLS: load_errors, decide, stability.  G4 precision overrides (F7, card :126) are
laid over FINAL categories for display.  Conventions and open items: README_D13.md.
"""
import ast
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
import time
import traceback
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS',
              'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[2]
ENTRY_FILES = ('execution_stage3/opening/figures.py',)
# Every project file this program imports or reads as source, full SHA256 (OPENING_CARD:275).
# a2_gates.py is not imported: only the source of tstar() is read (AST) for Fig. 1.
PINNED = {
    'execution_stage1/check_seals.py': 'dca248b25fef6417eee8f80964b14a04c21fc76b1fe0c71d46839a93bfdf9364',
    'execution_stage3/opening/ledger.py': '7f0ee3fc0d9790904d16c71b195cd320e45bd0d2629b6174e5a2a39cb4a45c50',
    'main_benchmark/g3_common.py': '0a6852a3f100d319f88927340b14f0ece45d72a6a22e41e40496797f2a24d0c3',
    'm1s/a2_gates.py': '718e9a91b6dc51f2147f2f4d6e588a92473785937b39b45cb6d0b2431c1f6a76',
}


def project_closure():
    """Read actual entry sources and all resolvable local static imports, never import."""
    seen, todo = set(), [ROOT/name for name in ENTRY_FILES]
    entries = set(todo)

    def enqueue(name):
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
        package = list(p.relative_to(ROOT).with_suffix('').parts)[:-1]
        enqueue('.'.join(package))
        for node in ast.walk(ast.parse(p.read_text(encoding='utf-8'), filename=str(p))):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    enqueue(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = '.'.join(package[:len(package)-node.level+1]+([node.module] if node.module else [])) if node.level else (node.module or '')
                enqueue(mod)
                for alias in node.names:
                    if alias.name != '*':
                        enqueue((mod+'.'+alias.name).strip('.'))
    return {p.relative_to(ROOT).as_posix() for p in seen-entries}


def _preflight():
    """stdlib only, before any project package is imported (OPENING_CARD:275)."""
    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    pins = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], 'id', None) == 'PINNED')
    closure = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'project_closure')
    entries = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], 'id', None) == 'ENTRY_FILES')
    namespace = dict(ROOT=ROOT, ENTRY_FILES=entries, ast=ast)
    exec(compile(ast.Module(body=[closure], type_ignores=[]), '<d13-preflight>', 'exec'), namespace)
    missing = sorted(namespace['project_closure']()-set(pins))
    if missing:
        raise RuntimeError('D13 statically imported project modules are not pinned: '+repr(missing))
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('D13 pinned file changed: '+name)
    return pins


PINNED = _preflight()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from execution_stage3.opening import ledger                            # noqa: E402 (hash checked)
from main_benchmark import g3_common as G3                             # noqa: E402 (hash checked)
import numpy as np                                                     # noqa: E402
import matplotlib                                                      # noqa: E402 (MAIN_PROTOCOL §9)
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib import font_manager                                    # noqa: E402
from matplotlib.colors import to_rgb                                   # noqa: E402

need, sha, OpeningFailure = ledger.need, ledger.sha, ledger.OpeningFailure
CARD = ledger.CARD


def audit_loaded():
    loaded = set()
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if not name:
            continue
        path = Path(os.path.abspath(name))
        if path.is_relative_to(ROOT) and path.exists():
            loaded.add(path.relative_to(ROOT).as_posix())
    loaded -= set(ENTRY_FILES)
    extra = sorted(loaded-set(PINNED))
    need(not extra, 'D13 loaded an unpinned project module', 'F4', modules=extra)
    return sorted(loaded)


LOADED_PROJECT_MODULES = audit_loaded()
STAGE = 'STEP7_FIGURES'
RESULT_SHELLS_REL = 'paper/RESULT_SHELLS.md'
RESULT_SHELLS_SHA_CARD = 'b2ed50b1b8709a7f6df65ee390ff71ba5b38f7f4bee354896973fb00dfc6fde9'   # OPENING_CARD:20
UNDEF = '不可定义'
PRECISION = '精度不足'

# --------------------------------------------------------------------------------------
# Fixed (stage, role) list of the locked tables step 7 reads (OPENING_CARD:77, :113, :178 (i)).
# ledger.FIXED_INPUTS['STEP7_FIGURES'] is still () (C2 deferred, README_D13 待决定 1): this list is the
# D13 side of that contract and is fixed with the program SHA.
# --------------------------------------------------------------------------------------
VARIANTS = ('T_L3', 'T_tight', 'M_rno025', 'M_e2refine', 'M_e2tight', 'M_bhalf', 'M_btight',
            'M_d3_025', 'M_d3_0125', 'JOINT')                       # OPENING_CARD:210
STEP7_INPUTS = (
    ('STEP2B_ERRORS', 'ERRORS.json'), ('STEP2B_ERRORS', 'MEDIANS.json'),
    ('STEP2C_REPORT', 'ERRORS_REPORT.json'),
    ('STEP0_GRU_DT_TAU', 'TAU_TABLE.json'), ('STEP0_M3_DRIFT', 'DRIFT.json'),
    ('STEP1_TSTAR_MASKS', 'TSTAR_REF.json'), ('STEP1_TSTAR_MASKS', 'MASKS.json'),
    ('STEP3_DECIDE', 'DECISIONS_MAIN.json'), ('STEP3_DECIDE', 'DECISIONS_SUPPL.json'),
    ('STEP3_DECIDE', 'PQ21_TABLE.json'), ('STEP3_DECIDE', 'PQ22_TABLE.json'),
    ('STEP4_STABILITY', 'STABILITY.json'), ('STEP4_STABILITY', 'FINAL.json'),
) + tuple(('STEP4_STABILITY', 'VARIANT_ERRORS_%s.json' % v) for v in VARIANTS) + (
    ('STEP5_G4', 'G4_FINAL.json'), ('STEP6_G4_RECHECK', 'G4_RECHECK.json'),
    ('STEP6_GRU_DT', 'TABLE.json'), ('STEP6_GRU_DT', 'DECISION.json'),
    ('STEP6_GRU_DT_TAU_D', 'MISMATCH.json'),
    ('STEP6_M3_DT', 'TABLE.json'), ('STEP6_M3_DT', 'DECISION.json'),
    ('STEP6_TAU_INV', 'DECISION.json'),
)
PURPOSE = 'opening:STEP7:locked_table'
# Seeds per family (decide_main.py:119 main 0-4; decide_supp.py:36 S1 10-14, :29 F0/Fx 20-24); B: one start.
EXPECTED_SEEDS = {'main': tuple(range(5)), 'S1': tuple(range(10, 15)), 'F0': tuple(range(20, 25)), 'Fx': tuple(range(20, 25))}
S1_KEY = ('S1', 200)                       # decide_main.py:130: the S1 error D8 uses
PQ22_GROUPS = ('slow', 'fast', 'middle', 'undefined')       # decide_main.py:242 GROUP_STATES
# R5/R6 (review M5, plan (b), 作者决定 2026-11-10): generated before the opening by r5r6_tables.py and sealed by the
# author; step 7 cites them by SHA only and never reads training records (README_D1_FIX §2).  The seal record binds
# the program SHA and every table SHA; R5R6_REF is that reference, never a recomputation.
R5R6_SEAL = 'execution_stage3/opening/R5R6_SEAL.json'
R5R6_SEAL_SHA256 = '096f24cd0e3a888b40fd5c4653b51a1998fb70f947ce1b1671b3faec693fc79c'
R5R6_REF = dict(path=R5R6_SEAL, sha256=R5R6_SEAL_SHA256)
G4_SOURCES = (('第 5 步 G4_FINAL', 'STEP5_G4', 'G4_FINAL.json'), ('6e G4_RECHECK', 'STEP6_G4_RECHECK', 'G4_RECHECK.json'))

# --------------------------------------------------------------------------------------
# Axes and regions (MAIN_PREDICTIONS_V1.md:27; S2 :57; S3 :69, :71)
# --------------------------------------------------------------------------------------
UT_GRID = (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 200, 1000)
TRAIN_RANGE = (0.2, 2.0)                  # MAIN_PREDICTIONS:27 训练间歇范围 [0.2, 2] s
CROSS_TSTAR = (5, 20, 50)                 # MAIN_PREDICTIONS:27 跨 t* 段
SATURATION = (200, 1000)                  # MAIN_PREDICTIONS:27 饱和区
U_PLUS = (5, 20, 50, 200, 1000)           # S2:57
U3 = (20, 50, 200, 1000)                  # S3:69
NS = (4, 8, 16, 32, 64)
MAIN_MODELS = ('GRU', 'window', 'RNO', 'e2', 'B1', 'B2', 'B3')
LEARNING = ('GRU', 'window', 'RNO', 'e2')
B_MODELS = ('B1', 'B2', 'B3')

# --------------------------------------------------------------------------------------
# Figure style.  RC copied from D:/Desktop/PHD_MULTIAXLE_HISTORY_CLOSURE/manuscript/figstyle_v16.py
# (SHA256 09951ec44f942af43e0dad918445c6d5fd36c61cd5e127321d6456f4cef06fd3, read-only; not imported):
# Times New Roman + STIX, 160 mm, 8.5/8 pt, PDF/SVG/PNG.  Semantic model colours: README_D13 约定 9.
# --------------------------------------------------------------------------------------
STYLE_SOURCE = dict(path='D:/Desktop/PHD_MULTIAXLE_HISTORY_CLOSURE/manuscript/figstyle_v16.py',
                    sha256='09951ec44f942af43e0dad918445c6d5fd36c61cd5e127321d6456f4cef06fd3')
MM = 1/25.4
WIDTH = 160*MM
MIN_TEXT_PT = 7.0
RC = {
    'font.family': 'Times New Roman', 'font.size': 8.5, 'mathtext.fontset': 'stix',
    'axes.labelsize': 8.5, 'axes.titlesize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'legend.title_fontsize': 8, 'axes.linewidth': .7, 'lines.linewidth': 1.2,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.spines.top': True, 'axes.spines.right': True, 'axes.titlepad': 5,
    'legend.handlelength': 2.0, 'legend.borderaxespad': .4,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    'figure.constrained_layout.h_pad': .05, 'figure.constrained_layout.w_pad': .06,
    'svg.hashsalt': 'D13', 'path.simplify': False,
}
# Okabe-Ito colours of figstyle_v16 COL (A5 #0072B2, L2 #D55E00, CORE #009E73, WIDE #E69F00, pk #CC79A7,
# A1 #767676); baselines in greys.
MODEL_COLOR = {'GRU': '#0072B2', 'window': '#E69F00', 'RNO': '#D55E00', 'e2': '#009E73', 'D3': '#CC79A7',
               'B1': '#000000', 'B2': '#767676', 'B3': '#B0B0B0'}
MODEL_MARKER = {'GRU': 'o', 'window': 's', 'RNO': '^', 'e2': 'D', 'D3': 'v', 'B1': 'P', 'B2': 'X', 'B3': '*'}
FAMILY_LINE = {'F0': '-', 'Fx': '--'}
REGION_COLOR = {'train': '#E5E5E5', 'cross': '#FBE3CF', 'saturation': '#D9E6F2'}

# Constructed decision tables of the D8/D9 smoke (no test data), used as smoke input shapes only.
CONSTRUCTED_DECISIONS = {
    'DECISIONS_MAIN.json': ('m1/runs/20261108-095344_D8_D9_CONSTRUCTED_R3/DECISIONS_MAIN.json',
                            'c0cb94b39b09f3def58579775d09bb1fe0cfb1de8f7e440ed37bc7284a1b4a24'),
    'DECISIONS_SUPPL.json': ('m1/runs/20261108-095344_D8_D9_CONSTRUCTED_R3/DECISIONS_SUPPL.json',
                             '4a57779a1ba1b429d8f7174e2daf4a3707f0287355e25163287e4df8520188da'),
    'PQ21_TABLE.json': ('m1/runs/20261108-095344_D8_D9_CONSTRUCTED_R3/PQ21_TABLE.json',
                        'b0309fdf34dfdf7f7b0b020d5e2f23c693a196388886e1adabc2cd59fd39ca0f'),
    'PQ22_TABLE.json': ('m1/runs/20261108-095344_D8_D9_CONSTRUCTED_R3/PQ22_TABLE.json',
                        '816f8ab89deaa4a50f4597510195841d5e1a4c4a3808395942917d0222890f1f'),
}
# STABILITY/FINAL written by D10's own stabilize() on those D8/D9 tables (d13_d10_constructed.py; Astra MUST_FIX 1):
# real D10 unit ids and leaf fields.  Every variant has the same decisions, so every leaf is stable.
CONSTRUCTED_STABILITY = {
    'STABILITY.json': ('m1/runs/20261110-161609-195188_D13_D10_CONSTRUCTED/STABILITY.json',
                       '3c8b3c80a943898b3e4a4a513b10b8ba1e813a782b578999d1f4c2d7482faa40'),
    'FINAL.json': ('m1/runs/20261110-161609-195188_D13_D10_CONSTRUCTED/FINAL.json',
                   '1d0b37d46254326e7ab3e1c777aec03900e8bd63b62b18edcde7b4fc6e84bf6e'),
}
TEST_LOCK = dict(path='execution_stage3/g2_lock/TEST_LOCK.json', sha256=ledger.LOCK_PINS['TEST_LOCK.json'])

# A3 1.1: step 7 F9 base is 100000 CPU h; limit 540000000 s exactly.
COST_FACTOR = Fraction('1.5')
# A3 1.1, protocol SHA256 93224ef0875697771636126de5a688ddf294fd6b4e32b9ef66af54ca42935fb8: base 100000 CPU h
STEP7_ESTIMATE_CPU_H = Fraction('100000')
STEP7_LIMIT_SECONDS = float(STEP7_ESTIMATE_CPU_H*COST_FACTOR*3600)


# --------------------------------------------------------------------------------------
# Encoding helpers
# --------------------------------------------------------------------------------------
def decode_tree(value):
    """Inverse of the {'value','hex'} encoding of G3.dump_new (same as D11)."""
    if isinstance(value, dict):
        if set(value) == {'value', 'hex'}:
            return float.fromhex(value['hex'])
        return {k: decode_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_tree(v) for v in value]
    return value


def number(x):
    """float for an int/float (bool excluded), None for strings such as 不可定义 / 分母为零."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x)


def finite(x):
    v = number(x)
    return v is not None and math.isfinite(v)


def text(x):
    if isinstance(x, float):
        return 'inf' if x == math.inf else '-inf' if x == -math.inf else '%.6g' % x
    if x is None:
        return '—'
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False, default=str)[:120]
    return str(x)


def as_opening_failure(exc):
    """OPENING_CARD:123: unclassified exceptions are F4; OpeningFailure keeps its category (as D11)."""
    if isinstance(exc, OpeningFailure):
        return exc
    out = OpeningFailure('F4', '%s: %s' % (type(exc).__name__, exc), original_type=type(exc).__name__,
                         original_message=str(exc))
    out.__cause__ = exc
    return out


def failure_record(exc):
    failure = as_opening_failure(exc)
    return dict(type=type(failure).__name__, category=failure.category, message=str(failure),
                original_type=failure.details.get('original_type', type(failure).__name__),
                details=repr(failure.details), traceback=''.join(traceback.format_exception(failure)))


def write_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    G3.dump_new(path, payload)
    raw = path.read_bytes()
    need(len(raw) > 0, 'Empty output', 'F4', path=str(path))
    return sha(raw)


# --------------------------------------------------------------------------------------
# Read policy: locked tables only (OPENING_CARD:113, :136)
# --------------------------------------------------------------------------------------
FORBIDDEN_PARTS = ('data',)


def under_data(path, root=ROOT):
    """String test only: is the normalised path <root>/data or below it (case-insensitive)."""
    t = os.path.normpath(str(path)).replace('\\', '/').lower()
    d = os.path.normpath(str(Path(root)/'data')).replace('\\', '/').lower()
    return t == d or t.startswith(d+'/')


def refuse_path(path, root=ROOT):
    """Policy on the path string only, before any filesystem call (no stat, resolve or open).

    Refused (F10), in this order: UNC and device prefixes (\\\\server, \\\\?\\, \\\\.\\, //); relative paths;
    '..'; then, on os.path.normpath (so ROOT/./data and ROOT//data collapse, review S1), anything under
    <root>/data (every test and truth file lives there) and any path not ending in .json (truth.npz,
    checkpoints, predictions are never tables)."""
    raw = str(path)
    need(not raw.replace('/', '\\').startswith('\\\\'), 'UNC or device path refused', 'F10', path=raw)
    need(Path(raw).is_absolute(), 'Locked table path must be absolute', 'F10', path=raw)
    need('..' not in Path(raw).parts, 'Parent references refused', 'F10', path=raw)
    norm = os.path.normpath(raw)
    need(not under_data(norm, root), 'Step 7 refuses every path under data/ (truth and test files)', 'F10', path=raw)
    need(norm.lower().endswith('.json'), 'Step 7 reads JSON tables only (no truth, checkpoint or npz)', 'F10', path=raw)
    return Path(norm)


class Reads:
    """READS records (card 1.5.10 fields); role 'test' never occurs in D13."""

    def __init__(self, root=ROOT):
        self.rows, self.root = [], root

    def add(self, path, digest, role, purpose, status='ok'):
        self.rows.append(dict(path=str(path), sha256=digest, role=role, stage=STAGE, purpose=purpose, status=status))

    def summary(self):
        """test_files counts role 'test' and every path under <root>/data (review S6)."""
        by = {}
        for r in self.rows:
            by[r['purpose']] = by.get(r['purpose'], 0)+1
        return dict(test_files=sum(r['role'] == 'test' or under_data(r['path'], self.root) for r in self.rows), by_purpose=by,
                    records=len(self.rows), sha_mismatch=sum(r['status'] != 'ok' for r in self.rows))


def read_checked(path, expected, reads, role, purpose, root=ROOT):
    """Policy, then link check, then bytes; SHA mismatch is F2 (card :121, predecessor output changed)."""
    p = refuse_path(path, root)
    p = ledger.safe_artifact(p) if Path(root) == ROOT else p
    need(p.is_file(), 'Locked table missing', 'F2', path=str(p))
    raw = p.read_bytes()
    digest = sha(raw)
    reads.add(p, digest, role, purpose, 'ok' if digest == expected else 'sha_mismatch')    # recorded before the verdict (M4)
    need(digest == expected, 'Locked table SHA differs from the ledger', 'F2', path=str(p), expected=expected, actual=digest)
    return raw


def entries_from_ledger(rows, inputs=STEP7_INPUTS, void=frozenset()):
    """(stage, role) -> output row {role, path, sha256, bytes} of the unique DONE ledger row (card 1.2 (i)).

    Missing, duplicated or non-DONE predecessors are F2.  The ledger chain and the full output
    re-hash are D1's (Ledger.require); this only selects the fixed list.  void: entry_sha256 of rows a
    PROGRAM_UPDATE invalidated (D1 Ledger._void_from), excluded as in Ledger.fixed_inputs."""
    selected = {}
    for stage, role in inputs:
        done = [r for r in rows if r.get('stage') == stage and r.get('status') == 'DONE'
                and r.get('entry_sha256') not in void]
        need(len(done) == 1, 'Required DONE stage missing or repeated', 'F2', stage=stage, found=len(done))
        found = [o for o in done[0]['outputs'] if o.get('role') == role]
        need(len(found) == 1, 'Fixed predecessor output missing', 'F2', stage=stage, role=role)
        o = found[0]
        need(isinstance(o.get('path'), str) and isinstance(o.get('sha256'), str) and len(o['sha256']) == 64,
             'Output row malformed', 'F2', stage=stage, role=role)
        selected[(stage, role)] = dict(stage=stage, role=role, path=o['path'], sha256=o['sha256'], bytes=o.get('bytes'))
    return selected


class LockedTables:
    """All step-7 table access goes through here; each file read once, SHA-checked, decoded."""

    def __init__(self, entries, reads, root=ROOT):
        need(set(entries) == set(STEP7_INPUTS), 'Entries differ from the fixed step-7 list', 'F4',
             missing=sorted(map(str, set(STEP7_INPUTS)-set(entries))), extra=sorted(map(str, set(entries)-set(STEP7_INPUTS))))
        self.entries, self.reads, self.root = dict(entries), reads, root
        self.cache, self.raw = {}, {}
        self._errors_index = {}
        self._overrides = None

    def get(self, stage, role):
        key = (stage, role)
        need(key in self.entries, 'Not a step-7 locked table', 'F10', stage=stage, role=role)
        if key not in self.cache:
            e = self.entries[key]
            raw = read_checked(e['path'], e['sha256'], self.reads, 'locked_table', PURPOSE, self.root)
            self.raw[key] = raw
            self.cache[key] = decode_tree(ledger.strict_json(raw))
        return self.cache[key]

    def verify_all(self):
        """Read and SHA-check all 31 tables before any figure (review S5)."""
        for stage, role in STEP7_INPUTS:
            self.get(stage, role)
        return len(self.cache)

    def inputs(self):
        return [dict(stage=s, role=r, path=e['path'], sha256=e['sha256']) for (s, r), e in sorted(self.entries.items())]

    # ---------------- RESULT_SHELLS interface ----------------
    def _rows(self, variant):
        if variant == 'base':
            return self.get('STEP2B_ERRORS', 'ERRORS.json')['rows']
        need(variant in VARIANTS, 'Unknown variant', 'F4', variant=variant)
        return self.get('STEP4_STABILITY', 'VARIANT_ERRORS_%s.json' % variant)['rows']

    def _index(self, variant):
        if variant not in self._errors_index:
            index = {}
            for r in self._rows(variant):
                key = error_key(r['family'], r['model'], r['N'], r['seed'], r['axis'], r['value'])
                index.setdefault(key, []).append(r)
            self._errors_index[variant] = index
        return self._errors_index[variant]

    def load_error_row(self, family, model, N, seed, axis, value, variant='base'):
        """The single-path ERRORS row.  Exactly one row, else F4 (a wrong axis name or value type stops, M1)."""
        found = self._index(variant).get(error_key(family, model, N, seed, axis, value), [])
        need(len(found) == 1, 'load_errors: not exactly one row', 'F4', family=family, model=model, N=N, seed=seed,
             axis=axis, value=value, variant=variant, found=len(found))
        return found[0]

    def load_errors(self, family, model, N, seed, axis, value, variant='base'):
        """OPENING_CARD:260 / RESULT_SHELLS: e of one path, a float or the table's own undefined string."""
        return self.load_error_row(family, model, N, seed, axis, value, variant)['e']

    # ---------------- G4 precision overrides (F7, OPENING_CARD:126; review B1) ----------------
    def g4_overrides(self):
        """precision_overrides of G4_FINAL (step 5) and G4_RECHECK (6e), each with its source; ids must be FINAL ids."""
        if self._overrides is None:
            out = []
            for source, stage, role in G4_SOURCES:
                for o in self.get(stage, role).get('precision_overrides') or []:
                    need(isinstance(o, dict) and isinstance(o.get('prediction_id'), str) and o.get('final') == PRECISION
                         and (o.get('rows') is None or isinstance(o['rows'], dict)), 'G4 precision override malformed', 'F4',
                         source=source, override=o)
                    out.append(dict(source=source, prediction_id=o['prediction_id'], final=o['final'], reason=o.get('reason'),
                                    rows=o.get('rows')))
            ids = {r['prediction_id'] for r in self.get('STEP4_STABILITY', 'FINAL.json')['rows']}
            unknown = [o for o in out if o['prediction_id'] not in ids]
            need(not unknown, 'G4 override names a prediction absent from FINAL.json', 'F4', overrides=unknown)
            self._overrides = out
        return self._overrides

    def accuracy_messages(self):
        """accuracy_message of step 5 and 6e (F7: '当前方案不满足精度要求'), with source; copied verbatim."""
        return [dict(source=source, message=self.get(stage, role)['accuracy_message'])
                for source, stage, role in G4_SOURCES if self.get(stage, role).get('accuracy_message')]

    def effective_final(self, prediction_id):
        """FINAL category with the G4 overrides laid over it (display only; nothing is recomputed).

        An override without `rows` makes the whole id 精度不足; one with `rows` (t_fail e2) changes only
        those rows, so the original category is kept and the changed rows are named."""
        row = self.final(prediction_id)
        ovs = [o for o in self.g4_overrides() if o['prediction_id'] == prediction_id]
        whole = [o for o in ovs if not o['rows']]
        partial = sorted({json.dumps(o['rows'], ensure_ascii=False, sort_keys=True) for o in ovs if o['rows']})
        if whole:
            effective = PRECISION
        elif partial:
            effective = '%s；其中 %s 改判为%s（F7）' % (row['final_category'], '、'.join(partial), PRECISION)
        else:
            effective = row['final_category']
        return dict(prediction_id=prediction_id, category=row.get('category'), final_category=row['final_category'],
                    effective_category=effective, overrides=ovs,
                    override_source='; '.join('%s（%s）' % (o['source'], o['reason']) for o in ovs) or '—')

    def decide(self, prediction_id, table, variant='base'):
        """OPENING_CARD:269: category, atomic conditions, margins of a locked decision (read, not recomputed).

        table: 'DECISIONS_MAIN' or 'DECISIONS_SUPPL'.  variant 'base' reads that table through base_item()
        (D10 unit ids such as S2-D2/e2/U_plus, S2-D1b/slow, P-S3.2/four_cell map to the nested D8/D9 entries);
        another variant reads the STABILITY.json row of that D10 unit id directly (Astra MUST_FIX 1)."""
        need(table in ('DECISIONS_MAIN', 'DECISIONS_SUPPL'), 'Unknown decision table', 'F4', table=table)
        if variant == 'base':
            return dict(base_item(self.get('STEP3_DECIDE', table+'.json'), prediction_id), variant='base', table=table)
        need(variant in VARIANTS, 'Unknown variant', 'F4', variant=variant)
        row = self.stability(prediction_id)
        req(row, ('prediction_id', 'source', 'category', 'atomic', 'counts'), 'STABILITY '+prediction_id)
        per = row.get('variant_category')
        if per is None:                     # D10 PASS_THROUGH units (P-Q2.4, D3-spectrum): no variant re-decision
            return dict(prediction_id=prediction_id, source=row['source'], category=row['category'], atomic=[],
                        counts=row['counts'], missing=[], variant=variant, table=table,
                        stability=req(row, ('stability',), 'STABILITY '+prediction_id)['stability'])
        need(isinstance(per, dict) and variant in per, 'Variant missing in STABILITY', 'F4', prediction_id=prediction_id, variant=variant)
        atomic = []
        for leaf in row['atomic']:
            req(leaf, ('name', 'value', 'margin', 'result', 'per_variant'), 'STABILITY %s leaf' % prediction_id)
            v = req(leaf['per_variant'], (variant,), 'STABILITY %s leaf %s per_variant' % (prediction_id, leaf['name']))[variant]
            req(v, ('value', 'margin', 'result'), 'STABILITY %s leaf %s %s' % (prediction_id, leaf['name'], variant))
            atomic.append(dict({k: leaf.get(k) for k in ('name', 'threshold', 'relation')},
                               **{k: v[k] for k in ('value', 'margin', 'result')}, base_value=leaf['value'],
                               base_margin=leaf['margin'], base_result=leaf['result']))
        return dict(prediction_id=prediction_id, source=row['source'], category=per[variant],
                    base_category=row['category'], atomic=atomic, counts=row['counts'], missing=[],
                    variant=variant, table=table)

    def stability(self, prediction_id):
        """OPENING_CARD:269: the STABILITY.json row (δ, δ<=|m|/10, boolean agreement per leaf)."""
        rows = [r for r in self.get('STEP4_STABILITY', 'STABILITY.json')['rows'] if r.get('prediction_id') == prediction_id]
        need(len(rows) == 1, 'stability: not exactly one row', 'F4', prediction_id=prediction_id, found=len(rows))
        return rows[0]

    def final(self, prediction_id):
        rows = [r for r in self.get('STEP4_STABILITY', 'FINAL.json')['rows'] if r.get('prediction_id') == prediction_id]
        need(len(rows) == 1, 'final: not exactly one row', 'F4', prediction_id=prediction_id, found=len(rows))
        return rows[0]

    def final_ids(self, prefix):
        return [r['prediction_id'] for r in self.get('STEP4_STABILITY', 'FINAL.json')['rows']
                if r['prediction_id'] == prefix or r['prediction_id'].startswith(prefix+'(') or r['prediction_id'].startswith(prefix+'/')]


def error_key(family, model, N, seed, axis, value):
    v = number(value)
    return (family, model, N, seed, axis, v if v is not None else value)


def _find_all(obj, prediction_id):
    found = []

    def walk(x):
        if isinstance(x, dict):
            if x.get('prediction_id') == prediction_id:
                found.append(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(obj)
    return found


def find_item(obj, prediction_id):
    """Exactly one nested dict with this prediction_id, else F4."""
    found = _find_all(obj, prediction_id)
    need(len(found) == 1, 'decide: prediction id not found exactly once', 'F4', prediction_id=prediction_id, found=len(found))
    return found[0]


BASE_FIELDS = ('prediction_id', 'source', 'category', 'atomic', 'counts', 'missing', 'rows')
# D10 unit ids whose D8/D9 entry carries no prediction_id of its own (stability.py:722 s_d2, :790 s_d1b, :820 s_s3).
NESTED_UNITS = (
    ('S2-D2/', 'S2-D2', lambda parent, rest: _nested(parent, ('models',)+tuple(rest.split('/')), 2)),
    ('S2-D1b/', 'S2-D1b', lambda parent, rest: _nested(parent, ('groups', rest), 1)),
    ('P-S3.2/four_cell', 'P-S3.2', lambda parent, rest: dict(category=req(parent, ('four_cell_category',), 'P-S3.2')['four_cell_category'],
                                                            wins=parent.get('wins'), field='four_cell_category')),
)


def _nested(parent, keys, parts):
    need(len(keys)-1 == parts, 'D10 unit id has the wrong number of parts', 'F4', keys=keys)
    node = parent
    for k in keys:
        need(isinstance(node, dict) and k in node, 'Nested D8/D9 entry missing', 'F4', path=keys, key=k)
        node = node[k]
    need(isinstance(node, dict) and 'category' in node, 'Nested D8/D9 entry has no category', 'F4', path=keys)
    return dict(node, field='/'.join(keys))


def base_item(table, prediction_id):
    """The D8/D9 base entry of a prediction or D10 unit id, copied (not recomputed).

    An id carried by exactly one nested entry (P-Q1.2(a), P-Q2.2/slow, P-Q2.3/GRU, ...) is that entry; the ids of
    NESTED_UNITS are mapped to models/groups/four_cell_category of their parent (Astra MUST_FIX 1).  Anything
    else, or an ambiguous id, is F4."""
    found = _find_all(table, prediction_id)
    need(len(found) <= 1, 'decide: prediction id found more than once', 'F4', prediction_id=prediction_id, found=len(found))
    if found:
        node = found[0]
        out = {k: node[k] for k in BASE_FIELDS if k in node}
        return dict(out, mapping='prediction_id')
    for prefix, parent_id, get in NESTED_UNITS:
        # 'X/' entries take any remainder (checked by get); the others match the full id exactly (narrow re-review 4)
        if (prediction_id.startswith(prefix) if prefix.endswith('/') else prediction_id == prefix) and prediction_id != parent_id:
            parent = find_item(table, parent_id)
            node = get(parent, prediction_id[len(prefix):])
            out = {k: node[k] for k in node if k != 'field'}
            out.update(prediction_id=prediction_id, source=parent['source'], parent=parent_id,
                       mapping='%s.%s' % (parent_id, node['field']))
            return out
    raise OpeningFailure('F4', 'decide: prediction id not found in the decision table', prediction_id=prediction_id)


def flatten_atomic(obj, path='', owner=None):
    """Every atomic condition {name, relation, result, ...} nested anywhere, with its JSON path and the
    nearest enclosing prediction_id (owner)."""
    out = []
    if isinstance(obj, dict):
        if {'name', 'relation', 'result'} <= set(obj):
            out.append(dict(path=path, name=obj['name'], value=obj.get('value'), threshold=obj.get('threshold'),
                            relation=obj['relation'], margin=obj.get('margin'), result=obj['result'], owner=owner))
            return out
        owner = obj.get('prediction_id', owner)
        for k, v in obj.items():
            out += flatten_atomic(v, path+'/'+str(k), owner)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += flatten_atomic(v, path+'[%d]' % i, owner)
    return out


def categories(obj, path=''):
    """Every nested {prediction_id, category} (sub-items included)."""
    out = []
    if isinstance(obj, dict):
        if 'prediction_id' in obj and 'category' in obj:
            out.append(dict(path=path, prediction_id=obj['prediction_id'], category=obj['category']))
        for k, v in obj.items():
            out += categories(v, path+'/'+str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += categories(v, path+'[%d]' % i)
    return out


# --------------------------------------------------------------------------------------
# Aggregates drawn in the figures (README_D13 约定 5-7; no decision is made from them)
# --------------------------------------------------------------------------------------
def median_or_undef(values):
    """MAIN_PROTOCOL median rule: middle, or the mean of the two middles; any undefined -> 不可定义."""
    if not values or any(not finite(v) for v in values):
        return UNDEF
    return float(statistics.median(values))


KIND_REASON = {
    'zero': '合法零值，对数轴画不出（数据未改，未加 epsilon）',
    'negative': '负值，对数轴画不出（数据未改）',
    'inf': '无穷，对数轴画不出（数据未改）',
    'missing': '上游表记录为不可定义（科学缺失，原字照录）',
    'missing_model': '上游缺模型分支（m3_dt.py:446-449，条文未定、需作者决定；原记录照录，无 log10R）',
    'inf_linear': '±无穷，线性轴画不出（数据未改）',
}

# The undefined/missing strings each field may carry, exactly as the upstream program writes them (Astra narrow
# re-review MUST_FIX 3).  Any other string, the empty string included, is F4.  None is accepted only where
# none_is_missing=True (D8 PQ21/PQ22, below).
MARKERS = {
    'ERRORS.e': ('分母为零', '不可定义'),        # test_errors.py:188-189; :259 zero truth norm; :463 failed path
    'MEDIANS.e': ('不可定义',),                 # test_errors.py:533 all paths failed or missing
    'PQ21.e_ut200': ('分母为零', '不可定义'),    # decide_main.py:190 copies ERRORS e; None when the row is absent
    'PQ21.D': (),                               # decide_main.py:133-134 c.number(): float or None, never a string
    'PQ22.e': (),                               # decide_main.py:333 t.error(): d8_d9_common.py:273-277 float or None
    'MASKS.D_decay': ('不可定义',),             # tstar_masks.py:187 UNDEFINED; :723
    'TAU_INV.r': ('不可定义',),                 # tau_inv.py:82 UNDEF; band() :174-183
    'DRIFT.drift_formal_D': ('MISSING',),       # m3_dt_open.py:119, :133 (MISSING = m3_dt.py:69)
    'P-Q2.5.k': ('MISSING',),                   # m3_dt.py:392 k=MISSING
    'M3.log10R': ('不可定义',),                 # m3_dt.py:141-144 ext_log10
    'D13': ('不可定义',),                       # this program: median_or_undef, e_c_u3, Fig. 6 ratio (UNDEF :135)
}
# m3_dt.py:446-449: a T with a missing model writes exactly this record, without log10R
M3_MISSING_RECORD = {'R': '缺模型（条文未定，需作者决定）', 'tier': '不可定义', 'direction': '不可定义'}
M3_TS = (.1, .2, .5, 1, 2, 5, 10, 20, 50, 200, 1000)         # m3_dt.py:72 TS (fixed upstream hold grid)


def value_kind(v, where, markers, none_is_missing=False):
    """'positive' | 'zero' | 'negative' | 'inf' for numbers; 'missing' for a string in `markers` (the exact text the
    upstream program writes for this field, MARKERS), and for None only where the upstream program writes None for
    an undefined value (D8 PQ21/PQ22 e and D fields, decide_main.py:190, :334).  Any other string ('', 'garbage',
    '0.1', ...), bool, dict, list, NaN or None elsewhere is a format error: F4 (Astra MUST_FIX 2, 5; narrow
    re-review MUST_FIX 3)."""
    need(isinstance(markers, tuple), 'value_kind: markers must be a tuple', 'F4', where=where)
    if v is None and none_is_missing:
        return 'missing'
    if isinstance(v, str):
        need(v in markers, 'String that is not an undefined marker the upstream program writes for this field', 'F4',
             where=where, value=v[:80], accepted=list(markers))
        return 'missing'
    need(not isinstance(v, bool) and isinstance(v, (int, float)), 'Value of the wrong type', 'F4', where=where, value=repr(v)[:80])
    v = float(v)
    need(not math.isnan(v), 'NaN in a locked table', 'F4', where=where)
    if v == math.inf:
        return 'inf'
    if v == -math.inf or v < 0:
        return 'negative'
    return 'zero' if v == 0 else 'positive'


def log_drawable(v, ident, skipped, field, markers, none_is_missing=False):
    """True when v can be drawn on a log axis; otherwise the point is listed with identity, raw value, kind, reason."""
    kind = value_kind(v, dict(ident, field=field), markers, none_is_missing)
    if kind == 'positive':
        return True
    skipped.append(dict(ident, field=field, value=v, kind=kind, reason=KIND_REASON[kind]))
    return False


def linear_drawable(v, ident, skipped, field, markers):
    """True when v can be drawn on a linear axis (zero and negative included); ±inf and markers are listed."""
    kind = value_kind(v, dict(ident, field=field), markers)
    if kind == 'missing' or (kind in ('inf', 'negative') and math.isinf(v)):
        kind = 'missing' if kind == 'missing' else 'inf_linear'
        skipped.append(dict(ident, field=field, value=v, kind=kind, reason=KIND_REASON[kind]))
        return False
    return True


def req(row, keys, where):
    """Every required key present (Astra MUST_FIX 2: a missing field is F4, never an empty default)."""
    need(isinstance(row, dict), 'Record is not an object', 'F4', where=where)
    missing = [k for k in keys if k not in row]
    need(not missing, 'Required field missing', 'F4', where=where, missing=missing)
    return row


def req_list(obj, key, where):
    req(obj, (key,), where)
    need(isinstance(obj[key], list), 'Field is not a list', 'F4', where=where, field=key)
    return obj[key]


def unique_keys(rows, keys, where):
    """{key tuple: row}; a repeated key is F4."""
    out = {}
    for r in rows:
        k = tuple(req(r, keys, where)[x] for x in keys)
        need(k not in out, 'Repeated record', 'F4', where=where, key=k)
        out[k] = r
    return out


def exact_set(found, expected, where):
    found, expected = set(found), set(expected)
    need(found == expected, 'Record set differs from the expected one', 'F4', where=where,
         missing=sorted(map(str, expected-found))[:20], extra=sorted(map(str, found-expected))[:20])


def e_c_u3(errors_by_ut):
    """S3:71  E_C(N,s) = 1/4 Σ_{UT∈U3} e_C(N,s,UT); undefined if any of the four is undefined."""
    vals = [errors_by_ut.get(u) for u in U3]
    if any(not finite(v) for v in vals):
        return UNDEF
    return math.fsum(vals)/4


def region_of(ut):
    if TRAIN_RANGE[0] <= ut <= TRAIN_RANGE[1]:
        return 'train'
    if ut in CROSS_TSTAR:
        return 'cross'
    if ut in SATURATION:
        return 'saturation'
    return 'other'


def load_tstar_function():
    """tstar() of m1s/a2_gates.py (pinned), the generator's own function (OPENING_CARD:230), from source only."""
    raw = (ROOT/'m1s/a2_gates.py').read_bytes()
    need(sha(raw) == PINNED['m1s/a2_gates.py'], 'a2_gates.py changed', 'F4')
    tree = ast.parse(raw.decode('utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'tstar')
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'm1s/a2_gates.py', 'exec'), namespace)
    return namespace['tstar']


# --------------------------------------------------------------------------------------
# Style and saving
# --------------------------------------------------------------------------------------
def apply_style():
    plt.rcParams.update(RC)
    found = font_manager.findfont(font_manager.FontProperties(family='Times New Roman'), fallback_to_default=False)
    need(Path(found).is_file(), 'Times New Roman not available', 'F4')
    return found


def shade(color, k, n):
    """k-th of n shades from light to the full colour (N ordering inside one model)."""
    r, g, b = to_rgb(color)
    f = .35+.65*(k+1)/n
    return (1-f+f*r, 1-f+f*g, 1-f+f*b)


def panel(ax, letter, title=''):
    ax.set_title((('(%s) ' % letter if letter else '')+title).rstrip(), loc='left')


def small_text(fig):
    """Visible text below 7 pt (figstyle_v16 MIN_TEXT_PT)."""
    out = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_TEXT_PT-1e-9:
            out.append((t.get_fontsize(), t.get_text()[:30]))
    return out


COMMON_CAPTION = '配色为语义模型色（README_D13 约定 9），图中文字用英文（约定 10）；只作展示，不进入判定。'
CAPTIONS = {
    'FIG_1': '纯公式示意（作者决定 3，2026-11-10）：MAIN_PREDICTIONS:27 的区间与 a2_gates.tstar 的 t*(y0) 曲线；第 7 步不读真解，不画路径波形。',
    'FIG_2': '每个种子一个点；线为种子中位数（任一种子不可定义即不画该点，约定 8）；N* 取 DECISIONS_MAIN P-Q1.2 N_star；B 注 k/12 有效起点。',
    'FIG_3': '虚线为 main/axis_UT/11 第 0 次休止的 t*_ref，仅作示意（约定 12）；线为种子中位数（约定 8）；t_fail 不画，只写进 JSON（作者决定 5，2026-11-10）。',
    'FIG_4': 'D = |log10(τ_slow/t*_ref)|、D_decay = |log10(τ_decay/t*_ref)|（MAIN_PREDICTIONS:30，tstar_masks.py:770）；D 轴为线性，D = 0 照画；'
             'D = ∞ 单列在右；未画的点逐条记进 FIG_4.json（not_plotted，含原因）。',
    'FIG_5': '色标 k = drift_GRU > drift_RNO 的种子数（m3_dt.py:394）；(d) 为补充前瞻检验（SUPP_M3_DT_V1）。',
    'FIG_6': 'Fx/F0 之比 = Fx 种子中位数 / F0 种子中位数（逐模型、N、UT），只作展示，不进入判定（约定 17）；阴影为 U+。',
    'FIG_7': 'E_C(N,s) = 1/4 Σ_{U3} e（S3:71），不用 U+；短横为种子中位数，任一种子不可定义即不画（约定 8）。',
}
# Every non-empty axis and colour-bar label of each figure, exactly (review S8, M2, M3).
D_LABEL = r'$D = |\log_{10}(\tau_{\rm slow}/t^*_{\rm ref})|$'
D_DECAY_LABEL = r'$D_{\rm decay} = |\log_{10}(\tau_{\rm decay}/t^*_{\rm ref})|$'
K_LABEL = 'seeds with drift GRU > RNO (k of 5)'
FIGURE_LABELS = {
    'FIG_1': {'rest duration UT (s)', r'$y_0 = p - q^{vp}$ after unloading', r'finite arrival time $t^*$ (s)'},
    'FIG_2': {'training paths N', 'ID error e (median over 16 paths)'},
    'FIG_3': {'rest duration UT (s)', 'error e'},
    'FIG_4': {D_LABEL, 'e(UT = 200 s)', D_DECAY_LABEL, 'e(S1 path, UT = 200 s)', 'e(UT = 50 s)', 'e(UT = 1000 s)',
              'training paths N', r'$r$ (SUPP_TAU_INV)'},
    'FIG_5': {'hold duration T (s)', r'drift $D$', 'T (s)', 'N', K_LABEL, r'$\log_{10} R$'},
    'FIG_6': {'UT (s)', r'median$_s\,e_{Fx}$ / median$_s\,e_{F0}$'},
    'FIG_7': {'training paths N', r'$E_C(N,s)=\frac{1}{4}\sum_{UT\in U_3} e$'},
}


def figure_labels(fig):
    out = set()
    for ax in fig.axes:
        for label in (ax.get_xlabel(), ax.get_ylabel()):
            if label.strip():
                out.add(label)
    return out


def save_figure(fig, out, name, mode):
    """PDF, SVG, PNG at 160 mm; refuses text below 7 pt and labels other than FIGURE_LABELS; returns output rows."""
    if name in FIGURE_LABELS:
        got = figure_labels(fig)
        need(got == FIGURE_LABELS[name], 'Axis or colour-bar labels differ from the fixed text', 'F4', name=name,
             unexpected=sorted(got-FIGURE_LABELS[name]), missing=sorted(FIGURE_LABELS[name]-got))
    if mode != 'FORMAL':
        fig.suptitle('CONSTRUCTED INPUT - not a test result', x=.995, ha='right', fontsize=7, color='#C00000')
    w, _ = fig.get_size_inches()
    need(abs(w-WIDTH) < 1e-9, 'Figure width is not 160 mm', 'F4', name=name, width=w)
    small = small_text(fig)
    need(not small, 'Text below 7 pt', 'F4', name=name, small=small)
    rows = []
    for ext in ('pdf', 'svg', 'png'):
        path = Path(out)/'figures'/('%s.%s' % (name, ext))
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {'pdf': {'CreationDate': None, 'ModDate': None}, 'svg': {'Date': None}, 'png': {}}[ext]
        with path.open('xb') as stream:
            fig.savefig(stream, format=ext, dpi=600, metadata=meta)
        raw = path.read_bytes()
        rows.append(dict(role='%s.%s' % (name, ext), path=str(path), sha256=sha(raw), bytes=len(raw)))
    plt.close(fig)
    return rows


def new_figure(rows, cols, height_mm):
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH, height_mm*MM), constrained_layout=True, squeeze=False)
    return fig, axes


def log_ok(values):
    return [v for v in values if finite(v) and v > 0]


# --------------------------------------------------------------------------------------
# Figures (each returns (output rows, record))
# --------------------------------------------------------------------------------------
FINAL_EXTRAS = ('rows', 'unresolved', 'group_counts', 'zero_changes', 'stability')    # D10 Item.close extra fields


def record_decisions(T, ids):
    """Decision record attached to a figure: base decision, FINAL category, G4-effective category, read only."""
    out = []
    for table, pid in ids:
        item = dict(prediction_id=pid, table=table, base=T.decide(pid, table), final=[], effective=[])
        for fid in T.final_ids(pid):
            row = T.final(fid)
            item['final'].append({k: row[k] for k in ('prediction_id', 'category', 'final_category')+FINAL_EXTRAS if k in row})
            item['effective'].append(T.effective_final(fid))
        out.append(item)
    return out


def fig1(T, out, mode):
    """Rest-duration axis with the predefined regions and t*_ref; t*(y0) of the generator (HR finite arrival time)."""
    tstar = load_tstar_function()
    rows = T.get('STEP1_TSTAR_MASKS', 'TSTAR_REF.json')['rows']
    checks = []
    for r in rows:
        y0 = r.get('y0_L2')
        if finite(y0) and y0 >= 0:
            again = tstar(float(y0))
            checks.append(dict(path_key=r['path_key'], rest_ordinal=r['rest_ordinal'],
                               same=float(again).hex() == float(r['tstar_recomputed']).hex()))
    need(all(c['same'] for c in checks), 'tstar() of a2_gates does not reproduce TSTAR_REF', 'F4', rows=[c for c in checks if not c['same']])
    fig, axes = new_figure(1, 2, 62)
    ax = axes[0, 0]
    ax.axvspan(*TRAIN_RANGE, color=REGION_COLOR['train'], lw=0, label='training rests [0.2, 2] s')
    ax.axvspan(min(CROSS_TSTAR), max(CROSS_TSTAR), color=REGION_COLOR['cross'], lw=0, label=r'cross-$t^*$ {5, 20, 50} s')
    ax.axvspan(min(SATURATION), max(SATURATION), color=REGION_COLOR['saturation'], lw=0, label='saturation {200, 1000} s')
    ax.plot(UT_GRID, [1]*len(UT_GRID), 'o', color='#000000', ms=3.5, label='UT grid (13)')
    ax.plot(U_PLUS, [.7]*len(U_PLUS), 's', color='#767676', ms=3.2, label=r'S2 $U^+$')
    ax.plot(U3, [.4]*len(U3), 'v', color='#CC79A7', ms=3.5, label=r'S3 $U_3$')
    marks = []
    for key, y in (('main/axis_UT/11', 1.15), ('S1/new_prefix/00', 1.3), ('S2/axis/11', .85)):
        hit = [r for r in rows if r['path_key'] == key and r['rest_ordinal'] == 0 and finite(r.get('tstar_ref'))]
        if hit:
            ax.axvline(hit[0]['tstar_ref'], color='#0072B2', lw=.8, ls=':')
            ax.text(hit[0]['tstar_ref'], y, r'$t^*_{\rm ref}$ '+key, fontsize=7, rotation=0, ha='left', va='center')
            marks.append(dict(path_key=key, tstar_ref=hit[0]['tstar_ref']))
    ax.set_xscale('log')
    ax.set_ylim(0, 1.5)
    ax.set_yticks([])
    ax.set_xlabel('rest duration UT (s)')
    ax.legend(loc='upper left', frameon=False, fontsize=7, ncol=1, bbox_to_anchor=(0, .62))
    panel(ax, 'a', 'Rest-duration axis')
    ax = axes[0, 1]
    ys = [float(r['y0_L2']) for r in rows if finite(r.get('y0_L2')) and r['y0_L2'] > 0]
    if ys:
        lo, hi = min(ys)/3, max(ys)*3
        grid = np.geomspace(lo, hi, 200)
        ax.plot(grid, [tstar(float(y)) for y in grid], color='#000000', lw=1, label=r'$t^*(y_0)$ (a2_gates.tstar)')
        ax.plot(ys, [tstar(y) for y in ys], 'o', color='#D55E00', ms=3, label=r'TSTAR_REF rows ($y_0$ at $L_2$)')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(frameon=False, loc='upper left')
    ax.set_xlabel(r'$y_0 = p - q^{vp}$ after unloading')
    ax.set_ylabel(r'finite arrival time $t^*$ (s)')
    panel(ax, 'b', 'HR finite-time arrival')
    rec = dict(figure='Fig. 1', regions=dict(train=TRAIN_RANGE, cross=CROSS_TSTAR, saturation=SATURATION, source='MAIN_PREDICTIONS_V1.md:27'),
               tstar_marks=marks, tstar_reproduced=len(checks), tstar_source=dict(file='m1s/a2_gates.py', sha256=PINNED['m1s/a2_gates.py']),
               path_waveform='不画（纯公式示意，作者决定 3，2026-11-10）')
    return save_figure(fig, out, 'FIG_1', mode), rec


def fig2(T, out, mode):
    """ID error vs N, every seed drawn, N* marks (RESULT_SHELLS Fig. 2)."""
    all_rows = req_list(T.get('STEP2B_ERRORS', 'MEDIANS.json'), 'rows', 'MEDIANS')
    medians = [r for r in all_rows if req(r, ('family', 'axis'), 'MEDIANS')['family'] == 'main' and r['axis'] == 'ID']
    # exactly the expected (model, N, seed): a missing, repeated or extra seed is F4 (M1; Astra MUST_FIX 2)
    index = unique_keys(medians, ('model', 'N', 'seed'), 'MEDIANS main/ID')
    exact_set(index, [(m, n, s) for m in MAIN_MODELS for n in NS for s in expected_seeds('main', m)], 'MEDIANS main/ID')
    for r in medians:
        req(r, ('e', 'valid_starts', 'path_count', 'missing_count'), 'MEDIANS main/ID')
    q12 = T.decide('P-Q1.2', 'DECISIONS_MAIN')
    nstar = req(find_item(T.get('STEP3_DECIDE', 'DECISIONS_MAIN.json'), 'P-Q1.2'), ('N_star',), 'P-Q1.2')['N_star']
    need(isinstance(nstar, dict), 'P-Q1.2 N_star is not an object', 'F4')
    fig, axes = new_figure(1, 2, 70)
    plotted, undefined = [], []
    for ax, models, letter, title in ((axes[0, 0], LEARNING, 'a', 'Learning models (five seeds each)'),
                                      (axes[0, 1], B_MODELS, 'b', 'Baselines B1-B3 (selected start, k/12 valid)')):
        for j, model in enumerate(models):
            rows = [index[(model, n, s)] for n in NS for s in expected_seeds('main', model)]
            off = 1+.06*(j-(len(models)-1)/2)
            ok = [r for r in rows if log_drawable(r['e'], dict(model=model, N=r['N'], seed=r['seed']), undefined, 'e', MARKERS['MEDIANS.e'])]
            ax.plot([r['N']*off for r in ok], [r['e'] for r in ok], MODEL_MARKER[model], color=MODEL_COLOR[model], ms=3, alpha=.85,
                    mfc='none' if model in B_MODELS else MODEL_COLOR[model])
            line = []
            for n in NS:
                m = median_or_undef([r['e'] for r in rows if r['N'] == n])
                if log_drawable(m, dict(model=model, N=n, seed='median'), undefined, 'seed median of e', MARKERS['D13']):
                    line.append((n, m))
            if line:
                ax.plot([n for n, _ in line], [m for _, m in line], '-', color=MODEL_COLOR[model], lw=1, label=model)
            if model in B_MODELS:
                for r in ok:
                    if r['valid_starts'] is not None:
                        ax.annotate('%s/12' % r['valid_starts'], (r['N'], r['e']), fontsize=7, xytext=(3, 2), textcoords='offset points')
            if model in nstar and finite(nstar[model]):
                ax.axvline(nstar[model]*off, color=MODEL_COLOR[model], lw=.8, ls=':')
            plotted += [dict(model=model, N=r['N'], seed=r['seed'], e=r['e'], path_count=r.get('path_count'),
                             missing_count=r.get('missing_count'), valid_starts=r.get('valid_starts')) for r in rows]
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(NS)
        ax.set_xticklabels([str(n) for n in NS])
        ax.set_xlabel('training paths N')
        ax.set_ylabel('ID error e (median over 16 paths)')
        ax.legend(frameon=False, loc='best')
        panel(ax, letter, title)
    rec = dict(figure='Fig. 2', points=plotted, not_plotted=undefined, N_star=nstar, N_star_source='DECISIONS_MAIN P-Q1.2 N_star',
               decisions=record_decisions(T, [('DECISIONS_MAIN', 'P-Q1.1'), ('DECISIONS_MAIN', 'P-Q1.2')]), q12_category=q12['category'])
    return save_figure(fig, out, 'FIG_2', mode), rec


def ut_series(T, family, axis, model, n, seed, uts=UT_GRID, variant='base'):
    """e at every value of the axis; a missing row (wrong axis name, wrong value type, absent path) is F4 (M1).
    Only an e the table itself records as undefined may later be listed as not plotted."""
    return {u: T.load_errors(family, model, n, seed, axis, u, variant=variant) for u in uts}


def expected_seeds(family, model):
    return (None,) if model in B_MODELS else EXPECTED_SEEDS[family]


def fig3(T, out, mode):
    """Error vs UT, all 13 points; training / cross-t* / saturation regions (RESULT_SHELLS Fig. 3)."""
    fig, axes = new_figure(4, 2, 210)
    tref = [r for r in T.get('STEP1_TSTAR_MASKS', 'TSTAR_REF.json')['rows'] if r['path_key'] == 'main/axis_UT/11' and r['rest_ordinal'] == 0]
    points, missing = [], []
    for k, model in enumerate(MAIN_MODELS):
        ax = axes[k//2, k % 2]
        ax.axvspan(*TRAIN_RANGE, color=REGION_COLOR['train'], lw=0)
        ax.axvspan(min(CROSS_TSTAR), max(CROSS_TSTAR), color=REGION_COLOR['cross'], lw=0)
        ax.axvspan(min(SATURATION), max(SATURATION), color=REGION_COLOR['saturation'], lw=0)
        if tref and finite(tref[0].get('tstar_ref')):
            ax.axvline(tref[0]['tstar_ref'], color='#000000', lw=.7, ls=':')
        for j, n in enumerate(NS):
            col = shade(MODEL_COLOR[model], j, len(NS))
            per_seed = []
            for seed in expected_seeds('main', model):
                s = ut_series(T, 'main', 'UT', model, n, seed)
                per_seed.append(s)
                xs = [u for u in UT_GRID if log_drawable(s[u], dict(model=model, N=n, seed=seed, UT=u), missing, 'e', MARKERS['ERRORS.e'])]
                ax.plot(xs, [s[u] for u in xs], '.', color=col, ms=2.5)
                points += [dict(model=model, N=n, seed=seed, UT=u, e=s[u], region=region_of(u)) for u in UT_GRID]
            line = []
            for u in UT_GRID:
                m = median_or_undef([s[u] for s in per_seed])
                if log_drawable(m, dict(model=model, N=n, seed='median', UT=u), missing, 'seed median of e', MARKERS['D13']):
                    line.append((u, m))
            if line:
                ax.plot([u for u, _ in line], [m for _, m in line], '-', color=col, lw=1, label='N=%d' % n)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('rest duration UT (s)')
        ax.set_ylabel('error e')
        ax.legend(frameon=False, fontsize=7, ncol=2, loc='upper left')
        panel(ax, 'abcdefg'[k], model+(' (seed-median lines; B: one start)' if k == 0 else ''))
    ax = axes[3, 1]
    ax.axis('off')
    for (lab, c) in (('training rests [0.2, 2] s', REGION_COLOR['train']), (r'cross-$t^*$ {5, 20, 50} s', REGION_COLOR['cross']),
                     ('saturation {200, 1000} s', REGION_COLOR['saturation'])):
        ax.fill_between([], [], color=c, label=lab)
    ax.plot([], [], ':', color='#000000', lw=.7, label=r'$t^*_{\rm ref}$ main/axis_UT/11, rest 0')
    ax.legend(frameon=False, loc='center')
    rec = dict(figure='Fig. 3', points=points, not_plotted=missing,
               decisions=record_decisions(T, [('DECISIONS_MAIN', 'P-Q1.3'), ('DECISIONS_MAIN', 'P-Q1.4'),
                                              ('DECISIONS_MAIN', 'P-Q2.4'), ('DECISIONS_MAIN', 't_fail')]),
               t_fail=t_fail_record(T),
               t_fail_marks='不画，只记录（作者决定 5，2026-11-10）', tstar_line=dict(path_key='main/axis_UT/11', rest_ordinal=0, note='仅作示意（约定 12）'))
    return save_figure(fig, out, 'FIG_3', mode), rec


def override_matches(row, overrides):
    """G4 overrides that cover this row: no `rows` (whole id) or every key of `rows` equal (F7; copied, not recomputed)."""
    return [dict(source=o['source'], rows=o['rows'], final=o['final'], reason=o['reason']) for o in overrides
            if not o['rows'] or all(k in row and row[k] == v for k, v in o['rows'].items())]


def t_fail_record(T):
    """Every (model, N, seed) row of t_fail: the D8 row as locked, D10's final_t_fail, and the G4 F7 overrides covering
    it (Astra MUST_FIX 3).  Nothing is recomputed and nothing is drawn (作者决定 5)."""
    base = T.decide('t_fail', 'DECISIONS_MAIN')
    d8_rows = unique_keys(req_list(base, 'rows', 't_fail DECISIONS_MAIN'), ('model', 'N', 'seed'), 't_fail DECISIONS_MAIN rows')
    final = T.final('t_fail')
    d10_rows = unique_keys(req_list(final, 'rows', 't_fail FINAL'), ('model', 'N', 'seed'), 't_fail FINAL rows')
    exact_set(d10_rows, d8_rows, 't_fail FINAL rows vs DECISIONS_MAIN rows')
    overrides = [o for o in T.g4_overrides() if o['prediction_id'] == 't_fail']
    rows = []
    for key in sorted(d8_rows, key=lambda k: (MAIN_MODELS.index(k[0]) if k[0] in MAIN_MODELS else 99, k[1], -1 if k[2] is None else k[2])):
        d8_row, d10_row = d8_rows[key], req(d10_rows[key], ('t_fail', 'final_t_fail'), 't_fail FINAL row %s' % (key,))
        req(d8_row, ('t_fail',), 't_fail DECISIONS_MAIN row %s' % (key,))
        need(d10_row['t_fail'] == d8_row['t_fail'], 'FINAL t_fail differs from the locked D8 row', 'F4', key=key,
             d8=d8_row['t_fail'], d10=d10_row['t_fail'])
        rows.append(dict(model=key[0], N=key[1], seed=key[2], t_fail=d8_row['t_fail'], final_t_fail=d10_row['final_t_fail'],
                         g4_override=override_matches(d8_row, overrides), d8_row=d8_row))
    e = T.effective_final('t_fail')
    return dict(category=base['category'], final_category=final['final_category'], effective_category=e['effective_category'],
                unresolved=final.get('unresolved'), overrides=overrides, rows=rows,
                overridden_rows=sum(bool(r['g4_override']) for r in rows),
                source=dict(d8='DECISIONS_MAIN t_fail rows', d10='FINAL.json t_fail rows (final_t_fail)', g4=[s for s, _, _ in G4_SOURCES]))


def _scatter_inf(ax, rows, xkey, ykey, label_inf, xmarkers, ymarkers, none_is_missing=False):
    """x = D = |log10(tau/t*_ref)| >= 0 on a linear axis, so D = 0 is drawn (review M2); x = +inf in a separate
    column at the right (RESULT_SHELLS Fig. 4); y on a log axis.  Every row not drawn is returned with its reason."""
    fin, inf, skipped = [], [], []
    for r in rows:
        ident = dict(model=r.get('model'), N=r.get('N'), seed=r.get('seed'), x=r.get(xkey))
        if not log_drawable(r.get(ykey), ident, skipped, ykey, ymarkers, none_is_missing):
            continue
        kind = value_kind(r.get(xkey), dict(ident, field=xkey), xmarkers, none_is_missing)
        if kind == 'inf':
            inf.append(r)
        elif kind in ('positive', 'zero'):                  # D = 0 is legal and drawn on the linear axis
            fin.append(r)
        else:
            need(kind == 'missing', 'D < 0 contradicts D = |log10(tau/t*_ref)|', 'F4', where=dict(ident, field=xkey))
            skipped.append(dict(ident, field=xkey, value=r.get(xkey), y=r.get(ykey), kind=kind, reason=KIND_REASON['missing']))
    xmax = max([r[xkey] for r in fin], default=1.)
    col = xmax*1.3+.3
    for model in sorted({r['model'] for r in fin+inf}):
        f = [r for r in fin if r['model'] == model]
        i = [r for r in inf if r['model'] == model]
        ax.plot([r[xkey] for r in f], [r[ykey] for r in f], MODEL_MARKER.get(model, 'o'), color=MODEL_COLOR.get(model, '#000'), ms=3.2, label=model)
        ax.plot([col]*len(i), [r[ykey] for r in i], MODEL_MARKER.get(model, 'o'), color=MODEL_COLOR.get(model, '#000'), ms=3.2, mfc='none')
    ax.set_yscale('log')
    ax.set_xlim(left=min(0., -.03*col))
    if inf:
        ax.axvline((xmax+col)/2, color='#767676', lw=.6, ls='--')
        ax.text(col, ax.get_ylim()[1], label_inf, fontsize=7, ha='center', va='top')
    return len(fin), len(inf), skipped


def fig4(T, out, mode):
    """D vs e(200), model colours, +inf column; decay-subspectrum facet (S1); P-Q2.2 groups; SUPP_TAU_INV panel."""
    unit_keys = [(m, n, s) for m in ('GRU', 'RNO', 'e2') for n in NS for s in EXPECTED_SEEDS['main']]   # D8 decide_main.py:325-330
    pq21 = T.get('STEP3_DECIDE', 'PQ21_TABLE.json')
    pq21_rows = unique_keys(req_list(pq21, 'rows', 'PQ21_TABLE'), ('model', 'N', 'seed'), 'PQ21_TABLE rows')
    exact_set(pq21_rows, unit_keys, 'PQ21_TABLE rows')
    rows, not_valid = [], []
    for key, r in sorted(pq21_rows.items()):
        req(r, ('valid', 'D', 'e_ut200', 'state', 'reason'), 'PQ21_TABLE row %s' % (key,))
        need(isinstance(r['valid'], bool), 'PQ21 valid is not a boolean', 'F4', key=key)
        if r['valid']:
            rows.append(r)
        else:                                         # D8 marks the cell invalid: scientific missing, recorded as is
            not_valid.append(dict(model=key[0], N=key[1], seed=key[2], D=r['D'], e_ut200=r['e_ut200'], state=r['state'],
                                  missing_kind=r.get('missing_kind'), reason=r['reason'], kind='upstream_invalid',
                                  why='D8 PQ21_TABLE valid=False（上游记录的科学缺失）'))
    fig, axes = new_figure(2, 2, 130)
    ax = axes[0, 0]
    n_fin, n_inf, skip_a = _scatter_inf(ax, rows, 'D', 'e_ut200', r'$D=\infty$', MARKERS['PQ21.D'], MARKERS['PQ21.e_ut200'], none_is_missing=True)
    skip_a = not_valid+skip_a
    ax.set_xlabel(D_LABEL)
    ax.set_ylabel('e(UT = 200 s)')
    ax.legend(frameon=False, loc='lower right')
    panel(ax, 'a', 'P-Q2.1 (valid cells)')
    ax = axes[0, 1]
    masks_tab = T.get('STEP1_TSTAR_MASKS', 'MASKS.json')
    variants = req(masks_tab, ('variants',), 'MASKS')['variants']
    masks = req_list(req(variants, ('base',), 'MASKS variants')['base'], 'S1', 'MASKS base')
    s1_index = unique_keys(masks, ('model', 'N', 'seed'), 'MASKS base S1')
    exact_set(s1_index, [(m, n, s) for m in ('GRU', 'RNO', 'e2') for n in NS for s in EXPECTED_SEEDS['S1']], 'MASKS base S1')
    s1, skip_b = [], []
    for key, m in sorted(s1_index.items()):
        req(m, ('spectral_valid', 'D_decay', 'missing_kind', 'reason'), 'MASKS S1 %s' % (key,))
        need(isinstance(m['spectral_valid'], bool), 'MASKS spectral_valid is not a boolean', 'F4', key=key)
        e = T.load_errors('S1', key[0], key[1], key[2], *S1_KEY)        # missing row: F4 (M1)
        if not m['spectral_valid']:
            skip_b.append(dict(model=key[0], N=key[1], seed=key[2], D_decay=m['D_decay'], e=e, missing_kind=m['missing_kind'],
                               reason=m['reason'], kind='upstream_invalid', why='MASKS spectral_valid=False（上游记录的科学缺失）'))
            continue
        s1.append(dict(model=key[0], N=key[1], seed=key[2], D_decay=m['D_decay'], e=e))
    s_fin, s_inf, skip_b2 = _scatter_inf(ax, s1, 'D_decay', 'e', r'$D_{\rm decay}=\infty$', MARKERS['MASKS.D_decay'], MARKERS['ERRORS.e'])
    skip_b += skip_b2
    ax.set_xlabel(D_DECAY_LABEL)
    ax.set_ylabel('e(S1 path, UT = 200 s)')
    panel(ax, 'b', 'S-Q2.1-decay facet (S1, seeds 10-14)')
    ax = axes[1, 0]
    pq22 = T.get('STEP3_DECIDE', 'PQ22_TABLE.json')
    pq22_rows = unique_keys(req_list(pq22, 'rows', 'PQ22_TABLE'), ('model', 'N', 'seed'), 'PQ22_TABLE rows')
    exact_set(pq22_rows, unit_keys, 'PQ22_TABLE rows')                     # D8 decide_main.py:325-330
    g_rows, skip_c = [], []
    for key, r in sorted(pq22_rows.items()):
        req(r, ('group', 'state', 'kind', 'e_ut50', 'e_ut1000', 'reason'), 'PQ22_TABLE row %s' % (key,))
        need(r['group'] in PQ22_GROUPS, 'PQ22 group outside the D8 enumeration', 'F4', key=key, group=r['group'])
        ident = dict(model=key[0], N=key[1], seed=key[2], group=r['group'])
        if r['state'] != 'classified':                  # D8 left the cell out of every group: scientific missing
            skip_c.append(dict(ident, state=r['state'], kind_d8=r['kind'], e_ut50=r['e_ut50'], e_ut1000=r['e_ut1000'],
                               reason=r['reason'], kind='upstream_unclassified', why='D8 PQ22 state≠classified（上游记录）'))
            continue
        if (log_drawable(r['e_ut50'], ident, skip_c, 'e_ut50', MARKERS['PQ22.e'], True)
                & log_drawable(r['e_ut1000'], ident, skip_c, 'e_ut1000', MARKERS['PQ22.e'], True)):
            g_rows.append(r)
    for group, mk in (('slow', 'o'), ('fast', 's'), ('middle', '.')):
        g = [r for r in g_rows if r.get('group') == group]
        ax.plot([r['e_ut50'] for r in g], [r['e_ut1000'] for r in g], mk, color={'slow': '#0072B2', 'fast': '#D55E00', 'middle': '#B0B0B0'}[group],
                ms=3, label=group)
    if g_rows:
        lim = [min(min(r['e_ut50'], r['e_ut1000']) for r in g_rows)/2, max(max(r['e_ut50'], r['e_ut1000']) for r in g_rows)*2]
        ax.plot(lim, lim, '-', color='#000000', lw=.6)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(frameon=False, loc='best')
    ax.set_xlabel('e(UT = 50 s)')
    ax.set_ylabel('e(UT = 1000 s)')
    panel(ax, 'c', 'P-Q2.2 groups (by locked decay group)')
    ax = axes[1, 1]
    tau_inv = T.get('STEP6_TAU_INV', 'DECISION.json')
    # tau_inv_open.decide (:137-147): 75 units x q in {eq, w}, scalar r or the undefined text
    units = unique_keys(req_list(tau_inv, 'per_unit', 'SUPP_TAU_INV DECISION'), ('model', 'N', 'seed', 'q'), 'SUPP_TAU_INV per_unit')
    exact_set(units, [k+(q,) for k in unit_keys for q in ('eq', 'w')], 'SUPP_TAU_INV per_unit')
    req(tau_inv, ('summary', 'correlation'), 'SUPP_TAU_INV DECISION')
    drawn, skip_d = 0, []
    for model in ('GRU', 'RNO', 'e2'):
        for k, q in enumerate(('eq', 'w')):
            vals = []
            for (m, n, s, qq), x in sorted(units.items()):
                if m == model and qq == q and linear_drawable(req(x, ('r',), 'SUPP_TAU_INV unit')['r'],      # r = log10 ratio
                                                              dict(model=m, N=n, seed=s, q=q), skip_d, 'r', MARKERS['TAU_INV.r']):
                    vals.append((n, x['r']))
            drawn += len(vals)
            ax.plot([n*(1.04 if k else .96) for n, _ in vals], [v for _, v in vals], MODEL_MARKER[model], color=MODEL_COLOR[model],
                    ms=3, mfc='none' if k else MODEL_COLOR[model], label='%s r_%s' % (model, q) if vals else None)
    ax.set_xscale('log', base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.axhline(0, color='#767676', lw=.6)                       # linear y: r = log10(tau_new/tau_slow), tau_inv.py:182
    if drawn:
        ax.legend(frameon=False, fontsize=7, ncol=3, loc='best')
    else:
        ax.text(.5, .5, 'no numeric r in SUPP_TAU_INV DECISION.per_unit', transform=ax.transAxes, ha='center', fontsize=7)
    ax.set_xlabel('training paths N')
    ax.set_ylabel(r'$r$ (SUPP_TAU_INV)')
    panel(ax, 'd', 'SUPP_TAU_INV_V1 (suppl. analysis)')
    rec = dict(figure='Fig. 4', pq21_rows=len(pq21_rows), plotted_finite=n_fin, plotted_inf=n_inf, not_valid=len(not_valid),
               not_plotted=dict(pq21=skip_a, s1=skip_b, pq22=skip_c, tau_inv=skip_d), D_definition='|log10(tau/t*_ref)| (MAIN_PREDICTIONS:30; tstar_masks.py:770)',
               s1=dict(points=s1, finite=s_fin, inf=s_inf, key=S1_KEY), pq22_points=len(g_rows), tau_inv_points=drawn,
               decisions=record_decisions(T, [('DECISIONS_MAIN', 'P-Q2.1'), ('DECISIONS_MAIN', 'P-Q2.2'), ('DECISIONS_SUPPL', 'S-Q2.1-decay')]),
               supp_tau_inv=dict(label='补充分析（SUPP_TAU_INV_V1）', summary=tau_inv.get('summary'), correlation=tau_inv.get('correlation')))
    return save_figure(fig, out, 'FIG_4', mode), rec


def fig5(T, out, mode):
    """Hold drift vs duration, two prefixes; 55-combination heat map; SUPP_M3_DT panel."""
    drift = unique_keys(req_list(T.get('STEP0_M3_DRIFT', 'DRIFT.json'), 'rows', 'DRIFT'), ('model', 'N', 'seed', 'prefix', 'T'), 'DRIFT rows')
    holds = M3_TS                                               # fixed grid m3_dt.py:72, never taken from the data
    need(all(value_kind(k[4], 'DRIFT T', ()) == 'positive' for k in drift), 'DRIFT hold duration T not a positive number', 'F4')
    exact_set(drift, [(m, n, s, p, t) for m in ('GRU', 'RNO') for n in NS for s in EXPECTED_SEEDS['main']
                      for p in ('H_el', 'H_pl') for t in holds], 'DRIFT rows')
    fig, axes = new_figure(2, 2, 130)
    pts, skip_drift = [], []
    for ax, prefix, letter in ((axes[0, 0], 'H_el', 'a'), (axes[0, 1], 'H_pl', 'b')):
        for model in ('GRU', 'RNO'):
            for j, n in enumerate(NS):
                rows = [drift[(model, n, s, prefix, t)] for s in EXPECTED_SEEDS['main'] for t in holds]
                ok = [r for r in rows if log_drawable(req(r, ('drift_formal_D',), 'DRIFT row')['drift_formal_D'],
                                                      dict(model=model, N=n, seed=r['seed'], prefix=prefix, T=r['T']), skip_drift, 'drift_formal_D',
                                                      MARKERS['DRIFT.drift_formal_D'])]
                ax.plot([r['T'] for r in ok], [r['drift_formal_D'] for r in ok], MODEL_MARKER[model],
                        color=shade(MODEL_COLOR[model], j, len(NS)), ms=2.5, label='%s N=%d' % (model, n) if ok else None)
                pts += [dict(model=model, N=n, seed=r['seed'], prefix=prefix, T=r['T'], drift=r.get('drift_formal_D')) for r in rows]
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('hold duration T (s)')
        ax.set_ylabel(r'drift $D$')
        panel(ax, letter, 'Prefix '+prefix)
    axes[0, 1].legend(frameon=False, fontsize=7, ncol=2, loc='best')
    ax = axes[1, 0]
    q25 = find_item(T.get('STEP3_DECIDE', 'DECISIONS_MAIN.json'), 'P-Q2.5')
    cells = unique_keys(req_list(q25, 'paired_counts', 'P-Q2.5'), ('N', 'T'), 'P-Q2.5 paired_counts')
    ts = list(M3_TS)                                            # fixed grid m3_dt.py:72, never taken from the data
    need(all(value_kind(t, 'P-Q2.5 T', ()) == 'positive' for _, t in cells), 'P-Q2.5 T not a positive number', 'F4')
    exact_set(cells, [(n, t) for n in NS for t in ts], 'P-Q2.5 paired_counts')
    need(len(cells) == 55, 'P-Q2.5 paired_counts is not the 55 (N, T) combinations', 'F4', found=len(cells))
    grid = np.full((len(NS), len(ts)), np.nan)
    skip_heat = []
    for (n, t), c in sorted(cells.items()):
        k = req(c, ('k',), 'P-Q2.5 paired_counts')['k']
        if isinstance(k, str):                                  # m3_dt.py:392 k=MISSING only: not drawn, recorded
            need(k in MARKERS['P-Q2.5.k'], 'P-Q2.5 k is a string other than MISSING', 'F4', N=n, T=t, k=k[:80])
            skip_heat.append(dict(N=n, T=t, value=k, kind='missing', reason=KIND_REASON['missing']))
            continue
        need(isinstance(k, int) and not isinstance(k, bool) and 0 <= k <= 5, 'P-Q2.5 k is not a seed count 0-5', 'F4', N=n, T=t, k=repr(k))
        grid[NS.index(n), ts.index(t)] = k
    im = ax.imshow(grid, cmap='Greys', vmin=0, vmax=5, aspect='auto', origin='lower')
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, '%d' % grid[i, j], ha='center', va='center', fontsize=7, color='white' if grid[i, j] >= 3 else 'black')
    ax.set_yticks(range(len(NS)))
    ax.set_yticklabels([str(n) for n in NS])
    ax.set_xticks(range(len(ts)))
    ax.set_xticklabels(['%g' % t for t in ts], rotation=90)
    ax.set_xlabel('T (s)')
    ax.set_ylabel('N')
    fig.colorbar(im, ax=ax, label=K_LABEL)
    panel(ax, 'c', 'P-Q2.5: k per (N, T), 55 combinations')
    ax = axes[1, 1]
    m3 = T.get('STEP6_M3_DT', 'DECISION.json')
    A = req(m3, ('A', 'B'), 'SUPP_M3_DT DECISION')['A']
    need(isinstance(A, dict), 'SUPP_M3_DT A is not an object', 'F4')
    exact_set(A, ['%s/%s' % (m, p) for m in ('GRU', 'RNO') for p in ('H_el', 'H_pl')], 'SUPP_M3_DT A')   # m3_dt.py:458
    for key, per in A.items():                                  # every key: exactly the fixed grid m3_dt.py:72 (:445)
        keys = req(per, ('per_T',), 'SUPP_M3_DT A '+key)['per_T']
        need(isinstance(keys, dict) and all(_is_float_text(t) for t in keys), 'SUPP_M3_DT per_T is not an object of T keys', 'F4', key=key)
        need(len(keys) == len(M3_TS) and {float(t) for t in keys} == set(M3_TS), 'SUPP_M3_DT per_T is not the fixed T grid',
             'F4', key=key, found=sorted(keys, key=float), expected=list(M3_TS))
    drawn, skip_m3 = 0, []
    for key, per in sorted(A.items()):
        xy = []
        for t, v in sorted(per['per_T'].items(), key=lambda x: float(x[0])):
            need(isinstance(v, dict), 'SUPP_M3_DT per_T entry is not an object', 'F4', key=key, T=t)
            if 'log10R' not in v:                                   # only the missing-model branch m3_dt.py:446-449
                need(v == M3_MISSING_RECORD, 'SUPP_M3_DT entry without log10R that is not the missing-model record', 'F4',
                     key=key, T=t, entry=v)
                skip_m3.append(dict(key=key, T=t, record=dict(v), kind='missing_model', source='m3_dt.py:449',
                                    reason=KIND_REASON['missing_model']))
                continue
            if linear_drawable(v['log10R'], dict(key=key, T=t), skip_m3, 'log10R', MARKERS['M3.log10R']):
                xy.append((float(t), v['log10R']))                  # linear y axis: zero and negative log10 R are drawn
        drawn += len(xy)
        model = key.split('/')[0]
        ax.plot([x for x, _ in xy], [y for _, y in xy], ('-' if key.endswith('H_el') else '--'), marker=MODEL_MARKER.get(model, 'o'),
                color=MODEL_COLOR.get(model, '#000'), ms=3, label=key if xy else None)
    ax.set_xscale('log')
    if drawn:
        ax.legend(frameon=False, fontsize=7)
    else:
        ax.text(.5, .5, 'no numeric log10 R in SUPP_M3_DT DECISION.A', transform=ax.transAxes, ha='center', fontsize=7)
    ax.axhline(0, color='#767676', lw=.6)
    ax.set_xlabel('T (s)')
    ax.set_ylabel(r'$\log_{10} R$')
    panel(ax, 'd', 'SUPP_M3_DT_V1 (suppl. prospective)')
    rec = dict(figure='Fig. 5', drift_points=pts, heat=dict(cells=len(cells), T=ts, k='drift_GRU > drift_RNO 的种子数（m3_dt.py:394）'), supp_m3_dt_points=drawn,
               not_plotted=dict(drift=skip_drift, heat=skip_heat, supp_m3_dt=skip_m3),
               decisions=record_decisions(T, [('DECISIONS_MAIN', 'P-Q2.5')]),
               supp_m3_dt=dict(label='补充前瞻检验（SUPP_M3_DT_V1）', B=m3.get('B')))
    return save_figure(fig, out, 'FIG_5', mode), rec


def _is_float_text(t):
    try:
        float(t)
        return True
    except (TypeError, ValueError):
        return False


def fig6(T, out, mode):
    """Fx / F0 error ratio per UT on S2-axis (seed medians, README_D13 待决定 4); U+ shaded."""
    fig, axes = new_figure(1, 3, 66)
    ratios, skipped = [], []
    for k, model in enumerate(('GRU', 'RNO', 'e2')):
        ax = axes[0, k]
        ax.axvspan(min(U_PLUS), max(U_PLUS), color=REGION_COLOR['saturation'], lw=0)
        for j, n in enumerate(NS):
            med = {}
            for fam in ('F0', 'Fx'):
                series = {s: ut_series(T, fam, 'S2axis', model, n, s) for s in expected_seeds(fam, model)}
                for s, ser in series.items():
                    for u in UT_GRID:
                        value_kind(ser[u], dict(family=fam, model=model, N=n, seed=s, UT=u, field='e'), MARKERS['ERRORS.e'])   # format check
                med[fam] = {u: median_or_undef([ser[u] for ser in series.values()]) for u in UT_GRID}
            xy = []
            for u in UT_GRID:
                ident = dict(model=model, N=n, UT=u, F0=med['F0'][u], Fx=med['Fx'][u])
                kf, kx = value_kind(med['F0'][u], ident, MARKERS['D13']), value_kind(med['Fx'][u], ident, MARKERS['D13'])
                if 'missing' in (kf, kx):
                    ratio, why = UNDEF, '任一族种子中位数不可定义（任一种子不可定义，约定 8）'
                elif kf == 'zero':
                    ratio, why = UNDEF, 'F0 种子中位数为合法零值，比值无定义（数据未改，未加 epsilon）'
                else:
                    ratio, why = med['Fx'][u]/med['F0'][u], None
                    if not log_drawable(ratio, ident, skipped, 'ratio', MARKERS['D13']):
                        why = 'recorded'
                if why is None:
                    xy.append((u, ratio))
                elif why != 'recorded':
                    skipped.append(dict(ident, field='ratio', value=ratio, kind='undefined_ratio', reason=why))
                ratios.append(dict(model=model, N=n, UT=u, F0=med['F0'][u], Fx=med['Fx'][u], ratio=ratio, in_U_plus=u in U_PLUS))
            ax.plot([u for u, _ in xy], [r for _, r in xy], '-', marker=MODEL_MARKER[model], color=shade(MODEL_COLOR[model], j, len(NS)), ms=2.5,
                    lw=.9, label='N=%d' % n if xy else None)
        ax.axhline(1, color='#000000', lw=.6)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('UT (s)')
        if k == 0:
            ax.set_ylabel(r'median$_s\,e_{Fx}$ / median$_s\,e_{F0}$')
        ax.legend(frameon=False, fontsize=7)
        panel(ax, 'abc'[k], model)
    rec = dict(figure='Fig. 6', ratios=ratios, not_plotted=skipped, U_plus=U_PLUS, note='主判定 U+ 与预定分项分开写：类别见 decisions（S2-D2 各模型子项）',
               decisions=record_decisions(T, [('DECISIONS_SUPPL', 'S2-D2')]))
    return save_figure(fig, out, 'FIG_6', mode), rec


def fig7(T, out, mode):
    """Four cells per N: E_C(N,s) over U3 (S3:71), never U+ (RESULT_SHELLS Fig. 7)."""
    cells = (('D0', 'F0', 'D3'), ('Dx', 'Fx', 'D3'), ('R0', 'F0', 'RNO'), ('Rx', 'Fx', 'RNO'))
    fig, axes = new_figure(1, 1, 75)
    ax = axes[0, 0]
    values, medians, skipped = [], [], []
    for j, (cell, fam, model) in enumerate(cells):
        off = 1+.07*(j-1.5)
        for n in NS:
            es = []
            for seed in expected_seeds(fam, model):
                ser = ut_series(T, fam, 'S2axis', model, n, seed, uts=U3)
                for u in U3:
                    value_kind(ser[u], dict(family=fam, model=model, N=n, seed=seed, UT=u, field='e'), MARKERS['ERRORS.e'])   # format check
                E = e_c_u3(ser)
                values.append(dict(cell=cell, family=fam, model=model, N=n, seed=seed, E=E, e_U3=ser))
                es.append(E)
                if log_drawable(E, dict(cell=cell, family=fam, model=model, N=n, seed=seed), skipped, 'E_C', MARKERS['D13']):
                    ax.plot(n*off, E, MODEL_MARKER[model], color=MODEL_COLOR[model], ms=3, mfc='none' if fam == 'F0' else MODEL_COLOR[model])
            m = median_or_undef(es)                  # any undefined seed: not drawn (约定 8, review S4)
            medians.append(dict(cell=cell, N=n, median=m))
            if log_drawable(m, dict(cell=cell, family=fam, model=model, N=n, seed='median'), skipped, 'seed median of E_C', MARKERS['D13']):
                ax.plot([n*off*.97, n*off*1.03], [m, m], '-', color=MODEL_COLOR[model], lw=1.4)
        ax.plot([], [], MODEL_MARKER[model], color=MODEL_COLOR[model], ms=3, mfc='none' if fam == 'F0' else MODEL_COLOR[model], label=cell+' (%s %s)' % (fam, model))
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel('training paths N')
    ax.set_ylabel(r'$E_C(N,s)=\frac{1}{4}\sum_{UT\in U_3} e$')
    ax.legend(frameon=False, ncol=4, loc='upper center')
    panel(ax, '', 'Four cells over $U_3$ = {20, 50, 200, 1000} s (bar: seed median, all seeds defined)')
    rec = dict(figure='Fig. 7', E=values, medians=medians, not_plotted=skipped, U3=U3, source='MAIN_SUPPLEMENT_S3_DRAFT.md:71',
               decisions=record_decisions(T, [('DECISIONS_SUPPL', 'P-S3.1'), ('DECISIONS_SUPPL', 'P-S3.2')]))
    return save_figure(fig, out, 'FIG_7', mode), rec


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------
def md_table(title, header, rows, notes=()):
    lines = ['# '+title, '']
    lines += ['> '+n for n in notes] + ([''] if notes else [])
    lines.append('| '+' | '.join(header)+' |')
    lines.append('|'+'---|'*len(header))
    for r in rows:
        lines.append('| '+' | '.join(text(r.get(h)).replace('|', '\\|') for h in header)+' |')
    return '\n'.join(lines)+'\n'


def save_table(out, name, title, header, rows, payload, notes=(), appendix=()):
    """appendix: (title, header, rows) blocks appended to the MD (their data are also in payload)."""
    out = Path(out)/'tables'
    out.mkdir(parents=True, exist_ok=True)
    j = out/(name+'.json')
    write_new(j, dict(schema='OPENING_D13_TABLE_V1', table=name, title=title, notes=list(notes), header=list(header), rows=rows, **payload))
    m = out/(name+'.md')
    md = md_table(title, header, rows, notes)
    for a_title, a_header, a_rows in appendix:
        md += '\n'+md_table(a_title, a_header, a_rows).replace('# ', '## ', 1)
    with m.open('xb') as stream:
        stream.write(md.encode('utf-8'))
    res = []
    for p in (j, m):
        raw = p.read_bytes()
        res.append(dict(role=p.name, path=str(p), sha256=sha(raw), bytes=len(raw)))
    return res


ATOMIC_HEADER = ('prediction_id', 'owner', 'final_category', 'effective_category', 'override_source', 'path', 'name', 'value',
                 'threshold', 'relation', 'margin', 'result')


def category_columns(T, pid, owner):
    """FINAL category and the G4-effective category of the owning FINAL id; if the owner is not a FINAL id,
    every FINAL id under pid is listed (B1)."""
    ids = T.final_ids(pid)
    if owner in ids:
        e = T.effective_final(owner)
        return dict(final_category=e['final_category'], effective_category=e['effective_category'], override_source=e['override_source'])
    effs = [T.effective_final(f) for f in ids]
    if not effs:
        return dict(final_category='（FINAL 无此项）', effective_category='（FINAL 无此项）', override_source='—')
    return dict(final_category='; '.join('%s=%s' % (e['prediction_id'], e['final_category']) for e in effs),
                effective_category='; '.join('%s=%s' % (e['prediction_id'], e['effective_category']) for e in effs),
                override_source='; '.join('%s: %s' % (e['prediction_id'], e['override_source']) for e in effs if e['overrides']) or '—')


def g4_notes(T):
    """F7 (OPENING_CARD:126): the accuracy statement verbatim and every override, for the table notes."""
    notes = ['%s：%s（F7，OPENING_CARD:126）' % (m['source'], m['message']) for m in T.accuracy_messages()]
    ovs = T.g4_overrides()
    if ovs:
        notes.append('G4 改判（F7）：'+'；'.join('%s → %s%s〔%s：%s〕' % (o['prediction_id'], o['final'],
                     '（仅 %s）' % json.dumps(o['rows'], ensure_ascii=False, sort_keys=True) if o['rows'] else '', o['source'], o['reason'])
                     for o in ovs)+'。effective_category 为改判后的类别。')
    return notes


def atomic_rows(T, table, pids):
    rows, cats = [], []
    for pid in pids:
        item = find_item(T.get('STEP3_DECIDE', table+'.json'), pid)
        for c in categories(item):
            cats.append(dict(c, **category_columns(T, pid, c['prediction_id'])))
        for a in flatten_atomic(item):
            rows.append(dict(a, prediction_id=pid, **category_columns(T, pid, a['owner'])))
    return rows, cats


def table_r1(T, out):
    rows, cats = atomic_rows(T, 'DECISIONS_MAIN', ('P-Q1.1', 'P-Q1.2', 'P-Q1.3'))
    return save_table(out, 'TABLE_R1', 'Table R1 交叉与胜过的逐 N 原子条件（P-Q1.1–1.3）', ATOMIC_HEADER, rows,
                      dict(categories=cats, valid_starts={p: find_item(T.get('STEP3_DECIDE', 'DECISIONS_MAIN.json'), p).get('valid_starts')
                                                          for p in ('P-Q1.1', 'P-Q1.2', 'P-Q1.3')}),
                      notes=('含种子计数与 .8 中位条件（原子条件原样转录）；B 的有效起点 k/12 见 valid_starts。',
                             '§7.3 不稳的原子条件，最终类别写"精度不足"（FINAL.json）。')+tuple(g4_notes(T)))


def table_r2(T, out):
    rows, cats = atomic_rows(T, 'DECISIONS_MAIN', ('P-Q2.3',))
    tau = [dict(r) for r in req_list(T.get('STEP0_GRU_DT_TAU', 'TAU_TABLE.json'), 'rows', 'TAU_TABLE')]
    mismatch = req_list(T.get('STEP6_GRU_DT_TAU_D', 'MISMATCH.json'), 'rows', 'MISMATCH')
    d3 = d3_spectrum_appendix(T)
    unit_header = ('family', 'model', 'N', 'seed', 'tau_decay', 'tau_slow', 'decay_spectrum', 'full_state_spectrum')
    return save_table(out, 'TABLE_R2', 'Table R2 Δt 对 τ 的影响（P-Q2.3）', ATOMIC_HEADER, rows,
                      dict(categories=cats, tau_table_0p8=tau, mismatch_0p8=mismatch, d3_spectrum=d3),
                      notes=('附列：SUPP_GRU_DT 0.8 的 τ(Δt_max) 与 τ(.5) 并列（TAU_TABLE），D 只作描述（MISMATCH），不判定。',
                             'D3 谱分报（S3:36,46,48；decide_supp.py:471-479）：固定衰减谱与完整状态谱照录于附项和 JSON d3_spectrum，'
                             '不进入 %s（judgment=%s）。' % ('、'.join(map(str, d3['excluded_from'])), d3['judgment']))+tuple(g4_notes(T)),
                      appendix=(('附项 D3 谱：共用量（照录）', ('field', 'value'),
                                 [dict(field=k, value=d3[k]) for k in ('category', 'final_category', 'effective_category', 'tau_decay',
                                                                       'tau_slow', 'taus', 'decay_spectrum', 'full_state_spectrum')]),
                                ('附项 D3 谱：逐单元（%d 行，完整数值见 JSON）' % len(d3['rows']), unit_header, d3['rows'])))


def d3_spectrum_appendix(T):
    """D3-spectrum of DECISIONS_SUPPL copied field by field (Astra MUST_FIX 4); required fields missing is F4."""
    d3 = req(find_item(T.get('STEP3_DECIDE', 'DECISIONS_SUPPL.json'), 'D3-spectrum'),
             ('source', 'category', 'taus', 'decay_spectrum', 'full_state_spectrum', 'tau_decay', 'tau_slow', 'excluded_from',
              'judgment', 'rows'), 'D3-spectrum')
    units = unique_keys(d3['rows'], ('family', 'model', 'N', 'seed'), 'D3-spectrum rows')
    exact_set(units, [(f, 'D3', n, s) for f in ('F0', 'Fx') for n in NS for s in EXPECTED_SEEDS[f]], 'D3-spectrum rows')
    for k, r in units.items():
        req(r, ('decay_spectrum', 'full_state_spectrum', 'tau_decay', 'tau_slow'), 'D3-spectrum row %s' % (k,))
    e = T.effective_final('D3-spectrum')
    return dict({k: d3[k] for k in ('source', 'category', 'taus', 'decay_spectrum', 'full_state_spectrum', 'tau_decay', 'tau_slow',
                                    'excluded_from', 'judgment')},
                rows=[units[k] for k in sorted(units)], final_category=e['final_category'], effective_category=e['effective_category'],
                card='OPENING_CARD :416 谱分报')


def table_r3(T, out):
    x3 = find_item(T.get('STEP3_DECIDE', 'DECISIONS_SUPPL.json'), 'S2-X3')
    rows = [dict(r) for r in x3.get('rows', [])]
    header = sorted({k for r in rows for k in r if not isinstance(r[k], (dict, list))}, key=lambda k: (k not in ('family', 'model', 'N', 'seed'), k))
    return save_table(out, 'TABLE_R3', 'Table R3 S2-X3 150 行部分秩相关（无 p 值）', header or ['family'], rows,
                      dict(category=x3.get('category'), final=T.final('S2-X3').get('final_category'),
                           effective=T.effective_final('S2-X3'), statistics=x3.get('statistics'),
                           atomic=flatten_atomic(x3), direction_note=x3.get('direction_note')),
                      notes=('描述，无 p 值（S2 §0.5）；150 行不是 150 个独立样本。',
                             'S2-X3 最终类别：%s；改判后：%s。' % (T.final('S2-X3').get('final_category'),
                                                         T.effective_final('S2-X3')['effective_category']))+tuple(g4_notes(T)))


def table_r4(T, out):
    rows = []
    for pid in ('S2-D1a', 'S2-D1b'):
        item = find_item(T.get('STEP3_DECIDE', 'DECISIONS_SUPPL.json'), pid)
        for a in flatten_atomic(item):
            rows.append(dict(a, prediction_id=pid, **category_columns(T, pid, a['owner'])))
    return save_table(out, 'TABLE_R4', 'Table R4 包络和代理核对（S2-D1a、S2-D1b）', ATOMIC_HEADER, rows,
                      dict(categories=[dict(c, **category_columns(T, pid, c['prediction_id'])) for pid in ('S2-D1a', 'S2-D1b')
                                       for c in categories(find_item(T.get('STEP3_DECIDE', 'DECISIONS_SUPPL.json'), pid))]),
                      notes=('这是推导/构造核对，不是发现（RESULT_SHELLS Table R4；S2:89）。',)+tuple(g4_notes(T)))


def table_supp(out, name, title, decision, label, extra=None):
    rows = flatten_atomic(decision)
    cats = categories(decision)
    scalar = []

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, path+'/'+str(k))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, path+'[%d]' % i)
        else:
            scalar.append(dict(path=path, value=x))
    walk(decision, '')
    header = ('path', 'value')
    return save_table(out, name, title, header, scalar, dict(label=label, atomic=rows, categories=cats, **(extra or {})),
                      notes=(label+'：自成一节，不改主判定、表、图。',))


def table_r7(T, out):
    d = T.get('STEP6_GRU_DT', 'DECISION.json')
    return table_supp(out, 'TABLE_R7', 'Table R7 SUPP_GRU_DT：逐族逐 UT 的 R、档位、0.6 结果', d, '补充前瞻检验（SUPP_GRU_DT_V1）',
                      dict(table_rows=len(T.get('STEP6_GRU_DT', 'TABLE.json').get('rows', []))))


def table_r8(T, out):
    d = T.get('STEP6_M3_DT', 'DECISION.json')
    return table_supp(out, 'TABLE_R8', 'Table R8 SUPP_M3_DT：逐 (模型类, 前缀, T) 的 R 与档位，关键判定', d, '补充前瞻检验（SUPP_M3_DT_V1）',
                      dict(table_rows=len(T.get('STEP6_M3_DT', 'TABLE.json').get('rows', []))))


def table_r9(T, out):
    d = T.get('STEP6_TAU_INV', 'DECISION.json')
    return table_supp(out, 'TABLE_R9', 'Table R9 SUPP_TAU_INV：逐单元 r 与档位，汇总，ρ，报告句，五条预测', d, '补充分析（SUPP_TAU_INV_V1）')


# --------------------------------------------------------------------------------------
# F9 gate (same rule as D11/D12: over the limit no new task; exactly at the limit still dispatches)
# --------------------------------------------------------------------------------------
class Gate:
    """origin=None: count from now; origin=0. with time.process_time: count the whole process from its start, i.e.
    interpreter start, imports, the pin preflight and module checks included (Astra suggestion 2).

    README_D1_FIX §2.1: unified OPENING_COST_V1 record; prior and unknown from `chain.stage_cost`."""
    def __init__(self, limit_seconds, prior=0., unknown=(), clock=time.process_time, origin=None):
        self.limit_seconds, self.prior, self.clock = float(limit_seconds), float(prior), clock
        self.unknown = list(unknown)
        self.start = clock() if origin is None else float(origin)
        self.cost_path = None

    def spent(self):
        return self.prior+self.clock()-self.start

    def blocked(self):
        return bool(self.unknown)

    def may_dispatch(self):
        return not self.blocked() and not self.spent() > self.limit_seconds

    def attach(self, path):
        self.cost_path = Path(path)

    def record(self, status):
        spent = self.spent()
        return dict(schema='OPENING_COST_V1', stage=STAGE, status=status,
                    limit_seconds=cost_number(self.limit_seconds), prior_seconds=cost_number(self.prior),
                    own_seconds=cost_number(spent-self.prior), spent_seconds=cost_number(spent),
                    factor=float(COST_FACTOR), estimate_cpu_h=float(STEP7_ESTIMATE_CPU_H),
                    card=dict(CARD), **dict(zip(('source', 'cost_amendment'), ledger.cost_provenance(STAGE))))

    def write(self, status):
        path = getattr(self, 'cost_path', None)
        return None if path is None else write_cost(path, self.record(status))


def cost_number(value):
    return {'value': float(value), 'hex': float(value).hex()}


def write_cost(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as stream:
        stream.write(ledger.canonical(payload)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return path


def gate_for(ledger_rows, unrecorded_seconds=0., chain=None, clock=time.process_time):
    """Every live STEP7_FIGURES row counts whatever its status, from `chain.stage_cost` when a chain is given."""
    need(float(unrecorded_seconds) >= 0., 'Unrecorded CPU seconds must be non-negative', 'F4')
    if chain is not None:
        cost = chain.stage_cost(ledger_rows, STAGE)
        prior, unknown = cost['cpu_seconds']+float(unrecorded_seconds), cost['unknown_cost_entries']
    else:
        prior = sum(r['cpu_seconds'] for r in ledger_rows if r['stage'] == STAGE)+float(unrecorded_seconds)
        unknown = []
    return Gate(STEP7_LIMIT_SECONDS, prior=prior, unknown=unknown, clock=clock,
                origin=0. if clock is time.process_time else None)


# --------------------------------------------------------------------------------------
# Step 7 driver core (shared by the smoke and, once wired, the formal entry)
# --------------------------------------------------------------------------------------
FIGURES = (('FIG_1', fig1), ('FIG_2', fig2), ('FIG_3', fig3), ('FIG_4', fig4), ('FIG_5', fig5), ('FIG_6', fig6), ('FIG_7', fig7))
TABLES = (('TABLE_R1', table_r1), ('TABLE_R2', table_r2), ('TABLE_R3', table_r3), ('TABLE_R4', table_r4),
          ('TABLE_R7', table_r7), ('TABLE_R8', table_r8), ('TABLE_R9', table_r9))
MAIN_IDS = ('P-Q1.1', 'P-Q1.2', 'P-Q1.3', 'P-Q1.4', 'P-Q2.1', 'P-Q2.2', 'P-Q2.3', 'P-Q2.4', 't_fail', 'P-Q2.5')
SUPPL_IDS = ('S-Q2.1-decay', 'S2-D2', 'S2-X3', 'S2-D1a', 'S2-D1b', 'P-S3.1', 'P-S3.2', 'P-S3.3', 'D3-spectrum')


def decision_record(T):
    """The JSON decision record of step 7: every prediction's base decision, FINAL rows, STABILITY rows, G4."""
    items = []
    for table, ids in (('DECISIONS_MAIN', MAIN_IDS), ('DECISIONS_SUPPL', SUPPL_IDS)):
        for pid in ids:
            items.append(dict(prediction_id=pid, table=table, base=T.decide(pid, table),
                              final=[T.final(f) for f in T.final_ids(pid)],
                              effective=[T.effective_final(f) for f in T.final_ids(pid)],
                              stability=[T.stability(f) for f in T.final_ids(pid)]))
    g4, g4r = T.get('STEP5_G4', 'G4_FINAL.json'), T.get('STEP6_G4_RECHECK', 'G4_RECHECK.json')
    report = T.get('STEP2C_REPORT', 'ERRORS_REPORT.json')
    messages = T.accuracy_messages()
    return dict(schema='OPENING_D13_DECISIONS_RECORD_V1', card=dict(CARD),
                nature='只读转录：类别取自锁定表，第 7 步不重算判定；effective 为叠加 G4 改判（F7）后的显示类别',
                accuracy_statement=[m['message'] for m in messages], accuracy_messages=messages,
                items=items, g4=dict(final=g4, recheck=g4r, overrides=T.g4_overrides()),
                report_only=dict(rows=len(req_list(report, 'rows', 'ERRORS_REPORT')), note='只计数，不出图、不进入判定（作者决定 Q4、Q11；作者决定 7，2026-11-10）'),
                r5r6=dict(ref=R5R6_REF, status='第 7 步不读训练记录；R5/R6 开测前另行生成并由作者封存后按 SHA 引用（M5 方案 b，作者决定 2026-11-10）'),
                inputs=T.inputs())


def _raw_items(obj, prediction_id, acc):
    """Independent walker over raw JSON (not find_item)."""
    if isinstance(obj, dict):
        if obj.get('prediction_id') == prediction_id:
            acc.append(obj)
        for v in obj.values():
            _raw_items(v, prediction_id, acc)
    elif isinstance(obj, list):
        for v in obj:
            _raw_items(v, prediction_id, acc)
    return acc


def verify_transcription(record, raw):
    """Check the decision record against the raw locked bytes with json.loads, not through LockedTables (review S3;
    Astra suggestion 1): the item id set, each item's FINAL id set, whole FINAL rows, base categories, every G4
    override field by field (prediction_id, rows, final, reason, source), the effective category and the accuracy
    statement."""
    def load(stage, role):
        return json.loads(raw[(stage, role)].decode('utf-8'))
    tables = {t: load('STEP3_DECIDE', t+'.json') for t in ('DECISIONS_MAIN', 'DECISIONS_SUPPL')}
    final = {r['prediction_id']: r for r in load('STEP4_STABILITY', 'FINAL.json')['rows']}
    overrides = []
    for source, stage, role in G4_SOURCES:
        g = load(stage, role)
        for o in g.get('precision_overrides') or []:
            overrides.append(dict(source=source, prediction_id=o.get('prediction_id'), final=o.get('final'),
                                  reason=o.get('reason'), rows=o.get('rows')))
    messages = [load(stage, role)['accuracy_message'] for _, stage, role in G4_SOURCES if load(stage, role).get('accuracy_message')]
    bad = []
    expected = [('DECISIONS_MAIN', p) for p in MAIN_IDS]+[('DECISIONS_SUPPL', p) for p in SUPPL_IDS]
    got = [(i.get('table'), i.get('prediction_id')) for i in record.get('items', [])]
    if sorted(got) != sorted(expected) or len(got) != len(set(got)):
        bad.append(dict(what='item ids', missing=sorted(set(expected)-set(got)), extra=sorted(set(got)-set(expected))))
    for item in record.get('items', []):
        pid = item.get('prediction_id')
        found = _raw_items(tables.get(item.get('table'), {}), pid, [])
        if len(found) != 1 or found[0].get('category') != (item.get('base') or {}).get('category'):
            bad.append(dict(pid=pid, what='base'))
        fids = sorted(f for f in final if f == pid or f.startswith(pid+'(') or f.startswith(pid+'/'))
        for part in ('final', 'effective', 'stability'):
            if sorted(x.get('prediction_id') for x in item.get(part, [])) != fids:
                bad.append(dict(pid=pid, what=part+' ids', expected=fids))
        for f in item.get('final', []):
            if f != decode_tree(final.get(f.get('prediction_id'), {})):
                bad.append(dict(pid=f.get('prediction_id'), what='final row'))
        for e in item.get('effective', []):
            fid = e.get('prediction_id')
            ov = [o for o in overrides if o['prediction_id'] == fid]
            key = lambda o: json.dumps({k: o.get(k) for k in ('source', 'prediction_id', 'final', 'reason', 'rows')},
                                       ensure_ascii=False, sort_keys=True)
            if sorted(map(key, e.get('overrides', []))) != sorted(map(key, ov)):
                bad.append(dict(pid=fid, what='overrides'))
            base = final.get(fid, {}).get('final_category')
            partial = sorted({json.dumps(o['rows'], ensure_ascii=False, sort_keys=True) for o in ov if o['rows']})
            want = (PRECISION if any(not o['rows'] for o in ov) else
                    '%s；其中 %s 改判为%s（F7）' % (base, '、'.join(partial), PRECISION) if partial else base)
            if e.get('final_category') != base or e.get('effective_category') != want:
                bad.append(dict(pid=fid, what='effective'))
    if sorted(record.get('accuracy_statement', [])) != sorted(messages):
        bad.append(dict(what='accuracy_statement'))
    need(not bad, 'Decision record differs from the raw locked tables', 'F4', mismatches=bad[:20])
    return len(record['items'])


def step7(out, T, *, mode, gate=None):
    """All figures and tables.  The gate is checked before each new task (card :128); the 31 locked
    tables are SHA-checked first (S5).  No training record is read (M5 (b))."""
    out = Path(out)
    apply_style()
    if gate is not None:
        gate.attach(out/'COST.json')
        gate.write('RUNNING')
    outputs, records, done = [], {}, []

    def checked(name):
        if gate is not None and not gate.may_dispatch():
            gate.write('F9_STOPPED')
            raise OpeningFailure('F9', 'CPU cost over 1.5 x the step estimate: not dispatched', task=name, done=done,
                                 spent_seconds=gate.spent(), limit_seconds=gate.limit_seconds, unknown=gate.unknown)
    checked('VERIFY_LOCKED_TABLES')
    T.verify_all()
    T.g4_overrides()
    done.append('VERIFY_LOCKED_TABLES')
    for name, function in FIGURES:
        checked(name)
        rows, rec = function(T, out, mode)
        rec.update(mode=mode, caption=CAPTIONS[name], caption_common=COMMON_CAPTION)
        digest = write_new(out/'figures'/(name+'.json'), rec)
        outputs += rows+[dict(role='%s.json' % name, path=str(out/'figures'/(name+'.json')), sha256=digest,
                              bytes=(out/'figures'/(name+'.json')).stat().st_size)]
        records[name] = digest
        done.append(name)
    for name, function in TABLES:
        checked(name)
        outputs += function(T, out)
        done.append(name)
    checked('DECISIONS_RECORD')
    p = out/'DECISIONS_RECORD.json'
    digest = write_new(p, dict(decision_record(T), mode=mode))
    outputs.append(dict(role='DECISIONS_RECORD.json', path=str(p), sha256=digest, bytes=p.stat().st_size))
    if gate is not None:
        gate.write('COMPLETE')
    return outputs, records


def ledger_outputs(outputs):
    """[(role, path)] reserved for a future D1 STEP7 DONE append (D1 hashes them; the pinned ledger.py has no STEP7 driver).  Roles are basenames
    (C2 candidate convention, ledger.py:79); not yet called: the formal driver is not wired."""
    roles = [o['role'] for o in outputs]
    need(len(roles) == len(set(roles)), 'Duplicate output role', 'F4')
    need(all(r == Path(o['path']).name for r, o in zip(roles, outputs)), 'Output role is not the basename', 'F4')
    return [(o['role'], o['path']) for o in outputs]


# --------------------------------------------------------------------------------------
# Constructed locked tables for the smoke (labelled CONSTRUCTED; no test file is read)
# --------------------------------------------------------------------------------------
def _seed_list(family):
    return list(range(10, 15)) if family == 'S1' else list(range(20, 25)) if family in ('F0', 'Fx') else list(range(5))


def constructed_errors(rng):
    rows = []

    def add(family, model, n, seed, axis, value, e, valid=None):
        rows.append(dict(family=family, model=model, N=n, seed=seed, start=(3 if seed is None else None), valid_starts=valid,
                         variant='base', path_key='%s/%s/%s' % (family, axis, value), relative_path='CONSTRUCTED',
                         axis=axis, value=value, truth_level='L2', e=e, abs_error=e if isinstance(e, float) else UNDEF,
                         true_norm=1., node_count=10, status='OK' if isinstance(e, float) else 'nonfinite', reason='',
                         prediction_sha256='0'*64, truth_npz_sha256=None))
    level = {'GRU': .05, 'window': .08, 'RNO': .03, 'e2': .02, 'B1': .06, 'B2': .04, 'B3': .05, 'D3': .03}
    for model in MAIN_MODELS:
        seeds = [None] if model in B_MODELS else _seed_list('main')
        for n in NS:
            for seed in seeds:
                valid = int(rng.integers(6, 13)) if seed is None else None
                base = level[model]*(n/4)**-.4*(1+.2*rng.random())
                for i in range(16):
                    add('main', model, n, seed, 'ID', i, base*(1+.1*rng.standard_normal()**2), valid)
                for u in UT_GRID:
                    e = base*(1+.4*math.log10(max(u, .02)/.02))*(1+.05*rng.random())
                    add('main', model, n, seed, 'UT', u, e if not (model == 'window' and n == 64 and seed == 4 and u == 1000) else '分母为零', valid)
    for model in ('GRU', 'RNO', 'e2'):
        for n in NS:
            for seed in _seed_list('S1'):
                add('S1', model, n, seed, 'S1', 200, level[model]*(n/4)**-.3*(1+.3*rng.random()))
    for fam in ('F0', 'Fx'):
        for model in ('GRU', 'RNO', 'e2', 'D3'):
            for n in NS:
                for seed in _seed_list(fam):
                    for u in UT_GRID:
                        f = 1. if fam == 'F0' else (.6 if u > 2 else 1.)
                        e = level[model]*(n/4)**-.3*f*(1+.3*math.log10(max(u, .02)/.02))*(1+.05*rng.random())
                        if fam == 'Fx' and model == 'D3' and n == 64 and seed == 20:
                            e = UNDEF
                        add(fam, model, n, seed, 'S2axis', u, e)
    return rows


def constructed_medians(rows):
    out = {}
    for r in rows:
        if r['axis'] == 'ID':
            out.setdefault((r['family'], r['model'], r['N'], r['seed'], r['valid_starts']), []).append(r['e'])
    return [dict(family=k[0], model=k[1], N=k[2], seed=k[3], start=None, valid_starts=k[4], axis='ID', variant='base',
                 path_count=len(v), missing_count=sum(not finite(x) for x in v), e=median_or_undef([x for x in v if finite(x)]))
            for k, v in out.items()]


def build_constructed(folder, reads):
    """Write every step-7 table under folder; return constructed ledger rows (DONE, outputs with SHA)."""
    rng = np.random.default_rng(20261110)
    folder = Path(folder)
    tstar = load_tstar_function()
    errors = constructed_errors(rng)
    tables = {}
    tables[('STEP2B_ERRORS', 'ERRORS.json')] = dict(schema='OPENING_ERRORS_V1', mode='CONSTRUCTED', variant='base', rows=errors)
    tables[('STEP2B_ERRORS', 'MEDIANS.json')] = dict(schema='OPENING_MEDIANS_V1', mode='CONSTRUCTED', variant='base', rows=constructed_medians(errors))
    tables[('STEP2C_REPORT', 'ERRORS_REPORT.json')] = dict(schema='OPENING_ERRORS_V1', mode='CONSTRUCTED', rows=errors[:5])
    for v in VARIANTS:
        vr = [dict(r, variant=v, e=(r['e']*(1+1e-6) if finite(r['e']) else r['e'])) for r in errors if r['family'] == 'main' and r['model'] == 'GRU']
        tables[('STEP4_STABILITY', 'VARIANT_ERRORS_%s.json' % v)] = dict(schema='OPENING_VARIANT_ERRORS_V1', mode='CONSTRUCTED', variant=v, rows=vr, medians=[])
    t_rows = []
    for key, y0 in (('main/axis_UT/11', .02), ('S1/new_prefix/00', .03), ('S2/axis/11', .015), ('S2/axis/09', .01), ('S2/axis/12', .04)):
        t = tstar(y0)
        t_rows.append(dict(path_key=key, relative_path='CONSTRUCTED', rest_ordinal=0, output_index=0, t=0., UT=200,
                           tstar_ref=t, y0_L2=y0, tstar_recomputed=t, bitwise_equal=True, variants={}, uses=[], y0_tstar_sha256='0'*64,
                           truth_npz_sha256='0'*64))
    tables[('STEP1_TSTAR_MASKS', 'TSTAR_REF.json')] = dict(schema='OPENING_TSTAR_REF_V1', mode='CONSTRUCTED', rows=t_rows, row_count=len(t_rows))
    s1 = []
    for model in ('GRU', 'RNO', 'e2'):
        for n in NS:
            for seed in _seed_list('S1'):
                dd = math.inf if model == 'e2' and seed == 10 else float(10**rng.uniform(-1, 2))
                s1.append(dict(family='S1', model=model, N=n, seed=seed, variant='base', tau_decay=dd*1.9, t_star_ref=1.9, D_decay=dd,
                               category='—', D_decay_rank=None, spectral_valid=not (model == 'RNO' and seed == 11), missing_kind=None, reason=''))
    tables[('STEP1_TSTAR_MASKS', 'MASKS.json')] = dict(schema='OPENING_MASKS_V1', mode='CONSTRUCTED', variants=dict(base=dict(S1=s1)))
    for stage, inputs in (('STEP3_DECIDE', CONSTRUCTED_DECISIONS), ('STEP4_STABILITY', CONSTRUCTED_STABILITY)):
        for role, (rel, digest) in inputs.items():
            raw = read_checked(ROOT/rel, digest, reads, 'constructed', 'opening:STEP7:constructed_smoke_input')
            tables[(stage, role)] = json.loads(raw)
    tau = [dict(family=f, N=n, seed=s, tau_dt_max=float(10**rng.uniform(0, 2)), tau_0p5=float(10**rng.uniform(0, 2)),
                tau_decay_dt_max=1., tau_decay_0p5=1., status='OK') for f in ('main', 'F0', 'S1') for n in NS for s in _seed_list(f)]
    tables[('STEP0_GRU_DT_TAU', 'TAU_TABLE.json')] = dict(mode='CONSTRUCTED', rows=tau)
    ts = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 200, 1000)
    drift = [dict(model=m, N=n, seed=s, prefix=p, T=float(t), card='CONSTRUCTED', drift_formal_D=float((.002 if m == 'GRU' else .001)*t**.5*(1+rng.random())))
             for m in ('GRU', 'RNO') for n in NS for s in range(5) for p in ('H_el', 'H_pl') for t in ts]
    tables[('STEP0_M3_DRIFT', 'DRIFT.json')] = dict(mode='CONSTRUCTED', rows=drift)
    tables[('STEP5_G4', 'G4_FINAL.json')] = dict(mode='CONSTRUCTED', status='TRIGGERED', G=1e-4, e_min=.005, accuracy_message=None,
                                                 precision_overrides=[dict(prediction_id='P-Q1.2(a)', final=PRECISION, reason='Q7：M_e2refine 输出差 > G（F7）'),
                                                                      dict(prediction_id='t_fail', rows=dict(model='e2'), final=PRECISION,
                                                                           reason='Q7：M_e2refine 输出差 > G（F7）')])
    tables[('STEP6_G4_RECHECK', 'G4_RECHECK.json')] = dict(mode='CONSTRUCTED', status='TRIGGERED', G=1e-4, e_min_decreased=True,
                                                           accuracy_message='当前方案不满足精度要求',
                                                           precision_overrides=[dict(prediction_id='P-Q1.2(a)', final=PRECISION, reason='Q7：M_e2refine 输出差 > G（F7）'),
                                                                                dict(prediction_id='P-Q1.3', final=PRECISION, reason='测试路径 ACCURACY 门控量超 G（F7）')])
    tables[('STEP6_GRU_DT', 'TABLE.json')] = dict(mode='CONSTRUCTED', rows=[dict(family='main', N=4, seed=0, UT=200, e_L_D=.01)])
    tables[('STEP6_GRU_DT', 'DECISION.json')] = dict(mode='CONSTRUCTED', main=dict(delta=.1, per_UT={'200': dict(R=1.2, tier='无影响')}, overall='无影响'))
    tables[('STEP6_GRU_DT_TAU_D', 'MISMATCH.json')] = dict(schema='OPENING_MISMATCH_V1', mode='CONSTRUCTED', descriptive=True,
                                                          rows=[dict(family='main', N=4, seed=0, D_dt_max=2., D_0p5=1.5)])
    tables[('STEP6_M3_DT', 'TABLE.json')] = dict(mode='CONSTRUCTED', rows=[dict(model='GRU', N=4, seed=0, prefix='H_el', T=1.)])
    tables[('STEP6_M3_DT', 'DECISION.json')] = dict(mode='CONSTRUCTED', A={'%s/%s' % (m, p): dict(per_T={str(t): dict(R=1.1, log10R=float(.05*math.log10(t)+(.1 if m == 'RNO' else 0)), tier='—') for t in ts})
                                                                           for m in ('GRU', 'RNO') for p in ('H_el', 'H_pl')},
                                                    B=dict(D='保持', Dp='保持'))
    tables[('STEP6_TAU_INV', 'DECISION.json')] = dict(mode='CONSTRUCTED', delta_m=dict(GRU=.991, RNO=.501, e2=.122),
                                                      per_unit=[dict(model=m, N=n, seed=s, q=q, r=(UNDEF if (m, n, s, q) == ('RNO', 4, 0, 'w') else float(rng.uniform(-1, 1))), category='—')
                                                                for m in ('GRU', 'RNO', 'e2') for n in NS for s in range(5) for q in ('eq', 'w')],
                                                      summary={}, correlation={}, main_rho=None)
    need(set(tables) == set(STEP7_INPUTS), 'Constructed set differs from the fixed list', 'F4')
    by_stage = {}
    for (stage, role), payload in sorted(tables.items()):
        path = folder/stage/role
        path.parent.mkdir(parents=True, exist_ok=True)
        if stage == 'STEP3_DECIDE' or (stage == 'STEP4_STABILITY' and role in CONSTRUCTED_STABILITY):   # already encoded
            with path.open('xb') as stream:
                stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8'))
        else:
            G3.dump_new(path, payload)
        raw = path.read_bytes()
        by_stage.setdefault(stage, []).append(dict(role=role, path=str(path), sha256=sha(raw), bytes=len(raw)))
    rows = [dict(stage=s, status='DONE', outputs=o, cpu_seconds=0., wall_seconds=0., run_dir=str(folder/s)) for s, o in sorted(by_stage.items())]
    return rows


# --------------------------------------------------------------------------------------
# Unit tests (constructed only; temporary directories outside the project)
# --------------------------------------------------------------------------------------
class _Report:
    def __init__(self):
        self.rows = []

    def ok(self, name, passed, **details):
        self.rows.append(dict(name=name, ok=bool(passed), **{k: str(v)[:300] for k, v in details.items()}))

    @property
    def passed(self):
        return all(r['ok'] for r in self.rows)


def _raises(function, category):
    try:
        function()
    except OpeningFailure as exc:
        return exc.category == category
    return False


def _fixture_entries(tmp, tables):
    entries = {}
    for (stage, role), payload in tables.items():
        p = Path(tmp)/stage/role
        p.parent.mkdir(parents=True, exist_ok=True)
        G3.dump_new(p, payload)
        entries[(stage, role)] = dict(stage=stage, role=role, path=str(p), sha256=sha(p.read_bytes()))
    return entries


def _locked_from_constructed(folder):
    reads = Reads()
    rows = build_constructed(folder, reads)
    entries = entries_from_ledger(rows)
    return LockedTables(entries, reads), entries, reads


def _replace_table(entries, key, payload, folder):
    """Entries with one table replaced by a re-dumped payload (new path, new SHA)."""
    p = Path(folder)/('%s_%s' % key)
    p.parent.mkdir(parents=True, exist_ok=True)
    G3.dump_new(p, payload)
    out = dict(entries)
    out[key] = dict(entries[key], path=str(p), sha256=sha(p.read_bytes()))
    return out


def _table_payload(entries, key):
    return decode_tree(ledger.strict_json(Path(entries[key]['path']).read_bytes()))


def astra_tests(t, root):
    """Tests added after the Astra D13 review 2026-11-10 (MUST_FIX 1-5, suggestion 1)."""
    folder = root/'astra'
    T, entries, _ = _locked_from_constructed(folder/'base')
    apply_style()
    # MUST_FIX 1: every D10 unit id resolves (base through the nested D8/D9 entry; a variant through STABILITY)
    fids = [r['prediction_id'] for r in T.get('STEP4_STABILITY', 'FINAL.json')['rows']]
    t.ok('a1_constructed_real_d10_ids', {'S2-D2/e2/U_plus', 'S2-D1b/slow', 'P-S3.2/four_cell', 'P-Q2.2/slow', 'P-Q2.3/GRU'} <= set(fids)
         and len(fids) == 30, ids=fids)
    table_of = {p: 'DECISIONS_MAIN' for p in MAIN_IDS}
    table_of.update({p: 'DECISIONS_SUPPL' for p in SUPPL_IDS})
    owner = {f: next(p for p in table_of if f == p or f.startswith(p+'(') or f.startswith(p+'/')) for f in fids}
    bad = []
    for f in fids:
        b, v = T.decide(f, table_of[owner[f]]), T.decide(f, table_of[owner[f]], 'T_L3')
        if b['category'] != T.final(f)['category'] or v['prediction_id'] != f:
            bad.append(f)
    t.ok('a1_every_d10_unit_base_and_variant', not bad, bad=bad)
    d2 = T.decide('S2-D2/e2/U_plus', 'DECISIONS_SUPPL')
    t.ok('a1_nested_models_mapping', d2['mapping'] == 'S2-D2.models/e2/U_plus' and d2['parent'] == 'S2-D2' and 'per_N' in d2
         and T.decide('S2-D1b/slow', 'DECISIONS_SUPPL')['mapping'] == 'S2-D1b.groups/slow'
         and T.decide('P-S3.2/four_cell', 'DECISIONS_SUPPL')['category'] == T.final('P-S3.2/four_cell')['category'])
    dv = T.decide('S2-D2/e2/U_plus', 'DECISIONS_SUPPL', 'M_e2refine')
    t.ok('a1_variant_leaf_fields', dv['category'] == '通过' and dv['atomic'] and all({'value', 'margin', 'result', 'base_margin'} <= set(a) for a in dv['atomic']))
    t.ok('a1_unknown_nested_F4', _raises(lambda: T.decide('S2-D2/X/U_plus', 'DECISIONS_SUPPL'), 'F4')
         and _raises(lambda: T.decide('S2-D1b/middle', 'DECISIONS_SUPPL'), 'F4'))
    stab = _table_payload(entries, ('STEP4_STABILITY', 'STABILITY.json'))
    for r in stab['rows']:
        if r['prediction_id'] == 'S2-D2/e2/U_plus':
            r['atomic'][0]['per_variant'].pop('T_L3')
    Tb = LockedTables(_replace_table(entries, ('STEP4_STABILITY', 'STABILITY.json'), stab, folder/'y1'), Reads())
    t.ok('a1_variant_leaf_missing_F4', _raises(lambda: Tb.decide('S2-D2/e2/U_plus', 'DECISIONS_SUPPL', 'T_L3'), 'F4'))
    # MUST_FIX 2: structure missing is F4, not an empty panel; extra seeds are F4
    cases = []
    p22 = _table_payload(entries, ('STEP3_DECIDE', 'PQ22_TABLE.json'))
    cases.append(('a2_pq22_rows_missing_F4', ('STEP3_DECIDE', 'PQ22_TABLE.json'), {k: v for k, v in p22.items() if k != 'rows'}, fig4))
    tau = _table_payload(entries, ('STEP6_TAU_INV', 'DECISION.json'))
    cases.append(('a2_tau_inv_per_unit_missing_F4', ('STEP6_TAU_INV', 'DECISION.json'), {k: v for k, v in tau.items() if k != 'per_unit'}, fig4))
    cases.append(('a2_tau_inv_duplicate_F4', ('STEP6_TAU_INV', 'DECISION.json'), dict(tau, per_unit=tau['per_unit']+tau['per_unit'][:1]), fig4))
    main = _table_payload(entries, ('STEP3_DECIDE', 'DECISIONS_MAIN.json'))
    no_pc = json.loads(json.dumps(main))
    for d in no_pc['decisions']:
        if d['prediction_id'] == 'P-Q2.5':
            d.pop('paired_counts')
    cases.append(('a2_paired_counts_missing_F4', ('STEP3_DECIDE', 'DECISIONS_MAIN.json'), no_pc, fig5))
    m3 = _table_payload(entries, ('STEP6_M3_DT', 'DECISION.json'))
    cases.append(('a2_m3_A_missing_F4', ('STEP6_M3_DT', 'DECISION.json'), {k: v for k, v in m3.items() if k != 'A'}, fig5))
    no_pt = json.loads(json.dumps(m3))
    no_pt['A']['GRU/H_el'].pop('per_T')
    cases.append(('a2_m3_per_T_missing_F4', ('STEP6_M3_DT', 'DECISION.json'), no_pt, fig5))
    med = _table_payload(entries, ('STEP2B_ERRORS', 'MEDIANS.json'))
    extra = dict(next(r for r in med['rows'] if r['model'] == 'GRU' and r['family'] == 'main'), seed=7)
    cases.append(('a2_extra_seed_F4_fig2', ('STEP2B_ERRORS', 'MEDIANS.json'), dict(med, rows=med['rows']+[extra]), fig2))
    for i, (name, key, payload, function) in enumerate(cases):
        Tx = LockedTables(_replace_table(entries, key, payload, folder/('m%d' % i)), Reads())
        t.ok(name, _raises(lambda: function(Tx, folder/('fm%d' % i), 'CONSTRUCTED'), 'F4'))
        plt.close('all')
    # MUST_FIX 5: a legal zero is listed with identity, raw value and reason, not dropped silently
    errs = _table_payload(entries, ('STEP2B_ERRORS', 'ERRORS.json'))
    hit = dict(family='main', model='GRU', N=4, seed=0, axis='UT', value=200)
    zero = dict(errs, rows=[dict(r, e=0.) if all(r[k] == v for k, v in hit.items()) else r for r in errs['rows']])
    Tz = LockedTables(_replace_table(entries, ('STEP2B_ERRORS', 'ERRORS.json'), zero, folder/'z1'), Reads())
    _, rec3 = fig3(Tz, folder/'fz', 'CONSTRUCTED')
    plt.close('all')
    z = [x for x in rec3['not_plotted'] if x.get('kind') == 'zero']
    t.ok('a5_zero_recorded_fig3', any(x['model'] == 'GRU' and x['N'] == 4 and x['seed'] == 0 and x['UT'] == 200 and x['value'] == 0.
                                      and x['reason'] for x in z), zero=z[:3])
    # MUST_FIX 3: t_fail rows of D8 and D10 with the e2 override, copied
    tf = rec3['t_fail']
    d8n = len(T.decide('t_fail', 'DECISIONS_MAIN')['rows'])
    t.ok('a3_t_fail_rows_copied', len(tf['rows']) == d8n > 0 and all('final_t_fail' in r and 't_fail' in r for r in tf['rows'])
         and all(bool(r['g4_override']) == (r['model'] == 'e2') for r in tf['rows'])
         and tf['overridden_rows'] == sum(r['model'] == 'e2' for r in tf['rows']) > 0, overridden=tf['overridden_rows'])
    tfin = _table_payload(entries, ('STEP4_STABILITY', 'FINAL.json'))
    for r in tfin['rows']:
        if r['prediction_id'] == 't_fail':
            r['rows'] = r['rows'][1:]
    Tt = LockedTables(_replace_table(entries, ('STEP4_STABILITY', 'FINAL.json'), tfin, folder/'t1'), Reads())
    t.ok('a3_t_fail_row_set_F4', _raises(lambda: t_fail_record(Tt), 'F4'))
    # MUST_FIX 4: R2 carries the D3 spectra
    table_r2(T, folder/'r2')
    j = decode_tree(json.loads((folder/'r2'/'tables'/'TABLE_R2.json').read_bytes()))['d3_spectrum']
    md = (folder/'r2'/'tables'/'TABLE_R2.md').read_text(encoding='utf-8')
    t.ok('a4_r2_d3_spectrum', len(j['rows']) == 50 and len(j['decay_spectrum']) == 21 and len(j['full_state_spectrum']) == 22
         and len(j['taus']) == 21 and j['tau_slow'] == math.inf and '附项 D3 谱' in md and all('decay_spectrum' in r for r in j['rows']))
    # suggestion 1: the transcription check sees a deleted effective item and a wrong override target
    rec = decision_record(T)
    t.ok('s_transcription_ok', verify_transcription(rec, T.raw) == len(MAIN_IDS)+len(SUPPL_IDS))
    mutations = (('drop_effective', lambda m: [i.update(effective=i['effective'][1:]) for i in m['items'] if i['prediction_id'] == 'P-Q1.2']),
                 ('override_target', lambda m: [o['rows'].update(model='GRU') for i in m['items'] for e in i['effective']
                                                for o in e['overrides'] if o['rows']]),
                 ('drop_item', lambda m: m['items'].pop()),
                 ('final_row', lambda m: [f.update(unresolved=99) for i in m['items'] for f in i['final'] if f['prediction_id'] == 't_fail']))
    for label, change in mutations:
        mutated = json.loads(json.dumps(rec, ensure_ascii=False, default=str))
        change(mutated)
        t.ok('s_transcription_detects_'+label, _raises(lambda m=mutated: verify_transcription(m, T.raw), 'F4'))


def narrow_tests(t, root):
    """Tests added after the Astra narrow re-review 2026-11-10 (MUST_FIX 1-3, suggestion 4; Fig. 4(d) linear r)."""
    folder = root/'narrow'
    T, entries, _ = _locked_from_constructed(folder/'base')
    apply_style()
    k_drift, k_m3, k_main = ('STEP0_M3_DRIFT', 'DRIFT.json'), ('STEP6_M3_DT', 'DECISION.json'), ('STEP3_DECIDE', 'DECISIONS_MAIN.json')
    drift, m3, main = (_table_payload(entries, k) for k in (k_drift, k_m3, k_main))

    def fig5_on(replacements, name):
        e = entries
        for i, (key, payload) in enumerate(replacements):
            e = _replace_table(e, key, payload, folder/('%s_%d' % (name, i)))
        try:
            return fig5(LockedTables(e, Reads()), folder/('f_'+name), 'CONSTRUCTED')
        finally:
            plt.close('all')

    def m3_with(edit):
        x = json.loads(json.dumps(m3))
        for key in x['A']:
            edit(key, x['A'][key]['per_T'])
        return x
    # MUST_FIX 1: the real missing-model branch of m3_dt.py:446-449 (R, tier, direction only) is recorded, not F4
    one_missing = m3_with(lambda key, per: per.__setitem__('50', {'R': '缺模型（条文未定，需作者决定）', 'tier': '不可定义',
                                                                  'direction': '不可定义'}) if key == 'GRU/H_el' else None)
    _, rec5 = fig5_on([(k_m3, one_missing)], 'mm')
    got = [x for x in rec5['not_plotted']['supp_m3_dt'] if x['kind'] == 'missing_model']
    t.ok('n1_m3_missing_model_recorded', len(got) == 1 and got[0]['key'] == 'GRU/H_el' and got[0]['T'] == '50'
         and got[0]['record'] == M3_MISSING_RECORD and got[0]['source'] == 'm3_dt.py:449' and got[0]['reason'], got=got)
    for label, entry in (('other_fields', {'R': 1.1, 'tier': '—'}),
                         ('wrong_R_text', dict(M3_MISSING_RECORD, R='缺模型')),
                         ('extra_field', dict(M3_MISSING_RECORD, median_drift_C_D=.1))):
        bad = m3_with(lambda key, per, entry=entry: per.__setitem__('50', entry) if key == 'GRU/H_el' else None)
        t.ok('n1_no_log10R_F4_'+label, _raises(lambda bad=bad: fig5_on([(k_m3, bad)], 'nl_'+label), 'F4'))
    # MUST_FIX 2: the expected T set is the fixed grid m3_dt.py:72, never the data
    empty = m3_with(lambda key, per: per.clear())
    t.ok('n2_drift_rows_empty_and_per_T_empty_F4', _raises(lambda: fig5_on([(k_drift, dict(drift, rows=[])), (k_m3, empty)], 'e0'), 'F4'))
    t.ok('n2_per_T_empty_F4', _raises(lambda: fig5_on([(k_m3, empty)], 'e1'), 'F4'))
    t.ok('n2_drift_rows_empty_F4', _raises(lambda: fig5_on([(k_drift, dict(drift, rows=[]))], 'e2'), 'F4'))
    same_gap = m3_with(lambda key, per: per.pop('1000'))
    t.ok('n2_all_groups_missing_same_T_F4', _raises(lambda: fig5_on([(k_m3, same_gap)], 'g1'), 'F4'))
    drift_gap = dict(drift, rows=[r for r in drift['rows'] if r['T'] != 1000])
    t.ok('n2_drift_all_missing_same_T_F4', _raises(lambda: fig5_on([(k_drift, drift_gap)], 'g2'), 'F4'))
    pc_gap = json.loads(json.dumps(main))
    for d in pc_gap['decisions']:
        if d['prediction_id'] == 'P-Q2.5':
            d['paired_counts'] = [c for c in d['paired_counts'] if c['T'] != 1000]
    t.ok('n2_paired_counts_missing_same_T_F4', _raises(lambda: fig5_on([(k_main, pc_gap)], 'g3'), 'F4'))
    t.ok('n2_fixed_grid', M3_TS == (.1, .2, .5, 1, 2, 5, 10, 20, 50, 200, 1000) and rec5['heat']['T'] == list(M3_TS))
    # MUST_FIX 3: per-field markers; any other string ('', 'garbage', '0.1') is F4
    for field in MARKERS:
        for v in ('', 'garbage', '0.1'):
            t.ok('n3_%s_%r_F4' % (field, v), _raises(lambda v=v, field=field: value_kind(v, field, MARKERS[field]), 'F4'))
        t.ok('n3_%s_markers_accepted' % field, all(value_kind(m, field, MARKERS[field]) == 'missing' for m in MARKERS[field]))
    t.ok('n3_marker_table', MARKERS['ERRORS.e'] == ('分母为零', '不可定义') and MARKERS['MEDIANS.e'] == ('不可定义',)
         and MARKERS['PQ21.D'] == () and MARKERS['PQ22.e'] == () and MARKERS['DRIFT.drift_formal_D'] == ('MISSING',)
         and MARKERS['P-Q2.5.k'] == ('MISSING',) and MARKERS['M3.log10R'] == ('不可定义',) and MARKERS['TAU_INV.r'] == ('不可定义',)
         and MARKERS['MASKS.D_decay'] == ('不可定义',) and MARKERS['D13'] == ('不可定义',))
    t.ok('n3_cross_field_marker_F4', _raises(lambda: value_kind('分母为零', 'MEDIANS e', MARKERS['MEDIANS.e']), 'F4')
         and _raises(lambda: value_kind('不可定义', 'DRIFT', MARKERS['DRIFT.drift_formal_D']), 'F4')
         and _raises(lambda: value_kind('MISSING', 'ERRORS e', MARKERS['ERRORS.e']), 'F4'))
    t.ok('n3_none_only_where_allowed', value_kind(None, 'PQ22', MARKERS['PQ22.e'], True) == 'missing'
         and _raises(lambda: value_kind(None, 'ERRORS e', MARKERS['ERRORS.e']), 'F4'))
    bad_drift = json.loads(json.dumps(drift))
    bad_drift['rows'][0]['drift_formal_D'] = '不可定义'
    t.ok('n3_drift_wrong_marker_F4', _raises(lambda: fig5_on([(k_drift, bad_drift)], 'd1'), 'F4'))
    ok_drift = json.loads(json.dumps(drift))
    ok_drift['rows'][0]['drift_formal_D'] = 'MISSING'
    _, recd = fig5_on([(k_drift, ok_drift)], 'd2')
    t.ok('n3_drift_MISSING_recorded', [x['kind'] for x in recd['not_plotted']['drift']] == ['missing'])
    for label, k in (('undefined_text', '不可定义'), ('empty', ''), ('garbage', 'garbage')):
        bad_k = json.loads(json.dumps(main))
        for d in bad_k['decisions']:
            if d['prediction_id'] == 'P-Q2.5':
                d['paired_counts'][0]['k'] = k
        t.ok('n3_heat_k_%s_F4' % label, _raises(lambda bad_k=bad_k, label=label: fig5_on([(k_main, bad_k)], 'k_'+label), 'F4'))
    # suggestion 4: P-S3.2/four_cell matched as the full id only
    supp = T.get('STEP3_DECIDE', 'DECISIONS_SUPPL.json')
    t.ok('n4_four_cell_exact', base_item(supp, 'P-S3.2/four_cell')['mapping'] == 'P-S3.2.four_cell_category')
    for bad_id in ('P-S3.2/four_cellBAD', 'P-S3.2/four_cell/x', 'P-S3.2/four_cel'):
        t.ok('n4_wrong_suffix_F4_'+bad_id.split('/', 1)[1].replace('/', '_'), _raises(lambda b=bad_id: base_item(supp, b), 'F4'))
    # extra: Fig. 4(d) r = log10 ratio on a linear axis -- negative r drawn, ±inf and 不可定义 listed
    skipped = []
    t.ok('x_linear_r', linear_drawable(-.5, {}, skipped, 'r', MARKERS['TAU_INV.r']) and linear_drawable(0., {}, skipped, 'r', MARKERS['TAU_INV.r'])
         and not linear_drawable(-math.inf, {}, skipped, 'r', MARKERS['TAU_INV.r'])
         and not linear_drawable(math.inf, {}, skipped, 'r', MARKERS['TAU_INV.r'])
         and not linear_drawable(UNDEF, {}, skipped, 'r', MARKERS['TAU_INV.r'])
         and [x['kind'] for x in skipped] == ['inf_linear', 'inf_linear', 'missing'], skipped=skipped)
    _, rec4 = fig4(T, folder/'f4', 'CONSTRUCTED')
    plt.close('all')
    tau = _table_payload(entries, ('STEP6_TAU_INV', 'DECISION.json'))
    negatives = sum(1 for u in tau['per_unit'] if isinstance(u['r'], float) and u['r'] < 0)
    t.ok('x_fig4d_negative_r_drawn', negatives > 0 and rec4['tau_inv_points'] == 149
         and [x['kind'] for x in rec4['not_plotted']['tau_inv']] == ['missing'], negatives=negatives, drawn=rec4['tau_inv_points'])


def review_tests(t, root):
    """Tests added after the D13 pre-review 2026-11-10 (B1, M1-M4, S1-S8)."""
    phrase = '当前方案不满足精度要求'
    fake = root/'proj'
    # S1: normalised before the data/ test; UNC and device prefixes refused on the string
    for label, p in (('dot', str(fake)+'/./data/x.json'), ('double_slash', str(fake)+'//data/x.json'),
                     ('device_prefix', '\\\\?\\'+str(fake/'data'/'x.json')), ('unc', '\\\\server\\share\\x.json'),
                     ('forward_unc', '//server/share/x.json')):
        t.ok('s1_refuse_'+label, _raises(lambda p=p: refuse_path(p, fake), 'F10'), path=p)
    # M4: a SHA-mismatch read is recorded (actual SHA) before F2
    f = root/'m4.json'
    f.write_bytes(b'{}')
    r = Reads(root=fake)
    t.ok('m4_sha_mismatch_recorded_then_F2', _raises(lambda: read_checked(f, '0'*64, r, 'locked_table', PURPOSE, root), 'F2')
         and r.rows[-1]['status'] == 'sha_mismatch' and r.rows[-1]['sha256'] == sha(b'{}') and r.summary()['sha_mismatch'] == 1)
    # S6: test_files counts the data/ prefix, not only role 'test'
    r2 = Reads(root=fake)
    r2.add(fake/'data'/'a.json', '0'*64, 'locked_table', PURPOSE)
    t.ok('s6_test_files_by_prefix', r2.summary()['test_files'] == 1)
    # constructed locked set (G4 overrides: step 5 P-Q1.2(a), t_fail e2 rows; 6e P-Q1.2(a), P-Q1.3, accuracy message)
    folder = root/'review'
    T, entries, reads = _locked_from_constructed(folder/'base')
    t.ok('s5_verify_all_31', T.verify_all() == 31 and len({x['path'] for x in reads.rows if x['purpose'] == PURPOSE}) == 31)
    e = {pid: T.effective_final(pid) for pid in ('P-Q1.2(a)', 'P-Q1.3', 't_fail', 'P-Q1.4')}
    t.ok('b1_pq12a_both_sources', e['P-Q1.2(a)']['effective_category'] == PRECISION and len(e['P-Q1.2(a)']['overrides']) == 2
         and {o['source'] for o in e['P-Q1.2(a)']['overrides']} == {G4_SOURCES[0][0], G4_SOURCES[1][0]}, e=e['P-Q1.2(a)'])
    t.ok('b1_pq13_from_6e', e['P-Q1.3']['effective_category'] == PRECISION and e['P-Q1.3']['final_category'] != PRECISION
         and [o['source'] for o in e['P-Q1.3']['overrides']] == [G4_SOURCES[1][0]], e=e['P-Q1.3'])
    t.ok('b1_rows_restricted_t_fail', e['t_fail']['effective_category'].startswith(e['t_fail']['final_category'])
         and '"model": "e2"' in e['t_fail']['effective_category'] and PRECISION in e['t_fail']['effective_category'], e=e['t_fail'])
    t.ok('b1_untouched', e['P-Q1.4']['effective_category'] == e['P-Q1.4']['final_category'] and not e['P-Q1.4']['overrides'])
    t.ok('b1_accuracy_message', [m['message'] for m in T.accuracy_messages()] == [phrase])
    out = folder/'out'
    apply_style()
    table_r1(T, out)
    md = (out/'tables'/'TABLE_R1.md').read_text(encoding='utf-8')
    j = decode_tree(json.loads((out/'tables'/'TABLE_R1.json').read_bytes()))
    cats = {c['prediction_id']: c for c in j['categories']}
    t.ok('b1_table_r1_shows_override', phrase in md and cats['P-Q1.2(a)']['effective_category'] == PRECISION
         and cats['P-Q1.3']['effective_category'] == PRECISION and cats['P-Q1.3']['final_category'] != PRECISION
         and all(x['effective_category'] == PRECISION for x in j['rows'] if x['owner'] in ('P-Q1.2(a)', 'P-Q1.3')))
    rec = decision_record(T)
    eff = {x['prediction_id']: x['effective_category'] for i in rec['items'] for x in i['effective']}
    t.ok('b1_decision_record', eff['P-Q1.2(a)'] == PRECISION and eff['P-Q1.3'] == PRECISION and rec['accuracy_statement'] == [phrase]
         and rec['g4']['recheck']['accuracy_message'] == phrase and len(rec['g4']['overrides']) == 4)
    # S3: the transcription check reads raw JSON and can fail
    t.ok('s3_transcription_ok', verify_transcription(rec, T.raw) == len(MAIN_IDS)+len(SUPPL_IDS))
    for label, change in (('base', lambda m: m['items'][0]['base'].update(category='X')),
                          ('effective', lambda m: [x.update(effective_category=x['final_category']) for i in m['items']
                                                   for x in i['effective'] if x['prediction_id'] == 'P-Q1.3']),
                          ('statement', lambda m: m.update(accuracy_statement=[]))):
        mutated = json.loads(json.dumps(rec, ensure_ascii=False, default=str))
        change(mutated)
        t.ok('s3_mutation_detected_'+label, _raises(lambda m=mutated: verify_transcription(m, T.raw), 'F4'))
    g = _table_payload(entries, ('STEP5_G4', 'G4_FINAL.json'))
    g['precision_overrides'] = [dict(prediction_id='P-NOPE', final=PRECISION, reason='x')]
    bad = _replace_table(entries, ('STEP5_G4', 'G4_FINAL.json'), g, folder/'x1')
    t.ok('b1_unknown_override_F4', _raises(lambda: LockedTables(bad, Reads()).g4_overrides(), 'F4'))
    # M1: a wrong axis name or value type stops (F4) instead of drawing an empty figure
    errs = _table_payload(entries, ('STEP2B_ERRORS', 'ERRORS.json'))
    bad_axis = dict(errs, rows=[dict(x, axis='S2-axis') if x['axis'] == 'S2axis' else x for x in errs['rows']])
    Ta = LockedTables(_replace_table(entries, ('STEP2B_ERRORS', 'ERRORS.json'), bad_axis, folder/'x2'), Reads())
    t.ok('m1_axis_name_F4_fig6', _raises(lambda: fig6(Ta, folder/'f6', 'CONSTRUCTED'), 'F4'))
    t.ok('m1_axis_name_F4_fig7', _raises(lambda: fig7(Ta, folder/'f7', 'CONSTRUCTED'), 'F4'))
    plt.close('all')
    bad_value = dict(errs, rows=[dict(x, value=str(x['value'])) if x['axis'] == 'UT' else x for x in errs['rows']])
    Tv = LockedTables(_replace_table(entries, ('STEP2B_ERRORS', 'ERRORS.json'), bad_value, folder/'x3'), Reads())
    t.ok('m1_value_type_F4_fig3', _raises(lambda: fig3(Tv, folder/'f3', 'CONSTRUCTED'), 'F4'))
    plt.close('all')
    no_s1 = dict(errs, rows=[x for x in errs['rows'] if x['axis'] != 'S1'])
    Ts = LockedTables(_replace_table(entries, ('STEP2B_ERRORS', 'ERRORS.json'), no_s1, folder/'x4'), Reads())
    t.ok('m1_missing_s1_row_F4_fig4', _raises(lambda: fig4(Ts, folder/'f4x', 'CONSTRUCTED'), 'F4'))
    plt.close('all')
    med = _table_payload(entries, ('STEP2B_ERRORS', 'MEDIANS.json'))
    Tm = LockedTables(_replace_table(entries, ('STEP2B_ERRORS', 'MEDIANS.json'), dict(med, rows=med['rows'][1:]), folder/'x5'), Reads())
    t.ok('m1_missing_median_F4_fig2', _raises(lambda: fig2(Tm, folder/'f2', 'CONSTRUCTED'), 'F4'))
    plt.close('all')
    # M2: D = 0 drawn on the linear axis; undefined or negative points returned with a reason
    fig, axes = new_figure(1, 1, 50)
    n_fin, n_inf, skipped = _scatter_inf(axes[0, 0], [dict(model='GRU', N=4, seed=0, D=0., e=.1), dict(model='GRU', N=4, seed=1, D=math.inf, e=.1),
                                                     dict(model='GRU', N=4, seed=2, D=1., e=UNDEF), dict(model='GRU', N=4, seed=3, D=UNDEF, e=.1),
                                                     dict(model='GRU', N=4, seed=4, D=1., e=0.)],
                                         'D', 'e', 'inf', MARKERS['MASKS.D_decay'], MARKERS['ERRORS.e'])
    t.ok('m2_d_zero_drawn_rest_listed', n_fin == 1 and n_inf == 1 and len(skipped) == 3 and all(x['reason'] for x in skipped)
         and sorted(x['kind'] for x in skipped) == ['missing', 'missing', 'zero'], skipped=skipped)
    t.ok('m2_negative_D_F4', _raises(lambda: _scatter_inf(axes[0, 0], [dict(model='GRU', N=4, seed=0, D=-1., e=.1)], 'D', 'e', 'inf', (), ()), 'F4'))
    plt.close(fig)
    t.ok('m2_labels_abs_log10', D_LABEL == r'$D = |\log_{10}(\tau_{\rm slow}/t^*_{\rm ref})|$'
         and D_DECAY_LABEL == r'$D_{\rm decay} = |\log_{10}(\tau_{\rm decay}/t^*_{\rm ref})|$')
    # M3, S8: real figure functions on the constructed set pass the fixed-label check; a wrong label is F4
    rows4, rec4 = fig4(T, folder/'f4', 'CONSTRUCTED')
    rows5, rec5 = fig5(T, folder/'f5', 'CONSTRUCTED')
    t.ok('s8_fig4_fig5_fixed_labels', len(rows4) == 3 and len(rows5) == 3 and set(rec4['not_plotted']) == {'pq21', 's1', 'pq22', 'tau_inv'})
    t.ok('m3_k_label', K_LABEL == 'seeds with drift GRU > RNO (k of 5)' and K_LABEL in FIGURE_LABELS['FIG_5'])
    fig, axes = new_figure(1, 1, 50)
    axes[0, 0].set_xlabel('rest duration UT (s)')
    axes[0, 0].set_ylabel('wrong label')
    t.ok('s8_label_mismatch_F4', _raises(lambda: save_figure(fig, folder/'f3x', 'FIG_3', 'CONSTRUCTED'), 'F4'))
    plt.close('all')
    t.ok('s4_median_any_undefined', median_or_undef([.1, .2, UNDEF]) == UNDEF)
    t.ok('captions_every_figure', set(CAPTIONS) == {n for n, _ in FIGURES} == set(FIGURE_LABELS))


def unit_tests():
    t = _Report()
    t.ok('N1 card categories', all(_card_category(x) == y for x, y in (('F1', 'F3'), ('F2', 'F2'), ('F3', 'F3'), ('F4', 'F4'), ('F6', 'F6'), ('F7', 'F7'), ('F9', 'F9'), ('F10', 'F10'), ('F11', 'F11'), ('F5', 'F4'), ('X', 'F4'), (None, 'F4'))))
    root = Path(tempfile.mkdtemp(prefix='d13_unit_'))
    try:
        fake_root = root/'proj'
        (fake_root).mkdir()
        # --- read policy: refused on the string, before any filesystem call
        for p in (fake_root/'data'/'M1'/'main'/'ID'/'00'/'truth.npz', fake_root/'data'/'x.json', fake_root/'DATA'/'M1'/'a.json'):
            t.ok('refuse_data_'+p.name, _raises(lambda p=p: refuse_path(p, fake_root), 'F10'))
        for name in ('truth.npz', 'best.pt', 'pred.npz', 'TABLE.csv'):
            t.ok('refuse_suffix_'+name, _raises(lambda n=name: refuse_path(fake_root/'m1'/n, fake_root), 'F10'))
        t.ok('refuse_relative', _raises(lambda: refuse_path(Path('m1/x.json'), fake_root), 'F10'))
        t.ok('refuse_parent', _raises(lambda: refuse_path(fake_root/'m1'/'..'/'data'/'x.json', fake_root), 'F10'))
        t.ok('accept_json', refuse_path(fake_root/'m1'/'runs'/'x.json', fake_root) == fake_root/'m1'/'runs'/'x.json')
        # the data/ check fires even though nothing exists there (no stat): the path does not exist
        t.ok('refuse_nonexistent_data_without_stat', not (fake_root/'data').exists()
             and _raises(lambda: refuse_path(fake_root/'data'/'none.json', fake_root), 'F10'))
        # --- SHA check
        f = root/'t.json'
        f.write_bytes(b'{"a": 1}')
        r = Reads()
        t.ok('sha_ok', read_checked(f, sha(b'{"a": 1}'), r, 'locked_table', PURPOSE, root) == b'{"a": 1}' and len(r.rows) == 1
             and r.rows[0]['stage'] == STAGE and r.summary()['test_files'] == 0)
        t.ok('sha_mismatch_F2', _raises(lambda: read_checked(f, '0'*64, Reads(), 'locked_table', PURPOSE, root), 'F2'))
        t.ok('missing_file_F2', _raises(lambda: read_checked(root/'none.json', '0'*64, Reads(), 'locked_table', PURPOSE, root), 'F2'))
        f.write_bytes(b'{"a": 2}')
        t.ok('changed_byte_F2', _raises(lambda: read_checked(f, sha(b'{"a": 1}'), Reads(), 'locked_table', PURPOSE, root), 'F2'))
        # --- ledger selection
        out_row = lambda role: dict(role=role, path=str(root/role), sha256='a'*64, bytes=1)
        rows = [dict(stage='S_A', status='DONE', outputs=[out_row('X.json'), out_row('Y.json')]),
                dict(stage='S_B', status='FAILED', outputs=[out_row('Z.json')])]
        sel = entries_from_ledger(rows, (('S_A', 'X.json'),))
        t.ok('ledger_select', sel[('S_A', 'X.json')]['path'] == str(root/'X.json'))
        t.ok('ledger_missing_role_F2', _raises(lambda: entries_from_ledger(rows, (('S_A', 'Q.json'),)), 'F2'))
        t.ok('ledger_not_done_F2', _raises(lambda: entries_from_ledger(rows, (('S_B', 'Z.json'),)), 'F2'))
        t.ok('ledger_repeated_stage_F2', _raises(lambda: entries_from_ledger(rows+[rows[0]], (('S_A', 'X.json'),)), 'F2'))
        dup = [dict(stage='S_A', status='DONE', outputs=[out_row('X.json'), out_row('X.json')])]
        t.ok('ledger_duplicate_role_F2', _raises(lambda: entries_from_ledger(dup, (('S_A', 'X.json'),)), 'F2'))
        bad = [dict(stage='S_A', status='DONE', outputs=[dict(role='X.json', path=str(root/'X.json'), sha256='abc')])]
        live = [dict(rows[0], entry_sha256='e1'), dict(rows[0], entry_sha256='e2', outputs=[dict(out_row('X.json'), path='new')])]
        t.ok('ledger_void_excluded', entries_from_ledger(live, (('S_A', 'X.json'),), void={'e1'})[('S_A', 'X.json')]['path'] == 'new'
             and _raises(lambda: entries_from_ledger(live, (('S_A', 'X.json'),)), 'F2'))
        t.ok('ledger_malformed_sha_F2', _raises(lambda: entries_from_ledger(bad, (('S_A', 'X.json'),)), 'F2'))
        t.ok('fixed_list_size', len(STEP7_INPUTS) == 31 and len(set(STEP7_INPUTS)) == 31)
        t.ok('fixed_list_no_truth_or_checkpoint', all(r.endswith('.json') for _, r in STEP7_INPUTS))
        t.ok('fixed_list_stages_in_chain', {s for s, _ in STEP7_INPUTS} <= set(ledger.REQUIRES))
        t.ok('ledger_requires_step7', set(ledger.REQUIRES[STAGE]) == {'STEP6_GRU_DT', 'STEP6_GRU_DT_TAU_D', 'STEP6_M3_DT',
                                                                       'STEP6_TAU_INV', 'STEP6_G4_RECHECK', 'STEP2C_REPORT'})
        t.ok('ledger_fixed_inputs_step7_matches_D13',
             len(ledger.FIXED_INPUTS[STAGE]) == 31 and set(ledger.FIXED_INPUTS[STAGE]) == set(STEP7_INPUTS))
        # --- decoding
        t.ok('decode_hex', decode_tree({'value': .1, 'hex': (.1).hex()}) == .1 and decode_tree({'value': 'inf', 'hex': 'inf'}) == math.inf)
        t.ok('decode_nested', decode_tree([{'a': {'value': 1., 'hex': '0x1.0p+0'}}]) == [{'a': 1.}])
        t.ok('number_rules', number(True) is None and number('分母为零') is None and number(3) == 3. and not finite(math.inf))
        # --- interface over a constructed locked set
        tables = {k: dict(rows=[]) for k in STEP7_INPUTS}
        err = lambda **kw: dict(dict(family='main', model='GRU', N=4, seed=0, axis='UT', value=200, e=.1, variant='base'), **kw)
        tables[('STEP2B_ERRORS', 'ERRORS.json')] = dict(rows=[err(), err(value=1000, e='分母为零'), err(value=50), err(value=50, seed=1),
                                                                err(model='B2', seed=None, value=200, e=.2)])
        tables[('STEP4_STABILITY', 'VARIANT_ERRORS_T_L3.json')] = dict(rows=[err(e=.11, variant='T_L3')])
        dm = dict(variant='base', decisions=[dict(prediction_id='P-Q1.2', source='s', category='分项判定', atomic=[], counts={}, missing=[],
                                                  subitems=[dict(prediction_id='P-Q1.2(a)', source='s', category='通过', counts={}, missing=[],
                                                                 atomic=[dict(name='N* <=64', value=4, threshold=64, relation='<=', margin=60., result=True)])])])
        tables[('STEP3_DECIDE', 'DECISIONS_MAIN.json')] = dm
        tables[('STEP3_DECIDE', 'DECISIONS_SUPPL.json')] = dict(variant='base', decisions=[dict(prediction_id='S2-X3', category='其余', atomic=[])])
        leaf = dict(name='N* <=64', value=4, threshold=64, relation='<=', margin=60., result=True, delta=0., delta_within_limit=True,
                    boolean_agreement=True, per_variant={'T_L3': dict(value=5, margin=59., result=True)})
        # S2-D1a (author 2026-11-11, scheme A) is stabilised by stability.s_d1a, no longer PASS_THROUGH;
        # the row has the shape s_d1a writes (stability.py:899-907): judge leaves with per_variant and a
        # variant_category dict.  d13_d10_constructed.py builds no S2-D1a input, so the row is written here.
        d1a_leaf = dict(name='S2-D1a/main/N4/T200/B(T)-abs_error', value=.01, threshold=.05, relation='<=', margin=.04,
                        result=True, delta=0., limit=.004, delta_within_limit=True, boolean_agreement=True, stable=True,
                        reason='', tri=True, per_variant={'T_L3': dict(value=.011, margin=.039, result=True),
                                                          'T_tight': dict(value=.01, margin=.04, result=True)})
        tables[('STEP4_STABILITY', 'STABILITY.json')] = dict(rows=[dict(prediction_id='P-Q1.2(a)', source='s', category='通过', final_category=PRECISION,
                                                                        atomic=[leaf], counts={}, variant_category={'T_L3': '通过'}),
                                                                   dict(prediction_id='S2-D1a', source='s', category='符合推导', final_category='符合推导',
                                                                        atomic=[d1a_leaf], counts=dict(comparisons=1, unstable=0, base_missing=0),
                                                                        variant_category={'T_L3': '符合推导', 'T_tight': '符合推导'}),
                                                                   dict(prediction_id='P-Q2.4', source='s', category='只报告', final_category='只报告', atomic=[],
                                                                        counts={}, stability='不做（0.4 规则 5）', variant_category=None)])
        tables[('STEP4_STABILITY', 'FINAL.json')] = dict(rows=[dict(prediction_id='P-Q1.2(a)', category='通过', final_category=PRECISION),
                                                               dict(prediction_id='P-Q1.2(b)', category='通过', final_category='通过')])
        entries = _fixture_entries(root/'locked', tables)
        reads = Reads()
        T = LockedTables(entries, reads, root=root)
        t.ok('load_errors_returns_e', T.load_errors('main', 'GRU', 4, 0, 'UT', 200) == .1
             and T.load_error_row('main', 'GRU', 4, 0, 'UT', 200)['e'] == .1)
        t.ok('load_errors_int_float_value', T.load_errors('main', 'GRU', 4, 0, 'UT', 200.0) == .1)
        t.ok('load_errors_undefined_string', T.load_errors('main', 'GRU', 4, 0, 'UT', 1000) == '分母为零')
        t.ok('load_errors_variant', T.load_errors('main', 'GRU', 4, 0, 'UT', 200, variant='T_L3') == .11)
        t.ok('load_errors_B_seed_none', T.load_errors('main', 'B2', 4, None, 'UT', 200) == .2)
        t.ok('load_errors_missing_F4', _raises(lambda: T.load_errors('main', 'GRU', 8, 0, 'UT', 200), 'F4'))
        tables2 = dict(tables)
        tables2[('STEP2B_ERRORS', 'ERRORS.json')] = dict(rows=[err(), err()])
        T2 = LockedTables(_fixture_entries(root/'locked2', tables2), Reads(), root=root)
        t.ok('load_errors_duplicate_F4', _raises(lambda: T2.load_errors('main', 'GRU', 4, 0, 'UT', 200), 'F4'))
        t.ok('load_errors_unknown_variant_F4', _raises(lambda: T.load_errors('main', 'GRU', 4, 0, 'UT', 200, variant='X'), 'F4'))
        d = T.decide('P-Q1.2(a)', 'DECISIONS_MAIN')
        t.ok('decide_subitem', d['category'] == '通过' and d['atomic'][0]['margin'] == 60.)
        t.ok('decide_top', T.decide('P-Q1.2', 'DECISIONS_MAIN')['category'] == '分项判定')
        t.ok('decide_wrong_table_F4', _raises(lambda: T.decide('P-Q1.2', 'DECISIONS_SUPPL'), 'F4'))
        t.ok('decide_unknown_table_F4', _raises(lambda: T.decide('P-Q1.2', 'FINAL'), 'F4'))
        dv = T.decide('P-Q1.2(a)', 'DECISIONS_MAIN', 'T_L3')
        t.ok('decide_variant_reads_stability', dv['category'] == '通过' and dv['atomic'][0]['margin'] == 59. and dv['base_category'] == '通过')
        t.ok('decide_variant_missing_F4', _raises(lambda: T.decide('P-Q1.2(a)', 'DECISIONS_MAIN', 'JOINT'), 'F4'))
        d1a = T.decide('S2-D1a', 'DECISIONS_SUPPL', 'T_L3')
        t.ok('decide_s2_d1a_variant_leaf_branch', d1a['category'] == '符合推导' and d1a['base_category'] == '符合推导'
             and [a['name'] for a in d1a['atomic']] == ['S2-D1a/main/N4/T200/B(T)-abs_error']
             and d1a['atomic'][0]['value'] == .011 and d1a['atomic'][0]['margin'] == .039
             and d1a['atomic'][0]['result'] is True and d1a['atomic'][0]['base_value'] == .01)
        t.ok('stability_row', T.stability('P-Q1.2(a)')['atomic'][0]['delta_within_limit'] is True)
        t.ok('stability_missing_F4', _raises(lambda: T.stability('P-Q9'), 'F4'))
        t.ok('final_ids_prefix', T.final_ids('P-Q1.2') == ['P-Q1.2(a)', 'P-Q1.2(b)'] and T.final('P-Q1.2(a)')['final_category'] == PRECISION)
        t.ok('reads_once_per_file', len({r['path'] for r in reads.rows}) == len(reads.rows) and reads.summary()['test_files'] == 0)
        t.ok('not_a_step7_table_F10', _raises(lambda: T.get('STEP2A_FORWARD', 'PRED_INDEX.json'), 'F10'))
        t.ok('entries_must_equal_list_F4', _raises(lambda: LockedTables({k: v for k, v in list(entries.items())[1:]}, Reads(), root), 'F4'))
        # tampered after selection: SHA from the ledger no longer matches
        target = Path(entries[('STEP5_G4', 'G4_FINAL.json')]['path'])
        target.write_bytes(target.read_bytes().replace(b'rows', b'rowz'))
        T3 = LockedTables(entries, Reads(), root=root)
        t.ok('tampered_table_F2', _raises(lambda: T3.get('STEP5_G4', 'G4_FINAL.json'), 'F2'))
        # --- flatteners
        nested = dict(prediction_id='A', category='c', x=[dict(y=dict(name='n', relation='<', result=False, margin=-1.))])
        t.ok('flatten_nested', flatten_atomic(nested) == [dict(path='/x[0]/y', name='n', value=None, threshold=None, relation='<', margin=-1.,
                                                                  result=False, owner='A')])
        t.ok('categories_nested', [c['prediction_id'] for c in categories(dict(prediction_id='A', category='c', s=[dict(prediction_id='A(a)', category='d')]))] == ['A', 'A(a)'])
        t.ok('find_item_twice_F4', _raises(lambda: find_item([dict(prediction_id='A'), dict(prediction_id='A')], 'A'), 'F4'))
        # --- aggregates
        t.ok('median_even', median_or_undef([1., 2., 3., 4.]) == 2.5 and median_or_undef([3., 1., 2.]) == 2.)
        t.ok('median_undefined', median_or_undef([1., '分母为零']) == UNDEF and median_or_undef([]) == UNDEF)
        t.ok('e_c_u3', e_c_u3({20: .1, 50: .2, 200: .3, 1000: .4}) == math.fsum([.1, .2, .3, .4])/4)
        t.ok('e_c_u3_ignores_u_plus_5', e_c_u3({5: 9., 20: .1, 50: .2, 200: .3, 1000: .4}) == e_c_u3({20: .1, 50: .2, 200: .3, 1000: .4}))
        t.ok('e_c_u3_undefined', e_c_u3({20: .1, 50: UNDEF, 200: .3, 1000: .4}) == UNDEF and e_c_u3({20: .1}) == UNDEF)
        t.ok('regions', [region_of(u) for u in (0.1, 0.2, 2, 5, 10, 50, 200, 1000)] == ['other', 'train', 'train', 'cross', 'other', 'cross', 'saturation', 'saturation'])
        t.ok('grids', len(UT_GRID) == 13 and set(U3) < set(U_PLUS) < set(UT_GRID))
        ts = load_tstar_function()
        t.ok('tstar_from_source', ts(.02) == .02**.7/(.7e-3) and _raises_value(ts))
        # --- F9 gate
        t.ok('limit_exact', STEP7_LIMIT_SECONDS == 540000000.)
        clock = iter([0., 0.]).__next__
        g = gate_for([dict(stage=STAGE, cpu_seconds=539999960.), dict(stage='STEP6_GRU_DT', cpu_seconds=1e6)], 40., clock=lambda: 0.)
        t.ok('gate_exactly_at_limit_dispatches', g.may_dispatch() and g.prior == 540000000.)
        g = gate_for([dict(stage=STAGE, cpu_seconds=540000001.)], clock=lambda: 0.)
        t.ok('gate_failed_history_over_limit_refuses', not g.may_dispatch())
        t.ok('gate_negative_unrecorded_F4', _raises(lambda: gate_for([], -1.), 'F4'))
        g = gate_for([])
        t.ok('gate_counts_from_process_start', g.start == 0. and g.spent() >= time.process_time()-1e-9 > 0.)
        del clock
        # --- style
        found = apply_style()
        t.ok('times_new_roman', Path(found).name.lower().startswith('times'))
        fig, axes = new_figure(1, 1, 50)
        axes[0, 0].text(0, 0, 'x', fontsize=6)
        panel(axes[0, 0], '', 'T')
        t.ok('panel_without_letter', axes[0, 0].get_title(loc='left') == 'T')
        t.ok('small_text_detected', bool(small_text(fig)))
        t.ok('small_text_refused_F4', _raises(lambda: save_figure(fig, root/'figs', 'F', 'CONSTRUCTED'), 'F4'))
        plt.close('all')
        fig, axes = new_figure(1, 1, 50)
        axes[0, 0].plot([1, 2], [1, 2])
        rows = save_figure(fig, root/'figs2', 'F', 'CONSTRUCTED')
        t.ok('save_three_formats', [Path(r['path']).suffix for r in rows] == ['.pdf', '.svg', '.png'] and all(r['bytes'] > 0 for r in rows))
        fig, axes = new_figure(1, 1, 50)
        t.ok('save_never_overwrites', _raises_any(lambda: save_figure(fig, root/'figs2', 'F', 'CONSTRUCTED')))
        plt.close('all')
        t.ok('ledger_outputs_dup_F4', _raises(lambda: ledger_outputs([dict(role='a', path='d/a', sha256='0'*64, bytes=1)]*2), 'F4'))
        t.ok('ledger_outputs_basename', ledger_outputs([dict(role='a.json', path=str(root/'x'/'a.json'))]) == [('a.json', str(root/'x'/'a.json'))]
             and _raises(lambda: ledger_outputs([dict(role='x/a.json', path=str(root/'x'/'a.json'))]), 'F4'))
        t.ok('pins_full_sha', all(len(v) == 64 for v in PINNED.values()))
        t.ok('no_training_records_in_step7', 'TRAINING_RECORDS' not in globals()
             and R5R6_REF == dict(path=R5R6_SEAL, sha256=R5R6_SEAL_SHA256)
             and ledger.digest_file(ROOT/R5R6_SEAL) == R5R6_SEAL_SHA256)
        review_tests(t, root)
        astra_tests(t, root)
        narrow_tests(t, root)
        t.ok('loaded_modules_pinned', set(audit_loaded()) <= set(PINNED))
        t.ok('failure_record_f4', failure_record(KeyError('k'))['category'] == 'F4' and failure_record(OpeningFailure('F9', 'x'))['category'] == 'F9')
    finally:
        plt.close('all')
        shutil.rmtree(root, ignore_errors=True)
    return t


def _raises_value(function):
    try:
        function(-1.)
    except ValueError:
        return True
    return False


def _raises_any(function):
    try:
        function()
    except Exception:
        return True
    return False


# --------------------------------------------------------------------------------------
# Smoke, manifest, formal entry
# --------------------------------------------------------------------------------------
def rejected_test_paths(count=6):
    """≥4 test truth paths from TEST_LOCK.json (the JSON itself; no test file) refused by the policy."""
    raw = (ROOT/TEST_LOCK['path']).read_bytes()
    need(sha(raw) == TEST_LOCK['sha256'], 'TEST_LOCK.json SHA differs', 'F3')
    paths = [p for p in json.loads(raw)['paths'] if p.get('role') == 'test']
    picks = [paths[i] for i in sorted({0, len(paths)//5, 2*len(paths)//5, 3*len(paths)//5, 4*len(paths)//5, len(paths)-1})][:count]
    refused = []
    for p in picks:
        for name in ('truth.npz', 'MANIFEST.json'):
            candidate = ROOT/'data'/p['relative_path']/name
            try:
                refuse_path(candidate)
                refused.append(dict(path=candidate.as_posix(), category=None))
            except OpeningFailure as exc:
                refused.append(dict(path=candidate.as_posix(), category=exc.category))
    need(all(r['category'] == 'F10' for r in refused), 'Test path not refused', 'F4', rows=refused)
    return refused


def write_manifest(out, mode, outputs, inputs, extra=None):
    payload = dict(schema='OPENING_RUN_MANIFEST_V1', stage=STAGE, mode=mode, card=dict(CARD),
                   card_seals=ledger.card_seals(),
                   program=dict(path=ENTRY_FILES[0], sha256=sha(Path(__file__).read_bytes())), pinned=dict(PINNED),
                   loaded_project_modules=audit_loaded(), style_source=STYLE_SOURCE,
                   result_shells=dict(path=RESULT_SHELLS_REL, sha256=sha((ROOT/RESULT_SHELLS_REL).read_bytes()), card_sha256=RESULT_SHELLS_SHA_CARD),
                   command=list(sys.orig_argv),
                   cwd=str(Path.cwd()), utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                   environment=dict(python=sys.version, numpy=np.__version__, matplotlib=matplotlib.__version__,
                                    threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')}),
                   inputs=inputs, outputs=outputs, **(extra or {}))
    return write_new(Path(out)/'MANIFEST.json', payload)


def smoke(out, reads, gate, report):
    """Constructed locked tables -> every figure and table (no training record, M5 (b)).  `reads` and `gate`
    come from main so that a failure still leaves READS and COST (M4, S2); `report` is filled as it goes."""
    out = Path(out)
    report.update(mode='CONSTRUCTED_SMOKE', label='构造（非测试结果）')
    report['rejected_test_paths'] = rejected_test_paths()
    rows = build_constructed(out/'CONSTRUCTED_LOCKED', reads)
    entries = entries_from_ledger(rows)
    T = LockedTables(entries, reads)
    report['inputs'] = T.inputs()
    outputs, records = step7(out, T, mode='CONSTRUCTED_SMOKE', gate=gate)
    report['outputs'] = len(outputs)
    report['figures'] = records
    report['ledger_outputs_preview'] = len(ledger_outputs(outputs))
    report['cost'] = gate.record('COMPLETE')
    rec = decode_tree(ledger.strict_json((out/'DECISIONS_RECORD.json').read_bytes()))
    need(len(rec['items']) == len(MAIN_IDS)+len(SUPPL_IDS), 'Decision record incomplete', 'F4')
    report['decision_items'] = verify_transcription(rec, T.raw)           # S3: raw JSON, not the interface
    mutated = json.loads(json.dumps(rec, ensure_ascii=False))
    mutated['items'][0]['base']['category'] = mutated['items'][0]['base']['category']+'X'
    report['transcription_check_detects_mutation'] = _raises(lambda: verify_transcription(mutated, T.raw), 'F4')
    need(report['transcription_check_detects_mutation'], 'Transcription check cannot fail', 'F4')
    phrase = '当前方案不满足精度要求'
    seen = {name: phrase in (out/'tables'/name).read_text(encoding='utf-8') for name in ('TABLE_R1.md', 'TABLE_R3.md', 'TABLE_R4.md')}
    seen['DECISIONS_RECORD.json'] = phrase in rec['accuracy_statement']
    need(all(seen.values()), 'F7 accuracy statement missing from the report', 'F4', seen=seen)
    report['accuracy_statement_in'] = seen
    report['effective'] = {pid: T.effective_final(pid)['effective_category'] for pid in ('P-Q1.2(a)', 'P-Q1.3', 't_fail', 'P-Q1.4')}
    need(report['effective']['P-Q1.2(a)'] == PRECISION and report['effective']['P-Q1.3'] == PRECISION, 'G4 override not shown', 'F4')
    report['reads'] = reads.summary()
    need(report['reads']['test_files'] == 0 and report['reads']['sha_mismatch'] == 0, 'Test/data path or SHA mismatch in READS', 'F10',
         reads=report['reads'])
    return outputs, T.inputs()


def written_outputs(out, skip=('READS.json', 'MANIFEST.json', 'SMOKE.json')):
    """Every file already written under the run directory, with SHA (M4: a failed run lists its partial outputs)."""
    rows = []
    for p in sorted(Path(out).rglob('*')):
        if p.is_file() and p.name not in skip:
            raw = p.read_bytes()
            rows.append(dict(role=p.relative_to(out).as_posix(), path=str(p), sha256=sha(raw), bytes=len(raw)))
    return rows


def _formal_chain(ledger_dir):
    """README_D1_FIX §2: current registry -> verified chain + external anchor."""
    ledger_dir = Path(ledger_dir)
    registry_path = ledger.trusted_registry(ledger_dir)
    raw = registry_path.read_bytes()
    mapping = ledger.verify_registry(ledger.strict_json(raw), ROOT)
    log = ROOT/'main_benchmark/TEST_LOG.md'
    chain = ledger.Ledger(ledger_dir/'LEDGER.jsonl', registry_sha256=ledger.sha(raw),
                          expected_registry=mapping, test_log=log)
    anchor = ledger.read_anchor(log, ledger_dir/'LEDGER.jsonl')
    return chain, anchor, chain.verify(anchor=anchor)


def _card_category(category):
    """Session failures must carry a card category (ledger.py:304, :1241); author 2026-11-11: F1 -> F3."""
    if category in ledger.FAIL_CATEGORIES:
        return category
    return 'F3' if category == 'F1' else 'F4'


def formal_entry(args):
    """Formal STEP7 entry (README_D1_FIX §2): the 31 locked tables -> figures/tables, DONE/FAILED."""
    ledger.card_seals()
    ledger.verify_pins(PINNED)
    audit_loaded()
    ledger.formal_ready(STAGE)           # author gate before the chain reads TEST_LOG (README_D1_FIX 2)
    chain, anchor, rows = _formal_chain(Path(args.ledger).parent)
    inputs = chain.fixed_inputs(STAGE, rows, chain.void)
    ledger.verify_open_binding(chain, args.record, anchor=anchor, stage=STAGE, inputs=inputs)
    gate = gate_for(rows, chain=chain)
    session = ledger.begin_stage(chain, STAGE, anchor=anchor, inputs=inputs, run_dir=Path(args.run_dir),
                                 program=Path(__file__).resolve())
    gate.attach(session.run_dir/'COST.json')
    gate.write('RUNNING')
    reads = Reads()
    try:
        entries = entries_from_ledger(rows, void=chain.void)
        fixed = {(item['path'], item['sha256']) for item in inputs}
        need(all((e['path'], e['sha256']) in fixed for e in entries.values()),
             'STEP7 fixed inputs differ from the locked list', 'F2')
        tables = LockedTables(entries, reads)
        outputs, records = step7(session.run_dir, tables, mode='formal', gate=gate)
        digest = write_new(session.run_dir/'READS.json', reads.rows)
        outputs.append(dict(role='READS.json', path=str(session.run_dir/'READS.json'), sha256=digest,
                            bytes=(session.run_dir/'READS.json').stat().st_size))
        manifest = write_manifest(session.run_dir, 'FORMAL', outputs, inputs,
                                  extra=dict(reads=reads.summary(), figures=records))
        session.done(ledger_outputs(outputs))
        return dict(outputs=len(outputs), manifest=manifest, reads=reads.summary())
    except BaseException as exc:
        try:                       # M4: READS stays on a failed run
            write_new(session.run_dir/'READS.json', reads.rows)
        except Exception:
            pass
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
                         dict(stage=STAGE, category=category,
                              message=str(exc), details=details))
        if not (session.run_dir/'MANIFEST.json').exists():
            ledger.write_new(session.run_dir/'MANIFEST.json', dict(schema='OPENING_RUN_MANIFEST_V1',
                                                                   stage=STAGE, mode='formal', status='FAILED'))
        if not (session.run_dir/'READS.json').exists():
            ledger.write_new(session.run_dir/'READS.json', [])
        os.rename(session.run_dir, session.run_dir.with_name(session.run_dir.name+'_FAILED'))
        session.failed()
        raise


def _evidence(out, name, payload):
    payload = dict(payload, program=ENTRY_FILES[0], program_sha256=sha(Path(__file__).read_bytes()),
                   command=list(sys.orig_argv), utc=dt.datetime.now(dt.timezone.utc).isoformat())
    return write_new(Path(out)/name, payload)


def run_dir(label):
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    out = ROOT/'m1/runs'/(stamp+'_'+label)
    out.mkdir(parents=False, exist_ok=False)
    return out


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='D13 step-7 figures and tables')
    parser.add_argument('--unit', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--formal', action='store_true')
    parser.add_argument('--run-dir')
    parser.add_argument('--ledger')
    parser.add_argument('--record')
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    except (AttributeError, ValueError):
        pass
    code = 0
    if args.unit:
        out = run_dir('D13_FIGURES_UNIT')
        print('RUN', out, flush=True)
        start = time.process_time()
        report = unit_tests()
        for row in report.rows:
            if not row['ok']:
                print('FAIL', json.dumps(row, ensure_ascii=False, default=str)[:600])
        status = 'PASS' if report.passed else 'FAIL'
        _evidence(out, 'UNIT.json', dict(status=status, tests=len(report.rows), failed=[r for r in report.rows if not r['ok']],
                                         rows=report.rows, cpu_seconds=time.process_time()-start))
        write_manifest(out, 'UNIT', [], [])
        print('UNIT', sum(r['ok'] for r in report.rows), '/', len(report.rows), status, flush=True)
        if not report.passed:
            out.rename(out.with_name(out.name+'_FAILED'))
            return 1
    if args.smoke:
        out = run_dir('D13_FIGURES_SMOKE')
        print('RUN', out, flush=True)
        gate = gate_for([], 0.)               # S2: the F9 clock starts before any read
        reads = Reads()
        start, wall = time.process_time(), time.time()
        payload, failure, outputs, inputs = dict(), None, [], []
        try:
            unit = unit_tests()
            payload['unit'] = dict(passed=unit.passed, tests=len(unit.rows), failed=[r for r in unit.rows if not r['ok']])
            need(unit.passed, 'Unit tests failed', 'F4')
            outputs, inputs = smoke(out, reads, gate, payload)
        except Exception as exc:          # the failure belongs in the run directory (OPENING_CARD:123, :135)
            failure = failure_record(exc)
            outputs = written_outputs(out)          # M4: partial outputs with SHA
            payload['cost'] = gate.record('FAILED')
            print('FAILED', failure['message'], flush=True)
        digest = write_new(out/'READS.json', reads.rows)           # M4: READS on success and on failure
        payload['reads'] = reads.summary()
        payload['reads_sha256'] = digest
        outputs = outputs+[dict(role='READS.json', path=str(out/'READS.json'), sha256=digest, bytes=(out/'READS.json').stat().st_size)]
        payload['failure'] = failure
        payload['cpu_seconds'] = time.process_time()-start
        payload['wall_seconds'] = time.time()-wall
        rejected = [r['path'] for r in payload.get('rejected_test_paths', [])]
        if failure:
            write_new(out/'FAILURE.json', dict(failure, stage=STAGE))
        _evidence(out, 'SMOKE.json', dict(payload, status='FAIL' if failure else 'PASS', test_files=payload['reads']['test_files'],
                                          rejected_test_paths=rejected))
        write_manifest(out, 'CONSTRUCTED_SMOKE', outputs, inputs)
        if failure:
            target = out.with_name(out.name+'_FAILED')
            out.rename(target)
            print('STOPPED', target, failure['category'], failure['message'], flush=True)
            return 1
        print('SMOKE PASS', out, 'outputs', len(outputs), 'cpu_s %.1f' % payload['cpu_seconds'], flush=True)
    if args.formal:
        if not (args.run_dir and args.ledger and args.record):
            print('FORMAL_STOP F2 --run-dir, --ledger and --record are required', file=sys.stderr)
            return 2
        try:
            formal_entry(args)
        except OpeningFailure as exc:
            print('FORMAL_STOP %s %s %s' % (exc.category, exc, exc.details), file=sys.stderr)
            return 2
        except Exception as exc:      # OPENING_CARD:123: an unclassified failure is F4
            print('FORMAL_STOP F4 %s %s' % (exc, getattr(exc, 'details', None)), file=sys.stderr)
            return 2
    return code


if __name__ == '__main__':
    sys.exit(main())
