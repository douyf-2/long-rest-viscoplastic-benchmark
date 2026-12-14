"""D10: §7.3 decision stability (OPENING_CARD_V1_DRAFT.md 0.4, 1.5.9, 1.6 line 288).

Variant dispatch (0.4 rule 7), error/mask/rank/decision recomputation per variant, then for every
comparison quantity delta, m, delta <= |m|/10 and boolean agreement (0.4 rule 4); FINAL.json.

    python -B execution_stage3/opening/stability.py --unit
    python -B execution_stage3/opening/stability.py --smoke [--inject NAME]
    python -B execution_stage3/opening/stability.py --formal ...   (stops at the ledger gate)

Test truth is read only through D2 in formal mode; in every other mode test paths are refused
(OPENING_CARD:275).  Conventions the sealed text leaves open are listed in README_D10.md.
"""
import ast
import copy
import datetime as dt
import hashlib
import io
import itertools
import json
import math
import os
import sys
import tempfile
import threading
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
# Threads fixed before numpy is imported (OPENING_CARD_V1_DRAFT.md:33,311).
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[2]
ENTRY_FILES = ('execution_stage3/opening/stability.py',)
# Every project file this program can load, full SHA256 (OPENING_CARD:275,288).
PINNED = {
    'execution_stage1/check_seals.py': 'dca248b25fef6417eee8f80964b14a04c21fc76b1fe0c71d46839a93bfdf9364',
    'execution_stage1/common.py': '5494bcc1413d04b065cbd0606002daa863c5553bf71c6c4dbd1013d9f2452081',
    'execution_stage1/dataset_paths.py': '6a4d965458f00dca4dedbd5ae7df9792325364a62e5e91ade7236daa4401823c',
    'execution_stage3/d3/d3_model.py': '9c3ebf7362c34e01eff274c13783d5618ef8c1a512e63e424dc46856610bf584',
    'execution_stage3/g2_lock/PERMUTATIONS.npz': 'b770973c13c7b15d7dca6d2ca97195bbd022dfaa2215b32e0a6e49545d1a945e',
    'execution_stage3/g2_lock/PERMUTATIONS_INDEX.json': '064eb36292aa4dd4a8212888a3ad442a9580dea78a97fa22a59a892e741818ea',
    'execution_stage3/gru_dt/gru_dt.py': 'd449d833569dc4ac41a4175569a1e13ed813c6d21c2de5ca5e23b58fee82cd8c',
    'execution_stage3/m3_dt/m3_dt.py': '4c89dec7342056d85b78e6887bbd255269c135bcde642467ca09ffc32b076cf7',
    'execution_stage3/main_spectrum/main_spectrum.py': '3226e9d7bf03d1a76e99d12ac8eea7152069cabce0cde1b46cf5006143689cb5',
    'execution_stage3/opening/d8_d9_common.py': '352eda4fb0774682192895ffd798f50a85c1cedf82ab01425ba4d3ffbdca23e5',
    'execution_stage3/opening/decide_main.py': '2fad0fe3c2e28874a9d1723602ee7a6c2b7afd2fb7c221529dca5fa08f14ed4d',
    'execution_stage3/opening/decide_supp.py': '689bc155d337ab865684392161aaed32134692d124491570daf69137e9cb8be6',
    'execution_stage3/opening/ledger.py': '7f0ee3fc0d9790904d16c71b195cd320e45bd0d2629b6174e5a2a39cb4a45c50',
    'execution_stage3/opening/refined_kernels.py': '90917b5b0259ad41d00e7f0508f5e57a9ac161fd9541340753149cf4959d1746',
    'execution_stage3/opening/d3_d4_common.py': '10573f5556f1180aaa273948cf7a0bd1136693ec2f748e0738a4e0b647afba80',
    'execution_stage3/opening/d1a_state.py': '9cdcff452bb7d5ba3019708259934dc46cda38a62ac2365c1a41c736d509c298',
    'execution_stage3/opening/test_errors.py': 'd8f616af86e237a932ba29bc86b1d524908abfd82f633cbd26be0a8026dbd29a',
    'execution_stage3/opening/test_reader.py': 'a445995aa611f79fe5064c30b5537c941cf7fbb0a26f6c6d59bd863d069abf02',
    'execution_stage3/opening/tstar_masks.py': 'dbb3d327436d038089ac2303fe5d9e2c6984f7e53d952fd9b83f620f7856c5a4',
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
# D3 and its smoke (reached through D3 launch_smoke's nested import).
PINNED_ENTRY_DEPENDENCIES = {
    'execution_stage3/opening/test_forward.py': 'c77bdc49b84d0518ea88b367bbdbd0ec626c8b9241e4089984341e10d6483a36',
    'execution_stage3/opening/smoke_d3.py': 'fde450f5134987af9e33c7102a4ee0d68af2dd1edb2e623a8fc5b6de333f04f6',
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
                        raise RuntimeError('D10 invalid relative project import: '+str(p))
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
        raise RuntimeError('D10 missing '+name+' in its own source')

    pins = dict(literal('PINNED'))
    pins.update(literal('PINNED_ENTRY_DEPENDENCIES'))
    entries = literal('ENTRY_FILES')
    closure_fn = next(n for n in tree.body
                      if isinstance(n, ast.FunctionDef) and n.name == 'project_closure')
    namespace = dict(ROOT=ROOT, ENTRY_FILES=entries, ast=ast)
    exec(compile(ast.Module(body=[closure_fn], type_ignores=[]), '<d10-preflight>', 'exec'),
         namespace)
    missing = sorted(namespace['project_closure']()-set(pins))
    if missing:
        raise RuntimeError('D10 statically imported project modules are not pinned: '+repr(missing))
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('D10 pinned file changed: '+name)
    return pins


PINNED = _preflight()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _private(relative, name):
    """Hash-checked source executed into a module object that stays out of sys.modules."""
    path = ROOT/relative
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINNED[relative]:
        raise RuntimeError('D10 pinned file changed before load: '+relative)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    return module


# D3, D4 and D6 each audit sys.modules against their own PINNED at import.  D4's list omits D6 and
# D6's omits D3/D4, and neither lists this entry file, so: this file leaves sys.modules during the
# imports (under __main__ or as an imported module), and D6 is loaded privately, first
# (README_D10 约定 1).  No pinned source is changed.
_self = Path(__file__).resolve()
_hidden = {name: mod for name, mod in list(sys.modules.items())
           if name == '__main__' or (getattr(mod, '__file__', None)
                                     and Path(mod.__file__).resolve() == _self)}
for _name in _hidden:
    del sys.modules[_name]
try:
    d6 = _private('execution_stage3/opening/tstar_masks.py', 'opening_d10_tstar_masks')
    # D3 no longer pins D4 (README_D1_FIX §2.2), so D4 must not be in sys.modules while D3 audits.
    d4 = _private('execution_stage3/opening/test_errors.py', 'opening_d10_test_errors')
    from execution_stage3.opening import test_forward as d3            # noqa: E402
finally:
    sys.modules.update(_hidden)
d9 = _private('execution_stage3/opening/decide_supp.py', 'opening_d10_decide_supp')
# README_D1_FIX §2.2: D9 no longer loads D8, so D10 loads both and D8 is the one that calls D9.
d8 = _private('execution_stage3/opening/decide_main.py', 'opening_d10_decide_main')
c = d8.c

d2, np, GD, G3, ledger = d3.d2, d3.np, d3.GD, d3.G3, d3.ledger
need, sha, OpeningFailure = ledger.need, ledger.sha, ledger.OpeningFailure
CARD = ledger.CARD
decode = d3.decode


def audit_loaded():
    """Every project module actually imported must appear in PINNED (OPENING_CARD:275)."""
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
    need(not extra, 'D10 loaded an unpinned project module', 'F4', modules=extra)
    return sorted(loaded)


LOADED_PROJECT_MODULES = audit_loaded()

# --------------------------------------------------------------------------------------
# Sealed definitions
# --------------------------------------------------------------------------------------
STAGE = 'STEP4_STABILITY'
VARIANTS = d3.VARIANTS                       # OPENING_CARD:210 (1.4)
NON_BASE = VARIANTS[1:]
NS = d3.NS
MAIN_UT = (5, 10, 20, 50, 200, 1000)         # 0.4 rule 7
S2_U_PLUS = (5, 20, 50, 200, 1000)           # 0.4 rule 7
U3 = (20, 50, 200, 1000)                     # S3:65,69; 1.8 row 4: 392 = 50 x 4 x 2 - 8
PRECISION = '精度不足'                        # 0.4 rule 4; 1.5.9
UNDECIDED = '不可判定'
# A2 1.1, protocol SHA256 7c7fdecb5b04fa553bb5c8be9cbe3c7824517775d88ec3f7cb910f5dc57265c0
# A3 1.1, protocol SHA256 93224ef0875697771636126de5a688ddf294fd6b4e32b9ef66af54ca42935fb8: base 100000 CPU h
STEP4_ESTIMATE_CPU_H = 100000                # OPENING_CARD:346 said 46; A3 1.1 replaces the F9 base
COST_FACTOR = d3.COST_FACTOR                 # OPENING_CARD:128
# Exact A3 value 100000 x 1.5 x 3600 = 540000000 s.
STEP4_LIMIT_SECONDS = float(Fraction('100000')*Fraction('1.5')*3600)
# Model-side variants each model class recomputes (OPENING_CARD:90-97).
MODEL_VARIANTS = {'RNO': ('M_rno025',), 'e2': ('M_e2refine', 'M_e2tight', 'JOINT'),
                  'D3': ('M_d3_025', 'M_d3_0125'),
                  'B1': ('M_bhalf', 'M_btight', 'JOINT'), 'B2': ('M_bhalf', 'M_btight', 'JOINT'),
                  'B3': ('M_bhalf', 'M_btight', 'JOINT')}
# JOINT with the options of a single model-side variant: reuse its files (0.4 table, RNO and D3 rows).
JOINT_REUSE = {'RNO': 'M_rno025', 'D3': 'M_d3_0125'}
DECISION_PAIRS = {'main': ('GRU', 'window', 'RNO', 'e2', 'B1', 'B2', 'B3'), 'S1': ('GRU', 'RNO', 'e2'),
                  'F0': ('GRU', 'RNO', 'e2', 'D3'), 'Fx': ('GRU', 'RNO', 'e2', 'D3')}
# 0.4 table, "涉及的判定": a variant outside this set must leave the prediction's margins unchanged.
_TRUTH = ('T_L3', 'T_tight', 'JOINT')
_RNO, _E2 = ('M_rno025',), ('M_e2refine', 'M_e2tight')
_B, _D3 = ('M_bhalf', 'M_btight'), ('M_d3_025', 'M_d3_0125')
INVOLVED = {'P-Q1.1': _TRUTH+_B, 'P-Q1.2': _TRUTH+_RNO+_E2+_B, 'P-Q1.3': _TRUTH+_B, 'P-Q1.4': _TRUTH+_B,
            't_fail': _TRUTH+_RNO+_E2+_B, 'P-Q2.1': _TRUTH+_RNO+_E2, 'P-Q2.2': _TRUTH+_RNO+_E2,
            'P-Q2.3': _TRUTH+_RNO, 'S-Q2.1-decay': _TRUTH+_RNO+_E2, 'S2-D2': _TRUTH+_RNO+_E2,
            'S2-X3': _TRUTH+_RNO+_E2, 'S2-D1b': _TRUTH+_RNO+_E2, 'P-S3.1': _TRUTH+_RNO+_D3,
            'P-S3.2': _TRUTH+_RNO+_D3, 'P-S3.3': _TRUTH, 'P-Q2.5': _RNO+('JOINT',),
            'S2-D1a': _TRUTH+_B}
# Report-only or self-stabilising predictions (0.4 rule 5).  Author 2026-11-11 (scheme A): S2-D1a
# is no longer self-stabilising; it has its own stabiliser s_d1a and appears in INVOLVED below.
PASS_THROUGH = ('P-Q2.4', 'D3-spectrum')

MAIN_SEEDS, S2_SEEDS = tuple(range(5)), d9.SEEDS


# --------------------------------------------------------------------------------------
# Three-valued helpers
# --------------------------------------------------------------------------------------
def resolve(tris, function):
    """Enumerate undetermined booleans; a value every branch agrees on is reported (0.4 rule 4)."""
    out = {function(*combo) for combo in itertools.product(
        *[(x,) if x is not None else (False, True) for x in tris])}
    return out.pop() if len(out) == 1 else None


def single(values):
    values = set(values)
    return values.pop() if len(values) == 1 else None


def judge(lid, atoms, variants):
    """delta, m, delta <= |m|/10 and boolean agreement for one comparison quantity.

    The rule is D9's stable_inequality (S2:118-120 and 0.4 rule 4 state the same test): a true tie
    has m=0, so delta <= 0 holds only when every variant repeats it, and no positive margin is made.
    """
    base = atoms['base'] or c.atom(lid, None, '>', None)
    others = [atoms[v] or c.atom(v, None, base['relation'], None) for v in variants if v != 'base']
    check = d9.stable_inequality(base, others)
    margin, delta = base['margin'], check.get('delta')
    return dict(name=lid, value=base['value'], threshold=base['threshold'], relation=base['relation'],
                margin=margin, result=base['result'], delta=delta,
                limit=None if margin is None else abs(margin)/10,
                delta_within_limit=None if margin is None or delta is None else delta <= abs(margin)/10,
                boolean_agreement=check.get('boolean_agreement'), stable=check['stable'],
                reason=check.get('reason', ''), tri=base['result'] if check['stable'] else None,
                per_variant={v: {k: (atoms[v] or {}).get(k) for k in ('value', 'margin', 'result')}
                             for v in variants if v != 'base'})


class Item:
    """One decision unit: its comparison quantities across all variants."""

    def __init__(self, ctx, prediction_id, source, category, variant_category=None, group=None):
        self.ctx, self.prediction_id, self.source, self.category = ctx, prediction_id, source, category
        self.group = group or prediction_id.split('/')[0].split('(')[0]
        self.variant_category = variant_category
        self.leaves = {}

    def leaf(self, lid, getter):
        need(lid not in self.leaves, 'Duplicate comparison quantity', 'F4', item=self.prediction_id, leaf=lid)
        self.leaves[lid] = judge(lid, {v: getter(v) for v in self.ctx.variants}, self.ctx.variants)
        return lid

    def base(self, lid):
        return self.leaves[lid]['result']

    def tri(self, lid):
        return self.leaves[lid]['tri']

    def check_involvement(self):
        """A variant outside the 0.4 table must leave every margin unchanged (bit for bit)."""
        involved = INVOLVED.get(self.group)
        if involved is None:
            return
        for leaf in self.leaves.values():
            for v, row in leaf['per_variant'].items():
                if v not in involved and (row['margin'] != leaf['margin'] or row['result'] != leaf['result']):
                    raise OpeningFailure('F4', 'Variant outside the 0.4 table changed a comparison',
                                         item=self.prediction_id, leaf=leaf['name'], variant=v)

    def close(self, evaluate, **extra):
        """Base rule first: a base mathematically undecidable stays so; else stabilized category."""
        self.check_involvement()
        if self.category != UNDECIDED:
            again = evaluate(self.base)
            need(again == self.category, 'Stabilizer logic differs from the D8/D9 base category', 'F4',
                 item=self.prediction_id, d8_d9=self.category, stabilizer=again)
            value = evaluate(self.tri)
            final = PRECISION if value is None else value
            need(final in (PRECISION, self.category), 'Determined branch differs from the base', 'F4',
                 item=self.prediction_id, base=self.category, final=final)
        else:
            final = UNDECIDED
        leaves = list(self.leaves.values())
        atomic = [{k: x[k] for k in ('name', 'value', 'threshold', 'relation', 'margin', 'result')} for x in leaves]
        counts = dict(comparisons=len(leaves), unstable=sum(not x['stable'] and x['result'] is not None for x in leaves),
                      base_missing=sum(x['result'] is None for x in leaves))
        final_row = dict(prediction_id=self.prediction_id, source=self.source, category=self.category,
                         final_category=final, atomic=atomic, counts=counts, **extra)
        per_variant = None if self.variant_category is None else {
            v: self.variant_category(v) for v in self.ctx.variants if v != 'base'}
        stability_row = dict(final_row, atomic=leaves, variant_category=per_variant)
        self.ctx.final.append(final_row)
        self.ctx.stability.append(stability_row)


def evaluating_base(truth):
    """True when a rule is evaluated on the base results (Item.close passes bound methods, new each time)."""
    return getattr(truth, '__func__', None) is Item.base


class Context:
    def __init__(self, decisions, variants):
        self.decisions, self.variants = decisions, variants
        self.final, self.stability = [], []

    def d(self, variant, prediction_id):
        return self.decisions[variant][prediction_id]


def find(atoms, name):
    return next((a for a in atoms if a['name'] == name), None)


def by_key(rows, *keys):
    out = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        need(key not in out, 'Duplicate decision row', 'F4', key=key)
        out[key] = row
    return out


# ---- comparison blocks (MAIN_PROTOCOL §7.3 table) ----
def win_outcomes(forward, reverse, med_forward, med_reverse):
    """Possible (forward, reverse) of one paired 4/5 + .8-median comparison."""
    choices = []
    for f, r in zip(forward, reverse):
        if f is True:
            choices.append(('+',))
        elif r is True:
            choices.append(('-',))
        elif f is False and r is False:
            choices.append(('0',))
        elif f is False:
            choices.append(('-', '0'))
        elif r is False:
            choices.append(('+', '0'))
        else:
            choices.append(('+', '-', '0'))
    out = set()
    for combo in itertools.product(*choices):
        for a in ((med_forward,) if med_forward is not None else (False, True)):
            for b in ((med_reverse,) if med_reverse is not None else (False, True)):
                out.add((combo.count('+') >= 4 and a, combo.count('-') >= 4 and b))
    return out


def grid_outcomes(per_n):
    """Possible (category, forward, reverse) over the five N (S2:59; S3:71)."""
    out = set()
    for combo in itertools.product(*per_n):
        k, kr = sum(x[0] for x in combo), sum(x[1] for x in combo)
        out.add(('通过' if k >= 4 else '方向错误' if kr >= 4 else '效应不足', k >= 4, kr >= 4))
    return out


def win_block(item, prefix, seeds, getter):
    """Register a comparison's quantities; -> function(truth) -> set of (forward, reverse)."""
    def atom_of(name):
        return lambda v: find(getter(v).get('atomic', []), name)
    forward = [item.leaf('%s/seed_%s: Y-X' % (prefix, s), atom_of('seed_%s: Y-X' % s)) for s in seeds]
    reverse = [item.leaf('%s/seed_%s: X-Y' % (prefix, s), atom_of('seed_%s: X-Y' % s)) for s in seeds]
    med_f = item.leaf(prefix+'/.8 medianY-medianX', atom_of('.8 medianY-medianX'))
    med_r = item.leaf(prefix+'/.8 medianX-medianY', atom_of('.8 medianX-medianY'))

    def outcomes(truth):
        return win_outcomes([truth(x) for x in forward], [truth(x) for x in reverse], truth(med_f), truth(med_r))
    return outcomes


def grid_block(item, prefix, seeds, getter):
    """getter(v) -> a c.grid_comparison dict; -> function(truth) -> outcomes over N."""
    blocks = [win_block(item, '%s/N%d' % (prefix, n), seeds,
                        (lambda v, n=n: getter(v)['per_N'][n])) for n in NS]

    def outcomes(truth):
        return grid_outcomes([block(truth) for block in blocks])
    return outcomes


# ---- predictions ----
def s_q11(ctx):
    d = ctx.d('base', 'P-Q1.1')
    item = Item(ctx, 'P-Q1.1', d['source'], d['category'], lambda v: ctx.d(v, 'P-Q1.1')['category'])
    b2, drop, e64 = (item.leaf(n, lambda v, n=n: find(ctx.d(v, 'P-Q1.1')['atomic'], n))
                     for n in ('B2 relative drop', 'B1 relative drop', 'B1 e64'))

    def category(truth):
        def rule(a, x, y):
            return '失败' if a is False else '通过' if x or y else '部分'
        return resolve((truth(b2), truth(drop), truth(e64)), rule)
    item.close(category)


def s_q12(ctx):
    d = ctx.d('base', 'P-Q1.2')
    forward = {}
    holder = Item(ctx, 'P-Q1.2', d['source'], '分项判定')    # shared quantities, reported once
    for m in d8.MODELS:
        blocks = {n: win_block(holder, '%s/N%d' % (m, n), MAIN_SEEDS,
                               (lambda v, m=m, n=n: ctx.d(v, 'P-Q1.2')['comparisons'][m][n])) for n in NS}
        forward[m] = blocks

    def stars(model, truth):
        options = [sorted({f for f, _ in forward[model][n](truth)}) for n in NS]
        return {d8.crossover({n: dict(forward=f) for n, f in zip(NS, combo)})
                for combo in itertools.product(*options)}
    subs = {s['prediction_id']: s for s in d['subitems']}
    numeric = lambda x: math.inf if x == '>64' else x
    for sub, m in (('a', 'e2'), ('b', 'RNO')):
        pid = 'P-Q1.2(%s)' % sub
        item = Item(ctx, pid, subs[pid]['source'], subs[pid]['category'], group='P-Q1.2',
                    variant_category=lambda v, pid=pid: next(
                        s for s in ctx.d(v, 'P-Q1.2')['subitems'] if s['prediction_id'] == pid)['category'])
        item.leaves = holder.leaves
        item.close(lambda truth, m=m: single('失败' if x == '>64' else '通过' for x in stars(m, truth)))
    pid = 'P-Q1.2(c)'
    item = Item(ctx, pid, subs[pid]['source'], subs[pid]['category'], group='P-Q1.2',
                variant_category=lambda v: next(s for s in ctx.d(v, 'P-Q1.2')['subitems']
                                                if s['prediction_id'] == 'P-Q1.2(c)')['category'])
    item.leaves = holder.leaves

    def c_rule(truth):
        return single('通过' if numeric(g) >= numeric(e) else '失败'
                      for g in stars('GRU', truth) for e in stars('e2', truth))
    item.close(c_rule)


SWAP_Q13 = {'通过': '方向错误', '方向错误': '通过'}


def s_q13(ctx):
    d = ctx.d('base', 'P-Q1.3')
    item = Item(ctx, 'P-Q1.3', d['source'], d['category'], lambda v: ctx.d(v, 'P-Q1.3')['category'])
    block = grid_block(item, 'GRU_vs_B2', MAIN_SEEDS, lambda v: ctx.d(v, 'P-Q1.3')['comparisons'])
    item.close(lambda truth: single(SWAP_Q13.get(x[0], x[0]) for x in block(truth)))


def s_q14(ctx):
    d = ctx.d('base', 'P-Q1.4')
    item = Item(ctx, 'P-Q1.4', d['source'], d['category'], lambda v: ctx.d(v, 'P-Q1.4')['category'])
    blocks = []
    for i, n in enumerate(NS):
        ids = []
        for name in ('e20-e5', 'e50-e20'):
            fwd = (lambda v, i=i, name=name: find(ctx.d(v, 'P-Q1.4')['rows'][i]['atomic'], name))
            # §7.3: "及反向严格差": the reversed strict difference has the same magnitude.
            rev = (lambda v, fwd=fwd, name=name: None if fwd(v)['value'] is None else
                   c.atom('rev '+name, -fwd(v)['value'], '>', 0.))
            ids.append((item.leaf('N%d/%s' % (n, name), fwd), item.leaf('N%d/rev %s' % (n, name), rev)))
        blocks.append(ids)

    def possible(ids, truth):
        choices = []
        for f, r in ids:
            a, b = truth(f), truth(r)
            choices.append(('+',) if a is True else ('-',) if b is True else ('0',) if a is False and b is False
                           else ('-', '0') if a is False else ('+', '0') if b is False else ('+', '-', '0'))
        return {(all(x == '+' for x in combo), all(x == '-' for x in combo)) for combo in itertools.product(*choices)}
    item.close(lambda truth: single(x[0] for x in grid_outcomes([possible(ids, truth) for ids in blocks])))


def s_correlation(ctx, pid):
    d = ctx.d('base', pid)
    item = Item(ctx, pid, d['source'], d['category'], lambda v: ctx.d(v, pid)['category'])
    base_complete = not d['missing']

    def atom(name):
        def getter(v):
            row = ctx.d(v, pid)
            # A variant with failed or absent cells has a rank table on fewer cells: unresolvable.
            return None if base_complete and row['missing'] else find(row['atomic'], name)
        return getter
    cells, rho, negative, p = (item.leaf(n, atom(n)) for n in (
        'valid cells', 'rho', 'rho direction', 'integer p numerator *100'))

    def rule(a, b, e, f):
        return UNDECIDED if not a else '通过' if b and f else '方向错误' if e else '效应不足'
    item.close(lambda truth: resolve((truth(cells), truth(rho), truth(negative), truth(p)), rule))


def possible_group(cells, group_atoms):
    """Possible (members, successes) over cells; each cell: (member tri, success tri)."""
    states = {(0, 0)}
    for member, success in cells:
        grown = set()
        for n, k in states:
            if member is not True:
                grown.add((n, k))
            if member is not False:
                if success is not False:
                    grown.add((n+1, k+1))
                if success is not True:
                    grown.add((n+1, k))
        states = grown
    return states


def s_q22(ctx):
    d = ctx.d('base', 'P-Q2.2')
    index = {v: by_key(ctx.decisions[v]['PQ22_TABLE']['rows'], 'model', 'N', 'seed') for v in ctx.variants}

    def field(v, key, name):
        return c.number(index[v][key].get(name))

    def tau_atom(key, relation, factor):
        def getter(v):
            row = index[v][key]
            if row['state'] != 'classified':
                return None
            return c.atom('tau', field(v, key, 'tau_decay'), relation, factor*field(v, key, 't_star_ref'))
        return getter

    def slow_atom(key):
        def getter(v):
            e50, e1000 = field(v, key, 'e_ut50'), field(v, key, 'e_ut1000')
            return None if e50 is None or e1000 is None else c.atom('e1000-e50', e1000-e50, '>', 0.)
        return getter

    def fast_atom(key):
        def getter(v):
            e50, e1000 = field(v, key, 'e_ut50'), field(v, key, 'e_ut1000')
            return None if e50 is None or e1000 is None else c.atom('.1e50-abs(diff)', .1*e50-abs(e1000-e50), '>', 0.)
        return getter

    holder = Item(ctx, 'P-Q2.2', d['source'], '分组判定')
    keys = list(index['base'])
    ids = {}
    for key in keys:
        name = '%s/N%d/s%d' % key
        ids[key] = (holder.leaf(name+'/tau-10t*', tau_atom(key, '>', 10.)),
                    holder.leaf(name+'/tau-.1t*', tau_atom(key, '<', .1)),
                    holder.leaf(name+'/e1000-e50', slow_atom(key)),
                    holder.leaf(name+'/.1e50-abs(diff)', fast_atom(key)))

    def member(key, position, truth):
        """D8 leaves a mathematical cell out of both groups and complete (decide_main.py:360-367)."""
        states = {index[v][key]['state'] for v in ctx.variants}
        if states == {'mathematical'} or (evaluating_base(truth) and index['base'][key]['state'] == 'mathematical'):
            return False
        return truth(ids[key][position])

    def verdict(states):
        return single(UNDECIDED if n < 3 else '通过' if 5*k >= 4*n else c.NOT_PASSED for n, k in states)
    for position, group in enumerate(('slow', 'fast')):
        pid = 'P-Q2.2/'+group
        base = d['groups'][group]
        item = Item(ctx, pid, base['source'], base['category'], group='P-Q2.2',
                    variant_category=lambda v, g=group: ctx.d(v, 'P-Q2.2')['groups'][g]['category'])
        item.leaves = holder.leaves

        def rule(truth, position=position):
            return verdict(possible_group([(member(k, position, truth), truth(ids[k][2+position])) for k in keys], None))
        item.close(rule, group_counts=base['counts'])


def s_q23(ctx):
    d = ctx.d('base', 'P-Q2.3')
    for m in ('GRU', 'RNO'):
        pid = 'P-Q2.3/'+m
        sub = d['subitems'][m]
        item = Item(ctx, pid, sub['source'], sub['category'], group='P-Q2.3',
                    variant_category=lambda v, m=m: ctx.d(v, 'P-Q2.3')['subitems'][m]['category'])
        index = {v: by_key(ctx.d(v, 'P-Q2.3')['subitems'][m]['rows'], 'N', 'seed') for v in ctx.variants}
        ids = []
        for key in index['base']:
            def getter(v, key=key):
                atoms = index[v][key]['atomic']
                return atoms[0] if atoms else None
            ids.append(item.leaf('N%d/s%d' % key, getter))

        def rule(truth, ids=tuple(ids)):
            lo = sum(truth(x) is True for x in ids)
            high = lo+sum(truth(x) is None for x in ids)
            return '通过' if lo >= 20 else c.NOT_PASSED if high < 20 else None
        item.close(rule)


def s_tfail(ctx):
    d = ctx.d('base', 't_fail')
    key = ('model', 'N', 'seed')
    index = {v: by_key(ctx.d(v, 't_fail')['rows'], *key) for v in ctx.variants}
    item = Item(ctx, 't_fail', d['source'], d['category'], group='t_fail',
                variant_category=lambda v: ctx.d(v, 't_fail')['category'])
    rows = []
    for k, row in index['base'].items():
        ids = []
        for u in MAIN_UT:
            name = 'UT=%s e-2e_ID' % u
            ids.append(item.leaf('%s/N%d/s%s/%s' % (*k, name),
                                 (lambda v, k=k, name=name: find(index[v][k]['atomic'], name))))
        rows.append((k, row, tuple(ids)))

    def first(ids, truth):
        """Smallest UT with e >= 2e_ID; an unresolved one before it makes the value unresolved."""
        for u, x in zip(MAIN_UT, ids):
            value = truth(x)
            if value is None:
                return None
            if value:
                return u
        return '>1000'
    finals = []
    for k, row, ids in rows:
        if row['t_fail'] == UNDECIDED:
            value = UNDECIDED
        else:
            need(first(ids, item.base) == row['t_fail'], 'Stabilizer t_fail differs from D8', 'F4', row=k)
            value = first(ids, item.tri)
            value = PRECISION if value is None else value
        finals.append(dict(model=k[0], N=k[1], seed=k[2], t_fail=row['t_fail'], final_t_fail=value))
    item.close(lambda truth: d['category'], rows=finals,
               unresolved=sum(r['final_t_fail'] == PRECISION for r in finals))


def s_q25(ctx):
    d = ctx.d('base', 'P-Q2.5')
    item = Item(ctx, 'P-Q2.5', d['source'], d['category'], lambda v: ctx.d(v, 'P-Q2.5')['category'])
    index = {v: {(r['N'], r['T'], r['seed']): r for r in ctx.d(v, 'P-Q2.5')['seed_margins'] if r['model'] == 'GRU'}
             for v in ctx.variants}
    groups = {}
    for (n, T, s) in index['base']:
        def getter(v, k=(n, T, s)):
            margin = index[v][k]['difference_margin']
            return None if margin is None else c.atom('drift', margin, '>', 0.)
        groups.setdefault((n, T), []).append(item.leaf('N%d/T%s/s%d' % (n, T, s), getter))

    def rule(truth):
        lo = high = 0
        for ids in groups.values():
            sure = sum(truth(x) is True for x in ids)
            open_ = sum(truth(x) is None for x in ids)
            lo += sure >= 4
            high += sure+open_ >= 4
        return '通过' if lo >= 44 else c.NOT_PASSED if high < 44 else None
    item.close(rule, prefix_review=prefix_review(ctx))


def prefix_review(ctx):
    """MAIN_PROTOCOL:244 "两原前缀也复核": delta, m and boolean per prefix; report only (README_D10 约定 12)."""
    tables = {v: {(r['N'], r['T'], r['seed'], r['prefix'], r['model']): r['drift']
                  for r in ctx.d(v, 'P-Q2.5')['prefix_originals']} for v in ctx.variants}
    out = dict(status='只报告，不影响最终类别（作者 2026-11-09 确认，README_D10 约定 12）', prefixes={})
    for prefix in sorted({k[3] for k in tables['base']}):
        rows, counts = [], {v: {} for v in ctx.variants}
        for n, T, seed in sorted({k[:3] for k in tables['base'] if k[3] == prefix}):
            def getter(v):
                gru, rno = (tables[v].get((n, T, seed, prefix, m)) for m in ('GRU', 'RNO'))
                return None if gru is None or rno is None else c.atom('GRU-RNO drift', gru-rno, '>', 0.)
            leaf = judge('N%d/T%s/s%d/%s' % (n, T, seed, prefix), {v: getter(v) for v in ctx.variants}, ctx.variants)
            rows.append(dict(N=n, T=T, seed=seed, **{k: leaf[k] for k in (
                'value', 'margin', 'result', 'delta', 'limit', 'delta_within_limit', 'boolean_agreement', 'stable')},
                per_variant=leaf['per_variant']))
            for v in ctx.variants:
                won = leaf['result'] if v == 'base' else leaf['per_variant'][v]['result']
                counts[v].setdefault((n, T), []).append(won)
        out['prefixes'][prefix] = dict(
            rows=rows, unstable=sum(not x['stable'] for x in rows),
            K={v: sum(sum(x is True for x in seeds) >= 4 for seeds in counts[v].values()) for v in ctx.variants})
    return out


def s_d2(ctx):
    d = ctx.d('base', 'S2-D2')
    for m in c.MODELS:
        for name in ('U_plus', 'saturation'):
            pid = 'S2-D2/%s/%s' % (m, name)
            grid = d['models'][m][name]
            item = Item(ctx, pid, d['source'], grid['category'], group='S2-D2',
                        variant_category=lambda v, m=m, name=name: ctx.d(v, 'S2-D2')['models'][m][name]['category'])
            block = grid_block(item, 'Fx_vs_F0', S2_SEEDS,
                               lambda v, m=m, name=name: ctx.d(v, 'S2-D2')['models'][m][name])
            item.close(lambda truth, block=block: single(x[0] for x in block(truth)))


def s_x3(ctx):
    d = ctx.d('base', 'S2-X3')
    item = Item(ctx, 'S2-X3', d['source'], d['category'], lambda v: ctx.d(v, 'S2-X3')['category'])
    base_complete = not d['incomplete']

    def atom(name):
        def getter(v):
            row = ctx.d(v, 'S2-X3')
            return None if base_complete and row['incomplete'] else find(row['atomic'], name)
        return getter
    ids = [item.leaf(n, atom(n)) for n in ('valid rows', 'complete layers', 'thin included cells', 'rho_D', 'rho_F')]

    def rule(valid, layers, thin, a, b):
        if not (valid and layers and thin):
            return UNDECIDED
        return d9.x3_category(.5 if a else 0., -.5 if b else 0.)
    item.close(lambda truth: resolve([truth(x) for x in ids], rule))


def s_d1b(ctx):
    d = ctx.d('base', 'S2-D1b')
    key = ('family', 'model', 'N', 'seed')
    index = {v: by_key(ctx.d(v, 'S2-D1b')['rows'], *key) for v in ctx.variants}
    holder = Item(ctx, 'S2-D1b', d['source'], '分组核对')
    cells = {}
    for k, row in index['base'].items():
        def q_atom(relation, bound, k=k):
            def getter(v):
                return c.atom('q', c.number(index[v][k].get('q_tau')), relation, bound)
            return getter
        name = '%s/%s/N%d/s%d' % k
        slow = holder.leaf(name+'/q>10', q_atom('>', 10.))
        fast = holder.leaf(name+'/q<.1', q_atom('<', .1))
        inequalities = []
        for atom in row['atomic']:
            inequalities.append(holder.leaf(name+'/'+atom['name'], (
                lambda v, k=k, n=atom['name']: find(index[v][k]['atomic'], n))))
        # d1b_proxy: an undefined scale without failure_kind is in neither group (S2:101-108).
        undefined = {index[v][k]['group'] == 'undefined' for v in ctx.variants}
        cells[k] = dict(slow=slow, fast=fast, group=row['group'], inequalities=tuple(inequalities),
                        undefined='all' if undefined == {True} else 'base' if row['group'] == 'undefined' else None)

    def verdict(group, truth):
        states = {(0, True)}
        for cell in cells.values():
            member = False if cell['undefined'] == 'all' or (cell['undefined'] == 'base' and evaluating_base(truth)) else truth(cell[group])
            passed = c.all3([truth(x) for x in cell['inequalities']]) if cell['group'] == group else None
            grown = set()
            for n, ok in states:
                if member is not True:
                    grown.add((n, ok))
                if member is not False:
                    for p in ((passed,) if passed is not None else (False, True)):
                        grown.add((n+1, ok and p))
            states = grown
        return single(d9.d1b_group_category(n, ok) for n, ok in states)
    for group in ('slow', 'fast'):
        pid = 'S2-D1b/'+group
        base = d['groups'][group]
        item = Item(ctx, pid, d['source'], base['category'], group='S2-D1b',
                    variant_category=lambda v, g=group: ctx.d(v, 'S2-D1b')['groups'][g]['category'])
        item.leaves = holder.leaves
        item.close(lambda truth, g=group: verdict(g, truth), group_counts=base)


def s_s3(ctx):
    d31, d32 = ctx.d('base', 'P-S3.1'), ctx.d('base', 'P-S3.2')
    item = Item(ctx, 'P-S3.1', d31['source'], d31['category'], lambda v: ctx.d(v, 'P-S3.1')['category'])
    block = grid_block(item, 'D0_R0', S2_SEEDS, lambda v: ctx.d(v, 'P-S3.1')['comparison'])
    item.close(lambda truth: single(x[0] for x in block(truth)))
    holder = Item(ctx, 'P-S3.2', d32['source'], '分项判定')
    blocks = {name: grid_block(holder, name, S2_SEEDS,
                               (lambda v, name=name: ctx.d(v, 'P-S3.2')['comparisons'][name]))
              for name in ('D0_R0', 'Dx_D0', 'D0_Rx', 'Rx_R0', 'Dx_Rx', 'Dx_R0')}
    item = Item(ctx, 'P-S3.2', d32['source'], d32['category'], lambda v: ctx.d(v, 'P-S3.2')['category'])
    item.leaves = holder.leaves
    item.close(lambda truth: single(x[0] for x in blocks['Dx_D0'](truth)))

    def four(truth):
        options = [sorted({(f, r) for _, f, r in blocks[name](truth)}) for name in blocks]
        names = list(blocks)
        out = set()
        for combo in itertools.product(*options):
            wins = {}
            for name, (f, r) in zip(names, combo):
                x, y = name.split('_')
                wins[x+'_'+y], wins[y+'_'+x] = f, r
            out.add(d9.four_cell_category(wins))
        return single(out)
    item = Item(ctx, 'P-S3.2/four_cell', d32['source'], d32['four_cell_category'], group='P-S3.2',
                variant_category=lambda v: ctx.d(v, 'P-S3.2')['four_cell_category'])
    item.leaves = holder.leaves
    item.close(four)


def s_s33(ctx):
    d = ctx.d('base', 'P-S3.3')
    index = {v: by_key(ctx.d(v, 'P-S3.3')['rows'], 'path_key', 'rest_ordinal') for v in ctx.variants}
    item = Item(ctx, 'P-S3.3', d['source'], d['category'], lambda v: ctx.d(v, 'P-S3.3')['category'])
    ids, zero_changes = [], 0
    for k, row in index['base'].items():
        if row['no_active_recovery']:
            # Base zero is reported apart (S3:89); a variant leaving zero cannot be resolved.
            zero_changes += any(not index[v][k]['no_active_recovery'] for v in ctx.variants)
            continue
        for name in ('t* lower', 't* upper'):
            ids.append(item.leaf('%s/%d/%s' % (*k, name), lambda v, k=k, name=name: find(index[v][k]['atomic'], name)))

    def rule(truth):
        values = [truth(x) for x in ids]
        if d['counts']['invalid'] or False in values:
            return '失败'
        return None if None in values or (zero_changes and not evaluating_base(truth)) else '覆盖'
    item.close(rule, zero_changes=zero_changes)


D1A_ATOMS = ('B(T)-abs_error', 'C-B(T)')
D1A_PREFIX_VARIANTS = ('M_bhalf', 'M_btight', 'JOINT')


def s_d1a(ctx):
    """S2-D1a base atoms stabilised over the variant bundles (author 2026-11-11, scheme A, base t*).

    Every (family, N, T) row's two atoms are leaves; each variant's own D1a decision supplies that
    variant's value.  A variant with a failed prefix has no row: its atom is missing, so the leaf is
    not stable and the final category is 不可判定.  The aggregation is explicit because the shared
    Item.close maps an unresolved leaf to 精度不足, while this prediction's contract asks for
    不可判定 (author 2026-11-11); the row shapes are the ones Item.close writes.
    """
    d = ctx.d('base', 'S2-D1a')
    key = ('family', 'N', 'T')
    index = {v: by_key(ctx.d(v, 'S2-D1a')['rows'], *key) for v in ctx.variants}
    holder = Item(ctx, 'S2-D1a', d['source'], d['category'])
    holder.leaves = {}
    # A base gap lives in decide_d1a's `missing` list (no row at all), not in a leaf.
    base_gap = bool(d.get('missing'))
    for k, row in index['base'].items():
        prefix = 'S2-D1a/%s/N%d/T%s/' % k
        for atom_name in D1A_ATOMS:
            def getter(v, k=k, atom_name=atom_name):
                return find(index[v][k]['atomic'], atom_name) if k in index[v] else None
            holder.leaf(prefix+atom_name, getter)

    def evaluate(truth):
        values = [truth(lid) for lid in holder.leaves]
        if base_gap or any(x is None for x in values):
            return UNDECIDED
        return '理论适用/实现核对失败' if False in values else '符合推导'

    holder.check_involvement()
    again = evaluate(holder.base)
    need(again == holder.category, 'Stabilizer logic differs from the D8/D9 base category', 'F4',
         item='S2-D1a', d8_d9=holder.category, stabilizer=again)
    final = evaluate(holder.tri)
    need(final in (UNDECIDED, holder.category), 'Determined branch differs from the base', 'F4',
         item='S2-D1a', base=holder.category, final=final)
    leaves = list(holder.leaves.values())
    atomic = [{k: x[k] for k in ('name', 'value', 'threshold', 'relation', 'margin', 'result')} for x in leaves]
    counts = dict(comparisons=len(leaves), unstable=sum(not x['stable'] and x['result'] is not None for x in leaves),
                  base_missing=sum(x['result'] is None for x in leaves))
    final_row = dict(prediction_id='S2-D1a', source=holder.source, category=holder.category,
                     final_category=final, atomic=atomic, counts=counts)
    per_variant = {v: ctx.d(v, 'S2-D1a')['category'] for v in ctx.variants if v != 'base'}
    ctx.final.append(final_row)
    ctx.stability.append(dict(final_row, atomic=leaves, variant_category=per_variant))


STABILIZERS = (s_q11, s_q12, s_q13, s_q14, lambda ctx: s_correlation(ctx, 'P-Q2.1'), s_q22, s_q23, s_tfail, s_q25,
               lambda ctx: s_correlation(ctx, 'S-Q2.1-decay'), s_d2, s_x3, s_d1b, s_d1a, s_s3, s_s33)


# --------------------------------------------------------------------------------------
# Decisions per variant
# --------------------------------------------------------------------------------------
def as_opening_failure(exc):
    """OPENING_CARD:123: a self-check failure or uncaught exception is F4.  An OpeningFailure keeps its category;
    anything else (e.g. D8/D9 ImplementationStop, KeyError) becomes F4 with the original type, message, details
    and the exception chain (__cause__) kept."""
    if isinstance(exc, OpeningFailure):
        return exc
    out = OpeningFailure('F4', '%s: %s' % (type(exc).__name__, exc), original_type=type(exc).__name__,
                         original_message=str(exc), original_details=repr(getattr(exc, 'details', None)))
    out.__cause__ = exc
    if hasattr(exc, 'dispatch_partial'):
        out.dispatch_partial = exc.dispatch_partial
    return out


def failure_record(exc):
    """JSON-safe details of a stop, written before it is raised (OPENING_CARD:123)."""
    failure = as_opening_failure(exc)
    return dict(type=type(failure).__name__, category=failure.category, message=str(failure),
                original_type=failure.details.get('original_type', type(failure).__name__),
                details=repr(failure.details), traceback=''.join(traceback.format_exception(failure)))


def raise_saved(exc, save):
    """Save the F4-classified record first, then raise it (chained to the original)."""
    failure = as_opening_failure(exc)
    save(failure_record(failure))
    if failure is exc:
        raise exc
    raise failure from exc


def retag(bundle, variant):
    """Rows of the per-variant bundle carry the variant name D8/D9 filter on (c.Tables)."""
    out = {}
    for key, value in bundle.items():
        out[key] = [dict(r, variant=variant) for r in value] if isinstance(value, list) else value
    return out


def decide_variant(bundle, variant, full):
    tagged = retag(bundle, variant)
    main = d8.decide_all(tagged, variant, full['main'])
    supp = d9.decide_all(tagged, variant, full['S1'])
    out = {d['prediction_id']: d for d in main['DECISIONS_MAIN']['decisions']+supp['DECISIONS_SUPPL']['decisions']}
    out['PQ21_TABLE'], out['PQ22_TABLE'] = main['PQ21_TABLE'], main['PQ22_TABLE']
    return out


def stop_details(decisions):
    rows = []
    for v, table in decisions.items():
        for pid, d in table.items():
            if isinstance(d, dict) and d.get('status') == 'implementation_stop':
                rows.append(dict(variant=v, prediction_id=pid, rejected=d.get('rejected') or d.get('unexplained')))
    return rows


def stabilize(decisions, variants):
    """-> (FINAL rows, STABILITY rows).  Pure: no file or dataset access."""
    ctx = Context(decisions, variants)
    for function in STABILIZERS:
        function(ctx)
    for pid in PASS_THROUGH:
        d = decisions['base'][pid]
        row = dict(prediction_id=pid, source=d['source'], category=d['category'], final_category=d['category'],
                   atomic=[], counts={}, stability='不做（0.4 规则 5）')
        ctx.final.append(row)
        ctx.stability.append(dict(row))
    return ctx.final, ctx.stability


def compare_with_locked(decisions_base, locked):
    """The base re-decided here must equal the locked STEP3 tables (0.3: 不许改基准判定)."""
    differing = []
    for pid, d in decisions_base.items():
        if pid in locked and isinstance(d, dict) and d.get('category') != locked[pid].get('category'):
            differing.append(dict(prediction_id=pid, here=d.get('category'), locked=locked[pid].get('category')))
    return differing


def finalize(out, bundles, variants, *, full, locked=None, e2_refine_output_diff=None):
    """Write STABILITY.json and FINAL.json.  Details are saved before any F4 stop (F4 row)."""
    out = Path(out)

    def saved_stop(**payload):
        d4.write_table(out/'STABILITY_STOP.json', dict(schema='OPENING_STABILITY_STOP_V1', **payload))
    try:
        decisions = {v: decide_variant(bundles[v], v, full) for v in variants}
    except Exception as exc:
        raise_saved(exc, lambda record: saved_stop(failure=record))
    stops = stop_details(decisions)
    if stops:
        saved_stop(stops=stops)
        raise OpeningFailure('F4', 'implementation_stop in a variant decision', stops=stops)
    if locked is not None:
        differing = compare_with_locked(decisions['base'], locked)
        if differing:
            saved_stop(differing=differing)
            raise OpeningFailure('F4', 'Base recomputation differs from the locked decisions', differing=differing)
    try:
        final, stability = stabilize(decisions, variants)
    except Exception as exc:
        raise_saved(exc, lambda record: saved_stop(failure=record))
    for name, rows in (('STABILITY.json', stability), ('FINAL.json', final)):
        d4.write_table(out/name, dict(schema='OPENING_'+name.split('.')[0]+'_V1', card=dict(CARD), variants=list(variants),
                                      rows=rows, **({'e2_refine_output_diff': e2_refine_output_diff}
                                                    if name == 'STABILITY.json' and e2_refine_output_diff is not None else {})))
    return final, stability


# --------------------------------------------------------------------------------------
# Spectra -> DT_TAUS (D8 reads this table; no builder exists upstream)
# --------------------------------------------------------------------------------------
def dt_taus_rows(payload):
    """One family='main' SPECTRA payload -> rows of decide_main.decide_q23 (PREDICTIONS:52).

    README_D1_FIX §2.2: the extraction is shared with D8 (STEP3) and lives in d8_d9_common.py;
    this wrapper keeps D10's existing name, tests and F4 stop category.
    """
    try:
        return c.dt_taus_rows(payload)
    except c.ImplementationStop as exc:
        raise OpeningFailure('F4', str(exc)) from exc


def variant_dt_taus_rows(tables, variant):
    """DT_TAUS of one decision variant.  `tables` is D6's input to merge_variant_spectra (load_spectra results).

    The unit of each (model, N, seed) is the one D6's merge chose, by identity of the merged summary: there is
    no second selection rule, and a recomputed model missing from its table has no row (never the base row).
    """
    merged = d6.merge_variant_spectra(tables)[d6.SPECTRA_VARIANT[variant]]['main']
    units = []
    for key, summary in merged.items():
        if key[0] not in ('GRU', 'RNO'):
            continue
        origin = next(t['main'] for t in tables.values() if t['main']['units'].get(key) is summary)
        units.append(next(u for u in origin['payload']['units'] if (u['model'], u['N'], u['seed']) == key))
    return dt_taus_rows(dict(units=units))


# --------------------------------------------------------------------------------------
# Dispatch (0.4 rule 7)
# --------------------------------------------------------------------------------------
class Gate(d3.CostGate):
    """Same interface as D3's CostGate; STEP4's estimate comes from OPENING_CARD:346.
    README_D1_FIX §2.1: prior and unknown come from `chain.stage_cost`; the record is unified."""

    def __init__(self, *, clock=None, prior=0., unknown=()):
        self.stage = STAGE
        self.limit_seconds = STEP4_LIMIT_SECONDS
        self.prior, self.unknown = float(prior), list(unknown)
        self.clock = time.process_time if clock is None else clock
        self.started = self.clock()
        self.tasks, self.cost_path = [], None

    def record(self, status, not_dispatched):
        spent = self.spent()
        return dict(schema='OPENING_COST_V1', stage=self.stage, status=status, card=dict(CARD),
                    estimate_cpu_h=STEP4_ESTIMATE_CPU_H, factor=COST_FACTOR,
                    limit_seconds=dict(value=float(self.limit_seconds), hex=float(self.limit_seconds).hex()),
                    prior_seconds=dict(value=self.prior, hex=self.prior.hex()),
                    own_seconds=dict(value=spent-self.prior, hex=(spent-self.prior).hex()),
                    spent_seconds=dict(value=spent, hex=spent.hex()),
                    tasks_completed=len(self.tasks), tasks_not_dispatched=not_dispatched, tasks=self.tasks)

    def attach(self, path):
        self.cost_path = Path(path)

    def write(self, status, not_dispatched=0):
        if self.cost_path is None:
            return None
        d3._write_cost(Path(self.cost_path).parent, self, status, not_dispatched)
        return self.cost_path


def gate_for(chain, rows):
    """STEP4 F9 gate from the ledger (README_D1_FIX §2.1); an unknown earlier cost blocks dispatch."""
    cost = chain.stage_cost(rows, STAGE)
    return Gate(prior=cost['cpu_seconds'], unknown=cost['unknown_cost_entries'])


def step4_paths(lock_rows, specs):
    """Decision path sets of 0.4 rule 7, from TEST_LOCK rows and card metadata only."""
    entries = [(r, d3.path_entry(r, specs[r['relative_path']])) for r in lock_rows]
    pick = lambda material, roles, prefix, keep: [e for r, e in entries if r['material'] == material and
                                                  r['test_role'] in roles and r['key'].startswith(prefix) and keep(e)]
    main = (pick('M1', ('ID',), 'main/', lambda e: True)+
            pick('M1', ('axis_UT',), 'main/', lambda e: e['value'] in MAIN_UT))
    s1 = pick('M1', ('new_prefix',), 'S1/', lambda e: True)
    s2 = pick('M1', ('axis',), 'S2/', lambda e: e['value'] in S2_U_PLUS)
    return dict(main=main, S1=s1, S2=s2, U3=[e for e in s2 if e['value'] in U3])


def plan_step4(paths):
    """-> ordered tasks.  forward: one cell x one variant; drift and D1a tasks are at the tail."""
    learn = {'main': paths['main'], 'S1': paths['S1'], 'F0': paths['S2'], 'Fx': paths['S2']}
    tasks = []
    for variant in NON_BASE:
        for model, variants in MODEL_VARIANTS.items():
            if variant not in variants:
                continue
            if model in d3.B_MODELS:
                cells = d3._cells([('main', model)])
                tasks.extend(dict(kind='forward', variant=variant, cell=x, entries=paths['main']) for x in cells)
            elif model == 'D3':
                cells = d3._cells([('F0', 'D3'), ('Fx', 'D3')])
                tasks.extend(dict(kind='forward', variant=variant, cell=x, entries=paths['U3']) for x in cells)
            else:
                for family in learn:
                    tasks.extend(dict(kind='forward', variant=variant, cell=x, entries=learn[family])
                                 for x in d3._cells([(family, model)]))
    tasks.append(dict(kind='drift', variant='M_rno025', cell=None, entries=None))
    for variant in MODEL_VARIANTS['B2']:
        for family in ('F0', 'Fx'):
            tasks.extend(dict(kind='d1a_prefix', variant=variant, cell=(family, 'B2', n, None), entries=None) for n in NS)
    return tasks


def plan_counts(tasks):
    rows = {}
    for task in tasks:
        if task['kind'] == 'forward':
            group = task['cell'][1]
            group = 'B' if group in d3.B_MODELS else group
            rows[group] = rows.get(group, 0)+len(task['entries'])
        elif task['kind'] == 'd1a_prefix':
            rows['B'] = rows.get('B', 0)+1
    return rows


# Author 2026-11-11 (scheme A): the S2-D1a prefix forward is implemented; D1A_INPUTS.json is the
# locked base input and each variant assembles its own D1a rows at STEP4.
D1A_READY = True


def d1a_prefix_hook(specs, inputs, *, cell_loader=None):
    """Formal S2-D1a prefix hook: one B2 state row per (family, N, variant), F5 failures recorded.

    Author 2026-11-11 (contract 2): numerical failures are classified exactly like
    `test_forward.forward_path` (forward_cell's worker): the same exception tuple is caught, an
    OpeningFailure is re-raised unchanged, and `d3.failure_status` decides.  Any protocol status
    it returns (`nonfinite`, `solver_failure`, `budget_truncated`, `precision_insufficient`)
    is a scientific result: the row is recorded with status 'failed', the status in
    `failure_status`, and the run continues (OPENING_CARD:120,123).  When `failure_status`
    itself raises F4 (a non-numerical defect) the existing F4 stop rule applies.
    """
    def run(task):
        family, model, n, seed = task['cell']
        need(model == 'B2' and seed is None, 'D1a prefix task is not a B2 cell', 'F4', cell=task['cell'])
        try:
            row = (cell_loader(family, n, task['variant']) if cell_loader is not None
                   else d3.d1a_state_row(family, n, specs, inputs, task['variant']))
        except (G3.G3Failure, ValueError, OverflowError, FloatingPointError) as exc:
            if isinstance(exc, OpeningFailure):
                raise
            status = d3.failure_status(exc)      # a non-numerical failure raises F4 here
            return dict(family=family, model='B2', N=n, seed=None, variant=task['variant'],
                        status='failed', failure_status=status, reason='%s: %s' % (status, exc),
                        p_hat=None, A_hat=None, a_hat=None, index=None)
        return dict(family=family, model='B2', N=n, seed=None, variant=task['variant'],
                    status='OK', failure_status=None, reason='', p_hat=row['p'],
                    A_hat=list(row['A']), a_hat=list(row['a']), index=row['index'],
                    theta=row['theta'], state=list(row['state']))
    return run


def d1a_prefix_index(prefix_rows):
    out = {}
    for row in prefix_rows:
        key = (row['family'], row['N'], row['variant'])
        need(key not in out, 'Duplicate D1a prefix row', 'F4', key=key)
        out[key] = row
    return out


def d1a_variant_rows(base_rows, prefix_rows, variant):
    """The D1a rows of one variant, from the locked D1A_INPUTS rows (author 2026-11-11, scheme A).

    - base, M_rno025, M_e2refine, M_e2tight, M_d3_025, M_d3_0125: the base rows unchanged.
    - T_L3, T_tight: truth-side p, A, a and each point's epsilon come from the truth variant;
      the model side is unchanged.
    - M_bhalf, M_btight: model-side p_hat, A_hat, a_hat come from the variant's prefix readout and
      each point's epsilon_hat is recomputed with d1a_state.extension on the same T values.
    - JOINT: the truth side as T_L3 but the 'JOINT' key, the model side from the JOINT prefix.
    A variant whose prefix failed on a cell has no row for it, so decide_d1a reports 缺参.
    """
    need(variant in VARIANTS, 'Unknown D1a variant', 'F4', variant=variant)
    # Author 2026-11-11 (decode fix): the locked D1A_INPUTS.json comes back through
    # ledger.strict_json, which leaves G3's {'value','hex'} floats as dicts; the copy is decoded
    # once here so every float()/np.asarray() below sees a number.
    rows = decode(copy.deepcopy(list(base_rows)))
    truth_side = variant in ('T_L3', 'T_tight', 'JOINT')
    model_side = variant in ('M_bhalf', 'M_btight', 'JOINT')
    if not truth_side and not model_side:
        return rows
    prefix = d1a_prefix_index(prefix_rows) if model_side else {}
    out = []
    for row in rows:
        if truth_side:
            params = row['truth_variant_params'][variant]
            row['p'] = params['p']
            row['A'] = [float(x) for x in params['A']]
            row['a'] = [float(x) for x in params['a']]
            for point in row['points']:
                point['epsilon'] = point['truth_variants'][variant]['epsilon']
        if model_side:
            cell = prefix.get((row['family'], row['N'], variant))
            if cell is None or cell['status'] != 'OK':
                continue
            row['p_hat'] = float(cell['p_hat'])
            row['A_hat'] = [float(x) for x in cell['A_hat']]
            row['a_hat'] = [float(x) for x in cell['a_hat']]
            state = dict(theta=cell['theta'], w=cell['state'], p=cell['p_hat'])
            for point in row['points']:
                point['epsilon_hat'] = float(d3.d1a_state.extension(state, point['T']))
        out.append(row)
    return out


def require_d1a(tasks, hook, category):
    """Refuse before any forward; F1 before the ledger opens, F4 once step 4 runs (OPENING_CARD:120,123)."""
    pending = sum(t['kind'] == 'd1a_prefix' for t in tasks)
    need(not pending or hook is not None or D1A_READY, 'S2-D1a prefix tasks have no D1A_INPUTS implementation (A6)',
         category, tasks=pending)


# A4 1.1 (protocol SHA256 e63b0b74835781197c9305d2c27e18e54874c22fb497a6d8a0b6958271aa9ccd): B-model path forwards
# in threads; b_numba._simulate is numba nogil and the paths of one cell are independent.
B_THREADS = 12


class BTables:
    """A5 1.1 (protocol SHA256 558b3f3214ff1463b2a08c031195bd15bc556ed9936d172232b0c6e5d17197b5): the B step
    tables `refined_kernels.b_arrays(table, half)` built once per (relative_path, half) in one step-4 process and
    shared by every cell and thread; one lock per key.  The B kernel only reads them.  A failed build is not
    cached, so it raises again exactly as without the cache."""

    def __init__(self, build=None):
        self._build = build
        self._lock = threading.Lock()
        self._slots = {}
        self.builds = {}

    def provider(self, relative):
        def get(table, half):
            build = d3.d7.b_arrays if self._build is None else self._build
            if type(half) is not bool:
                return build(table, half)
            key = (relative, half)
            with self._lock:
                slot = self._slots.setdefault(key, [threading.Lock(), None])
            with slot[0]:
                if slot[1] is None:
                    slot[1] = build(table, half)
                    self.builds[key] = self.builds.get(key, 0)+1
                return slot[1]
        return get


B_TABLES = BTables()


def bitwise_same(a, b):
    """Two tuples of arrays: same length, and per array the same shape, dtype and raw bytes (A5 1.4)."""
    return (len(a) == len(b) and
            all(np.asarray(x).shape == np.asarray(y).shape and np.asarray(x).dtype == np.asarray(y).dtype
                and np.ascontiguousarray(x).tobytes() == np.ascontiguousarray(y).tobytes() for x, y in zip(a, b)))


def forward_cell_threaded(cell, variant, paths, folder, *, specs, scope, modules, inputs, threads=B_THREADS,
                          tables=None):
    """`test_forward.forward_cell` with the B-model path forwards run in threads (A4 1.1).

    Per path the same admit / path_key / card_input / forward_path calls as forward_cell; results are
    taken in path order, so the first exception in path order is the one raised, and payload, rows and
    the npz bytes equal the serial ones.  Row cpu_seconds is that thread's CPU (time.thread_time); the
    step-4 gate keeps the process CPU of all threads.  Other models: forward_cell unchanged.
    """
    if cell['model'] not in d3.B_MODELS:
        return d3.forward_cell(cell, variant, paths, folder, specs=specs, scope=scope, modules=modules, inputs=inputs)
    need(not d3.reuses_base(cell['model'], variant), 'This variant reuses the base predictions', 'F4',
         model=cell['model'], variant=variant)
    if cell['status'] == 'OK':
        d3.kernel_options(cell['model'], variant)
    folder = Path(folder)
    cache = B_TABLES if tables is None else tables

    def one(entry):
        scope.admit(entry['relative_path'])
        need(entry['path_key'] not in ('', '.', '..'), 'Unsafe path_key', 'F10')
        if cell['status'] != 'OK':
            return None, None, cell['status'], cell['reason'], 0.
        card = d3.card_input(specs[entry['relative_path']])
        started = time.thread_time()
        y, status, reason, _ = d3.forward_path(cell, card, variant, modules, inputs,
                                               tables=cache.provider(entry['relative_path']))   # A5 1.1
        return card, y, status, reason, time.thread_time()-started

    need(isinstance(threads, int) and 1 <= threads <= B_THREADS, 'A4 1.1: at most 12 threads', 'F4', threads=threads)
    # The first path runs alone in this thread, so any numba compilation of the cell's kernel signature
    # happens before other threads call it (Astra A4 review); the rest run in the pool.
    results = [one(paths[0])] if paths else []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(one, entry) for entry in paths[1:]]
        results += [f.result() for f in futures]         # path order; first exception in path order
    payload, rows = {}, []
    for entry, (card, y, status, reason, cpu) in zip(paths, results):
        if status == 'OK' and card is not None:
            payload[entry['path_key']+'/t'] = card['t']
            payload[entry['path_key']+'/y_left'] = y
        need(status in d3.STATUSES, 'Status outside the admitted vocabulary', 'F4', status=status)
        rows.append(dict(family=cell['family'], model=cell['model'], N=cell['N'], seed=cell['seed'],
                         start=cell['start'], valid_starts=cell['valid_starts'], variant=variant,
                         path_key=entry['path_key'], relative_path=entry['relative_path'],
                         axis=entry['axis'], value=entry['value'], status=status, reason=reason,
                         cpu_seconds=cpu))
    name = d3.unit_name(cell, variant)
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


def dispatch(tasks, folder, *, specs, scope, modules, inputs, gate, load=None, forward=None, drift=None, d1a=None,
             retrieved=None):
    """Serial.  F9 is checked before every task, the tail included (OPENING_CARD:128,353).

    -> dict(rows, drift, d1a, not_dispatched).  Stopping leaves completed output for the caller;
    the S2-D1a prefix rows collected so far travel with it (`stop`), so a partial run still writes
    the D1A_VARIANTS evidence the author asked for (2026-11-11).
    """
    load = d3.load_cell if load is None else load
    forward = forward_cell_threaded if forward is None else forward     # A4 1.1
    drift = d3.drift_table if drift is None else drift
    d1a = d1a_prefix_hook(specs, inputs) if d1a is None else d1a
    rows, drift_rows, d1a_rows = [], [], []
    position = 0

    def stop(position, extra=0):
        return dict(rows=rows, drift=drift_rows, d1a=d1a_rows, not_dispatched=len(tasks)-position+extra)
    try:
        for position, task in enumerate(tasks):
            if not gate.may_dispatch():
                return stop(position)
            if task['kind'] == 'forward':
                family, model, n, seed = task['cell']

                def run(task=task, family=family, model=model, n=n, seed=seed):
                    kwargs = {} if model in d3.B_MODELS else dict(retrieved=retrieved)
                    cell = load(family, model, n, seed, inputs, **kwargs)
                    return forward(cell, task['variant'], task['entries'], folder, specs=specs, scope=scope,
                                   modules=modules, inputs=inputs)
                rows.extend(gate.run([task['variant'], family, model, n, seed], run))
            elif task['kind'] == 'drift':
                cells = []
                for _, _, n, s in d3._cells([('M3', 'RNO')]):
                    if not gate.may_dispatch():
                        return stop(position)
                    cells.append(load('M3', 'RNO', n, s, inputs, retrieved=retrieved))
                produced, not_done = drift(cells, task['variant'], specs=specs, scope=scope, modules=modules,
                                           inputs=inputs, gate=gate)
                drift_rows.extend(produced)
                if not_done:
                    return stop(position, not_done-1)
            else:
                d1a_rows.append(gate.run([task['variant'], *task['cell']], lambda t=task: d1a(t)))
    except Exception as exc:
        exc.dispatch_partial = stop(position)
        raise
    return dict(rows=rows, drift=drift_rows, d1a=d1a_rows, not_dispatched=0)


def joint_rows(rows):
    """JOINT rows for RNO and D3 are those of the single variant with identical options."""
    out = []
    for model, source in JOINT_REUSE.items():
        need(d3._OPTIONS[model]['JOINT'] == d3._OPTIONS[model][source], 'JOINT options differ from the reused variant',
             'F4', model=model, source=source)
        out.extend(dict(r, variant='JOINT') for r in rows if r['model'] == model and r['variant'] == source)
    return out


def relabelled(base_rows, variant, allowed):
    """Rows of a truth-only variant (or GRU/window JOINT) point at the base files unchanged."""
    picked = [r for r in base_rows if (r['family'], r['model'], r['path_key']) in allowed and
              d3.reuses_base(r['model'], variant)]
    return d3.relabel_rows(picked, variant)


def decision_keys(paths):
    keys = set()
    for family, entries in (('main', paths['main']), ('S1', paths['S1']), ('F0', paths['S2']), ('Fx', paths['S2'])):
        for model in DECISION_PAIRS[family]:
            for e in (paths['U3'] if model == 'D3' else entries):
                keys.add((family, model, e['path_key']))
    return keys


def variant_index(variant, computed, base_rows, allowed):
    """-> rows D4 recomputes for this variant (files are the ones the rows name)."""
    if variant in d3.TRUTH_ONLY:
        return relabelled(base_rows, variant, allowed)
    own = [r for r in computed if r['variant'] == variant]
    if variant == 'JOINT':
        return own+joint_rows(computed)+relabelled(base_rows, variant, allowed)
    return own


def recomputed_models(variant):
    if variant in d3.TRUTH_ONLY or variant == 'JOINT':
        return None
    return {m for m, vs in MODEL_VARIANTS.items() if variant in vs}


class CachedTruth:
    """One read per (path, variant): 真解三级 x 28 路径 (OPENING_CARD:346)."""

    def __init__(self, inner):
        self.inner, self.store = inner, {}

    def output(self, relative_path, family, variant='base'):
        key = (relative_path, family, variant)
        if key not in self.store:
            self.store[key] = self.inner.output(relative_path, family, variant)
        return self.store[key]


def variant_errors(variant, index_rows, base_error_rows, allowed, truth, *, folders, index_sha):
    """Rows of VARIANT_ERRORS_<variant>.json: D4 rows, plus base rows of models this variant leaves alone."""
    def arrays(row):
        folder = folders['base'] if row['file'].endswith('_base.npz') else folders['step4']
        return d4.prediction_arrays(folder, row)
    rows, counts = d4.build_errors(index_rows, truth, stage=STAGE, variant=variant, folder=None, arrays=arrays)
    done = {(r['family'], r['model'], r['N'], r['seed'], r['path_key']) for r in rows}
    copies = [dict(r, variant=variant, reused_from='base') for r in base_error_rows
              if (r['family'], r['model'], r['path_key']) in allowed and
              (r['family'], r['model'], r['N'], r['seed'], r['path_key']) not in done]
    keep = recomputed_models(variant)
    need(not copies or keep is not None, 'Truth-side variants recompute every model', 'F4', variant=variant)
    need(all(r['model'] not in keep for r in copies) if copies else True, 'A recomputed model fell back to base rows',
         'F4', variant=variant)
    counts['reused_rows'] = len(copies)
    table_rows = rows+copies
    return table_rows, counts, d4.build_medians(table_rows, variant=variant), index_sha


def e2_refine_differences(rows, base_rows, truth, *, folders):
    """OPENING_CARD:126 (Q7): ||y_refine-y_base||2/||y_true||2 on each test path."""
    base = {(r['family'], r['N'], r['seed'], r['path_key']): r for r in base_rows if r['model'] == 'e2'}
    out = []
    for row in rows:
        if row['model'] != 'e2' or row['variant'] != 'M_e2refine':
            continue
        key = (row['family'], row['N'], row['seed'], row['path_key'])
        other = base[key]
        entry = dict(family=key[0], N=key[1], seed=key[2], path_key=key[3], value=None)
        if row['status'] == 'OK' and other['status'] == 'OK':
            _, y1 = d4.prediction_arrays(folders['step4'], row)
            _, y0 = d4.prediction_arrays(folders['base'], other)
            y = truth.output(row['relative_path'], d4.DATA_FAMILY[row['family']], 'base')['y']
            result = d4.relative_error(y1, y0)
            denominator = float(np.linalg.norm(y))
            entry['value'] = None if denominator == 0 else result['abs_error']/denominator
        out.append(entry)
    return out


def write_manifest(out, mode, outputs, extra=None):
    payload = dict(schema='OPENING_RUN_MANIFEST_V1', stage=STAGE, mode=mode, card=dict(CARD),
                   program=dict(path=ENTRY_FILES[0], sha256=sha(Path(__file__).read_bytes())),
                   pinned=dict(PINNED), loaded_project_modules=audit_loaded(),
                   command=' '.join([sys.executable, '-B']+sys.argv), cwd=str(Path.cwd()),
                   utc=dt.datetime.now(dt.timezone.utc).isoformat(), python=sys.version, numpy=np.__version__,
                   threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                           'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')},
                   outputs=outputs, **(extra or {}))
    G3.dump_new(Path(out)/'MANIFEST.json', payload)


def d1a_variants_payload(prefix_rows, bundles=None, variants=()):
    """D1A_VARIANTS.json (author 2026-11-11, scheme A): the 30 prefix readouts and each variant's rows.

    Written before finalize and, as far as possible, on a failed run too.  It never rewrites the
    locked D1A_INPUTS.json; the per-variant rows are this run's assembled copy.
    """
    prefix = []
    for row in prefix_rows:
        prefix.append({k: row.get(k) for k in ('family', 'model', 'N', 'seed', 'variant', 'status',
                                               'reason', 'failure_status', 'p_hat', 'A_hat', 'a_hat',
                                               'index')})
    assembled = {}
    if bundles is not None:
        for variant in variants:
            assembled[variant] = bundles[variant].get('D1A_INPUTS')
    return dict(schema='OPENING_D1A_VARIANTS_V1', stage=STAGE, card=dict(CARD),
                contract='作者 2026-11-11 确认（方案 A，基准 t*：T_L3=right_L3/D1_truth_levels[2]，'
                         'T_tight=tight_right_L2/D1_tight_use，JOINT=tight_right_L3/D1_tight_finest）',
                prefix_tasks=len(prefix), prefix=prefix, variants=list(variants), rows=assembled,
                locked_inputs='D1A_INPUTS.json 只读，本文件不改写它')


def run_step4(out, tasks, *, specs, scope, modules, inputs, gate=None, **hooks):
    """Forward part of step 4.  F9 writes the partial index, COST and MANIFEST, then stops."""
    out = Path(out)
    folder = out/'PREDICTIONS'
    folder.mkdir(parents=False, exist_ok=False)
    gate = Gate() if gate is None else gate
    gate.attach(out/'COST.json')
    gate.write('RUNNING')

    def partial(state, status, **extra):
        digest = d3.write_index(out/'PRED_INDEX_STEP4_PARTIAL.json', state['rows'], stage=STAGE, mode=scope.mode)
        cost = d3._finish_cost(out, gate, status, state['not_dispatched'])
        G3.dump_new(out/'DISPATCH_PARTIAL.json', dict(schema='OPENING_STEP4_PARTIAL_V1', status=status, drift=state['drift'],
                                                      d1a_prefix=len(state.get('d1a', [])),
                                                      not_dispatched=state['not_dispatched'], **extra))
        outputs = {'PRED_INDEX_STEP4_PARTIAL.json': digest, 'COST.json': cost,
                   'DISPATCH_PARTIAL.json': sha((out/'DISPATCH_PARTIAL.json').read_bytes())}
        # The D1a evidence is written first among the optional tables, so a stop still keeps it.
        if state.get('d1a'):
            G3.dump_new(out/'D1A_VARIANTS.json', d1a_variants_payload(state['d1a']))
            outputs['D1A_VARIANTS.json'] = sha((out/'D1A_VARIANTS.json').read_bytes())
        write_manifest(out, scope.mode, outputs)
    try:
        require_d1a(tasks, hooks.get('d1a'), 'F4')
        result = dispatch(tasks, folder, specs=specs, scope=scope, modules=modules, inputs=inputs, gate=gate, **hooks)
    except Exception as exc:     # OPENING_CARD:123: the failure and everything completed are saved first
        raise_saved(exc, lambda record: partial(getattr(exc, 'dispatch_partial',
                                                         dict(rows=[], drift=[], d1a=[], not_dispatched=len(tasks))),
                                                'FAILED', failure=record))
    if result['not_dispatched']:
        partial(result, 'F9_STOPPED')
        d3._stop_f9(gate, result['not_dispatched'])
    digest = d3.write_index(out/'PRED_INDEX_STEP4.json', result['rows'], stage=STAGE, mode=scope.mode)
    cost = d3._finish_cost(out, gate, 'COMPLETE', 0)
    return dict(result, index_sha256=digest, cost_sha256=cost, gate=gate)


# --------------------------------------------------------------------------------------
# STEP4 formal body (README_D1_FIX §2; OPENING_CARD:70,347)
# --------------------------------------------------------------------------------------
FAMILIES = ('main', 'F0', 'Fx', 'S1')
SPECTRAL_VARIANTS = ('base', 'M_rno025', 'M_e2refine', 'M_e2tight', 'JOINT')
BASE_ROLES = ('PRED_INDEX.json', 'ERRORS.json', 'MEDIANS.json', 'D1A_INPUTS.json', 'TSTAR_REF.json',
              'MASKS.json', 'DRIFT.json', 'DECISIONS_MAIN.json', 'DECISIONS_SUPPL.json')


def spectra_role(family, spectral_variant):
    return 'SPECTRA_%s.json' % family if spectral_variant == 'base' else \
        'SPECTRA_%s__%s.json' % (family, spectral_variant)


SPECTRA_ROLES = tuple(spectra_role(family, sv) for sv in SPECTRAL_VARIANTS for family in FAMILIES)
STEP4_ROLES = BASE_ROLES+SPECTRA_ROLES
VARIANT_ERROR_FILES = tuple('VARIANT_ERRORS_%s.json' % v for v in NON_BASE)


def load_stage_tables(by_role):
    """Read locked G3.dump_new tables as numbers; provenance hashes remain over file bytes."""
    return {role: decode(ledger.strict_json(Path(item['path']).read_bytes()))
            for role, item in by_role.items()}


def _rows(payload):
    need(isinstance(payload, (dict, list)), 'Locked table is not a JSON object or list', 'F2')
    return payload.get('rows') if isinstance(payload, dict) else payload


def step4_bundles(tables, spectra, *, computed, base_index, base_errors, masks, truth, folders, index_sha,
                  drift_rows, d1a_rows, d1a_prefix=()):
    """Per-variant in-memory bundles for finalize (README_D8_D9 :18-28; README_D10 :21-26).

    `spectra` maps the five locked spectral variants to {family: d6.load_spectra result}.
    `d1a_rows` is the locked D1A_INPUTS table (read only); each variant gets its own assembled copy
    through `d1a_variant_rows`, so the bundles of two variants no longer share one D1a table
    (author 2026-11-11, scheme A).
    """
    allowed = {(r['family'], r['model'], r['path_key']) for r in base_index}
    base_drift = _rows(tables['DRIFT.json'])
    bundles, variant_tables = {}, {}
    for variant in VARIANTS:
        spectral = d6.SPECTRA_VARIANT[variant]
        sections = masks['variants'][variant]
        bundle = {name: sections[name] for name in ('PQ21', 'PQ22', 'S1', 'S2X3', 'D1b', 'PS33')}
        if variant == 'base':
            bundle['ERRORS'] = base_errors
            bundle['MEDIANS'] = _rows(tables['MEDIANS.json'])
        else:
            index_rows = variant_index(variant, computed, base_index, allowed)
            rows, counts, medians, _ = variant_errors(variant, index_rows, base_errors, allowed, truth,
                                                      folders=folders, index_sha=index_sha)
            variant_tables[variant] = (rows, counts, medians)
            bundle['ERRORS'], bundle['MEDIANS'] = rows, medians
        bundle['D1A_INPUTS'] = d1a_variant_rows(d1a_rows, d1a_prefix, variant)
        bundle['DT_TAUS'] = (variant_dt_taus_rows(spectra, variant) if spectral != 'base'
                             else dt_taus_rows(spectra['base']['main']['payload']))
        bundle['DRIFT'] = ([r for r in base_drift if r['model'] != 'RNO'] + drift_rows) if variant in ('M_rno025', 'JOINT') else base_drift
        bundles[variant] = bundle
    return bundles, variant_tables


def load_spectra_tables(input_paths):
    """20 locked spectra files -> {spectral variant: {family: d6.load_spectra result}}."""
    out = {}
    for spectral in SPECTRAL_VARIANTS:
        out[spectral] = {family: d6.load_spectra(Path(input_paths[spectra_role(family, spectral)]))
                         for family in FAMILIES}
    return out


def locked_categories(tables):
    """Locked STEP3 categories per prediction id (README_D10 约定 9: the base must re-decide equal)."""
    locked = {}
    for role in ('DECISIONS_MAIN.json', 'DECISIONS_SUPPL.json'):
        payload = tables[role]
        for decision in (payload.get('decisions') if isinstance(payload, dict) else payload):
            locked[decision['prediction_id']] = dict(category=decision.get('category'))
    return locked


def step4_bundles_saved(out, dispatch_result, call):
    """Assemble the STEP4 bundles; on any failure keep the 30 prefix readouts, then re-raise.

    Author 2026-11-11 (S1): the S2-D1a prefix rows are already collected in `dispatch_result['d1a']`,
    and D1A_VARIANTS.json is otherwise written only after the assembly succeeds.  A failure there
    (an unreadable table, a decode error, an F0-F4 stop) would lose the 30 readouts, so the file is
    written first with the prefix rows and empty `rows`, and the original exception travels on
    unchanged.  A failing write is reported on stderr and never replaces the original error.
    """
    try:
        return call()
    except BaseException:
        target = Path(out)/'D1A_VARIANTS.json'
        if not target.exists():
            try:
                G3.dump_new(target, d1a_variants_payload(dispatch_result.get('d1a') or ()))
            except BaseException as saved:
                print('D1A_VARIANTS.json was not saved: %r' % (saved,), file=sys.stderr)
        raise


def run_step4_stage(reader, tables, input_paths, out, gate, d1a=None):
    """STEP4 body: dispatch, variant errors, masks/DT_TAUS bundles, stability and FINAL.

    The S2-D1a prefix hook is the formal default (author 2026-11-11, scheme A): the prefix rows come
    from `d1a_prefix_hook`, the per-variant D1a rows from `d1a_variant_rows`, and the 30 readouts
    plus every assembled row set are written to D1A_VARIANTS.json before finalize.  A failure inside
    the bundle assembly still writes that file with the prefix readouts, then re-raises (author
    2026-11-11, S1).
    """
    specs = GD.registry()
    lock = list(reader.catalog.tests.values())
    scope = d3.Scope('formal', tests=set(reader.catalog.tests), stage=STAGE)
    modules = d3.Modules()
    paths = step4_paths(lock, specs)
    tasks = plan_step4(paths)
    d1a = d1a_prefix_hook(specs, reader.training) if d1a is None else d1a
    require_d1a(tasks, d1a, 'F4')
    dispatch_result = run_step4(out, tasks, specs=specs, scope=scope, modules=modules,
                                inputs=reader.training, gate=gate, d1a=d1a)
    index_rows, index_sha = dispatch_result['rows'], dispatch_result['index_sha256']
    base_rows = _rows(tables['PRED_INDEX.json'])
    scope_keys = decision_keys(paths)
    base_index = [r for r in base_rows if r['family'] != 'M3'
                  and (r['family'], r['model'], r['path_key']) in scope_keys]
    need(bool(base_index), 'STEP4 has no base prediction rows in scope', 'F2')
    folders = dict(base=Path(input_paths['PRED_INDEX.json']).parent/'PREDICTIONS',
                   step4=Path(out)/'PREDICTIONS')
    truth = CachedTruth(d4.ReaderTruth(reader, STAGE))
    masks = tables['MASKS.json']
    need(isinstance(masks, dict) and masks.get('schema') == 'OPENING_MASKS_V1'
         and set(masks.get('variants', {})) == set(VARIANTS),
         'MASKS.json is not the locked eleven-variant table', 'F2')
    bundles, variant_tables = step4_bundles_saved(
        out, dispatch_result,
        lambda: step4_bundles(
            tables, load_spectra_tables(input_paths), computed=index_rows, base_index=base_index,
            base_errors=_rows(tables['ERRORS.json']), masks=masks, truth=truth, folders=folders,
            index_sha=index_sha, drift_rows=dispatch_result['drift'],
            d1a_rows=_rows(tables['D1A_INPUTS.json']),
            d1a_prefix=dispatch_result.get('d1a') or ()))
    G3.dump_new(Path(out)/'D1A_VARIANTS.json',
                d1a_variants_payload(dispatch_result.get('d1a') or (), bundles, VARIANTS))
    for variant, (rows, counts, medians) in variant_tables.items():
        d4.write_table(Path(out)/('VARIANT_ERRORS_%s.json' % variant),
                       d4.variant_table(variant, STAGE, index_sha, rows, counts, medians))
    e2_diff = e2_refine_differences([r for r in index_rows if r['family'] != 'M3'], base_index, truth,
                                    folders=folders)
    final, stability = finalize(out, bundles, VARIANTS, full=dict(main=None, S1=None),
                                locked=locked_categories(tables), e2_refine_output_diff=e2_diff)
    return dict(dispatch=dispatch_result, final=final, stability=stability,
                variants=len(variant_tables), rows=len(index_rows))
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


def constructed_bundle():
    """Literals and formulas only.  Base categories are stated in unit_tests()."""
    b = dict(ERRORS=[], MEDIANS=[], PQ21=[], PQ22=[], DT_TAUS=[], S1=[], S2X3=[], D1b=[], D1A_INPUTS=[], DRIFT=[], PS33=[])
    for model in ('GRU', 'window', 'RNO', 'e2', 'B1', 'B2', 'B3'):
        for n in NS:
            for seed in ((None,) if model.startswith('B') else range(5)):
                v = .1 if model.startswith('B') else .02
                id_v = (.05 if n == 64 else .1) if model == 'B1' else (.09 if n == 64 else .1) if model == 'B2' else v
                b['MEDIANS'].append(dict(family='main', model=model, N=n, seed=seed, axis='ID', e=id_v, path_count=16,
                                         missing_count=0, valid_starts=8 if seed is None else None))
                for u in MAIN_UT:
                    b['ERRORS'].append(dict(family='main', model=model, N=n, seed=seed, axis='UT', value=u,
                                            e=v*(1+u/100), status='OK'))
    for i, (model, n, seed) in enumerate((m, x, s) for m in c.MODELS for x in NS for s in range(5)):
        D = i/25
        b['PQ21'].append(dict(family='main', model=model, N=n, seed=seed, D=D, tau_slow=10**D, t_star_ref=1., spectral_valid=True))
        b['PQ22'].append(dict(family='main', model=model, N=n, seed=seed, tau_decay=20. if i < 40 else .01, t_star_ref=1.,
                              group='slow' if i < 40 else 'fast', spectral_valid=True))
        if model != 'e2':
            b['DT_TAUS'].append(dict(family='main', model=model, N=n, seed=seed, tau_0p01=3. if model == 'GRU' else 1., tau_0p5=1.))
        for r in b['ERRORS']:
            if (r['family'], r['model'], r['N'], r['seed'], r['value']) == ('main', model, n, seed, 200):
                r['e'] = .01+i/1000
        b['S1'].append(dict(family='S1', model=model, N=n, seed=seed+10, D_decay=D, tau_decay=10**D, t_star_ref=1., spectral_valid=True))
        b['ERRORS'].append(dict(family='S1', model=model, N=n, seed=seed+10, axis='S1', value=200, e=.01+i/1000, status='OK'))
    for f in ('F0', 'Fx'):
        for model in ('GRU', 'RNO', 'e2', 'D3'):
            for ni, n in enumerate(NS):
                for seed in S2_SEEDS:
                    factor = (1 if f == 'F0' else .3)*(1 if model != 'D3' else .5)
                    for u in c.UT:
                        b['ERRORS'].append(dict(family=f, model=model, N=n, seed=seed, axis='S2axis', value=u,
                                                e=factor*(.1+(seed-20)/100+u/10000), status='OK'))
                    if model in c.MODELS:
                        D = float((seed-20)*2+ni*.1+(0 if f == 'F0' else 1))
                        b['S2X3'].append(dict(family=f, model=model, N=n, seed=seed, D=D, tau_slow=10**D, t_star_ref=1., spectral_valid=True))
                        b['D1b'].append(dict(family=f, model=model, N=n, seed=seed, tau_decay=20. if seed % 2 else .01, t_star_ref=1.))
        for n in NS:
            points = [dict(T=T, epsilon=0., epsilon_hat=0., source='构造的独立点值',
                           truth_variants={v: dict(epsilon=0.) for v in ('T_L3', 'T_tight', 'JOINT')})
                      for T in sorted(set(c.UT+(.1, 1., 2.)))]
            b['D1A_INPUTS'].append(dict(family=f, model='B2', N=n, seed=None, path_key='S2/axis/11', p=0., p_hat=0., A=[0.]*7,
                                        A_hat=[0.]*7, a=[1.]*7, a_hat=[1.]*7, t_star_ref=1., points=points, valid_starts=8,
                                        truth_variant_params={v: dict(p=0., A=[0.]*7, a=[1.]*7)
                                                              for v in ('T_L3', 'T_tight', 'JOINT')}))
    for model in ('GRU', 'RNO'):
        for n in NS:
            for seed in range(5):
                for T in c.TS:
                    for prefix in ('H_el', 'H_pl'):
                        b['DRIFT'].append(dict(model=model, N=n, seed=seed, T=T, prefix=prefix, drift_formal_D=.1 if model == 'GRU' else .01))
    for path in ('S2/axis/09', 'S2/axis/10', 'S2/axis/11', 'S2/axis/12'):
        for rest in range(20):
            b['PS33'].append(dict(path_key=path, rest_ordinal=rest, t_star_ref=10.))
    return b


_BASE_BUNDLE = constructed_bundle()
_TEST_VARIANTS = ('base', 'T_L3', 'M_e2refine', 'M_bhalf', 'M_rno025')
FAKE_FULL = dict(main=None, S1=None)
_DECISION_CACHE = {}


def _fake_permutation_stats(D, e, indices, key, full_table=None):
    """Unit tests only: skip the 10000 permutations; rho and ranks are the real functions."""
    dr, er = c_rank(D), c_rank(e)
    rho = d8.c.corr(dr, er)
    return dict(rho=rho, exceed=None if rho is None else 0, p=None if rho is None else 1/10001, D_rank=dr, e_rank=er)


c_rank = d8.c.rank


def _final_of(edit=None, variants=_TEST_VARIANTS):
    """Stabilize the constructed bundles; edit(bundles) perturbs the variant copies."""
    bundles = {v: copy.deepcopy(_BASE_BUNDLE) for v in variants}
    if edit is not None:
        edit(bundles)
    real, d8.c.permutation_stats = d8.c.permutation_stats, _fake_permutation_stats
    try:
        decisions = {}
        for v in variants:
            if bundles[v] == _BASE_BUNDLE:      # unit-test speed only: an unedited variant is reused
                if v not in _DECISION_CACHE:
                    _DECISION_CACHE[v] = decide_variant(bundles[v], v, FAKE_FULL)
                decisions[v] = _DECISION_CACHE[v]
            else:
                decisions[v] = decide_variant(bundles[v], v, FAKE_FULL)
        final, stability = stabilize(decisions, variants)
    finally:
        d8.c.permutation_stats = real
    return {r['prediction_id']: r for r in final}, {r['prediction_id']: r for r in stability}


def _set(bundles, variant, section, new_value, field, **query):
    n = 0
    for row in bundles[variant][section]:
        if all(row.get(k) == v for k, v in query.items()):
            row[field] = new_value
            n += 1
    need(n > 0, 'Unit-test edit matched no row', 'F4', query=query)


def unit_stable():
    r = _Report()
    atom = lambda value, relation='>': c.atom('x', value, relation, 0.)
    three = ('base', 'a', 'b')
    j = lambda m, a, b, rel='>': judge('x', dict(base=atom(m, rel), a=atom(a, rel), b=atom(b, rel)), three)
    x = j(1., 1.1, .95)
    r.ok('delta_is_max_abs_change_from_base', math.isclose(x['delta'], .1, abs_tol=1e-15) and x['margin'] == 1. and x['limit'] == .1)
    r.ok('delta_at_limit_is_stable', j(1., 1.+.0625, .9375)['stable'] is True and j(4., 4.25, 4.)['stable'] is True)
    r.ok('delta_exactly_at_limit_is_stable', j(5., 5.5, 5.)['delta'] == .5 and j(5., 5.5, 5.)['limit'] == .5 and j(5., 5.5, 5.)['stable'] is True)
    r.ok('delta_above_limit_is_unstable', j(1., 1.1000001, 1.)['stable'] is False)
    r.ok('negative_margin_uses_abs', j(-1., -1.05, -.95)['stable'] is True and j(-1., -1.5, -1.)['stable'] is False)
    r.ok('boolean_flip_is_unstable', j(.01, -.0005, .01)['stable'] is False and j(.01, -.0005, .01)['boolean_agreement'] is False)
    tie = j(0., 0., 0.)
    r.ok('true_tie_strict_stays_false', tie['stable'] is True and tie['tri'] is False and tie['delta'] == 0.)
    tie = j(0., 0., 0., '>=')
    r.ok('true_tie_nonstrict_stays_true', tie['stable'] is True and tie['tri'] is True)
    tie = j(0., 1e-300, 0., '>=')
    r.ok('tie_broken_by_a_variant_is_unstable', tie['stable'] is False and tie['tri'] is None)
    missing = judge('x', dict(base=atom(1.), a=None, b=atom(1.)), three)
    r.ok('variant_missing_cannot_resolve', missing['stable'] is False and missing['tri'] is None and missing['result'] is True)
    miss = judge('x', dict(base=None, a=atom(1.), b=atom(1.)), three)
    r.ok('base_missing_is_not_true_or_false', miss['result'] is None and miss['tri'] is None)
    r.ok('resolve_or_short_circuit', resolve((True, None), lambda a, b: a or b) is True)
    r.ok('resolve_and_short_circuit', resolve((False, None), lambda a, b: a and b) is False)
    r.ok('resolve_open_branch', resolve((None, True), lambda a, b: a and b) is None)
    return r


def unit_win_and_grid():
    r = _Report()
    T, F, N = True, False, None
    r.ok('win_one_open_seed_with_four_wins', win_outcomes([T, T, T, T, N], [F, F, F, F, N], T, F) == {(True, False)})
    r.ok('win_two_open_seeds_is_open', {x[0] for x in win_outcomes([T, T, T, N, N], [F, F, F, N, N], T, F)} == {True, False})
    r.ok('win_median_gate_applies', win_outcomes([T]*5, [F]*5, F, F) == {(False, False)})
    r.ok('win_median_open', win_outcomes([T]*5, [F]*5, N, F) == {(True, False), (False, False)})
    r.ok('win_tie_counts_neither', win_outcomes([T, T, T, F, F], [F, F, F, F, F], T, T) == {(False, False)})
    win = {(True, False)}
    lose = {(False, False)}
    both = {(True, False), (False, False)}
    r.ok('grid_four_wins_one_open_passes', {x[0] for x in grid_outcomes([win, win, win, win, both])} == {'通过'})
    r.ok('grid_three_wins_two_open_is_open', len({x[0] for x in grid_outcomes([win, win, win, both, both])}) == 2)
    r.ok('grid_direction_error', {x[0] for x in grid_outcomes([{(False, True)}]*4+[lose])} == {'方向错误'})
    states = possible_group([(True, True), (None, True), (False, False)], None)
    r.ok('group_membership_dp', states == {(1, 1), (2, 2)})
    states = possible_group([(True, None)], None)
    r.ok('group_success_dp', states == {(1, 0), (1, 1)})
    return r


def unit_propagation():
    """Each case changes one or two variant values and checks only the propagation consequence."""
    r = _Report()
    f0, s0 = _final_of()
    expected = {'P-Q1.1': '通过', 'P-Q1.2(a)': '通过', 'P-Q1.2(b)': '通过', 'P-Q1.2(c)': '通过', 'P-Q1.3': '方向错误', 'P-Q1.4': '通过',
                'P-Q2.1': '通过', 'P-Q2.2/slow': '通过', 'P-Q2.2/fast': c.NOT_PASSED, 'P-Q2.3/GRU': '通过', 'P-Q2.3/RNO': '通过',
                'P-Q2.5': '通过', 'S-Q2.1-decay': '通过', 'S2-D2/GRU/U_plus': '通过', 'P-S3.1': '通过', 'P-S3.2': '通过', 'P-S3.3': '覆盖'}
    r.ok('base_categories_constructed', all(f0[k]['category'] == v for k, v in expected.items()),
         seen={k: f0[k]['category'] for k in expected})
    r.ok('no_variant_change_keeps_every_category', all(x['final_category'] == x['category'] for x in f0.values()))

    # P-Q1.1: AND on B2, OR on (B1 drop, B1 e64)
    f, _ = _final_of(lambda b: _set(b, 'M_bhalf', 'MEDIANS', .0001, 'e', model='B1', N=64))
    r.ok('or_both_sides_open_is_precision', f['P-Q1.1']['category'] == '通过' and f['P-Q1.1']['final_category'] == PRECISION,
         final=f['P-Q1.1']['final_category'])

    def b1(b):
        _set(b, 'base', 'MEDIANS', .0005, 'e', model='B1', N=64)
        for v in b:
            _set(b, v, 'MEDIANS', .0005, 'e', model='B1', N=64)
        _set(b, 'T_L3', 'MEDIANS', .0006, 'e', model='B1', N=16)    # drop flips below .2 in this variant only
    f, s = _final_of(b1)
    leaf = next(x for x in s['P-Q1.1']['atomic'] if x['name'] == 'B1 relative drop')
    r.ok('or_true_side_determines', leaf['stable'] is False and f['P-Q1.1']['final_category'] == '通过',
         final=f['P-Q1.1']['final_category'])

    def b2_fail(b):
        for v in b:
            _set(b, v, 'MEDIANS', .01, 'e', model='B2', N=64)     # drop .9: stable False on the AND term
        _set(b, 'T_L3', 'MEDIANS', .05, 'e', model='B1', N=16)
    f, _ = _final_of(b2_fail)
    r.ok('and_false_side_determines', f['P-Q1.1']['final_category'] == '失败', final=f['P-Q1.1']['final_category'])

    # Paired seeds: one flipped seed is absorbed by 4/5; two are not.
    def seed(b, seeds, factor):
        for s in seeds:
            _set(b, 'M_e2refine', 'MEDIANS', factor, 'e', model='e2', N=4, seed=s)
    f, _ = _final_of(lambda b: seed(b, (0,), 10.))
    r.ok('single_seed_open_keeps_verdict', f['P-Q1.2(a)']['final_category'] == '通过', final=f['P-Q1.2(a)']['final_category'])

    def n_open(b):
        for s in range(5):
            _set(b, 'M_e2refine', 'MEDIANS', 10., 'e', model='e2', N=4, seed=s)
    f, s = _final_of(n_open)
    # N=4 unresolved but N*<=64 holds for every outcome at N=4 because N=8..64 win.
    r.ok('crossover_open_N_keeps_sub_a', f['P-Q1.2(a)']['final_category'] == '通过', final=f['P-Q1.2(a)']['final_category'])
    r.ok('crossover_open_N_opens_sub_c', f['P-Q1.2(c)']['final_category'] == PRECISION, final=f['P-Q1.2(c)']['final_category'])

    def all_n(b):
        for n in NS:
            for s in range(5):
                _set(b, 'M_e2refine', 'MEDIANS', 10., 'e', model='e2', N=n, seed=s)
    f, _ = _final_of(all_n)
    r.ok('all_N_open_gives_precision', f['P-Q1.2(a)']['final_category'] == PRECISION)

    # t_fail: unresolved before the first UT (UT=5) vs after it.
    def tf(b, u):
        _set(b, 'M_e2refine', 'ERRORS', .05, 'e', model='e2', N=4, seed=0, axis='UT', value=u)
    f, _ = _final_of(lambda b: tf(b, 5))
    row = next(x for x in f['t_fail']['rows'] if (x['model'], x['N'], x['seed']) == ('e2', 4, 0))
    r.ok('tfail_open_before_first', row['t_fail'] == 200 and row['final_t_fail'] == PRECISION, row=row)
    f, _ = _final_of(lambda b: tf(b, 1000))
    row = next(x for x in f['t_fail']['rows'] if (x['model'], x['N'], x['seed']) == ('e2', 4, 0))
    r.ok('tfail_open_after_first_keeps_value', row['final_t_fail'] == 200, row=row)

    # Rank correlation: a variant with a failed cell cannot resolve; a stable variant keeps the verdict.
    f, _ = _final_of(lambda b: _set(b, 'M_e2refine', 'PQ21', 'x', 'missing_kind', model='e2', N=4, seed=0) or
                     _set(b, 'M_e2refine', 'PQ21', False, 'spectral_valid', model='e2', N=4, seed=0) or
                     _set(b, 'M_e2refine', 'PQ21', 'actual', 'missing_kind', model='e2', N=4, seed=0))
    r.ok('corr_variant_incomplete_is_precision', f['P-Q2.1']['final_category'] == PRECISION, final=f['P-Q2.1']['final_category'])

    # Q2.2: one cell's membership moves out of the base group; the 80% count still holds or not.
    f, _ = _final_of(lambda b: _set(b, 'M_e2refine', 'PQ22', 10.5, 'tau_decay', model='e2', N=4, seed=0) or
                     _set(b, 'M_e2refine', 'PQ22', 'slow', 'group', model='e2', N=4, seed=0))
    r.ok('q22_membership_open_keeps_slow', f['P-Q2.2/slow']['final_category'] == '通过', final=f['P-Q2.2/slow']['final_category'])

    def many(b):
        for row in list(b['M_e2refine']['PQ22']):
            if row['group'] == 'slow':
                row['tau_decay'] = 10.5
    f, _ = _final_of(many)
    r.ok('q22_many_open_is_precision', f['P-Q2.2/slow']['final_category'] == PRECISION, final=f['P-Q2.2/slow']['final_category'])

    # Q2.2 near 80%: one slow cell mathematical in the base.  D8 leaves it out of the group (39 members, 31 wins).
    slow_keys = [(x['model'], x['N'], x['seed']) for x in _BASE_BUNDLE['PQ22'] if x['group'] == 'slow']

    def q22_boundary(b, *, variants):
        for v in b:
            for model, n, s in slow_keys[1:9]:
                _set(b, v, 'ERRORS', .0001, 'e', family='main', model=model, N=n, seed=s, axis='UT', value=1000)
        model, n, s = slow_keys[0]
        for v in variants:
            query = dict(family='main', model=model, N=n, seed=s)
            _set(b, v, 'PQ22', 'undefined', 'group', **query)
            _set(b, v, 'PQ22', False, 'spectral_valid', **query)
            _set(b, v, 'PQ22', None, 'tau_decay', **query)
            for row in b[v]['PQ22']:
                if (row['family'], row['model'], row['N'], row['seed']) == ('main', model, n, s):
                    row['missing_kind'] = 'mathematical'
    f, _ = _final_of(lambda b: q22_boundary(b, variants=tuple(b)))
    r.ok('q22_math_missing_all_variants_keeps_base', f['P-Q2.2/slow']['category'] == c.NOT_PASSED and f['P-Q2.2/slow']['final_category'] == c.NOT_PASSED,
         final=f['P-Q2.2/slow']['final_category'])
    f, _ = _final_of(lambda b: q22_boundary(b, variants=tuple(v for v in b if v != 'T_L3')))
    r.ok('q22_math_missing_variant_classified_opens', f['P-Q2.2/slow']['category'] == c.NOT_PASSED and f['P-Q2.2/slow']['final_category'] == PRECISION,
         final=f['P-Q2.2/slow']['final_category'])

    # Q2.3: GRU counts unaffected; RNO 4/25 flips still >=20 with 6 open is precision.
    def q23(b, k):
        keys = [(n, s) for n in NS for s in range(5)][:k]
        for n, s in keys:
            _set(b, 'M_rno025', 'DT_TAUS', 2., 'tau_0p01', model='RNO', N=n, seed=s)
    f, _ = _final_of(lambda b: q23(b, 5))
    r.ok('q23_open_within_slack_keeps_pass', f['P-Q2.3/RNO']['final_category'] == '通过', final=f['P-Q2.3/RNO']['final_category'])
    f, _ = _final_of(lambda b: q23(b, 6))
    r.ok('q23_open_beyond_slack_is_precision', f['P-Q2.3/RNO']['final_category'] == PRECISION, final=f['P-Q2.3/RNO']['final_category'])

    # Q2.5: a (N,T) needs 4/5; K>=44 of 55.
    def drift(b, cells):
        for n, T in cells:
            for s in range(2):
                _set(b, 'M_rno025', 'DRIFT', .1, 'drift_formal_D', model='RNO', N=n, seed=s, T=T)
    f, _ = _final_of(lambda b: drift(b, [(n, T) for n in NS for T in c.TS][:11]))
    r.ok('q25_open_within_slack_keeps_pass', f['P-Q2.5']['final_category'] == '通过', final=f['P-Q2.5']['final_category'])
    f, _ = _final_of(lambda b: drift(b, [(n, T) for n in NS for T in c.TS][:12]))
    r.ok('q25_open_beyond_slack_is_precision', f['P-Q2.5']['final_category'] == PRECISION, final=f['P-Q2.5']['final_category'])

    def prefix_one(b):
        _set(b, 'M_rno025', 'DRIFT', .1, 'drift_formal_D', model='RNO', N=4, seed=0, T=c.TS[0], prefix='H_el')
    f, _ = _final_of(prefix_one)
    review = f['P-Q2.5']['prefix_review']['prefixes']
    row = next(x for x in review['H_el']['rows'] if (x['N'], x['T'], x['seed']) == (4, c.TS[0], 0))
    r.ok('prefix_review_delta_margin_boolean', math.isclose(row['margin'], .09) and math.isclose(row['delta'], .09) and
         row['boolean_agreement'] is False and row['stable'] is False, row=row)
    r.ok('prefix_review_per_prefix', review['H_el']['unstable'] == 1 and review['H_pl']['unstable'] == 0 and len(review['H_el']['rows']) == 275 and
         review['H_el']['K']['base'] == 55 and review['H_el']['K']['M_rno025'] == 55)
    r.ok('prefix_review_report_only', f['P-Q2.5']['final_category'] == f['P-Q2.5']['category'])

    # Base mathematical missing stays 不可判定, never 精度不足.
    def base_missing(b):
        for v in ('base', 'M_e2refine', 'M_bhalf', 'M_rno025'):    # T_L3 keeps its value: variant has, base lacks
            _set(b, v, 'MEDIANS', None, 'e', model='B2', N=64)
    f, _ = _final_of(base_missing)
    r.ok('base_undecided_stays_undecided', f['P-Q1.1']['category'] == UNDECIDED and f['P-Q1.1']['final_category'] == UNDECIDED,
         final=f['P-Q1.1'])

    # A variant outside the 0.4 table must not move a margin.
    def stray(b):
        _set(b, 'M_e2refine', 'MEDIANS', .11, 'e', model='B1', N=16)
    r.ok('uninvolved_variant_change_stops', _raises(lambda: _final_of(stray), 'F4'))

    # Self-check of the stabilizer against the D8/D9 category.
    real = d9.four_cell_category
    d9.four_cell_category = lambda wins: '人为不同的类别'
    try:
        r.ok('stabilizer_mismatch_stops', _raises(lambda: _final_of(), 'F4'))
    finally:
        d9.four_cell_category = real
    return r


def unit_supp():
    r = _Report()
    f0, _ = _final_of()

    def d2_open(b, seeds):
        for s in seeds:
            for u in (5, 20, 50, 200, 1000):
                _set(b, 'M_e2refine', 'ERRORS', 1., 'e', family='Fx', model='e2', N=4, seed=s, axis='S2axis', value=u)
    f, _ = _final_of(lambda b: d2_open(b, S2_SEEDS))
    r.ok('d2_one_N_open_keeps_grid', f['S2-D2/e2/U_plus']['final_category'] == f0['S2-D2/e2/U_plus']['category'])

    def d2_two(b):
        for n in (4, 8):
            for s in S2_SEEDS:
                for u in (5, 20, 50, 200, 1000):
                    _set(b, 'M_e2refine', 'ERRORS', 1., 'e', family='Fx', model='e2', N=n, seed=s, axis='S2axis', value=u)
    f, _ = _final_of(d2_two)
    r.ok('d2_two_N_open_is_precision', f['S2-D2/e2/U_plus']['final_category'] == PRECISION, final=f['S2-D2/e2/U_plus']['final_category'])

    def d1b(b):
        rows = [x for x in b['M_e2refine']['D1b'] if x['model'] == 'e2' and x['family'] == 'F0' and x['tau_decay'] == 20.]
        rows[0]['tau_decay'] = 11.
    f, _ = _final_of(d1b)
    r.ok('d1b_open_inequality', f0['S2-D1b/slow']['category'] == '符合推导' and f['S2-D1b/slow']['final_category'] == PRECISION,
         final=f['S2-D1b/slow']['final_category'])

    def x3(b):
        rows = b['M_e2refine']['S2X3']
        top = max(x['D'] for x in rows)
        for x in rows:
            x['D'] = top-x['D']
    f, _ = _final_of(x3)
    r.ok('x3_rho_flip_is_precision', f0['S2-X3']['category'] not in (UNDECIDED, PRECISION) and f['S2-X3']['final_category'] == PRECISION,
         base=f0['S2-X3']['category'], final=f['S2-X3']['final_category'])

    def s33(b):
        b['T_L3']['PS33'][0]['t_star_ref'] = 2000.
    f, _ = _final_of(s33)
    r.ok('s33_upper_flip_is_precision', f['P-S3.3']['category'] == '覆盖' and f['P-S3.3']['final_category'] == PRECISION,
         final=f['P-S3.3']['final_category'])

    def s33_zero(b, keep):
        for v in b:
            if v not in keep:
                b[v]['PS33'][0]['t_star_ref'] = 0.
    f, _ = _final_of(lambda b: s33_zero(b, ('T_L3',)))
    r.ok('s33_zero_left_by_a_variant_is_precision', f['P-S3.3']['category'] == '覆盖' and f['P-S3.3']['final_category'] == PRECISION and
         f['P-S3.3']['zero_changes'] == 1, final=f['P-S3.3']['final_category'])
    f, _ = _final_of(lambda b: s33_zero(b, ()))
    r.ok('s33_zero_in_all_variants_stays_covered', f['P-S3.3']['final_category'] == '覆盖' and f['P-S3.3']['zero_changes'] == 0,
         final=f['P-S3.3']['final_category'])

    def d1b_undefined(b, variants):
        for v in variants:
            row = next(x for x in b[v]['D1b'] if (x['family'], x['model'], x['N'], x['seed']) == ('F0', 'GRU', 4, 21))
            row['tau_decay'] = None
    f, _ = _final_of(lambda b: d1b_undefined(b, tuple(b)))
    r.ok('d1b_math_missing_all_variants_keeps_base', f['S2-D1b/slow']['category'] == '符合推导' and f['S2-D1b/slow']['final_category'] == '符合推导',
         final=f['S2-D1b/slow']['final_category'])
    f, _ = _final_of(lambda b: d1b_undefined(b, tuple(v for v in b if v != 'T_L3')))
    # Base leaves the cell out; T_L3 puts it in the slow group with inequalities the base never tested: unresolvable.
    r.ok('d1b_math_missing_variant_defined_opens', f['S2-D1b/slow']['category'] == '符合推导' and
         f['S2-D1b/slow']['final_category'] == PRECISION, final=f['S2-D1b/slow']['final_category'])

    def s33_all(b):
        for v in b:
            b[v]['PS33'][0]['t_star_ref'] = 2000.
    f, _ = _final_of(s33_all)
    r.ok('s33_stable_failure', f['P-S3.3']['final_category'] == '失败')

    def four(b):
        for n in NS:
            for s in S2_SEEDS:
                for u in U3:
                    _set(b, 'M_rno025', 'ERRORS', 1., 'e', family='F0', model='RNO', N=n, seed=s, axis='S2axis', value=u)
    f, _ = _final_of(four)
    r.ok('four_cell_open_when_R0_changes', f['P-S3.2/four_cell']['final_category'] == PRECISION,
         final=f['P-S3.2/four_cell']['final_category'])
    r.ok('s3_2_unaffected_by_R0', f['P-S3.2']['final_category'] == f0['P-S3.2']['category'])
    r.ok('d1a_is_stabilised_not_report_only', f['S2-D1a']['final_category'] == f0['S2-D1a']['category'] == '符合推导' and
         f['S2-D1a']['counts']['comparisons'] > 0 and f['P-Q2.4']['atomic'] == [])
    return r


def unit_d1a():
    """S2-D1a (author 2026-11-11, scheme A): side assembly, prefix failures and the three categories."""
    r = _Report()
    base_rows = copy.deepcopy(_BASE_BUNDLE['D1A_INPUTS'])
    src = next(x for x in base_rows if x['family'] == 'F0' and x['N'] == 4)

    def prefix(family, n, variant, p_hat=.25):
        return dict(family=family, model='B2', N=n, seed=None, variant=variant, status='OK', reason='',
                    p_hat=p_hat, A_hat=[.5]*7, a_hat=[1.]*7, index=0, theta=np.zeros(12), state=[.1]*7)

    truth_row = copy.deepcopy(src)
    truth_row['truth_variant_params'] = {'T_L3': dict(p=.75, A=[.25]*7, a=[2.]*7),
                                         'T_tight': dict(p=.5, A=[.5]*7, a=[1.]*7),
                                         'JOINT': dict(p=.9, A=[.9]*7, a=[3.]*7)}
    for point in truth_row['points']:
        point['truth_variants'] = {'T_L3': dict(epsilon=.01), 'T_tight': dict(epsilon=.02),
                                   'JOINT': dict(epsilon=.03)}

    r.ok('d1a_base_variant_rows_are_unchanged', d1a_variant_rows(base_rows, [], 'base') == base_rows)

    out = d1a_variant_rows([truth_row], [], 'T_L3')
    r.ok('d1a_t_l3_swaps_the_truth_side_only',
         out[0]['p'] == .75 and out[0]['A'] == [.25]*7 and out[0]['a'] == [2.]*7 and
         out[0]['p_hat'] == truth_row['p_hat'] and out[0]['A_hat'] == truth_row['A_hat'] and
         {x['epsilon'] for x in out[0]['points']} == {.01} and
         {x['epsilon_hat'] for x in out[0]['points']} == {0.})

    out = d1a_variant_rows([copy.deepcopy(src)], [prefix('F0', 4, 'M_bhalf')], 'M_bhalf')
    state = dict(theta=np.zeros(12), w=[.1]*7, p=.25)
    r.ok('d1a_m_bhalf_swaps_the_model_side_only',
         out[0]['p'] == src['p'] and out[0]['A'] == src['A'] and out[0]['p_hat'] == .25 and
         out[0]['A_hat'] == [.5]*7 and {x['epsilon'] for x in out[0]['points']} == {0.} and
         all(x['epsilon_hat'] == float(d3.d1a_state.extension(state, x['T'])) for x in out[0]['points']))

    out = d1a_variant_rows([truth_row], [prefix('F0', 4, 'JOINT', p_hat=.6)], 'JOINT')
    r.ok('d1a_joint_swaps_both_sides',
         out[0]['p'] == .9 and out[0]['p_hat'] == .6 and
         {x['epsilon'] for x in out[0]['points']} == {.03} and
         all(x['epsilon_hat'] == float(d3.d1a_state.extension(dict(state, p=.6), x['T']))
             for x in out[0]['points']))

    failed = dict(prefix('F0', 4, 'M_bhalf'), status='failed', reason='nonfinite: injected',
                  p_hat=None, A_hat=None, a_hat=None, index=None)
    r.ok('d1a_failed_prefix_leaves_the_cell_missing',
         d1a_variant_rows([copy.deepcopy(src)], [failed], 'M_bhalf') == [] and
         d1a_variant_rows([copy.deepcopy(src)], [], 'M_bhalf') == [])

    f, _ = _final_of()
    r.ok('d1a_base_holds', f['S2-D1a']['category'] == f['S2-D1a']['final_category'] == '符合推导' and
         f['S2-D1a']['counts']['comparisons'] > 0, final=f['S2-D1a']['final_category'])

    def false_atom(b):
        for v in b:
            row = next(x for x in b[v]['D1A_INPUTS'] if x['family'] == 'F0' and x['N'] == 4)
            row['points'][0]['epsilon_hat'] = 1e6
    f, _ = _final_of(false_atom)
    r.ok('d1a_base_atom_false_is_a_failure',
         f['S2-D1a']['category'] == '理论适用/实现核对失败' and
         f['S2-D1a']['final_category'] == '理论适用/实现核对失败', final=f['S2-D1a']['final_category'])

    def drop_a_point(b):
        row = next(x for x in b['M_bhalf']['D1A_INPUTS'] if x['family'] == 'F0' and x['N'] == 4)
        row['points'].pop(0)
    f, _ = _final_of(drop_a_point)
    r.ok('d1a_variant_missing_point_is_undecided',
         f['S2-D1a']['category'] == '符合推导' and f['S2-D1a']['final_category'] == '不可判定' and
         f['S2-D1a']['counts']['unstable'] > 0, final=f['S2-D1a']['final_category'])

    def infinite_atom(b):
        for v in b:
            row = next(x for x in b[v]['D1A_INPUTS'] if x['family'] == 'F0' and x['N'] == 4)
            row['points'][0]['epsilon_hat'] = math.inf
    f, _ = _final_of(infinite_atom)
    r.ok('d1a_nonfinite_atom_is_undecided_not_f4',
         f['S2-D1a']['category'] == '不可判定' and f['S2-D1a']['final_category'] == '不可判定' and
         f['S2-D1a']['counts']['base_missing'] > 0, final=f['S2-D1a']['final_category'])

    f0, _ = _final_of()
    locked = {pid: dict(category=row['category']) for pid, row in f0.items()}
    r.ok('d1a_compare_with_locked_passes', 'S2-D1a' in locked and compare_with_locked(f0, locked) == [])

    # B2 (author 2026-11-11, decode fix): the locked D1A_INPUTS.json is written through G3.encode
    # and read back through ledger.strict_json, so d1a_variant_rows must decode it; every variant
    # must then assemble and decide exactly as it does on plain floats.
    locked_rows = copy.deepcopy(base_rows)
    coded_locked = ledger.strict_json(json.dumps(G3.encode(locked_rows), allow_nan=False).encode('utf-8'))
    readouts = [prefix(f, n, v) for f in ('F0', 'Fx') for n in (4, 8, 16, 32, 64)
                for v in D1A_PREFIX_VARIANTS]
    plain_rows = {v: d1a_variant_rows(copy.deepcopy(locked_rows), readouts, v) for v in VARIANTS}
    coded_rows = {v: d1a_variant_rows(copy.deepcopy(coded_locked), readouts, v) for v in VARIANTS}
    r.ok('d1a_coded_locked_rows_assemble_like_plain_rows',
         all(json.dumps(G3.encode(coded_rows[v]), sort_keys=True)
             == json.dumps(G3.encode(plain_rows[v]), sort_keys=True) for v in VARIANTS),
         readouts=len(readouts))

    def inject(rows):
        def edit(bundles):
            for v in bundles:
                bundles[v]['D1A_INPUTS'] = copy.deepcopy(rows[v])
        return edit

    plain_final, plain_stability = _final_of(inject(plain_rows), VARIANTS)
    coded_final, coded_stability = _final_of(inject(coded_rows), VARIANTS)
    r.ok('d1a_coded_rows_give_the_same_decision_and_margins',
         all(json.dumps(G3.encode(here), sort_keys=True)
             == json.dumps(G3.encode(there), sort_keys=True)
             for here, there in ((plain_final['S2-D1a'], coded_final['S2-D1a']),
                                 (plain_stability['S2-D1a'], coded_stability['S2-D1a']))),
         coded=coded_final['S2-D1a']['final_category'])
    locked_categories = {pid: dict(category=row['category']) for pid, row in plain_final.items()}
    r.ok('d1a_coded_rows_compare_with_locked', compare_with_locked(coded_final, locked_categories) == [])

    # S1 (author 2026-11-11): a failure inside the bundle assembly keeps the 30 prefix readouts.
    class Boom(RuntimeError):
        pass

    def failing():
        raise Boom('bundle assembly failed')

    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder)/'STEP4'
        target.mkdir()
        caught = None
        try:
            step4_bundles_saved(target, dict(d1a=readouts), failing)
        except BaseException as error:
            caught = error
        saved = ledger.strict_json((target/'D1A_VARIANTS.json').read_bytes())
    r.ok('step4_bundle_failure_keeps_the_thirty_prefix_rows',
         type(caught) is Boom and saved.get('schema') == 'OPENING_D1A_VARIANTS_V1'
         and saved.get('prefix_tasks') == 30 and len(saved.get('prefix') or []) == 30
         and saved.get('rows') == {} and saved.get('variants') == [], raised=type(caught).__name__)
    source = Path(__file__).read_bytes().decode('utf-8')
    body = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == 'run_step4_stage')
    segment = ast.get_source_segment(source, body) or ''
    r.ok('step4_bundles_runs_through_the_save_window',
         segment.count('step4_bundles(') == 1 and 'lambda: step4_bundles(' in segment
         and 'step4_bundles_saved(' in segment)
    return r


def unit_dispatch():
    r = _Report()
    reader = d2.TestReader(stage='SMOKE')
    specs = GD.registry()
    lock = list(reader.catalog.tests.values())
    paths = step4_paths(lock, specs)
    tasks = plan_step4(paths)
    counts = plan_counts(tasks)
    drift_rows = 25*22
    r.ok('paths_22_1_5_4', (len(paths['main']), len(paths['S1']), len(paths['S2']), len(paths['U3'])) == (22, 1, 5, 4))
    r.ok('truth_paths_28', len({e['relative_path'] for k in ('main', 'S1', 'S2') for e in paths[k]}) == 28)
    r.ok('count_rno_1375', counts['RNO']+drift_rows == 1375, seen=counts['RNO']+drift_rows)
    r.ok('count_e2_2475', counts['e2'] == 2475, seen=counts['e2'])
    r.ok('count_b_1020', counts['B'] == 1020, seen=counts['B'])
    r.ok('count_d3_400_before_failed_cell', counts['D3'] == 400, seen=counts['D3'])
    r.ok('rno_joint_not_recomputed', not any(t['variant'] == 'JOINT' and t['kind'] == 'forward' and t['cell'][1] in ('RNO', 'D3') for t in tasks))
    r.ok('d1a_prefix_tasks_are_tail', [t['kind'] for t in tasks[-30:]] == ['d1a_prefix']*30 and tasks[-31]['kind'] == 'drift')

    class Clock:
        now = 0.

        def __call__(self):
            return self.now

    def fake(limit_after):
        clock = Clock()
        gate = Gate(clock=clock)

        def forward(cell, variant, entries, folder, **kw):
            clock.now += limit_after
            return [dict(model=cell['model'], variant=variant, status='OK')]

        def load(family, model, n, seed, inputs, **kw):
            return dict(model=model, family=family, N=n, seed=seed, status='OK')
        return clock, gate, forward, load
    small = [dict(kind='forward', variant='M_rno025', cell=('main', 'RNO', 4, s), entries=[]) for s in range(3)]
    limit = 540000000.
    r.ok('f9_limit_is_exact_540000000', Gate(clock=lambda: 0.).limit_seconds == 540000000. and STEP4_LIMIT_SECONDS == 540000000.)
    probe = Gate(clock=lambda: 540000000.)
    probe.started = 0.
    below = Gate(clock=lambda: 540000000.)
    below.started = 0.
    below.limit_seconds = math.nextafter(540000000., 0.)
    r.ok('f9_spent_exactly_540000000_dispatches', probe.may_dispatch())
    r.ok('f9_limit_one_float_below_refuses', not below.may_dispatch())
    _, gate, forward, load = fake(limit)
    out = dispatch(small, None, specs=None, scope=None, modules=None, inputs=None, gate=gate, load=load, forward=forward)
    r.ok('f9_equal_limit_still_dispatches', len(out['rows']) == 2 and out['not_dispatched'] == 1, seen=len(out['rows']))
    _, gate, forward, load = fake(limit+1.)
    out = dispatch(small, None, specs=None, scope=None, modules=None, inputs=None, gate=gate, load=load, forward=forward)
    r.ok('f9_over_limit_stops_next', len(out['rows']) == 1 and out['not_dispatched'] == 2, seen=len(out['rows']))

    clock, gate, forward, load = fake(limit+1.)
    tail = small[:1]+[dict(kind='d1a_prefix', variant='M_bhalf', cell=('F0', 'B2', 4, None), entries=None)]
    seen = []
    out = dispatch(tail, None, specs=None, scope=None, modules=None, inputs=None, gate=gate, load=load, forward=forward,
                   d1a=lambda t: seen.append(t))
    r.ok('f9_checked_before_tail_task', seen == [] and out['not_dispatched'] == 1)
    clock, gate, forward, load = fake(limit+1.)
    tail = small[:1]+[dict(kind='drift', variant='M_rno025', cell=None, entries=None)]
    called = []

    def drift(cells, variant, **kw):
        called.append(1)
        return [], 0
    out = dispatch(tail, None, specs=None, scope=None, modules=None, inputs=None, gate=gate, load=load, forward=forward, drift=drift)
    r.ok('f9_checked_before_drift_task', called == [] and out['not_dispatched'] == 1)

    def drift_partial(cells, variant, **kw):
        return [dict(x=1)], 7
    clock, gate, forward, load = fake(1.)
    out = dispatch(tail, None, specs=None, scope=None, modules=None, inputs=None, gate=gate, load=load, forward=forward, drift=drift_partial)
    r.ok('drift_partial_reports_not_dispatched', out['not_dispatched'] == 7 and out['drift'] == [dict(x=1)])
    d1a_task = dict(kind='d1a_prefix', variant='M_bhalf', cell=('F0', 'B2', 4, None), entries=None)
    def stub_row(family, n, variant, status='OK'):
        return dict(family=family, model='B2', N=n, seed=None, path_key='S2/axis/11', variant=variant,
                    status=status, reason='', p=.5, A=[.5]*7, a=[1.]*7, index=0,
                    theta=np.zeros(12), state=[.1]*7)

    r.ok('d1a_ready_never_refuses_before_open', D1A_READY and require_d1a(small, None, 'F1') is None and
         require_d1a([d1a_task], None, 'F1') is None)
    loaded = d1a_prefix_hook(None, None, cell_loader=lambda f, n, v: stub_row(f, n, v))(d1a_task)
    r.ok('d1a_prefix_hook_records_the_readout', loaded['status'] == 'OK' and
         loaded['failure_status'] is None and loaded['p_hat'] == .5 and
         loaded['A_hat'] == [.5]*7 and loaded['variant'] == 'M_bhalf', row=loaded)

    def nonfinite(family, n, variant):
        raise G3.G3Failure('nonfinite', 'injected')
    r.ok('d1a_prefix_nonfinite_is_a_recorded_failure',
         d1a_prefix_hook(None, None, cell_loader=nonfinite)(d1a_task)['status'] == 'failed')

    def software(family, n, variant):
        raise G3.G3Failure('software_failure', 'injected')
    r.ok('d1a_prefix_software_failure_is_f4',
         _raises(lambda: d1a_prefix_hook(None, None, cell_loader=software)(d1a_task), 'F4'))

    def truncated(family, n, variant):
        raise G3.G3Failure('budget_truncation', 'injected')
    cut = d1a_prefix_hook(None, None, cell_loader=truncated)(d1a_task)
    r.ok('d1a_prefix_budget_truncation_is_a_recorded_failure',
         cut['status'] == 'failed' and cut['failure_status'] == 'budget_truncated' and
         cut['reason'].startswith('budget_truncated: '), row=cut)

    def overflow(family, n, variant):
        raise ValueError('math range overflow')
    over = d1a_prefix_hook(None, None, cell_loader=overflow)(d1a_task)
    r.ok('d1a_prefix_value_error_overflow_is_nonfinite',
         over['status'] == 'failed' and over['failure_status'] == 'nonfinite', row=over)

    def bad_shape(family, n, variant):
        raise ValueError('bad shape')
    r.ok('d1a_prefix_value_error_bad_shape_is_f4',
         _raises(lambda: d1a_prefix_hook(None, None, cell_loader=bad_shape)(d1a_task), 'F4'))

    def readout_f4(family, n, variant):
        raise G3.G3Failure('F4', 'readout copy check failed')
    r.ok('d1a_prefix_readout_f4_is_f4',
         _raises(lambda: d1a_prefix_hook(None, None, cell_loader=readout_f4)(d1a_task), 'F4'))

    def loading(limit_after):
        clock, gate, forward, _ = fake(1.)

        def load(family, model, n, seed, inputs, **kw):
            clock.now += limit_after
            loads.append((n, seed))
            return dict(model=model, family=family, N=n, seed=seed, status='OK')
        return gate, forward, load
    loads = []
    gate, forward, load = loading(limit+1.)
    called.clear()
    out = dispatch(small[:0]+[tail[1]], None, specs=None, scope=None, modules=None, inputs=None, gate=gate, load=load, forward=forward, drift=drift)
    r.ok('f9_checked_between_drift_loads', len(loads) == 1 and called == [] and out['not_dispatched'] == 1, loads=len(loads))

    class Scope:
        mode = 'smoke'

    def stopped_run(folder, tasks, **hooks):
        category = None
        try:
            _, gate, forward, load = fake(1.)
            run_step4(folder, tasks, specs=None, scope=Scope, modules=None, inputs=None, gate=gate, load=load, forward=forward, **hooks)
        except OpeningFailure as exc:
            category = exc.category
        files = {name.name for name in Path(folder).iterdir()}
        return category, files
    import tempfile
    stub = d1a_prefix_hook(None, None, cell_loader=lambda f, n, v: stub_row(f, n, v))
    with tempfile.TemporaryDirectory() as folder:
        category, files = stopped_run(folder, small[:1]+[d1a_task], d1a=stub)
        r.ok('step4_uses_the_given_d1a_hook', category is None and 'PRED_INDEX_STEP4.json' in files,
             category=category, files=sorted(files))

    calls = []

    def second_fails(task):
        family, _model, n, _seed = task['cell']
        calls.append(task['variant'])
        if len(calls) == 2:
            raise OpeningFailure('F4', 'injected', task=task['cell'])
        return stub_row(family, n, task['variant'])
    with tempfile.TemporaryDirectory() as folder:
        later = dict(d1a_task, cell=('Fx', 'B2', 4, None))
        category, files = stopped_run(folder, small[:1]+[d1a_task, later], d1a=second_fails)
        kept = json.loads((Path(folder)/'PRED_INDEX_STEP4_PARTIAL.json').read_text(encoding='utf-8'))['rows']
        detail = json.loads((Path(folder)/'DISPATCH_PARTIAL.json').read_text(encoding='utf-8'))
        payload = json.loads((Path(folder)/'D1A_VARIANTS.json').read_text(encoding='utf-8'))
        r.ok('midrun_failure_keeps_completed_rows', category == 'F4' and len(kept) == 1 and
             detail['not_dispatched'] == 1 and detail['failure']['message'] == 'injected', category=category)
        r.ok('d1a_prefix_rows_saved_on_stop', detail['d1a_prefix'] == 1 and
             payload['schema'] == 'OPENING_D1A_VARIANTS_V1' and
             [x['variant'] for x in payload['prefix']] == ['M_bhalf'], payload=payload['prefix'])

    base = [dict(family='main', model='RNO', N=4, seed=0, variant='M_rno025', path_key='p', file='a', status='OK')]
    joined = joint_rows(base)
    r.ok('joint_reuses_rno025_files', len(joined) == 1 and joined[0]['variant'] == 'JOINT' and joined[0]['file'] == 'a')
    r.ok('joint_options_identical', d3._OPTIONS['RNO']['JOINT'] == d3._OPTIONS['RNO']['M_rno025'] and
         d3._OPTIONS['D3']['JOINT'] == d3._OPTIONS['D3']['M_d3_0125'])
    allowed = decision_keys(paths)
    relab = [dict(family='main', model='GRU', N=4, seed=0, variant='base', path_key=paths['main'][0]['path_key'], status='OK')]
    r.ok('truth_variant_relabels_base', relabelled(relab, 'T_L3', allowed)[0]['variant'] == 'T_L3')
    relab2 = [dict(relab[0], model='RNO')]
    r.ok('rno_joint_not_relabelled', relabelled(relab2, 'JOINT', allowed) == [])
    rows = [dict(family='main', model='RNO', N=4, seed=0, path_key='p', variant='base', e=1., status='OK', file='x_base.npz')]
    r.ok('recomputed_set', recomputed_models('M_rno025') == {'RNO'} and recomputed_models('T_L3') is None and
         recomputed_models('M_bhalf') == {'B1', 'B2', 'B3'})
    # Suggestion 2 (Astra 2026-11-10): a recomputed model whose index row is missing must not fall back to base rows.
    base_rows = [dict(family='main', model=m, N=4, seed=0, path_key='p', variant='base', e=1., status='OK', file='x_base.npz')
                 for m in ('RNO', 'GRU')]
    allowed_p = {('main', 'RNO', 'p'), ('main', 'GRU', 'p')}
    real_build, real_medians = d4.build_errors, d4.build_medians
    d4.build_errors = lambda index_rows, truth, **kw: ([dict(r, e=.5) for r in index_rows], {})
    d4.build_medians = lambda table_rows, variant: []
    try:
        rno_index = [dict(base_rows[0], variant='M_rno025', file='x_M_rno025.npz')]
        missing = _raises(lambda: variant_errors('M_rno025', [], base_rows, allowed_p, None, folders={}, index_sha='s'), 'F4')
        table, counts, _, _ = variant_errors('M_rno025', rno_index, base_rows, allowed_p, None, folders={}, index_sha='s')
    finally:
        d4.build_errors, d4.build_medians = real_build, real_medians
    r.ok('recomputed_model_missing_index_row_is_f4', missing)
    r.ok('non_recomputed_model_still_reused', counts['reused_rows'] == 1 and
         {(x['model'], x.get('reused_from')) for x in table} == {('RNO', None), ('GRU', 'base')})
    # DT_TAUS builder: failed row, absent unit, undefined tau, normal row.
    unit = lambda model, n, status, a, b: dict(model=model, N=n, seed=0, taus={'0.01': dict(status=status, tau_slow=a, tau_decay=a),
                                                                               '0.5': dict(status=status, tau_slow=b, tau_decay=b)})
    rows = dt_taus_rows(dict(units=[unit('GRU', 4, 'OK', 3., 1.), unit('RNO', 4, '实现失败', '不可定义', '不可定义'),
                                    unit('RNO', 8, 'OK', '不可定义', 1.), unit('e2', 4, 'OK', 1., 1.)], absent=[dict(model='GRU', N=8)]))
    r.ok('dt_taus_rows', [x['model'] for x in rows] == ['GRU', 'RNO', 'RNO'] and rows[0]['spectral_valid'] is True and
         rows[1]['missing_kind'] == 'actual' and rows[1]['spectral_valid'] is False and rows[2]['missing_kind'] == 'mathematical')
    r.ok('dt_taus_consumed_by_d8', d8.q23_tau_state(rows[0])['state'] == 'valid' and d8.q23_tau_state(rows[1])['state'] == 'actual_failure'
         and d8.q23_tau_state(rows[2])['state'] == 'mathematical')
    r.ok('dt_taus_contradiction_is_f4', _raises(lambda: dt_taus_rows(dict(units=[unit('GRU', 4, '求谱失败', 2., 1.)])), 'F4'))
    split = lambda s1, a, s2, b: dict(model='GRU', N=4, seed=0, taus={'0.01': dict(status=s1, tau_slow=a), '0.5': dict(status=s2, tau_slow=b)})
    one = dt_taus_rows(dict(units=[split('OK', 3., '求谱失败', '不可定义')]))[0]
    r.ok('dt_taus_one_label_failed_is_f5_row', one['missing_kind'] == 'failure' and one['spectral_valid'] is False and d8.q23_tau_state(one)['state'] == 'actual_failure', row=one)
    r.ok('dt_taus_failed_label_with_finite_tau_is_f4', _raises(lambda: dt_taus_rows(dict(units=[split('OK', 3., '求谱失败', 1.)])), 'F4'))

    def table(models):
        units = [dict(model=m, N=n, seed=0, taus={'0.01': dict(status='OK', tau_slow=v), '0.5': dict(status='OK', tau_slow=1.)})
                 for m, n, v in models]
        return dict(main=dict(payload=dict(units=units), units={(m, n, 0): dict(status='OK') for m, n, _ in models}, ignored_d3_units=0))
    tables = dict(base=table([('GRU', 4, 3.), ('RNO', 4, 1.), ('RNO', 8, 1.), ('e2', 4, 1.)]), M_rno025=table([('RNO', 4, 7.)]),
                  M_e2refine=table([('e2', 4, 1.)]), M_e2tight=table([('e2', 4, 1.)]), JOINT=table([('e2', 4, 1.)]))
    tau = lambda rows: {(x['model'], x['N']): x['tau_0p01'] for x in rows}
    r.ok('variant_dt_taus_recomputed_model_from_own_table', tau(variant_dt_taus_rows(tables, 'M_rno025')) == {('GRU', 4): 3., ('RNO', 4): 7.})
    r.ok('variant_dt_taus_missing_recomputed_row_not_base', ('RNO', 8) not in tau(variant_dt_taus_rows(tables, 'M_rno025')))
    r.ok('variant_dt_taus_joint_rno_is_rno025', tau(variant_dt_taus_rows(tables, 'JOINT'))[('RNO', 4)] == 7.)
    r.ok('variant_dt_taus_truth_variant_uses_base', tau(variant_dt_taus_rows(tables, 'T_L3')) == {('GRU', 4): 3., ('RNO', 4): 1., ('RNO', 8): 1.})
    r.ok('scope_refuses_test_path', _raises(lambda: d3.Scope('smoke', tests=reader.catalog.tests, whitelist=reader.catalog.whitelist)
                                            .admit('M1/main/ID/00'), 'F10'))

    cached = []

    class Inner:
        def output(self, relative, family, variant='base'):
            cached.append((relative, variant))
            return dict(t=1, y=2, sha256='s')
    truth = CachedTruth(Inner())
    truth.output('a', 'f', 'T_L3')
    truth.output('a', 'f', 'T_L3')
    truth.output('a', 'f', 'base')
    r.ok('truth_cache_one_read_per_key', cached == [('a', 'T_L3'), ('a', 'base')])
    return r


def unit_real_permutation():
    """One end-to-end base pass through the real permutation table and the file writers."""
    r = _Report()
    import tempfile
    full = dict(main=c.permutations('main'), S1=c.permutations('S1'))
    with tempfile.TemporaryDirectory() as folder:
        bundles = {v: copy.deepcopy(_BASE_BUNDLE) for v in ('base', 'T_L3')}
        final, _ = finalize(folder, bundles, ('base', 'T_L3'), full=full)
        written = {name: json.loads((Path(folder)/name).read_text(encoding='utf-8')) for name in ('STABILITY.json', 'FINAL.json')}
    rows = {x['prediction_id']: x for x in final}
    r.ok('real_table_keeps_verdict', rows['P-Q2.1']['category'] == '通过' and rows['P-Q2.1']['final_category'] == '通过')
    row = next(x for x in written['STABILITY.json']['rows'] if x['prediction_id'] == 'P-Q1.1')
    atom = next(x for x in row['atomic'] if x['name'] == 'B1 e64')
    r.ok('stability_row_fields', {'value', 'threshold', 'margin', 'relation', 'result', 'delta', 'delta_within_limit',
                                  'boolean_agreement', 'per_variant'} <= set(atom) and row['variant_category'] == {'T_L3': '通过'})
    r.ok('final_row_fields', {'prediction_id', 'source', 'category', 'final_category', 'atomic', 'counts'} <= set(written['FINAL.json']['rows'][0]))
    b = {v: copy.deepcopy(_BASE_BUNDLE) for v in ('base', 'T_L3')}
    _set(b, 'T_L3', 'PQ21', False, 'spectral_valid', model='GRU', N=4, seed=0)   # no source flag: D8 rejects
    with tempfile.TemporaryDirectory() as folder:
        real, d8.c.permutation_stats = d8.c.permutation_stats, _fake_permutation_stats
        try:
            stopped = _raises(lambda: finalize(folder, b, ('base', 'T_L3'), full=FAKE_FULL), 'F4')
        finally:
            d8.c.permutation_stats = real
        r.ok('implementation_stop_saved_then_f4', stopped and (Path(folder)/'STABILITY_STOP.json').is_file())
    b = {v: copy.deepcopy(_BASE_BUNDLE) for v in ('base', 'T_L3')}
    with tempfile.TemporaryDirectory() as folder:
        real, d8.c.permutation_stats = d8.c.permutation_stats, _fake_permutation_stats
        try:
            stopped = _raises(lambda: finalize(folder, b, ('base', 'T_L3'), full=FAKE_FULL,
                                               locked={'P-Q1.1': dict(category='失败')}), 'F4')
        finally:
            d8.c.permutation_stats = real
        r.ok('locked_base_difference_stops', stopped)
    b = {v: copy.deepcopy(_BASE_BUNDLE) for v in ('base', 'M_e2refine')}
    _set(b, 'M_e2refine', 'MEDIANS', .11, 'e', model='B1', N=16)      # outside the 0.4 table: F4 inside stabilize
    with tempfile.TemporaryDirectory() as folder:
        real, d8.c.permutation_stats = d8.c.permutation_stats, _fake_permutation_stats
        try:
            stopped = _raises(lambda: finalize(folder, b, ('base', 'M_e2refine'), full=FAKE_FULL), 'F4')
        finally:
            d8.c.permutation_stats = real
        saved = (Path(folder)/'STABILITY_STOP.json')
        r.ok('stabilizer_f4_saved_then_raised', stopped and saved.is_file() and
             json.loads(saved.read_text(encoding='utf-8'))['failure']['category'] == 'F4')
    b = {v: copy.deepcopy(_BASE_BUNDLE) for v in ('base', 'T_L3')}
    with tempfile.TemporaryDirectory() as folder:
        real, d8.c.permutation_stats = d8.c.permutation_stats, _fake_permutation_stats
        try:
            def broken(bundle, variant, full):
                raise OpeningFailure('F4', 'decide failed', variant=variant)
            keep, globals()['decide_variant'] = decide_variant, broken
            try:
                stopped = _raises(lambda: finalize(folder, b, ('base', 'T_L3'), full=FAKE_FULL), 'F4')
            finally:
                globals()['decide_variant'] = keep
        finally:
            d8.c.permutation_stats = real
        r.ok('decide_failure_saved_then_raised', stopped and (Path(folder)/'STABILITY_STOP.json').is_file())
    for label, error in (('implementation_stop', lambda: d8.c.require(False, 'injected self-check', variant='T_L3')),
                         ('key_error', lambda: {}['missing'])):
        with tempfile.TemporaryDirectory() as folder:
            real, d8.c.permutation_stats = d8.c.permutation_stats, _fake_permutation_stats
            caught = None
            try:
                def broken(bundle, variant, full):
                    error()
                keep, globals()['decide_variant'] = decide_variant, broken
                try:
                    finalize(folder, b, ('base', 'T_L3'), full=FAKE_FULL)
                except Exception as exc:
                    caught = exc
                finally:
                    globals()['decide_variant'] = keep
            finally:
                d8.c.permutation_stats = real
            saved = Path(folder)/'STABILITY_STOP.json'
            record = json.loads(saved.read_text(encoding='utf-8'))['failure'] if saved.is_file() else {}
            original = 'ImplementationStop' if label == 'implementation_stop' else 'KeyError'
            r.ok('unclassified_%s_is_f4_saved_then_raised' % label,
                 isinstance(caught, OpeningFailure) and caught.category == 'F4' and type(caught.__cause__).__name__ == original and
                 record.get('category') == 'F4' and record.get('original_type') == original and original in record.get('traceback', ''),
                 record=record)
    # Narrow re-review MUST_FIX 1: the real --formal entry, with a non-OpeningFailure and an F9 injected inside it.
    import contextlib
    import io as _io

    def formal_with(error, runs=None):
        def broken(*a, **k):
            raise error
        global FORMAL_RUNS
        keep, ledger.card_seals = ledger.card_seals, broken
        keep_runs, stream = FORMAL_RUNS, _io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            FORMAL_RUNS = Path(folder) if runs is None else runs(Path(folder))
            try:
                with contextlib.redirect_stderr(stream):
                    code = main(['--formal', '--run-dir', str(Path(folder)/'run'),
                                 '--ledger', str(Path(folder)/'L.jsonl'),
                                 '--record', str(Path(folder)/'R.json')])
            finally:
                ledger.card_seals, FORMAL_RUNS = keep, keep_runs
            lines = [l for l in stream.getvalue().splitlines() if l.startswith('FORMAL_STOP_RECORD ')]
            record = json.loads(lines[0][len('FORMAL_STOP_RECORD '):]) if len(lines) == 1 else {}
            stops = sorted(Path(folder).glob('*_D10_FORMAL_STOP/FORMAL_STOP.json'))
            saved = json.loads(stops[0].read_text(encoding='utf-8')) if len(stops) == 1 else None
        return code, record, saved
    code, record, saved = formal_with(OSError('injected disk error'))
    r.ok('formal_stop_folder_and_json_written', saved is not None and saved == record and
         record.get('stop_folder', '').endswith('_D10_FORMAL_STOP'), record=record)
    r.ok('formal_entry_unclassified_is_f4_recorded', code == 2 and record.get('category') == 'F4' and
         record.get('original_type') == 'OSError' and 'injected disk error' in record.get('traceback', '') and
         'direct cause' in record.get('traceback', ''), record=record)
    code, record, saved = formal_with(OpeningFailure('F9', 'injected F9'))
    r.ok('formal_entry_f9_keeps_category', code == 2 and record.get('category') == 'F9' and (saved or {}).get('category') == 'F9',
         record=record)
    code, record, saved = formal_with(OSError('x'), runs=lambda tmp: tmp/'missing'/'runs')
    r.ok('formal_stop_folder_failure_falls_back_to_stderr', code == 2 and saved is None and record.get('category') == 'F4' and
         record.get('stop_folder') is None and 'FileNotFoundError' in record.get('stop_folder_not_created', ''), record=record)
    r.ok('opening_failure_keeps_category', as_opening_failure(OpeningFailure('F9', 'x')).category == 'F9' and
         failure_record(OpeningFailure('F5', 'x'))['category'] == 'F5')
    with tempfile.TemporaryDirectory() as folder:
        real, d8.c.permutation_stats = d8.c.permutation_stats, _fake_permutation_stats
        try:
            bundles = {v: copy.deepcopy(_BASE_BUNDLE) for v in ('base', 'T_L3')}
            finalize(folder, bundles, ('base', 'T_L3'), full=FAKE_FULL, e2_refine_output_diff=[dict(path_key='p', value=1e-6)])
        finally:
            d8.c.permutation_stats = real
        table = json.loads((Path(folder)/'STABILITY.json').read_text(encoding='utf-8'))
        other = json.loads((Path(folder)/'FINAL.json').read_text(encoding='utf-8'))
        r.ok('e2_refine_diff_written_to_stability_only', table['e2_refine_output_diff'][0]['path_key'] == 'p' and 'e2_refine_output_diff' not in other)
    return r


def unit_encoded_tables():
    """Model-side variants must retain base e values through the formal table reader."""
    from unittest import mock
    r = _Report()
    base = [dict(family='main', model=m, N=4, seed=0, axis='ID', value=i,
                 path_key='p%d' % i, variant='base', status='OK', e=e,
                 file='x_base.npz')
            for m in ('GRU', 'RNO', 'e2', 'B1', 'B2', 'B3', 'D3')
            for i, e in enumerate((.1, .3, 'undefined'))]
    plain = {'ERRORS.json': dict(rows=base),
             'MEDIANS.json': dict(rows=d4.build_medians(base, variant='base')),
             'DRIFT.json': dict(rows=[dict(drift=.125)]),
             'PRED_INDEX.json': dict(rows=[dict(base[0], cpu_seconds=.25)]),
             'MASKS.json': dict(schema='OPENING_MASKS_V1', variants=dict(base=dict(t_star=.5))),
             'D1A_INPUTS.json': dict(rows=[dict(p=.5, A=[.1])]),
             'DECISIONS_MAIN.json': dict(decisions=[dict(prediction_id='p', category='kept')]),
             'DECISIONS_SUPPL.json': dict(decisions=[]),
             'TSTAR_REF.json': dict(value=.5, hex='metadata', unit='s')}
    with tempfile.TemporaryDirectory() as folder:
        by_role = {}
        for role, payload in plain.items():
            path = Path(folder)/role
            path.write_bytes(json.dumps(G3.encode(payload), allow_nan=False).encode('utf-8'))
            by_role[role] = dict(path=str(path))
        coded = load_stage_tables(by_role)
    r.ok('encoded_base_tables_all_fields_equal', coded == plain and decode(coded) == coded)
    r.ok('encoded_locked_categories_equal', locked_categories(coded) == locked_categories(plain) and
         compare_with_locked({'p': dict(category='kept')}, locked_categories(coded)) == [])
    allowed = {(x['family'], x['model'], x['path_key']) for x in base}
    def built(index_rows, truth, **kw):
        return [dict(row, e=.2 if isinstance(row['e'], float) else row['e']) for row in index_rows], {}
    with mock.patch.object(d4, 'build_errors', built):
        for variant in NON_BASE:
            keep = recomputed_models(variant)
            if keep is None:
                continue
            index = [dict(row, variant=variant) for row in base if row['model'] in keep]
            results = [variant_errors(variant, index, _rows(tables['ERRORS.json']), allowed,
                                      None, folders={}, index_sha='constructed')
                       for tables in (plain, coded)]
            a, b = results
            r.ok('encoded_medians_'+variant, a == b and a[1]['reused_rows'] > 0 and
                 [x['missing_count'] for x in a[2]] == [1]*7)
    return r


def constructed_drift_bundles(tables, drift_rows):
    """Constructed B4 fixture: keep real bundle assembly; unrelated error/spectrum/D1a work is stubbed."""
    from unittest import mock
    masks = dict(variants={v: {k: [] for k in ('PQ21', 'PQ22', 'S1', 'S2X3', 'D1b', 'PS33')}
                           for v in VARIANTS})
    with mock.patch(__name__+'.variant_index', return_value=[]), \
         mock.patch(__name__+'.variant_errors', return_value=([], {}, [], None)), \
         mock.patch(__name__+'.d1a_variant_rows', return_value=[]), \
         mock.patch(__name__+'.dt_taus_rows', return_value=[]), \
         mock.patch(__name__+'.variant_dt_taus_rows', return_value=[]):
        return step4_bundles(tables, {'base': {'main': {'payload': {}}}}, computed=[],
                             base_index=[], base_errors=[], masks=masks, truth=None,
                             folders={}, index_sha='constructed', drift_rows=drift_rows, d1a_rows=[])[0]


def unit_step4_drift():
    r = _Report()
    base = copy.deepcopy(_BASE_BUNDLE['DRIFT'])
    # drift_row writes no variant field, for either the base or the RNO-only recomputation.
    changed = [dict(row, drift_formal_D=.005) for row in base if row['model'] == 'RNO']
    bundles = constructed_drift_bundles({'DRIFT.json': dict(rows=base), 'MEDIANS.json': dict(rows=[])}, changed)
    for variant in ('M_rno025', 'JOINT'):
        rows = bundles[variant]['DRIFT']
        t = d8.c.Tables(retag(bundles[variant], variant), variant)
        decision = d8.decide_q25(t)
        r.ok('RNO-only drift preserves and finds base GRU '+variant,
             [row for row in rows if row['model'] == 'GRU'] == [row for row in base if row['model'] == 'GRU']
             and all(t.one('DRIFT', **{k: row[k] for k in ('model', 'N', 'seed', 'prefix', 'T')})['drift_formal_D']
                     == row['drift_formal_D'] for row in base if row['model'] == 'GRU')
             and decision['category'] == '通过' and not decision['missing'])
    r.ok('base drift rows remain unchanged', bundles['base']['DRIFT'] == base
         and all('variant' not in row for row in base+changed))
    return r


def unit_a4_threads():
    """A4 1.1/1.4: the threaded B unit equals forward_cell (rows bar cpu_seconds, npz bytes), raises the
    first failure in path order, and leaves other models to forward_cell."""
    from unittest import mock
    r = _Report()

    class S:
        def admit(self, relative):
            need(not relative.startswith('bad'), 'admit', 'F10')

    def fake_path(cell, card, variant, modules, inputs, tables=None):
        k = card['k']
        time.sleep(.002*((7*k) % 5))
        if k == 99:
            raise ValueError('path 99')
        if k == 98:
            raise KeyError('path 98')
        y = np.linspace(0., 1., 5)*(k+1)
        return (y, 'OK', '', .5) if k % 4 else (None, 'nonfinite', 'non-finite model output', .5)

    def entries(keys):
        return [dict(path_key='p%02d' % k, relative_path='r%02d' % k, axis='ID', value=k) for k in keys]

    specs = {'r%02d' % k: k for k in range(100)}
    cell = dict(family='main', model='B1', N=4, seed=None, start=0, valid_starts=1, status='OK', reason='')
    kw = dict(specs=specs, scope=S(), modules=None, inputs=None)
    strip = lambda rows: [{k: v for k, v in x.items() if k != 'cpu_seconds'} for x in rows]
    with tempfile.TemporaryDirectory() as tmp,             mock.patch.object(d3, 'forward_path', fake_path),             mock.patch.object(d3, 'card_input', lambda k: dict(k=k, t=np.arange(5.)*k)),             mock.patch.object(d3, 'kernel_options', lambda *a: None):
        tmp = Path(tmp)
        for name in ('s', 't', 'u', 'v', 'w', 'x'):
            (tmp/name).mkdir()
        keys = list(range(30))
        a = d3.forward_cell(cell, 'M_bhalf', entries(keys), tmp/'s', **kw)
        b = forward_cell_threaded(cell, 'M_bhalf', entries(keys), tmp/'t', **kw)
        r.ok('A4 threaded rows equal serial', strip(a) == strip(b) and [x['path_key'] for x in b] == ['p%02d' % k for k in keys])
        r.ok('A4 threaded npz bytes equal serial', (tmp/'s'/a[0]['file']).read_bytes() == (tmp/'t'/b[0]['file']).read_bytes())
        r.ok('A4 thread cpu recorded per row', all(isinstance(x['cpu_seconds'], float) and x['cpu_seconds'] >= 0 for x in b))
        failed = dict(cell, status='solver_failure', reason='x')
        a = d3.forward_cell(failed, 'M_bhalf', entries(keys[:3]), tmp/'u', **kw)
        b = forward_cell_threaded(failed, 'M_bhalf', entries(keys[:3]), tmp/'v', **kw)
        r.ok('A4 failed cell rows equal serial', a == b)
        try:
            forward_cell_threaded(cell, 'M_bhalf', entries([1, 2, 99, 3, 98]), tmp/'w', **kw)
            seen = None
        except Exception as exc:
            seen = type(exc).__name__
        r.ok('A4 first exception in path order', seen == 'ValueError', seen=seen)
        bad = entries([1, 2]) + [dict(path_key='q', relative_path='bad', axis='ID', value=0)] + entries([98])
        r.ok('A4 admit failure in path order', _raises(lambda: forward_cell_threaded(cell, 'M_bhalf', bad, tmp/'w', **kw), 'F10'))
        r.ok('A4 nothing written after a failure', not any((tmp/'w').iterdir()))
        calls = []
        with mock.patch.object(d3, 'forward_cell', lambda *a, **k: calls.append(a[0]['model']) or 'serial'):
            out = forward_cell_threaded(dict(cell, model='RNO'), 'M_rno025', entries([1]), tmp/'w', **kw)
        r.ok('A4 non-B models use forward_cell', out == 'serial' and calls == ['RNO'])
        r.ok('A4 threads above 12 refused', _raises(lambda: forward_cell_threaded(cell, 'M_bhalf', entries([1]), tmp/'w', threads=13, **kw), 'F4')
             and _raises(lambda: forward_cell_threaded(cell, 'M_bhalf', entries([1]), tmp/'w', threads=0, **kw), 'F4'))
        order = []
        first = lambda c, card, *a, **k: (order.append((card['k'], __import__('threading').current_thread().name)), fake_path(c, card, *a, **k))[1]
        with mock.patch.object(d3, 'forward_path', first):
            forward_cell_threaded(cell, 'M_bhalf', entries([5, 6, 7]), tmp/'x', **kw)
        r.ok('A4 first path runs alone in the calling thread', order[0] == (5, __import__('threading').current_thread().name)
             and all(name != order[0][1] for _, name in order[1:]))
    return r


def unit_a5_tables():
    """A5 1.1/1.4: per-(path, half) step tables built once, shared across cells and threads, same outputs."""
    from unittest import mock
    r = _Report()
    calls = []
    lock = threading.Lock()

    def build(table, half):
        if type(half) is not bool:
            raise ValueError('Invalid half flag')
        if table['k'] == 97:
            raise ValueError('bad table')
        with lock:
            calls.append((table['k'], half))
        time.sleep(.01)
        return (np.arange(4.)*(table['k']+1)*(2 if half else 1),)

    t = BTables(build)
    got = []
    threads = [threading.Thread(target=lambda: got.append(t.provider('p')(dict(k=3), True))) for _ in range(12)]
    for x in threads:
        x.start()
    for x in threads:
        x.join()
    r.ok('A5 one build per key under 12 threads', calls == [(3, True)] and len(got) == 12
         and all(g is got[0] for g in got) and t.builds == {('p', True): 1})
    other = t.provider('p')(dict(k=3), False), t.provider('q')(dict(k=3), True)
    r.ok('A5 keys are (path, half)', calls == [(3, True), (3, False), (3, True)] and other[0] is not got[0])
    r.ok('A5 failed build not cached', all(_raises_any(lambda: t.provider('bad')(dict(k=97), True), ValueError)
                                           for _ in range(2)) and ('bad', True) not in t.builds)
    z = np.zeros(3)
    r.ok('A5 bitwise_same separates signed zero, dtype, shape and length',
         bitwise_same((z,), (z.copy(),)) and not bitwise_same((z,), (-z,)) and bool(np.array_equal(z, -z))
         and not bitwise_same((z,), (z.astype(np.float32),)) and not bitwise_same((z,), (z.reshape(3, 1),))
         and not bitwise_same((z,), (z, z)))
    r.ok('A5 non-bool half not cached', _raises_any(lambda: t.provider('p')(dict(k=3), 1), ValueError)
         and t.builds == {('p', True): 1, ('p', False): 1, ('q', True): 1})   # ('p', 1) == ('p', True)

    class S:
        def admit(self, relative):
            pass

    def fake_path(cell, card, variant, modules, inputs, tables=None):
        arrays = (d3.d7.b_arrays if tables is None else tables)(card['table'], True)
        return arrays[0]+card['k'], 'OK', '', 0.

    def entries(keys):
        return [dict(path_key='p%02d' % k, relative_path='r%02d' % k, axis='ID', value=k) for k in keys]

    specs = {'r%02d' % k: k for k in range(30)}
    kw = dict(specs=specs, scope=S(), modules=None, inputs=None)
    cell = dict(family='main', model='B1', N=4, seed=None, start=0, valid_starts=1, status='OK', reason='')
    calls.clear()
    with tempfile.TemporaryDirectory() as tmp,             mock.patch.object(d3, 'forward_path', fake_path),             mock.patch.object(d3.d7, 'b_arrays', build),             mock.patch.object(d3, 'card_input', lambda k: dict(k=k, t=np.arange(4.), table=dict(k=k))),             mock.patch.object(d3, 'kernel_options', lambda *a: None):
        tmp = Path(tmp)
        cache = BTables()
        same = []
        for i, model in enumerate(('B1', 'B2', 'B3')):
            for name in ('s%d' % i, 't%d' % i):
                (tmp/name).mkdir()
            c = dict(cell, model=model)
            a = d3.forward_cell(c, 'M_bhalf', entries(range(20)), tmp/('s%d' % i), **kw)
            b = forward_cell_threaded(c, 'M_bhalf', entries(range(20)), tmp/('t%d' % i), tables=cache, **kw)
            same.append([{k: v for k, v in x.items() if k != 'cpu_seconds'} for x in a] ==
                        [{k: v for k, v in x.items() if k != 'cpu_seconds'} for x in b]
                        and (tmp/('s%d' % i)/a[0]['file']).read_bytes() == (tmp/('t%d' % i)/b[0]['file']).read_bytes())
        r.ok('A5 cached threaded cells equal serial uncached', all(same))
        r.ok('A5 each path table built once across three cells', sorted(cache.builds.values()) == [1]*20
             and len(cache.builds) == 20)
    return r


def _raises_any(function, kind):
    try:
        function()
    except kind:
        return True
    return False


def unit_tests():
    report = _Report()
    report.ok('N1 card categories', all(_card_category(x) == y for x, y in (('F1', 'F3'), ('F2', 'F2'), ('F3', 'F3'), ('F4', 'F4'), ('F6', 'F6'), ('F7', 'F7'), ('F9', 'F9'), ('F10', 'F10'), ('F11', 'F11'), ('F5', 'F4'), ('X', 'F4'), (None, 'F4'))))
    for part in (unit_stable, unit_win_and_grid, unit_propagation, unit_d1a, unit_supp, unit_dispatch,
                 unit_real_permutation, unit_encoded_tables, unit_step4_drift, unit_a4_threads, unit_a5_tables):
        report.rows.extend(dict(row, section=part.__name__) for row in part().rows)
    return report


# --------------------------------------------------------------------------------------
# Validation-path smoke
# --------------------------------------------------------------------------------------
SMOKE_CELLS = (('main', 'GRU'), ('main', 'window'), ('main', 'RNO'), ('main', 'e2'), ('main', 'B1'), ('main', 'B2'),
               ('main', 'B3'), ('F0', 'D3'), ('M3', 'RNO'))
REFUSED = (('M1/main/ID/00', 'M1/main'), ('M1/main/axis_UT/11', 'M1/main'), ('M1/S1/new_prefix/00', 'M1/main'),
           ('M1/S2/axis/11', 'M1/S2/F0'), ('M3/main/ID/00', 'M3/main'), ('M3/main/H_el/03', 'M3/main'))


class SmokeTruth:
    """Validation paths only, through D2's training reader.  Mirrors STEP4 truth_output columns."""

    def __init__(self, reader):
        self.reader = reader

    def output(self, relative, family, variant='base'):
        purpose = d2.SMOKE_PURPOSE
        if family == 'M3/main':
            path = self.reader.training.load(family, relative, purpose)
            return dict(t=path['t'], y=path['target'], sha256='m3')
        raw = self.reader.read_training(relative, family, 'truth.npz', purpose=purpose)
        import io
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            key = {'base': 'left', **d2.VARIANTS}[variant]
            t, y = z['t'].copy(), z[key][:, 6].copy()
        path = self.reader.training.load(family, relative, purpose)
        if variant == 'base':
            need(bool(np.array_equal(y, path['target'])), 'Validation truth column differs from the training target', 'F4',
                 relative=relative)
        return dict(t=t, y=y, sha256=sha(raw))


def smoke_cell(family, model, reader):
    seed = None if model in d3.B_MODELS else d3.SEEDS[family][0]
    cell = d3.load_cell(family, model, 4, seed, reader.training)
    if model in d3.B_MODELS and cell['status'] == 'OK':
        cell['norm'] = reader.training.norm(d3.FAMILY_DATA[family], 4)['rms']
    need(cell['status'] == 'OK', 'Smoke cell did not load', 'F4', family=family, model=model)
    return cell


def smoke(out, inject=None):
    GD.thread_setup()
    reader = d2.TestReader(stage='SMOKE')
    specs = GD.registry()
    scope = d3.Scope('smoke', tests=reader.catalog.tests, whitelist=reader.catalog.whitelist)
    modules = d3.Modules()
    report = {}
    refusals = []
    for relative, family in REFUSED:
        row = dict(relative=relative, scope=None, reader=None)
        try:
            scope.admit(relative)
        except OpeningFailure as exc:
            row['scope'] = exc.category
        try:
            reader.read_training(relative, family, 'MANIFEST.json')
        except OpeningFailure as exc:
            row['reader'] = exc.category
        refusals.append(row)
    report['rejection'] = refusals
    need(all(r['scope'] == 'F10' and r['reader'] == 'F10' for r in refusals), 'Test path not refused', 'F4', rows=refusals)
    folder_base, folder_v = out/'PRED_BASE', out/'PREDICTIONS'
    folder_base.mkdir()
    folder_v.mkdir()
    gate = Gate()
    base_rows, rows, per = [], [], []
    truth = CachedTruth(SmokeTruth(reader))
    for family, model in SMOKE_CELLS:
        data = d3.FAMILY_DATA[family]
        relative = reader.training.validation_rows(data, 'mc3')[0]['relative_path']
        need(relative not in reader.catalog.tests, 'Smoke chose a test path', 'F10', relative=relative)
        axis = 'M3_ID' if family == 'M3' else 'ID'
        entries = [dict(path_key=relative, relative_path=relative, axis=axis, value=0)]
        cell = smoke_cell(family, model, reader)
        kw = dict(specs=specs, scope=scope, modules=modules, inputs=reader.training)
        cost = {}
        before = gate.spent()
        base_rows.extend(d3.forward_cell(cell, 'base', entries, folder_base, **kw))
        cost['base'] = gate.spent()-before
        for variant in MODEL_VARIANTS.get(model, ()):
            before = gate.spent()
            rows.extend(d3.forward_cell(cell, variant, entries, folder_v, **kw))
            cost[variant] = gate.spent()-before
        per.append(dict(family=family, model=model, path=relative, nodes=int(d3.card_input(specs[relative])['nodes']), cpu=cost))
        print('SMOKE_FORWARD', family, model, {k: round(v, 3) for k, v in cost.items()}, flush=True)
    report['cells'] = per
    # A4 1.1/1.4 and A5 1.4 on the real B kernels: threaded cached unit = serial uncached forward_cell,
    # 4 validation paths, base (h0) and M_bhalf (h0/2) variants, one table cache shared by B1-B3.
    folder_s, folder_t = out/'A4_SERIAL', out/'A4_THREADED'
    folder_s.mkdir()
    folder_t.mkdir()
    picked = reader.training.validation_rows(d3.FAMILY_DATA['main'], 'mc3')[:4]
    entries4 = [dict(path_key=x['relative_path'], relative_path=x['relative_path'], axis='ID', value=i)
                for i, x in enumerate(picked)]
    need(len(entries4) == 4 and not any(e['relative_path'] in reader.catalog.tests for e in entries4),
         'A4 smoke paths', 'F10')
    same = []
    cache = BTables()
    for model, variant in itertools.product(d3.B_MODELS, ('base', 'M_bhalf')):
        cell = smoke_cell('main', model, reader)
        kw = dict(specs=specs, scope=scope, modules=modules, inputs=reader.training)
        a = d3.forward_cell(cell, variant, entries4, folder_s, **kw)
        b = forward_cell_threaded(cell, variant, entries4, folder_t, tables=cache, **kw)
        strip = [{k: v for k, v in x.items() if k != 'cpu_seconds'} for x in a] ==             [{k: v for k, v in x.items() if k != 'cpu_seconds'} for x in b]
        same.append(dict(model=model, variant=variant, rows_equal=strip, ok=all(x['status'] == 'OK' for x in a),
                         bytes_equal=(folder_s/a[0]['file']).read_bytes() == (folder_t/b[0]['file']).read_bytes()))
    report['a4_threaded_equals_serial'] = same
    # A5: one build per (path, half); cached arrays unchanged by the kernels (bytes equal a fresh build).
    unchanged = all(bitwise_same(cache.provider(rel)(d3.card_input(specs[rel])['table'], half),
                                 d3.d7.b_arrays(d3.card_input(specs[rel])['table'], half))
                    for rel, half in list(cache.builds))
    report['a5_table_cache'] = dict(builds=sorted(cache.builds.values()), keys=len(cache.builds), unchanged=unchanged)
    need(len(cache.builds) == 8 and set(cache.builds.values()) == {1} and unchanged, 'A5 table cache', 'F4',
         seen=report['a5_table_cache'])
    need(all(x['rows_equal'] and x['bytes_equal'] and x['ok'] for x in same), 'A4 threaded B differs from serial', 'F4', rows=same)
    expected_variants = {m: set(vs) for m, vs in MODEL_VARIANTS.items()}
    seen_variants = {}
    for row in rows:
        seen_variants.setdefault(row['model'], set()).add(row['variant'])
    report['dispatch_matches_card'] = all(seen_variants.get(m, set()) == vs for m, vs in expected_variants.items())
    need(report['dispatch_matches_card'], 'Variant dispatch differs', 'F4', seen={k: sorted(v) for k, v in seen_variants.items()})
    need(all(r['status'] == 'OK' for r in rows+base_rows), 'Smoke forward failed', 'F4')
    allowed = {(r['family'], r['model'], r['path_key']) for r in base_rows if r['family'] != 'M3'}
    folders = dict(base=folder_base, step4=folder_v)
    base_index = [r for r in base_rows if r['family'] != 'M3']
    base_errors, _ = d4.build_errors([dict(r, variant='base') for r in base_index], truth, stage='STEP2B_ERRORS', variant='base', folder=None,
                                     arrays=lambda r: d4.prediction_arrays(folder_base, r))
    results = {}
    for variant in NON_BASE:
        index_rows = variant_index(variant, [r for r in rows if r['family'] != 'M3'], base_index, allowed)
        table, counts, medians, _ = variant_errors(variant, index_rows, base_errors, allowed, truth, folders=folders, index_sha='smoke')
        results[variant] = dict(rows=len(table), recomputed=counts['total'], reused=counts['reused_rows'],
                                ok=counts['ok'], valid=counts['valid_e'], medians=len(medians))
        d4.write_table(out/('VARIANT_ERRORS_%s.json' % variant), d4.variant_table(variant, STAGE, 'smoke', table, counts, medians))
    report['variant_errors'] = results
    planned = {'T_L3': 8, 'T_tight': 8, 'M_rno025': 1, 'M_e2refine': 1, 'M_e2tight': 1, 'M_bhalf': 3, 'M_btight': 3,
               'M_d3_025': 1, 'M_d3_0125': 1, 'JOINT': 8}
    report['recompute_counts_match'] = all(results[k]['recomputed'] == v for k, v in planned.items())
    need(report['recompute_counts_match'], 'Recomputed row count differs from dispatch', 'F4', results=results)
    # JOINT error for RNO/D3 must come from the single-variant files, base truth replaced by tight_L3.
    rno = [r for r in variant_index('JOINT', [x for x in rows if x['family'] != 'M3'], base_index, allowed) if r['model'] == 'RNO']
    report['joint_reuses_rno_file'] = len(rno) == 1 and rno[0]['file'].endswith('_M_rno025.npz')
    need(report['joint_reuses_rno_file'], 'JOINT RNO file', 'F4', rows=[dict(family=r['family'], variant=r['variant'], file=r['file']) for r in rno])
    report['e2_refine_difference'] = e2_refine_differences([r for r in rows if r['family'] != 'M3'], base_index, truth, folders=folders)
    need(all(x['value'] is not None and x['value'] >= 0 for x in report['e2_refine_difference']), 'e2 refine difference', 'F4')
    # One real task through dispatch/run_step4 (a fresh gate, real forward and index writers).
    probe = out/'DISPATCH_PROBE'
    probe.mkdir(parents=False, exist_ok=False)
    relative = reader.training.validation_rows(d3.FAMILY_DATA['main'], 'mc3')[0]['relative_path']
    probe_cell = smoke_cell('main', 'RNO', reader)
    probe_task = [dict(kind='forward', variant='M_rno025', cell=('main', 'RNO', 4, d3.SEEDS['main'][0]),
                       entries=[dict(path_key=relative, relative_path=relative, axis='ID', value=0)])]
    done = run_step4(probe, probe_task, specs=specs, scope=scope, modules=modules, inputs=reader.training,
                     load=lambda *a, **k: probe_cell)
    report['real_dispatch'] = dict(tasks_completed=len(done['gate'].tasks), rows=len(done['rows']), not_dispatched=done['not_dispatched'])
    need(report['real_dispatch'] == dict(tasks_completed=1, rows=1, not_dispatched=0), 'Real dispatch probe', 'F4', seen=report['real_dispatch'])
    # F9 tail evidence on the real objects: no forward after an exhausted gate.
    report['cost'] = gate.record('COMPLETE', 0)
    report['cost'].pop('tasks')
    # Rough extrapolation only: smoke paths and test paths have different node counts.
    unit = {}
    for row in per:
        for variant, cpu in row['cpu'].items():
            if variant != 'base':
                unit.setdefault(row['model'], []).append(cpu/row['nodes'])
    report['cost_per_node_cpu_s'] = {k: sum(v)/len(v) for k, v in unit.items()}
    report['test_entries'] = [r for r in reader.reads+reader.training.reads if r.get('path', '').rsplit('/', 1)[0] in reader.catalog.tests]
    need(not report['test_entries'], 'Test path in READS', 'F10', entries=report['test_entries'])
    report['reads'] = reader.summary()
    G3.dump_new(out/'READS.json', reader.reads+reader.training.reads)
    if inject == 'dispatch':
        report['dispatch_matches_card'] = False
        need(False, 'Injected smoke failure', 'F4')
    return report


# --------------------------------------------------------------------------------------
# Formal entry
# --------------------------------------------------------------------------------------
FORMAL_RUNS = ROOT/'m1/runs'      # unit tests point this at a temporary folder


def run_formal(entry, stream=None):
    """Formal entry wrapper (Astra 2026-11-10 narrow re-review MUST_FIX 1).  Any exception stops the entry: an
    OpeningFailure keeps its category (F1/F2/F4/F9...), anything else becomes F4 (OPENING_CARD:123).  The diagnostic
    record is written first to a new failure folder FORMAL_RUNS/<UTC>_D10_FORMAL_STOP/FORMAL_STOP.json (same
    pattern as the retrieval preflight failure), then as one FORMAL_STOP_RECORD line on stderr with the same JSON;
    the entry exits with code 2.  If the folder or file cannot be written, the record says so and stderr is kept."""
    stream = sys.stderr if stream is None else stream
    try:
        entry()
    except Exception as exc:
        record = failure_record(exc)
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        folder = Path(FORMAL_RUNS)/(stamp+'_D10_FORMAL_STOP')
        record['stop_folder'] = str(folder)
        try:
            folder.mkdir(parents=False, exist_ok=False)
            (folder/'FORMAL_STOP.json').write_text(json.dumps(record, ensure_ascii=False, default=str, indent=1), encoding='utf-8')
        except Exception as save_exc:
            record['stop_folder'] = None
            record['stop_folder_not_created'] = '%s: %s (attempted %s)' % (type(save_exc).__name__, save_exc, folder)
        print('FORMAL_STOP_RECORD '+json.dumps(record, ensure_ascii=False, default=str), file=stream, flush=True)
        print('FORMAL_STOP %s %s %s' % (record['category'], record['message'], record['details']), file=stream, flush=True)
        return 2
    return 0


def _card_category(category):
    """Session failures must carry a card category (ledger.py:304, :1241); author 2026-11-11: F1 -> F3."""
    if category in ledger.FAIL_CATEGORIES:
        return category
    return 'F3' if category == 'F1' else 'F4'


def formal_entry(args):
    """Formal STEP4 entry (README_D1_FIX §2): gate, dispatch, variants, stability, DONE/FAILED.

    S2-D1a prefix tasks run through the formal `d1a_prefix_hook` (author 2026-11-11, scheme A): the
    locked D1A_INPUTS.json is read only, each variant assembles its own D1a rows, and the readouts go
    to D1A_VARIANTS.json.  No contract is missing, so nothing is refused before the ledger gate.
    """
    ledger.card_seals()
    ledger.verify_pins({k: v for k, v in PINNED.items()})
    audit_loaded()
    ledger.formal_ready(STAGE)           # author gate before the chain reads TEST_LOG (README_D1_FIX 2)
    built = d2.formal_chain(Path(args.ledger).parent)
    chain, anchor, rows = built['chain'], built['anchor'], built['rows']
    inputs = chain.fixed_inputs(STAGE, rows, chain.void)
    ledger.verify_open_binding(chain, args.record, anchor=anchor, stage=STAGE, inputs=inputs)
    gate = gate_for(chain, rows)
    session = ledger.begin_stage(chain, STAGE, anchor=anchor, inputs=inputs, run_dir=Path(args.run_dir),
                                 program=Path(__file__).resolve())
    gate.attach(session.run_dir/'COST.json')
    gate.write('RUNNING')
    reader = None
    try:
        by_role = {item['role']: item for item in inputs}
        need(all(role in by_role for role in STEP4_ROLES), 'STEP4 fixed inputs missing',
             missing=[r for r in STEP4_ROLES if r not in by_role])
        tables = load_stage_tables(by_role)
        input_paths = {role: item['path'] for role, item in by_role.items()}
        reader = d2.TestReader(formal=True, stage=STAGE, chain=chain, record=args.record, anchor=anchor,
                               inputs=inputs, run_dir=session.run_dir)
        result = run_step4_stage(reader, tables, input_paths, session.run_dir, gate,
                                 d1a=args_hook(args))
        reader.write_reads(session.run_dir/'READS.json')
        outputs = [p.name for p in sorted(session.run_dir.iterdir())
                   if p.is_file() and p.name not in ('MANIFEST.json', 'READS.json')]
        write_manifest(session.run_dir, 'formal',
                       {name: sha((session.run_dir/name).read_bytes()) for name in outputs})
        session.done([(name, session.run_dir/name) for name in outputs])
        return result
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
                             dict(stage=STAGE, category=category,
                                  message=str(exc), details=details))
        if reader is not None and not (session.run_dir/'READS.json').exists():
            try:
                reader.write_reads(session.run_dir/'READS.json')
            except Exception:
                pass
        if not (session.run_dir/'MANIFEST.json').exists():
            ledger.write_new(session.run_dir/'MANIFEST.json', dict(schema='OPENING_RUN_MANIFEST_V1',
                                                                   stage=STAGE, mode='formal', status='FAILED'))
        if not (session.run_dir/'READS.json').exists():
            ledger.write_new(session.run_dir/'READS.json', [])
        os.rename(session.run_dir, session.run_dir.with_name(session.run_dir.name+'_FAILED'))
        session.failed()
        raise


def args_hook(args):
    """Optional S2-D1a prefix hook (tests only).  Production passes None and run_step4_stage installs
    the formal `d1a_prefix_hook` as its default (author 2026-11-11, scheme A)."""
    return getattr(args, 'd1a_hook', None)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='D10 §7.3 stability')
    parser.add_argument('--unit', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--inject')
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
    if args.smoke:
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        out = ROOT/'m1/runs'/(stamp+'_D10_STABILITY_SMOKE'+('' if args.inject is None else '_INJECT_'+args.inject))
        out.mkdir(parents=False, exist_ok=False)
        print('RUN', out, flush=True)
        payload, failure = dict(), None
        try:
            unit = unit_tests()
            payload['unit'] = dict(passed=unit.passed, tests=len(unit.rows), failed=[r for r in unit.rows if not r['ok']])
            G3.dump_new(out/'UNIT.json', dict(rows=unit.rows))
            need(unit.passed, 'Unit tests failed', 'F4')
            payload.update(smoke(out, args.inject))
        except Exception as exc:     # the failure belongs in the run directory (OPENING_CARD:125,135)
            failure = failure_record(exc)
            print('FAILED', failure['message'], flush=True)
        payload['failure'] = failure
        G3.dump_new(out/'SMOKE.json', payload)
        write_manifest(out, 'TRAIN_VALIDATION_SMOKE', {})
        if failure:
            target = out.with_name(out.name+'_FAILED')
            out.rename(target)
            print('STOPPED', target, failure['category'], failure['message'], flush=True)
            return 1
        print('DONE', out, flush=True)
    if args.unit:
        report = unit_tests()
        for row in report.rows:
            if not row['ok']:
                print('FAIL', json.dumps(row, ensure_ascii=False, default=str)[:600])
        print('UNIT', sum(r['ok'] for r in report.rows), '/', len(report.rows))
        code = 0 if report.passed else 1
    if args.formal:
        if not (args.run_dir and args.ledger and args.record):
            print('FORMAL_STOP F2 --run-dir, --ledger and --record are required', file=sys.stderr)
            return 2
        if run_formal(lambda: formal_entry(args)):
            return 2
    return code


if __name__ == '__main__':
    sys.exit(main())
