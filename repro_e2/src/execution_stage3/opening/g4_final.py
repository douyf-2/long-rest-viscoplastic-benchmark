"""D11: step 5 G4 final check and 6e recheck (OPENING_CARD_V1_DRAFT.md 1.6 line 289, :71, :76, :83, :126).

    python -B execution_stage3/opening/g4_final.py --unit
    python -B execution_stage3/opening/g4_final.py --smoke
    python -B execution_stage3/opening/g4_final.py --formal ...   (stops at the ledger gate)

e_min over the errors that enter decisions, G = min(1e-4, .01 e_min), ACCURACY and SENSITIVITY of
the test paths through D2, the E1 margin line .00638, the e2 h0/2 line 2.8e-3, the B checkpoint
verification value.  G4 triggers follow F7 (Q7).  Conventions are listed in README_D11.md.
"""
import ast
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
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
ENTRY_FILES = ('execution_stage3/opening/g4_final.py',)
PINNED = {
    'execution_stage3/opening/test_reader.py': 'a445995aa611f79fe5064c30b5537c941cf7fbb0a26f6c6d59bd863d069abf02',
    'execution_stage3/opening/ledger.py': '7f0ee3fc0d9790904d16c71b195cd320e45bd0d2629b6174e5a2a39cb4a45c50',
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
    'main_benchmark/b_path_parallel.py': '583b6901347763f5eb306bec00f605a4934b713f5ee11131fc30e26eb27defa9',
    'main_benchmark/g3_common.py': '0a6852a3f100d319f88927340b14f0ece45d72a6a22e41e40496797f2a24d0c3',
    'main_benchmark/learning_data.py': '29696ac40197b78cb6b909a14189ac6e92fd45262b409bb47cd2a72f42b2f3b9',
    'main_benchmark/learning_models.py': '29b090bb1c962a1e2184e53b8d2fd19fd9facc7a2540a7989dfd15f9381b1f9b',
    'm2/verification_paths.py': '90262244187edd7a16a889173f9ea546080e2070fe5894ecc25db6dda63a70c7',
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
    exec(compile(ast.Module(body=[closure], type_ignores=[]), '<d11-preflight>', 'exec'), namespace)
    missing = sorted(namespace['project_closure']()-set(pins))
    if missing:
        raise RuntimeError('D11 statically imported project modules are not pinned: '+repr(missing))
    for name, expected in pins.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('D11 pinned file changed: '+name)
    return pins


PINNED = _preflight()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from execution_stage3.opening import test_reader as d2                 # noqa: E402 (hash checked)
from main_benchmark import g3_common as G3                             # noqa: E402

GD, ledger = d2.gru_dt, d2.ledger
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
    need(not extra, 'D11 loaded an unpinned project module', 'F4', modules=extra)
    return sorted(loaded)


LOADED_PROJECT_MODULES = audit_loaded()
G_CAP = 1e-4                                    # MAIN_PROTOCOL:40 (G4), :214
E1_LINE = .00638                                # OPENING_CARD:126; G_RECHECK_ZH.md section 2
E2_H02_LINE = 2.8e-3                            # OPENING_CARD:126; TEST_LOG 2026-10-29
B_RECORD = 1.5608690e-5                         # TEST_LOG:239
B_SUMMARY = 'm1/runs/20261030-003301-623041_B_CHECKPOINT_VERIFICATION/SUMMARY.json'
MAIN_UT, S2_U_PLUS, U3 = (5, 10, 20, 50, 200, 1000), (5, 20, 50, 200, 1000), (20, 50, 200, 1000)
ACCURACY_NOT_SATISFIED = '当前方案不满足精度要求'                # MAIN_PROTOCOL §7.1 last sentence; OPENING_CARD:126
PRECISION = '精度不足'
M3_ERROR_COLUMNS = ('sigma_error', 'epl', 'alpha', 'ahat')      # KKT_dissipation is a boolean column
# OPENING_CARD:93 (0.4 table, e2 row), at the FINAL.json id level (D10): only the comparisons that involve e2.
# P-Q1.2(b) is RNO vs B2 and S2-D2/GRU|RNO/* compare other models; t_fail is overridden on its e2 rows only.
E2_OVERRIDES = (dict(prediction_id='P-Q1.2(a)'), dict(prediction_id='P-Q1.2(c)'), dict(prediction_id='t_fail', rows=dict(model='e2')),
                dict(prediction_id='P-Q2.1'), dict(prediction_id='P-Q2.2/slow'), dict(prediction_id='P-Q2.2/fast'),
                dict(prediction_id='S-Q2.1-decay'), dict(prediction_id='S2-D2/e2/U_plus'), dict(prediction_id='S2-D2/e2/saturation'),
                dict(prediction_id='S2-X3'), dict(prediction_id='S2-D1b/slow'), dict(prediction_id='S2-D1b/fast'))
# Amendment OPENING_CARD A6 1.1 (section0 20627928cee95e522c6b5fd7b61fe37a1c5581c14099fb7d195d3eb7471e7283,
# protocol 6e6de5aaa3df458172e22d883e787291006eb35b665fbf2e02de8e78efe02c6f): B checkpoint E_use > G -> the
# comparisons involving B (card :94, D10 INVOLVED with M_bhalf/M_btight) are 精度不足; continue (F7 "照此处理后继续").
B_OVERRIDES = (dict(prediction_id='P-Q1.1'), dict(prediction_id='P-Q1.2(a)'), dict(prediction_id='P-Q1.2(b)'),
               dict(prediction_id='P-Q1.2(c)'), dict(prediction_id='P-Q1.3'), dict(prediction_id='P-Q1.4'),
               dict(prediction_id='t_fail', rows=dict(model='B1')), dict(prediction_id='t_fail', rows=dict(model='B2')),
               dict(prediction_id='t_fail', rows=dict(model='B3')), dict(prediction_id='S2-D1a'))
B_REASON = 'B 检查点 E_use 超 G（修订 OPENING_CARD A6）'
# Paths that enter e comparisons (0.4 rule 7).  B2's S2-axis errors do not enter a comparison.
DECISION_MODELS = {'main': ('GRU', 'window', 'RNO', 'e2', 'B1', 'B2', 'B3'), 'S1': ('GRU', 'RNO', 'e2'),
                   'F0': ('GRU', 'RNO', 'e2', 'D3'), 'Fx': ('GRU', 'RNO', 'e2', 'D3')}


def enters_decision(row):
    """OPENING_CARD:83: errors entering decisions by main protocol and S1-S3 (README_D11 约定 1)."""
    family, model, axis, value = row['family'], row['model'], row['axis'], row['value']
    if model not in DECISION_MODELS.get(family, ()):
        return False
    if family == 'main':
        return axis == 'ID' or (axis == 'UT' and value in MAIN_UT)
    if family == 'S1':
        return axis == 'S1'
    return axis == 'S2axis' and value in (U3 if model == 'D3' else S2_U_PLUS)


def e_min_of(rows):
    """-> dict(value, row, excluded).  Undefined e (zero denominator, failures) cannot enter."""
    usable, excluded = [], 0
    for row in rows:
        if not enters_decision(row):
            continue
        if row.get('status', 'OK') == 'OK' and isinstance(row.get('e'), float) and math.isfinite(row['e']):
            usable.append(row)
        else:
            excluded += 1
    need(bool(usable), 'No error enters e_min', 'F4')
    chosen = min(usable, key=lambda r: r['e'])
    return dict(value=chosen['e'], where={k: chosen[k] for k in ('family', 'model', 'N', 'seed', 'axis', 'value')},
                entering=len(usable), excluded=excluded)


def gate_of(e_min):
    """MAIN_PROTOCOL:40."""
    return min(G_CAP, .01*e_min)


def predictions_of_path(entry):
    """Which predictions use a test path's truth (README_D11 约定 3; 前置审查认为可由条文推出)."""
    family, axis, value = entry['family'], entry['axis'], entry['value']
    if family == 'main' and axis == 'ID':
        return ['P-Q1.1', 'P-Q1.2', 't_fail']
    if family == 'main' and axis == 'UT':
        out = ['t_fail']
        out += ['P-Q1.4'] if value in (5, 20, 50) else []
        out += ['P-Q2.2'] if value in (50, 1000) else []
        out += ['P-Q2.1'] if value == 200 else []
        out += ['P-Q1.3'] if value in (200, 1000) else []
        return out
    if family == 'S1':
        return ['S-Q2.1-decay']
    if family == 'S2':
        out = ['S2-D2']
        out += ['S2-X3'] if value == 200 else []
        out += ['P-S3.1', 'P-S3.2'] if value in U3 else []
        return out
    return []


def path_catalog(lock_rows, specs):
    """Decision scope of every TEST_LOCK row, from catalogue and card metadata only."""
    out = []
    for r in lock_rows:
        spec = specs[r['relative_path']]
        role = r['test_role']
        if r['material'] == 'M1' and role == 'ID' and r['key'].startswith('main/'):
            entry = dict(family='main', axis='ID', value=int(r['key'].rsplit('/', 1)[1]))
        elif r['material'] == 'M1' and role == 'axis_UT' and r['key'].startswith('main/'):
            entry = dict(family='main', axis='UT', value=spec['metadata']['UT'])
        elif r['material'] == 'M1' and role == 'new_prefix':
            entry = dict(family='S1', axis='S1', value=None)
        elif r['material'] == 'M1' and role == 'axis':
            entry = dict(family='S2', axis='S2axis', value=spec['metadata']['UT'])
        else:
            entry = dict(family=r['material'], axis=role, value=None)
        keep = ((entry['family'] == 'main' and (entry['axis'] == 'ID' or entry['value'] in MAIN_UT)) or
                entry['family'] == 'S1' or (entry['family'] == 'S2' and entry['value'] in S2_U_PLUS))
        out.append(dict(entry, relative_path=r['relative_path'], data_family=r['family'], material=r['material'],
                        in_decision=bool(keep), predictions=predictions_of_path(entry) if keep else []))
    return out


def _float(text):
    return float(text) if text not in ('', None) else None


def _is_true(text):
    return text == 'True'


# ACCURACY gated rows with their own sealed gate, not G (generate_datasets.py, passed only):
# y0/T_y (A2 §0 "门 G 换成 1", scope A4/A6 designated starts); A6 I P-S3.3 t* band robustness.
OWN_GATE_ROWS = ('y0_over_Ty', 'a6_tstar_band_robustness')


def parse_accuracy(raw):
    """M1: the gated row (eps_total, §A2) and the reported rows; OWN_GATE_ROWS carry their own gate (passed only).
    M3: sigma_error of each level."""
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    need(bool(rows), 'ACCURACY.csv is empty', 'F3')
    if 'variable' in rows[0]:
        all_gated = [r for r in rows if r['gated'] == 'True']
        gated = [r for r in all_gated if r['variable'] == 'eps_total']
        own = [r for r in all_gated if r['variable'] in OWN_GATE_ROWS]
        need(len(gated) == 1 and len(gated)+len(own) == len(all_gated) and
             all(sum(r['variable'] == v for r in own) <= 1 for v in OWN_GATE_ROWS),
             'Gated ACCURACY row is not unique eps_total', 'F4', rows=[r['variable'] for r in all_gated])
        report = {r['variable']: _float(r['E_use']) for r in rows if r['variable'] in ('h', 'p', 'qvp', 'k1', 'evp')}
        return dict(kind='M1', E_use=_float(gated[0]['E_use']), passed=_is_true(gated[0]['passed']), reported=report,
                    failed_rows=sum(not _is_true(r['passed']) for r in rows if r['variable'] in ('h', 'p', 'qvp', 'k1', 'evp', 'eps_total')),
                    counted_rows=sum(r['variable'] in ('h', 'p', 'qvp', 'k1', 'evp', 'eps_total') for r in rows),
                    own_gate_failed=sorted(r['variable'] for r in own if not _is_true(r['passed'])))
    return dict(kind='M3', E_use=None, passed=all(_is_true(r['passed']) for r in rows),
                sigma_error=max(_float(r['sigma_error']) for r in rows),
                column_max={k: max(abs(_float(r[k])) for r in rows) for k in M3_ERROR_COLUMNS if k in rows[0]}, failed_rows=sum(not _is_true(r['passed']) for r in rows),
                counted_rows=len(rows), reported={})


def parse_sensitivity(raw):
    """eps_total: ordinary/tight difference (§7.1 table: <= .01G); other gated rows carry their own gate."""
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    eps = [r for r in rows if r['variable'] == 'eps_total' and r['gated'] == 'True']
    need(bool(eps), 'SENSITIVITY has no gated eps_total row', 'F4')
    others = [r for r in rows if r['gated'] == 'True' and r['variable'] not in ('eps_total',)]
    # MAIN:216 "普通/收紧输出相对差": `difference` is rel(tight, base), L2 relative (m1s/a2_gates.py:106,
    # execution_stage1/common.py:53-57); `absolute_difference` is max|Δ| and is not the sealed quantity.
    # The file's `passed` uses the fixed 1e-6; with G < 1e-4 the comparison is redone against .01G in evaluate.
    return dict(eps_difference=max(_float(r['difference']) for r in eps),
                other_gated_failed=sum(not _is_true(r['passed']) for r in others),
                y0_sensitivity_failed=sum(not _is_true(r['passed']) for r in others if r['variable'] == 'y0_over_Ty'))


def collect_accuracy(catalog, read):
    """read(row, file name) -> bytes; through D2 only."""
    out = []
    for row in catalog:
        item = dict(relative_path=row['relative_path'], family=row['family'], axis=row['axis'], value=row['value'],
                    material=row['material'], in_decision=row['in_decision'], predictions=row['predictions'])
        item.update(parse_accuracy(read(row, 'ACCURACY.csv')))
        if row['material'] == 'M1':
            item.update(parse_sensitivity(read(row, 'SENSITIVITY.csv')))
        out.append(item)
    return out


def b_checkpoint_value(summary):
    """Largest E_use of the 20 groups' A/B cards (TEST_LOG:239), ordinary tier."""
    values = []
    for group in summary['groups']:
        for card in group['cards'].values():
            values.append(float.fromhex(card['accuracy']['E_use']['ordinary']['hex']))
    need(len(values) == 40, 'B checkpoint record has an unexpected group count', 'F4', count=len(values))
    return max(values)


def evaluate(e_min, accuracy, e2_differences, b_value):
    """F7 (OPENING_CARD:126) as a pure function of the evidence; used by steps 5 and 6e."""
    G = gate_of(e_min)
    decision = [row for row in accuracy if row['in_decision']]
    over = [row for row in decision if row['E_use'] is not None and row['E_use'] > G]
    # A row over G is handled by F7 ("照此处理后继续"); only passed=False within G is outside the table.
    failed = [row for row in decision if not row['passed'] and not (row['E_use'] is not None and row['E_use'] > G)]
    e1_trigger, h02_trigger = e_min < E1_LINE, e_min < E2_H02_LINE
    e2_values = [row['value'] for row in e2_differences if row.get('value') is not None]
    e2_missing = len(e2_differences)-len(e2_values)
    q7_needed = e1_trigger or h02_trigger
    q7_passed = None
    overrides = []
    if q7_needed:
        q7_passed = bool(e2_values) and e2_missing == 0 and max(e2_values) <= G
        if not q7_passed:
            why = ('Q7：M_e2refine 输出差缺值或无定义（F7）' if e2_missing or not e2_values else 'Q7：M_e2refine 输出差 > G（F7）')
            overrides.extend(dict(target, final=PRECISION, reason=why) for target in E2_OVERRIDES)
    message = None
    if over:
        message = ACCURACY_NOT_SATISFIED
        names = sorted({p for row in over for p in row['predictions']})
        overrides.extend(dict(prediction_id=p, final=PRECISION, reason='测试路径 ACCURACY 门控量超 G（F7）') for p in names)
    stop = []
    if failed:
        stop.append(dict(kind='accuracy_passed_false', paths=[r['relative_path'] for r in failed]))
    own = [row for row in decision if row.get('own_gate_failed') or row.get('y0_sensitivity_failed')]
    if own:
        stop.append(dict(kind='own_gate_passed_false', paths=[r['relative_path'] for r in own],
                         accuracy_rows=[list(r.get('own_gate_failed', [])) for r in own],
                         sensitivity_rows=[r.get('y0_sensitivity_failed', 0) for r in own]))
    sens = [row for row in decision if 'eps_difference' in row and row['eps_difference'] > .01*G]
    if sens:
        stop.append(dict(kind='ordinary_tight_difference_over_.01G', paths=[r['relative_path'] for r in sens],
                         values=[r['eps_difference'] for r in sens]))
    b_over = b_value > G
    if b_over:      # A6 1.1-1.2: no longer a stop for the author
        overrides.extend(dict(target, final=PRECISION, reason=B_REASON) for target in B_OVERRIDES)
    report_only = [row for row in accuracy if not row['in_decision'] and row['E_use'] is not None and row['E_use'] > G]
    return dict(e_min=e_min, G=G, E1_line=E1_LINE, e2_h0_2_line=E2_H02_LINE, e1_trigger=e1_trigger,
                e2_h02_trigger=h02_trigger, q7_needed=q7_needed, q7_passed=q7_passed,
                e2_refine_max=max(e2_values) if e2_values else None, e2_refine_undefined=e2_missing,
                accuracy_over_G=[dict(relative_path=r['relative_path'], E_use=r['E_use'], predictions=r['predictions']) for r in over],
                accuracy_message=message, report_only_over_G=len(report_only),
                precision_overrides=overrides, B_checkpoint_E_use=b_value, stop_to_author=stop,
                b_checkpoint_message=ACCURACY_NOT_SATISFIED if b_over else None,
                status='STOP_AUTHOR' if stop else 'TRIGGERED' if (q7_needed or over or b_over) else 'PASS')


def decode_tree(value):
    """Inverse of the {'value','hex'} encoding of G3.dump_new."""
    if isinstance(value, dict):
        if set(value) == {'value', 'hex'}:
            return float.fromhex(value['hex'])
        return {k: decode_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_tree(v) for v in value]
    return value


def load_decoded(path):
    return decode_tree(ledger.strict_json(Path(path).read_bytes()))


def as_opening_failure(exc):
    """OPENING_CARD:123: a self-check failure or uncaught exception is F4.  An OpeningFailure keeps its category;
    anything else becomes F4 with the original type, message, details and the exception chain (__cause__) kept."""
    if isinstance(exc, OpeningFailure):
        return exc
    out = OpeningFailure('F4', '%s: %s' % (type(exc).__name__, exc), original_type=type(exc).__name__,
                         original_message=str(exc), original_details=repr(getattr(exc, 'details', None)))
    out.__cause__ = exc
    return out


def failure_record(exc):
    failure = as_opening_failure(exc)
    return dict(type=type(failure).__name__, category=failure.category, message=str(failure),
                original_type=failure.details.get('original_type', type(failure).__name__),
                details=repr(failure.details), traceback=''.join(traceback.format_exception(failure)))


def raise_saved(exc, out, name):
    """Entry-level conversion (narrow re-review MUST_FIX 2): save the record first, then raise.  An OpeningFailure
    keeps its category; anything else is raised as F4 from the original (exception chain kept)."""
    failure = as_opening_failure(exc)
    try:
        write_new(Path(out)/name, dict(schema='OPENING_G4_STOP_V1', card=dict(CARD), failure=failure_record(failure)))
    except Exception as save_exc:       # the stop itself must not be lost; the failed save is noted on it
        failure.details['stop_record_not_saved'] = repr(save_exc)
    if failure is exc:
        raise exc
    raise failure from exc


def write_new(path, payload):
    G3.dump_new(Path(path), payload)
    raw = Path(path).read_bytes()
    need(len(raw) > 0, 'Empty output', 'F4', path=str(path))
    return sha(raw)


def finish(path, payload, outcome):
    """Written first; a stop outside F7 then raises (OPENING_CARD:126: 本格之外的触发情形停下交作者)."""
    digest = write_new(path, payload)
    if outcome['stop_to_author']:
        raise OpeningFailure('F7', 'G4 trigger outside the F7 row: stop for the author', stop=outcome['stop_to_author'])
    return digest


# --------------------------------------------------------------------------------------
# F9 (OPENING_CARD:128, :347-:348, :353).  Unified with d12_common.cost_gate (README_D1_FIX §2.1).
# --------------------------------------------------------------------------------------
COST_FACTOR = Fraction('1.5')
# A2 1.1, protocol SHA256 7c7fdecb5b04fa553bb5c8be9cbe3c7824517775d88ec3f7cb910f5dc57265c0
# A3 1.1, protocol SHA256 93224ef0875697771636126de5a688ddf294fd6b4e32b9ef66af54ca42935fb8: base 100000 CPU h
STEP5_ESTIMATE_CPU_H = Fraction('100000')
STEP6_ESTIMATE_CPU_H = Fraction('100000')
# Exact A3 values (no float rounding): 540000000 s each.
STEP5_LIMIT_SECONDS = float(STEP5_ESTIMATE_CPU_H*COST_FACTOR*3600)
STEP6_LIMIT_SECONDS = float(STEP6_ESTIMATE_CPU_H*COST_FACTOR*3600)
STEP6_STAGES = ('STEP6_GRU_DT', 'STEP6_GRU_DT_TAU_D', 'STEP6_M3_DT', 'STEP6_TAU_INV', 'STEP6_G4_RECHECK')


def _cost_number(value):
    return {'value': float(value), 'hex': float(value).hex()}


class Gate:
    """Over the limit no work is dispatched; exactly at the limit still dispatches (same rule as D3/D10/D12)."""

    def __init__(self, stage, limit_seconds, prior=0., unknown=(), clock=time.process_time):
        self.stage, self.limit_seconds, self.prior, self.clock = stage, float(limit_seconds), float(prior), clock
        self.unknown = list(unknown)
        self.start = clock()
        self.tasks, self.cost_path = [], None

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
        payload = dict(schema='OPENING_COST_V1', stage=self.stage, status=status,
                       limit_seconds=_cost_number(self.limit_seconds), prior_seconds=_cost_number(self.prior),
                       own_seconds=_cost_number(spent-self.prior), spent_seconds=_cost_number(spent),
                       factor=float(COST_FACTOR), estimate_cpu_h=float(STEP6_ESTIMATE_CPU_H if self.stage.startswith('STEP6_') else STEP5_ESTIMATE_CPU_H),
                       card=dict(CARD), **dict(zip(('source', 'cost_amendment'), ledger.cost_provenance(self.stage))))
        return payload

    def write(self, status):
        path = getattr(self, 'cost_path', None)
        if path is None:
            return None
        return write_cost(path, self.record(status))


def write_cost(path, payload):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as stream:
        stream.write(d2.ledger.canonical(payload)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return path


def gate_for(stage, ledger_rows, chain=None, unrecorded_seconds=0., clock=time.process_time):
    """Card :128 counts the step's actual CPU.  README_D1_FIX §2.1: prior and unknown from
    `chain.stage_cost`; failed attempts count.  `unrecorded_seconds` is kept for the old callers that
    summed unrecorded folders (D11's smoke); production passes a chain and 0."""
    need(float(unrecorded_seconds) >= 0., 'Unrecorded CPU seconds must be non-negative', 'F4', unrecorded_seconds=unrecorded_seconds)
    if stage == 'STEP6_G4_RECHECK':
        if chain is not None:
            total, unknown = float(unrecorded_seconds), []
            for name in STEP6_STAGES:
                cost = chain.stage_cost(ledger_rows, name)
                total += cost['cpu_seconds']
                unknown += cost['unknown_cost_entries']
            return Gate(stage, STEP6_LIMIT_SECONDS, prior=total, unknown=unknown, clock=clock)
        prior = sum(r['cpu_seconds'] for r in ledger_rows if r['stage'].startswith('STEP6_'))+float(unrecorded_seconds)
        return Gate(stage, STEP6_LIMIT_SECONDS, prior=prior, clock=clock)
    need(stage == 'STEP5_G4', 'No D11 cost row for this stage', 'F4', stage=stage)
    if chain is not None:
        cost = chain.stage_cost(ledger_rows, 'STEP5_G4')
        return Gate(stage, STEP5_LIMIT_SECONDS, prior=cost['cpu_seconds']+float(unrecorded_seconds),
                    unknown=cost['unknown_cost_entries'], clock=clock)
    prior = sum(r['cpu_seconds'] for r in ledger_rows if r['stage'] == 'STEP5_G4')+float(unrecorded_seconds)
    return Gate(stage, STEP5_LIMIT_SECONDS, prior=prior, clock=clock)


def _checked(out, gate):
    """Before the work: an exhausted or unknown budget writes COST.json, then F9."""
    if gate is not None and not gate.may_dispatch():
        gate.attach(Path(out)/'COST.json')
        gate.write('F9_STOPPED')
        raise OpeningFailure('F9', 'CPU cost over 1.5 x the step estimate: not dispatched', stage=gate.stage,
                             spent_seconds=gate.spent(), limit_seconds=gate.limit_seconds,
                             unknown=gate.unknown)


def _cost(out, gate):
    if gate is not None:
        gate.attach(Path(out)/'COST.json')
        gate.write('COMPLETE')


def step5(out, errors_rows, accuracy, e2_differences, b_value, g_recheck_sha, gate=None, *, b_summary=None):
    try:
        return _step5(out, errors_rows, accuracy, e2_differences, b_value, g_recheck_sha, gate, b_summary)
    except Exception as exc:
        raise_saved(exc, out, 'G4_FINAL_STOP.json')


def _step5(out, errors_rows, accuracy, e2_differences, b_value, g_recheck_sha, gate, b_summary=None):
    _checked(out, gate)
    minimum = e_min_of(errors_rows)
    outcome = evaluate(minimum['value'], accuracy, e2_differences, b_value)
    payload = dict(schema='OPENING_G4_FINAL_V1', card=dict(CARD), e_min_detail=minimum, g_recheck_sha256=g_recheck_sha,
                   b_summary=b_summary, accuracy=accuracy, e2_refine_output_diff=e2_differences, **outcome)
    _cost(out, gate)
    digest = finish(Path(out)/'G4_FINAL.json', payload, outcome)
    return outcome, digest


def step6e(out, g4_final, gru_dt_rows, gate=None):
    """OPENING_CARD:83: add SUPP_GRU_DT e_L, e_C; a conclusion can change only if e_min shrinks."""
    try:
        return _step6e(out, g4_final, gru_dt_rows, gate)
    except Exception as exc:
        raise_saved(exc, out, 'G4_RECHECK_STOP.json')


def _step6e(out, g4_final, gru_dt_rows, gate):
    _checked(out, gate)
    values = [(row[k], dict(family=row['family'], N=row['N'], seed=row['seed'], UT=row['UT'], field=k))
              for row in gru_dt_rows for k in ('e_L_D', 'e_L_Dp', 'e_C_D', 'e_C_Dp')
              if isinstance(row.get(k), float) and math.isfinite(row[k])]
    need(bool(values), 'SUPP_GRU_DT rows carry no defined error', 'F4')
    smallest = min(values, key=lambda x: x[0])
    old = g4_final['e_min']
    new_min = min(old, smallest[0])
    shrank = new_min < old
    outcome = evaluate(new_min, g4_final['accuracy'], g4_final['e2_refine_output_diff'], g4_final['B_checkpoint_E_use'])
    if not shrank:
        need(outcome['status'] == g4_final['status'] and outcome['G'] == g4_final['G'], 'e_min unchanged but the outcome moved', 'F4')
    payload = dict(schema='OPENING_G4_RECHECK_V1', card=dict(CARD), step5_e_min=old, supp_gru_dt_min=smallest[0], supp_gru_dt_min_where=smallest[1],
                   e_min_decreased=shrank, **outcome)
    _cost(out, gate)
    digest = finish(Path(out)/'G4_RECHECK.json', payload, outcome)
    return outcome, digest


# --------------------------------------------------------------------------------------
# Unit tests (constructed numbers)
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


def _e(error, **kw):
    row = dict(family='main', model='GRU', N=4, seed=0, axis='ID', value=0, e=error, status='OK')
    row.update(kw)
    return row


def _acc(path, value, *, in_decision=True, passed=True, predictions=('P-Q1.1',), eps=None, material='M1'):
    return dict(relative_path=path, family='main', axis='ID', value=0, material=material, in_decision=in_decision,
                predictions=list(predictions), E_use=value, passed=passed, eps_difference=0. if eps is None else eps, kind='M1')


def unit_encoded_tables():
    """The formal read boundary must preserve every STEP5/6 result after G3 encoding."""
    from types import SimpleNamespace
    from unittest import mock
    r = _Report()
    errors = [_e(.05), _e(.02, model='RNO'), _e('undefined', model='e2'),
              _e(float('inf'), model='B1'), _e(.001, status='solver_failure'),
              _e(.0001, axis='UT', value=2)]
    plain = {'ERRORS.json': dict(rows=errors),
             'STABILITY.json': dict(e2_refine_output_diff=[dict(value=1e-6)])}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        by_role = {}
        for role, payload in plain.items():
            path = root/role
            path.write_bytes(json.dumps(G3.encode(payload), allow_nan=False).encode('utf-8'))
            by_role[role] = dict(path=str(path))
        coded = load_stage_tables(by_role)
        summary = root/B_SUMMARY
        summary.parent.mkdir(parents=True)
        summary.write_bytes(json.dumps(G3.encode(dict(groups=[dict(cards={
            k: dict(accuracy=dict(E_use=dict(ordinary=1e-6))) for k in ('A', 'B')})
            for _ in range(20)]))).encode('utf-8'))
        record = root/'main_benchmark/G_RECHECK_ZH.md'
        record.parent.mkdir(exist_ok=True)
        record.write_bytes(b'constructed G recheck')
        reader = SimpleNamespace(catalog=SimpleNamespace(tests={}))
        outputs = []
        with mock.patch.dict(globals(), ROOT=root), mock.patch.object(GD, 'registry', lambda: {}), \
                mock.patch.dict(globals(), collect_accuracy=lambda *a: [_acc('constructed', 2e-6)]):
            for label, tables in (('plain', plain), ('coded', coded)):
                out = root/label
                out.mkdir()
                result = run_step5_stage(out, reader, tables)
                outputs.append((result, (out/'G4_FINAL.json').read_bytes()))
        r.ok('encoded_step5_all_fields_and_bytes_equal', outputs[0] == outputs[1])
        detail = load_decoded(root/'coded/G4_FINAL.json')['e_min_detail']
        r.ok('encoded_inf_still_excluded', detail == e_min_of(errors) and
             detail['value'] == .02 and detail['entering'] == 2 and detail['excluded'] == 3)
        g4 = load_decoded(root/'plain/G4_FINAL.json')
        for label, minimum in (('unchanged', .5), ('decreased', .005)):
            table = dict(rows=[dict(family='main', N=4, seed=10, UT=200,
                                   e_L_D=minimum, e_L_Dp='undefined', e_C_D=.6, e_C_Dp=.7)])
            inputs = {'G4_FINAL.json': g4, 'TABLE.json': table}
            by_role = {}
            for role, payload in inputs.items():
                path = root/(label+'_'+role)
                path.write_bytes(json.dumps(G3.encode(payload), allow_nan=False).encode('utf-8'))
                by_role[role] = dict(path=str(path))
            loaded = load_stage_tables(by_role)
            results = []
            for form, tables in (('plain', inputs), ('coded', loaded)):
                out = root/(label+'_'+form)
                out.mkdir()
                result = run_step6e_stage(out, tables)
                results.append((result, (out/'G4_RECHECK.json').read_bytes()))
            r.ok('encoded_step6_'+label+'_all_fields_and_bytes_equal', results[0] == results[1])
        # Exact-key decoding is idempotent; additional keys retain their structural meaning.
        structured = dict(value=2, hex='metadata', unit='s')
        r.ok('decode_exact_keys_only_and_idempotent', decode_tree(structured) == structured and
             decode_tree(coded) == coded)
    return r


def unit_b_summary():
    from types import SimpleNamespace
    from unittest import mock
    r = _Report()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root/'main_benchmark').mkdir()
        (root/'main_benchmark/G_RECHECK_ZH.md').write_bytes(b'constructed g recheck')
        summary = dict(groups=[dict(cards={key: dict(accuracy=dict(E_use=dict(
            ordinary=dict(value=1e-5, hex=(1e-5).hex())))) for key in ('A', 'B')}) for _ in range(20)])
        raw = json.dumps(summary, indent=2).encode('utf-8')+b'\n'
        (root/'B_SUMMARY.json').write_bytes(raw)
        out = root/'out'
        out.mkdir()
        reader = SimpleNamespace(catalog=SimpleNamespace(tests={}))
        tables = {'ERRORS.json': dict(rows=[_e(.05)]),
                  'STABILITY.json': dict(e2_refine_output_diff=[dict(value=1e-6)])}
        with mock.patch(__name__+'.ROOT', root), mock.patch(__name__+'.B_SUMMARY', 'B_SUMMARY.json'), \
             mock.patch.object(GD, 'registry', return_value={}), \
             mock.patch(__name__+'.collect_accuracy', return_value=[_acc('constructed', 2e-5)]):
            run_step5_stage(out, reader, tables)
        payload = ledger.strict_json((out/'G4_FINAL.json').read_bytes())
        r.ok('STEP5 records observed B_SUMMARY raw-byte SHA',
             payload['b_summary'] == dict(path='B_SUMMARY.json', sha256=sha(raw)))
    return r


def unit_tests():
    r = unit_encoded_tables()
    r.ok('N1 card categories', all(_card_category(x) == y for x, y in (('F1', 'F3'), ('F2', 'F2'), ('F3', 'F3'), ('F4', 'F4'), ('F6', 'F6'), ('F7', 'F7'), ('F9', 'F9'), ('F10', 'F10'), ('F11', 'F11'), ('F5', 'F4'), ('X', 'F4'), (None, 'F4'))))
    r.rows.extend(unit_b_summary().rows)
    # Inspect the real formal branch: no fixture may supply STEP6 success metadata.
    import ast
    tree = ast.parse(Path(__file__).read_bytes().decode('utf-8'))
    formal = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'formal_entry')
    attempt = next(n for n in formal.body if isinstance(n, ast.Try))
    branch = next(n for n in attempt.body if isinstance(n, ast.If))
    expected = ast.dump(ast.parse("ledger.write_new(session.run_dir/'READS.json', [])").body[0],
                        include_attributes=False)
    writes = [n for n in branch.orelse if ast.dump(n, include_attributes=False) == expected]
    body = next(n for n in branch.orelse if isinstance(n, ast.Assign) and
                isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and
                n.value.func.id == 'run_step6e_stage')
    manifest = next(n for n in attempt.body if isinstance(n, ast.Expr) and
                    isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and
                    n.value.func.id == 'write_manifest')
    done = next(n for n in attempt.body if isinstance(n, ast.Expr) and
                isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and
                n.value.func.attr == 'done')
    r.ok('step6_success_empty_reads_before_manifest_and_done', len(writes) == 1 and
         body.lineno < writes[0].lineno < manifest.lineno < done.lineno)
    r.ok('window_only_in_tfail_family', enters_decision(_e(.1, model='window')) and not enters_decision(_e(.1, family='S1', model='window', axis='S1')))
    r.ok('b2_s2_axis_excluded', not enters_decision(_e(.1, family='F0', model='B2', axis='S2axis', value=200)))
    r.ok('ut_not_in_decision_set_excluded', not enters_decision(_e(.1, axis='UT', value=2)))
    r.ok('m3_excluded', not enters_decision(_e(.1, family='M3', axis='M3_ID')))
    r.ok('d3_only_u3', enters_decision(_e(.1, family='F0', model='D3', axis='S2axis', value=20)) and
         not enters_decision(_e(.1, family='F0', model='D3', axis='S2axis', value=5)))
    r.ok('ut_10_enters_for_tfail', enters_decision(_e(.1, axis='UT', value=10)))
    rows = [_e(.02), _e(.005, model='RNO'), _e('分母为零', model='e2'), _e(.0001, model='e2', status='solver_failure'), _e(.0001, axis='UT', value=2)]
    got = e_min_of(rows)
    r.ok('e_min_skips_undefined_failed_and_undecided', got['value'] == .005 and got['entering'] == 2 and got['excluded'] == 2, got=got)
    r.ok('g_cap_above_e01', gate_of(.05) == 1e-4 and gate_of(.01) == .01*.01 and gate_of(.002) == .01*.002)
    r.ok('no_usable_error_is_f4', _raises(lambda: e_min_of([_e('分母为零')]), 'F4'))
    entry = lambda f, a, v: predictions_of_path(dict(family=f, axis=a, value=v))
    r.ok('map_id_path', set(entry('main', 'ID', 3)) == {'P-Q1.1', 'P-Q1.2', 't_fail'})
    r.ok('map_ut200', set(entry('main', 'UT', 200)) == {'t_fail', 'P-Q2.1', 'P-Q1.3'})
    r.ok('map_ut10_tfail_only', entry('main', 'UT', 10) == ['t_fail'])
    r.ok('map_s2_u5_d2_only', entry('S2', 'S2axis', 5) == ['S2-D2'])
    r.ok('map_s2_u200', set(entry('S2', 'S2axis', 200)) == {'S2-D2', 'S2-X3', 'P-S3.1', 'P-S3.2'})
    b = 1.56e-5
    ok = evaluate(.05, [_acc('a', 2e-5)], [], b)
    r.ok('clean_pass', ok['status'] == 'PASS' and ok['G'] == 1e-4 and not ok['q7_needed'] and not ok['precision_overrides'])
    x = evaluate(E1_LINE, [_acc('a', 2e-5)], [], b)
    r.ok('e1_line_is_strict', x['e1_trigger'] is False)
    x = evaluate(math.nextafter(E1_LINE, 0.), [_acc('a', 2e-5)], [dict(value=1e-5)], b)
    r.ok('below_e1_line_q7_passes', x['e1_trigger'] and x['q7_passed'] is True and not x['precision_overrides'] and x['status'] == 'TRIGGERED')
    x = evaluate(.005, [_acc('a', 2e-5)], [dict(value=1e-3)], b)
    ids = [o['prediction_id'] for o in x['precision_overrides']]
    r.ok('q7_failure_marks_e2_subitems_only', x['q7_passed'] is False and len(ids) == 12 and 'P-Q1.2(b)' not in ids and
         not any(i.startswith(('S2-D2/GRU', 'S2-D2/RNO')) for i in ids) and
         next(o for o in x['precision_overrides'] if o['prediction_id'] == 't_fail')['rows'] == dict(model='e2'), ids=ids)
    r.ok('q7_over_G_reason', all(o['reason'] == 'Q7：M_e2refine 输出差 > G（F7）' for o in x['precision_overrides']))
    x = evaluate(.005, [_acc('a', 2e-5)], [dict(value=1e-6), dict(value=None)], b)
    r.ok('q7_one_missing_among_defined_fails', x['q7_passed'] is False and x['e2_refine_max'] == 1e-6 and
         all('缺值' in o['reason'] for o in x['precision_overrides']))
    x = evaluate(.005, [_acc('a', 2e-5)], [dict(value=None)], b)
    r.ok('q7_undefined_difference_fails', x['q7_passed'] is False)
    x = evaluate(E2_H02_LINE, [_acc('a', 2e-5)], [], b)
    r.ok('e2_line_is_strict', x['e2_h02_trigger'] is False and x['e1_trigger'] is True and x['q7_passed'] is False)
    x = evaluate(.05, [_acc('a', 2e-4, predictions=('P-Q2.1',))], [], b)
    r.ok('accuracy_over_G_is_precision_with_message', x['accuracy_message'] == ACCURACY_NOT_SATISFIED and
         [o['prediction_id'] for o in x['precision_overrides']] == ['P-Q2.1'] and x['status'] == 'TRIGGERED')
    x = evaluate(.05, [_acc('a', 1e-4)], [], b)
    r.ok('accuracy_equal_G_passes', x['accuracy_message'] is None)
    x = evaluate(.05, [_acc('a', 2e-4, in_decision=False)], [], b)
    r.ok('non_decision_path_only_reported', x['status'] == 'PASS' and x['report_only_over_G'] == 1 and not x['precision_overrides'])
    x = evaluate(.05, [_acc('a', 2e-5, passed=False)], [], b)
    r.ok('passed_false_stops', x['status'] == 'STOP_AUTHOR')
    x = evaluate(.05, [_acc('a', 2e-4, passed=False)], [], b)
    r.ok('passed_false_over_G_follows_f7', x['status'] == 'TRIGGERED' and x['accuracy_message'] == ACCURACY_NOT_SATISFIED and not x['stop_to_author'])
    x = evaluate(.05, [_acc('a', 2e-5, eps=2e-6)], [], b)
    r.ok('sensitivity_over_001G_stops', x['status'] == 'STOP_AUTHOR')
    x = evaluate(.05, [_acc('a', 2e-5, eps=1e-6)], [], b)
    r.ok('sensitivity_equal_001G_passes', x['status'] == 'PASS')
    x = evaluate(.001, [_acc('a', 1e-6)], [dict(value=1e-6)], 1.56e-5)
    b_ids = [(o['prediction_id'], o.get('rows')) for o in x['precision_overrides'] if o['reason'] == B_REASON]
    r.ok('a6_b_checkpoint_over_G_is_precision', x['status'] == 'TRIGGERED' and not x['stop_to_author'] and
         x['b_checkpoint_message'] == ACCURACY_NOT_SATISFIED and x['q7_passed'] is True and
         b_ids == [(o['prediction_id'], o.get('rows')) for o in B_OVERRIDES] and len(x['precision_overrides']) == 10,
         got=x['precision_overrides'])
    x = evaluate(.0015, [_acc('a', 1e-6)], [dict(value=1e-4)], 1.56e-5)
    r.ok('a6_b_and_q7_overrides_coexist', x['status'] == 'TRIGGERED' and not x['stop_to_author'] and
         len(x['precision_overrides']) == len(E2_OVERRIDES)+len(B_OVERRIDES) and
         sum(o['prediction_id'] == 'P-Q1.2(a)' for o in x['precision_overrides']) == 2)
    x = evaluate(.05, [_acc('a', 1e-6)], [], 1e-4)
    r.ok('a6_b_checkpoint_equal_G_unchanged', x['status'] == 'PASS' and x['b_checkpoint_message'] is None and not x['precision_overrides'])
    x = evaluate(.05, [_acc('a', 2e-5, passed=False)], [], 1.56e-5*10)
    r.ok('a6_other_stops_still_stop', x['status'] == 'STOP_AUTHOR' and len(x['precision_overrides']) == 10)
    with tempfile.TemporaryDirectory() as folder:
        accuracy = [_acc('a', 2e-5)]
        rows = [_e(.05)]
        outcome, digest = step5(folder, rows, accuracy, [], b, 'sha')
        written = json.loads((Path(folder)/'G4_FINAL.json').read_text(encoding='utf-8'))
        r.ok('step5_writes_record', outcome['status'] == 'PASS' and written['schema'] == 'OPENING_G4_FINAL_V1' and len(digest) == 64)
        supp = lambda v: [dict(family='main', N=4, seed=10, UT=200, e_L_D=v, e_L_Dp='不可定义', e_C_D=.06, e_C_Dp=.07)]
        g4 = dict(e_min=.05, G=1e-4, status='PASS', accuracy=accuracy, e2_refine_output_diff=[], B_checkpoint_E_use=b)
        out, _ = step6e(folder, g4, supp(.5))
        r.ok('6e_unchanged_when_not_smaller', out['G'] == 1e-4)
    with tempfile.TemporaryDirectory() as folder:
        out, _ = step6e(folder, dict(g4, status='PASS'), supp(.005))
        record = json.loads((Path(folder)/'G4_RECHECK.json').read_text(encoding='utf-8'))
        r.ok('6e_smaller_e_min_retightens', out['e_min'] == .005 and out['G'] == 5e-5 and record['e_min_decreased'] is True and out['q7_needed'] is True)
    with tempfile.TemporaryDirectory() as folder:
        stopped = _raises(lambda: step5(folder, [_e(.05)], [_acc('a', 2e-5, passed=False)], [], b, 'sha'), 'F7')
        r.ok('stop_writes_record_first', stopped and (Path(folder)/'G4_FINAL.json').is_file())
    class Clock:
        now = 0.

        def __call__(self):
            return self.now
    r.ok('limits_are_exact_card_values', STEP6_LIMIT_SECONDS == 540000000. and STEP5_LIMIT_SECONDS == 540000000.)
    rows6 = [dict(stage='STEP6_GRU_DT', status='DONE', cpu_seconds=500.), dict(stage='STEP6_M3_DT', status='DONE', cpu_seconds=166.),
             dict(stage='STEP6_TAU_INV', status='FAILED', cpu_seconds=900.), dict(stage='STEP2B_ERRORS', status='DONE', cpu_seconds=9e9)]
    g = gate_for('STEP6_G4_RECHECK', rows6, clock=Clock())
    r.ok('6e_gate_counts_failed_step6_rows', g.limit_seconds == 540000000. and g.prior == 1566. and g.may_dispatch())
    with tempfile.TemporaryDirectory() as folder:
        out, _ = step6e(folder, g4, supp(.5), gate=g)
        cost = load_decoded(Path(folder)/'COST.json')
        r.ok('6e_spent_exactly_1566_dispatches', out['status'] == 'PASS' and cost['status'] == 'COMPLETE' and cost['spent_seconds'] == 1566.)
    g = gate_for('STEP6_G4_RECHECK', rows6[:2], unrecorded_seconds=900., clock=Clock())
    r.ok('6e_gate_counts_unrecorded_cost_json', g.prior == 1566. and g.may_dispatch())
    r.ok('6e_gate_failed_retry_cannot_bypass', not gate_for('STEP6_G4_RECHECK', rows6+[dict(stage='STEP6_TAU_INV', status='FAILED', cpu_seconds=540000000.)],
                                                            clock=Clock()).may_dispatch())
    r.ok('negative_unrecorded_is_f4', _raises(lambda: gate_for('STEP6_G4_RECHECK', [], unrecorded_seconds=-1.), 'F4'))
    over = gate_for('STEP6_G4_RECHECK', rows6+[dict(stage='STEP6_GRU_DT_TAU_D', status='DONE', cpu_seconds=540000000.)], clock=Clock())
    with tempfile.TemporaryDirectory() as folder:
        stopped = _raises(lambda: step6e(folder, g4, supp(.5), gate=over), 'F9')
        r.ok('6e_over_limit_is_f9_before_work', stopped and (Path(folder)/'COST.json').is_file() and not (Path(folder)/'G4_RECHECK.json').exists())
    g5 = gate_for('STEP5_G4', rows6, clock=Clock())
    r.ok('step5_gate_own_row', g5.limit_seconds == 540000000. and g5.prior == 0.)
    clock = Clock()
    g5 = gate_for('STEP5_G4', [], clock=clock)
    clock.now = g5.limit_seconds+1.
    try:
        {}['missing']
    except KeyError as exc:
        record = failure_record(exc)
    r.ok('unclassified_key_error_is_f4', record['category'] == 'F4' and record['original_type'] == 'KeyError' and 'KeyError' in record['traceback'])
    r.ok('opening_failure_keeps_category', failure_record(OpeningFailure('F9', 'x'))['category'] == 'F9')

    def entry_stop(function, name):
        with tempfile.TemporaryDirectory() as folder:
            caught = None
            try:
                function(folder)
            except Exception as exc:
                caught = exc
            path = Path(folder)/name
            record = load_decoded(path)['failure'] if path.is_file() else {}
        return caught, record
    # Narrow re-review MUST_FIX 2: the real step5 / step6e entries.
    caught, record = entry_stop(lambda f: step5(f, None, [_acc('a', 2e-5)], [], b, 'sha'), 'G4_FINAL_STOP.json')
    r.ok('step5_unclassified_is_f4_saved_chained', isinstance(caught, OpeningFailure) and caught.category == 'F4' and
         type(caught.__cause__).__name__ == 'TypeError' and record.get('category') == 'F4' and record.get('original_type') == 'TypeError',
         record=record)
    caught, record = entry_stop(lambda f: step6e(f, g4, [None]), 'G4_RECHECK_STOP.json')
    r.ok('step6e_unclassified_is_f4_saved_chained', isinstance(caught, OpeningFailure) and caught.category == 'F4' and
         type(caught.__cause__).__name__ == 'AttributeError' and record.get('category') == 'F4' and
         record.get('original_type') == 'AttributeError', record=record)
    full6 = [dict(stage='STEP6_GRU_DT', status='DONE', cpu_seconds=540000001.)]
    caught, record = entry_stop(lambda f: step6e(f, g4, supp(.5), gate=gate_for('STEP6_G4_RECHECK', full6, clock=Clock())),
                                'G4_RECHECK_STOP.json')
    r.ok('step6e_f9_keeps_category_saved', isinstance(caught, OpeningFailure) and caught.category == 'F9' and
         caught.__cause__ is None and record.get('category') == 'F9', record=record)
    caught, record = entry_stop(lambda f: step5(f, [_e(.05)], [_acc('a', 2e-5)], [], b, 'sha',
                                                gate=gate_for('STEP5_G4', [dict(stage='STEP5_G4', status='FAILED', cpu_seconds=540000001.)],
                                                              clock=Clock())), 'G4_FINAL_STOP.json')
    r.ok('step5_f9_keeps_category_saved', isinstance(caught, OpeningFailure) and caught.category == 'F9' and record.get('category') == 'F9',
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
            stops = sorted(Path(folder).glob('*_D11_FORMAL_STOP/FORMAL_STOP.json'))
            saved = json.loads(stops[0].read_text(encoding='utf-8')) if len(stops) == 1 else None
        return code, record, saved
    code, record, saved = formal_with(OSError('injected disk error'))
    r.ok('formal_stop_folder_and_json_written', saved is not None and saved == record and
         record.get('stop_folder', '').endswith('_D11_FORMAL_STOP'), record=record)
    r.ok('formal_entry_unclassified_is_f4_recorded', code == 2 and record.get('category') == 'F4' and
         record.get('original_type') == 'OSError' and 'injected disk error' in record.get('traceback', '') and
         'direct cause' in record.get('traceback', ''), record=record)
    code, record, saved = formal_with(OpeningFailure('F9', 'injected F9'))
    r.ok('formal_entry_f9_keeps_category', code == 2 and record.get('category') == 'F9' and (saved or {}).get('category') == 'F9',
         record=record)
    code, record, saved = formal_with(OSError('x'), runs=lambda tmp: tmp/'missing'/'runs')
    r.ok('formal_stop_folder_failure_falls_back_to_stderr', code == 2 and saved is None and record.get('category') == 'F4' and
         record.get('stop_folder') is None and 'FileNotFoundError' in record.get('stop_folder_not_created', ''), record=record)
    hist = [dict(stage='STEP5_G4', status='FAILED', cpu_seconds=540000001.)]
    r.ok('step5_failed_history_over_limit_refuses', not gate_for('STEP5_G4', hist, clock=Clock()).may_dispatch())
    hist = [dict(stage='STEP5_G4', status='FAILED', cpu_seconds=300.), dict(stage='STEP5_G4', status='DONE', cpu_seconds=200.),
            dict(stage='STEP6_GRU_DT', status='DONE', cpu_seconds=9e9)]
    g5b = gate_for('STEP5_G4', hist, unrecorded_seconds=40., clock=Clock())
    with tempfile.TemporaryDirectory() as folder:
        out5, _ = step5(folder, [_e(.05)], [_acc('a', 2e-5)], [], b, 'sha', gate=g5b)
        cost5 = load_decoded(Path(folder)/'COST.json')
        r.ok('step5_spent_exactly_540_dispatches', g5b.prior == 540. and cost5['status'] == 'COMPLETE' and cost5['spent_seconds'] == 540.)
    with tempfile.TemporaryDirectory() as folder:
        r.ok('step5_over_limit_is_f9', _raises(lambda: step5(folder, [_e(.05)], [_acc('a', 2e-5)], [], b, 'sha', gate=g5), 'F9') and
             not (Path(folder)/'G4_FINAL.json').exists())
    csv_m1 = ('card,variable,E_use,gated,gate,passed\nx,h,1e-13,False,,True\nx,eps_total,1.5e-5,True,0.0001,True\nx,p,2e-5,False,,True\n').encode()
    got = parse_accuracy(csv_m1)
    r.ok('parse_accuracy_m1', got['E_use'] == 1.5e-5 and got['passed'] and got['reported'] == dict(h=1e-13, p=2e-5) and got['counted_rows'] == 3)
    r.ok('parse_accuracy_ambiguous_gate_stops', _raises(lambda: parse_accuracy(csv_m1.replace(b'x,p,2e-5,False', b'x,p,2e-5,True')), 'F4'))
    # Shape of generate_datasets.scope_y0_refinement: own-gate y0 row (gate 1) beside eps_total.
    csv_y0 = csv_m1 + b'x,y0_over_Ty,6.5,True,1.0,True\nx,y0_over_Ty_all_rest_diagnostic,9.0,False,1.0,True\n'
    got = parse_accuracy(csv_y0)
    r.ok('parse_accuracy_y0_own_gate', got['E_use'] == 1.5e-5 and got['passed'] and got['own_gate_failed'] == [] and
         got['counted_rows'] == 3 and got['failed_rows'] == 0)
    got = parse_accuracy(csv_y0.replace(b'6.5,True,1.0,True', b'6.5,True,1.0,False'))
    r.ok('parse_accuracy_y0_failed_reported', got['E_use'] == 1.5e-5 and got['passed'] and got['own_gate_failed'] == ['y0_over_Ty'] and
         got['failed_rows'] == 0)
    r.ok('parse_accuracy_two_y0_stops', _raises(lambda: parse_accuracy(csv_y0 + b'x,y0_over_Ty,1,True,1.0,True\n'), 'F4'))
    r.ok('parse_accuracy_two_eps_stops', _raises(lambda: parse_accuracy(csv_y0 + b'x,eps_total,1e-6,True,0.0001,True\n'), 'F4'))
    r.ok('parse_accuracy_y0_without_eps_stops', _raises(lambda: parse_accuracy(csv_y0.replace(b'x,eps_total,1.5e-5,True', b'x,eps_total,1.5e-5,False')), 'F4'))
    # Shape of generate_datasets.scope_y0_band (S2/axis U3): no E_use, quoted text gate, own passed.
    csv_band = csv_y0 + b'x,a6_tstar_band_robustness,,True,"all five variants in [1e-7,1e3] s; delta <= m/10",True\n'
    got = parse_accuracy(csv_band)
    r.ok('parse_accuracy_three_gated_kinds', got['E_use'] == 1.5e-5 and got['passed'] and got['own_gate_failed'] == [] and
         got['counted_rows'] == 3 and got['failed_rows'] == 0 and got['reported'] == dict(h=1e-13, p=2e-5))
    got = parse_accuracy(csv_band.replace(b'm/10",True', b'm/10",False').replace(b'6.5,True,1.0,True', b'6.5,True,1.0,False'))
    r.ok('parse_accuracy_band_failed_reported', got['E_use'] == 1.5e-5 and got['own_gate_failed'] == ['a6_tstar_band_robustness', 'y0_over_Ty'] and
         got['failed_rows'] == 0)
    r.ok('parse_accuracy_unknown_gated_still_stops', _raises(lambda: parse_accuracy(csv_band + b'x,VE_independent,1e-9,True,0.0001,True\n'), 'F4'))
    csv_m3 = b'level,divisions,sigma_error,passed\n0,1,2e-16,True\n1,2,3e-16,True\n'
    got = parse_accuracy(csv_m3)
    r.ok('parse_accuracy_m3', got['kind'] == 'M3' and got['sigma_error'] == 3e-16 and got['E_use'] is None)
    # Real files: `difference` is a non-negative L2 relative difference, `absolute_difference` a max|Δ| (other units).
    csv_s = (b'card,variable,difference,absolute_difference,gated,gate,passed\nx,h,0.0,0.0,True,,True\n'
             b'x,eps_total,1e-12,7e-12,True,1e-06,True\nx,eps_total,5e-12,2e-12,True,1e-06,True\nx,y0_over_Ty,1e-9,1e-9,True,0.01,False\n')
    got = parse_sensitivity(csv_s)
    r.ok('parse_sensitivity_uses_relative_difference', got['eps_difference'] == 5e-12 and got['other_gated_failed'] == 1 and
         got['y0_sensitivity_failed'] == 1)
    ok_row = _acc('a', 1e-7)
    r.ok('evaluate_own_gate_pass_unchanged', evaluate(.05, [ok_row, dict(_acc('b', 1e-7), own_gate_failed=[], y0_sensitivity_failed=0)], [], 0.)['status'] == 'PASS')
    out = evaluate(.05, [ok_row, dict(_acc('b', 1e-7), own_gate_failed=['y0_over_Ty'], y0_sensitivity_failed=0),
                         dict(_acc('c', 1e-7), own_gate_failed=[], y0_sensitivity_failed=2),
                         dict(_acc('d', 1e-7, in_decision=False), own_gate_failed=['y0_over_Ty'])], [], 0.)
    r.ok('evaluate_own_gate_failure_stops', out['status'] == 'STOP_AUTHOR' and
         [x for x in out['stop_to_author'] if x['kind'] == 'own_gate_passed_false'][0]['paths'] == ['b', 'c'] and out['precision_overrides'] == [])
    lock = [dict(material='M1', test_role='ID', key='main/ID/03', relative_path='a', family='M1/main/ID'),
            dict(material='M1', test_role='axis_UT', key='main/UT/x', relative_path='b', family='M1/main/axis_UT'),
            dict(material='M1', test_role='axis_UT', key='main/UT/y', relative_path='c', family='M1/main/axis_UT'),
            dict(material='M1', test_role='axis_amplitude', key='main/amp/z', relative_path='d', family='M1/main/axis_amplitude'),
            dict(material='M1', test_role='new_prefix', key='S1/new', relative_path='e', family='M1/S1/new_prefix'),
            dict(material='M1', test_role='axis', key='S2/x', relative_path='f', family='M1/S2/axis'),
            dict(material='M1', test_role='axis', key='S2/y', relative_path='g', family='M1/S2/axis'),
            dict(material='M3', test_role='ID', key='main/ID/00', relative_path='h', family='M3/main/ID')]
    specs = dict(a=dict(metadata=dict()), b=dict(metadata=dict(UT=200)), c=dict(metadata=dict(UT=2)), d=dict(metadata=dict()), e=dict(metadata=dict()),
                 f=dict(metadata=dict(UT=5)), g=dict(metadata=dict(UT=2)), h=dict(metadata=dict()))
    cat = {x['relative_path']: x for x in path_catalog(lock, specs)}
    r.ok('catalog_scope', [k for k in 'abcdefgh' if cat[k]['in_decision']] == ['a', 'b', 'e', 'f'] and cat['b']['value'] == 200 and cat['h']['predictions'] == [])
    asked = []

    def fake_read(row, name):
        asked.append((row['relative_path'], name))
        return csv_m3 if row['material'] == 'M3' else (csv_m1 if name == 'ACCURACY.csv' else csv_s)
    collected = collect_accuracy([cat['a'], cat['h']], fake_read)
    r.ok('collect_no_sensitivity_for_m3', asked == [('a', 'ACCURACY.csv'), ('a', 'SENSITIVITY.csv'), ('h', 'ACCURACY.csv')] and
         collected[0]['eps_difference'] == 5e-12 and collected[1]['in_decision'] is False)
    with tempfile.TemporaryDirectory() as folder:
        step5(folder, [_e(.05)], [_acc('a', 2e-5)], [dict(value=3e-6)], b, 'sha')
        loaded = load_decoded(Path(folder)/'G4_FINAL.json')
        r.ok('written_record_decodes', loaded['e_min'] == .05 and loaded['G'] == 1e-4 and loaded['e2_refine_output_diff'][0]['value'] == 3e-6)
        out, _ = step6e(folder, loaded, supp(.5))
        r.ok('6e_runs_on_written_step5_record', out['status'] == 'PASS' and out['e_min'] == .05)
    return r


# --------------------------------------------------------------------------------------
# Smoke: reproduce G_RECHECK_ZH.md (validation proxy of e_min, 288 train/validation paths)
# --------------------------------------------------------------------------------------
RUNS = ROOT/'m1/runs'
FORMAL = RUNS/'20261031-061224-575372_FORMAL'
E2_MAIN = RUNS/'20261102-005121-349133_E2_FORMAL'
S1_P1 = ROOT/'S1_PHASE1_RETURN_20261103/20261103-071511-485516_S1_TRAIN_PHASE1'
# G_RECHECK_ZH.md section 1: (run, task pattern, seeds, value, N, seed)
SECTION_1 = (('main GRU', FORMAL, 'M1_main_GRU_N{n:02d}_seed{s:02d}_c10', range(5), .00866, 64, 2),
             ('main RNO', FORMAL, 'M1_main_RNO_N{n:02d}_seed{s:02d}_c02', range(5), .02227, 64, 0),
             ('main window', FORMAL, 'M1_main_window_N{n:02d}_seed{s:02d}_c12', range(5), .10696, 64, 4),
             ('F0 GRU', FORMAL, 'M1_S2_F0_GRU_N{n:02d}_seed{s:02d}_c10', range(20, 25), .00996, 32, 20),
             ('F0 RNO', FORMAL, 'M1_S2_F0_RNO_N{n:02d}_seed{s:02d}_c01', range(20, 25), .02415, 64, 23),
             ('M3 GRU', FORMAL, 'M3_main_GRU_N{n:02d}_seed{s:02d}_c09', range(5), .04931, 64, 1),
             ('M3 RNO', FORMAL, 'M3_main_RNO_N{n:02d}_seed{s:02d}_c05', range(5), .05210, 64, 2),
             ('main e2', E2_MAIN, 'M1_main_e2_N{n:02d}_seed{s:02d}_c12', range(5), .00979, 64, 4),
             ('S1 GRU', S1_P1, 'M1_main_GRU_S1_N{n:02d}_seed{s:02d}_c10', range(10, 15), .00730, 64, 10),
             ('S1 RNO', S1_P1, 'M1_main_RNO_S1_N{n:02d}_seed{s:02d}_c02', range(10, 15), .02220, 16, 11))
NS = (4, 8, 16, 32, 64)


def round_sig(x, digits):
    return float('%.*g' % (digits, x))


def proxy_table():
    rows = []
    for label, run, pattern, seeds, expected, en, es in SECTION_1:
        found = []
        for n in NS:
            for s in seeds:
                result = run/pattern.format(n=n, s=s)/'RESULT.json'
                if result.is_file():
                    state = json.loads(result.read_text(encoding='utf-8'))['state']
                    found.append((float.fromhex(state['mc3']['best']['hex']), n, s))
        best = min(found)
        rows.append(dict(label=label, tasks=len(found), minimum=best[0], N=best[1], seed=best[2], recorded=expected, recorded_N=en, recorded_seed=es,
                         reproduces=round(best[0], 5) == expected and (best[1], best[2]) == (en, es)))
    return rows


def accuracy_table(reader):
    """Section 2: every train/validation path of the G2 whitelist, through D2."""
    per = {}
    counted = failed = 0
    for relative, entry in reader.catalog.whitelist.items():
        family = entry['family']
        got = parse_accuracy(reader.read_training(relative, family, 'ACCURACY.csv'))
        slot = per.setdefault(family, dict(paths=0, gated_max=None, reported_max={}, sigma_max=None, eps_diff_max=None, failed=0))
        slot['paths'] += 1
        slot['failed'] += got['failed_rows']
        if family != 'M3/main':
            counted += got['counted_rows']
            failed += got['failed_rows']
            slot['gated_max'] = max(got['E_use'], slot['gated_max'] or 0.)
            for k, v in got['reported'].items():
                slot['reported_max'][k] = max(v, slot['reported_max'].get(k, 0.))
            sens = parse_sensitivity(reader.read_training(relative, family, 'SENSITIVITY.csv'))
            slot['eps_diff_max'] = max(sens['eps_difference'], slot['eps_diff_max'] or 0.)
        else:
            slot['sigma_max'] = max(got['sigma_error'], slot['sigma_max'] or 0.)
            for k, v in got['column_max'].items():
                slot['reported_max'][k] = max(v, slot['reported_max'].get(k, 0.))
    return dict(per_family=per, counted=counted, failed=failed)


E1_RECORD = 'main_benchmark/engineering_records/2026-10-31T031632_537867+0000_E1_G4'


def e1_table():
    """G_RECHECK_ZH.md section 2, E1 rows: the finite-reference groups."""
    finite = n = 0
    largest, reference, tight = 0., 0., 0.
    for path in sorted((ROOT/E1_RECORD).glob('*_RESULT.json')):
        record = decode_tree(ledger.strict_json(path.read_bytes()))
        n += 1
        if record['excluded_reference_nonfinite']:
            continue
        finite += 1
        largest = max([largest]+[t['E_use'] for t in record['tiers']])
        reference = max([reference]+[t['reference_difference'] for t in record['tiers']])
        tight = max([tight]+[abs(x) for x in record['ordinary_tight']])
    return dict(results=n, finite_groups=finite, E_use=largest, reference_difference=reference, ordinary_tight=tight)


def b_tight_difference(summary):
    return max(float.fromhex(item['difference']['value']['hex']) for group in summary['groups'] for card in group['cards'].values()
               for item in card['accuracy']['ordinary_tight'])


def smoke(out):
    GD.thread_setup()
    reader = d2.TestReader(stage='SMOKE')
    report = {}
    refused = []
    for relative, family in (('M1/main/ID/00', 'M1/main'), ('M1/main/axis_UT/11', 'M1/main'), ('M1/S1/new_prefix/00', 'M1/main'),
                             ('M1/S2/axis/11', 'M1/S2/F0'), ('M3/main/ID/00', 'M3/main')):
        try:
            reader.read_training(relative, family, 'ACCURACY.csv')
            refused.append(dict(relative=relative, category=None))
        except OpeningFailure as exc:
            refused.append(dict(relative=relative, category=exc.category))
    report['rejection'] = refused
    need(all(r['category'] == 'F10' for r in refused), 'Test path not refused', 'F4', rows=refused)
    specs = GD.registry()
    catalog = path_catalog(list(reader.catalog.tests.values()), specs)
    report['catalog'] = dict(paths=len(catalog), in_decision=sum(x['in_decision'] for x in catalog),
                             test_files_opened=0)
    need(sum(x['in_decision'] for x in catalog) == 28, 'Decision paths differ from 0.4 rule 7', 'F4', count=report['catalog']['in_decision'])
    rows = proxy_table()
    report['section_1'] = rows
    main_only = min(x['minimum'] for x in rows if x['label'] in ('main GRU', 'main RNO', 'main window', 'main e2'))
    with_s1 = min(main_only, *(x['minimum'] for x in rows if x['label'].startswith('S1')))
    report['g_proxy_main'] = dict(e=main_only, G=gate_of(main_only), recorded=8.66e-5, reproduces=round_sig(gate_of(main_only), 3) == 8.66e-5)
    report['g_proxy_with_s1'] = dict(e=with_s1, G=gate_of(with_s1), recorded=7.30e-5, reproduces=round_sig(gate_of(with_s1), 3) == 7.30e-5)
    table = accuracy_table(reader)
    report['section_2'] = table
    per = table['per_family']
    report['section_2_checks'] = dict(
        gated=dict(main=per['M1/main']['gated_max'], recorded_main=1.35e-5, F0=per['M1/S2/F0']['gated_max'], recorded_F0=1.93e-5,
                   Fx=per['M1/S2/Fx']['gated_max'], recorded_Fx=2.64e-5,
                   reproduces=[round_sig(per['M1/main']['gated_max'], 3) == 1.35e-5, round_sig(per['M1/S2/F0']['gated_max'], 3) == 1.93e-5,
                               round_sig(per['M1/S2/Fx']['gated_max'], 3) == 2.64e-5]),
        nongated_fx_qvp=dict(value=per['M1/S2/Fx']['reported_max'].get('qvp'), recorded=3.75e-5,
                             reproduces=round_sig(per['M1/S2/Fx']['reported_max'].get('qvp'), 3) == 3.75e-5),
        m3_columns=dict(values=per['M3/main']['reported_max'], recorded='<= 7.6e-16 (σ 误差等)',
                        largest=max(per['M3/main']['reported_max'].values()),
                        within_record=max(per['M3/main']['reported_max'].values()) <= 7.6e-16,
                        equals_record=round_sig(max(per['M3/main']['reported_max'].values()), 2) == 7.6e-16),
        failed_rows=dict(failed=table['failed'], counted=table['counted'], recorded='0 / 1296', reproduces=(table['failed'], table['counted']) == (0, 1296)))
    raw = (ROOT/B_SUMMARY).read_bytes()
    summary = json.loads(raw)
    value = b_checkpoint_value(summary)
    report['b_checkpoint'] = dict(sha256=sha(raw), value=value, recorded=B_RECORD, reproduces=round_sig(value, 8) == B_RECORD)
    e1 = e1_table()
    tight = max(b_tight_difference(summary), e1['ordinary_tight'])
    report['e1'] = dict(e1, recorded=dict(E_use=1.69e-5, reference_difference=6.38e-5, finite_groups=19),
                        reproduces=dict(E_use=round_sig(e1['E_use'], 3) == 1.69e-5, reference_difference=round_sig(e1['reference_difference'], 3) == 6.38e-5,
                                        finite_groups=e1['finite_groups'] == 19))
    report['ordinary_tight'] = dict(b=b_tight_difference(summary), e1=e1['ordinary_tight'], largest=tight, recorded=1.6e-12, reproduces=round_sig(tight, 2) == 1.6e-12)
    report['e1_line'] = dict(line=E1_LINE, from_reference=e1['reference_difference']/.01, reproduces=round_sig(e1['reference_difference']/.01, 3) == E1_LINE)
    report['e2_h02_line'] = dict(line=E2_H02_LINE, recorded_estimate=2.8e-5, note='文字记录（TEST_LOG:139），D11 不重算')
    report['g_recheck_sha256'] = sha((ROOT/'main_benchmark/G_RECHECK_ZH.md').read_bytes())
    # The proxy run of the F7 logic: no test accuracy exists here, only the recorded proxies.
    proxy_accuracy = [dict(relative_path=family, family=family, axis='proxy', value=None, material='M1', in_decision=True, predictions=[],
                           E_use=slot['gated_max'], passed=True, eps_difference=slot['eps_diff_max'], kind='M1')
                      for family, slot in per.items() if slot['gated_max'] is not None]
    outcome = evaluate(with_s1, proxy_accuracy, [], value)
    report['proxy_evaluation'] = outcome
    report['test_entries'] = [r for r in reader.reads if r.get('path', '').rsplit('/', 1)[0] in reader.catalog.tests]
    need(not report['test_entries'], 'Test path in READS', 'F10', entries=report['test_entries'])
    report['reads'] = reader.summary()
    reader.write_reads(out/'READS.json')
    checks = reproduction_flags(report)
    report['reproduction'] = checks
    need(all(checks.values()), 'G_RECHECK_ZH.md not reproduced', 'F4', failed=[k for k, v in checks.items() if not v])
    return report


def reproduction_flags(report):
    """Every number of G_RECHECK_ZH.md this smoke recomputes (2.8e-5 is a text estimate, not recomputed)."""
    s2 = report['section_2_checks']
    flags = {'section_1/'+row['label']: row['reproduces'] for row in report['section_1']}
    flags.update({'g_proxy_main': report['g_proxy_main']['reproduces'], 'g_proxy_with_s1': report['g_proxy_with_s1']['reproduces'],
                  'gated_main': s2['gated']['reproduces'][0], 'gated_F0': s2['gated']['reproduces'][1], 'gated_Fx': s2['gated']['reproduces'][2],
                  'nongated_fx_qvp': s2['nongated_fx_qvp']['reproduces'], 'm3_within': s2['m3_columns']['within_record'],
                  'm3_equals': s2['m3_columns']['equals_record'], 'failed_rows': s2['failed_rows']['reproduces'],
                  'b_checkpoint': report['b_checkpoint']['reproduces'], 'ordinary_tight': report['ordinary_tight']['reproduces'],
                  'e1_line': report['e1_line']['reproduces']})
    flags.update({'e1/'+k: v for k, v in report['e1']['reproduces'].items()})
    return flags


def write_manifest(out, outputs):
    payload = dict(schema='OPENING_RUN_MANIFEST_V1', stage='STEP5_G4', mode='TRAIN_VALIDATION_SMOKE', card=dict(CARD),
                   program=dict(path=ENTRY_FILES[0], sha256=sha(Path(__file__).read_bytes())), pinned=dict(PINNED),
                   loaded_project_modules=audit_loaded(), command=' '.join([sys.executable, '-B']+sys.argv), cwd=str(Path.cwd()),
                   utc=dt.datetime.now(dt.timezone.utc).isoformat(), python=sys.version, outputs=outputs)
    G3.dump_new(Path(out)/'MANIFEST.json', payload)


FORMAL_RUNS = ROOT/'m1/runs'      # unit tests point this at a temporary folder


def run_formal(entry, stream=None):
    """Formal entry wrapper (Astra 2026-11-10 narrow re-review MUST_FIX 1).  Any exception stops the entry: an
    OpeningFailure keeps its category (F1/F2/F4/F9...), anything else becomes F4 (OPENING_CARD:123).  The diagnostic
    record is written first to a new failure folder FORMAL_RUNS/<UTC>_D11_FORMAL_STOP/FORMAL_STOP.json (same
    pattern as the retrieval preflight failure), then as one FORMAL_STOP_RECORD line on stderr with the same JSON;
    the entry exits with code 2.  If the folder or file cannot be written, the record says so and stderr is kept."""
    stream = sys.stderr if stream is None else stream
    try:
        entry()
    except Exception as exc:
        record = failure_record(exc)
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        folder = Path(FORMAL_RUNS)/(stamp+'_D11_FORMAL_STOP')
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


STEP5_ROLES = ('ERRORS.json', 'STABILITY.json')
STEP6E_ROLES = ('G4_FINAL.json', 'TABLE.json')
FORMAL_STAGES = {'STEP5_G4': STEP5_ROLES, 'STEP6_G4_RECHECK': STEP6E_ROLES}


def load_stage_tables(by_role):
    """Read locked G3.dump_new tables as numbers; provenance hashes remain over file bytes."""
    return {role: decode_tree(ledger.strict_json(Path(item['path']).read_bytes()))
            for role, item in by_role.items()}


def run_step5_stage(out, reader, tables, gate=None):
    """STEP5 body: ERRORS + STABILITY + TEST_LOCK accuracy -> G4_FINAL.json (README_D11 :53)."""
    errors = tables['ERRORS.json']
    errors_rows = errors.get('rows') if isinstance(errors, dict) else errors
    stability = tables['STABILITY.json']
    need(isinstance(errors_rows, list) and errors_rows, 'ERRORS.json has no rows', 'F2')
    need(isinstance(stability, dict), 'STABILITY.json is not an object', 'F2')
    e2 = stability.get('e2_refine_output_diff')
    need(isinstance(e2, list) and bool(e2), 'STABILITY.json carries no e2_refine_output_diff', 'F2')
    catalog = path_catalog(list(reader.catalog.tests.values()), GD.registry())
    purpose = d2.STAGE_PURPOSE['STEP5_G4']
    accuracy = collect_accuracy(catalog, lambda row, name: reader.read_metadata(
        row['relative_path'], name, purpose=purpose))
    raw = (ROOT/B_SUMMARY).read_bytes()
    summary = ledger.strict_json(raw)
    b_value = b_checkpoint_value(summary)
    g_recheck_sha = sha((ROOT/'main_benchmark/G_RECHECK_ZH.md').read_bytes())
    outcome, digest = step5(out, errors_rows, accuracy, e2, b_value, g_recheck_sha, gate=gate,
                            b_summary=dict(path=B_SUMMARY, sha256=sha(raw)))
    return dict(outcome=outcome, sha256=digest)


def run_step6e_stage(out, tables, gate=None):
    """STEP6_G4_RECHECK body: G4_FINAL + SUPP_GRU_DT TABLE -> G4_RECHECK.json (card :83)."""
    g4 = tables['G4_FINAL.json']
    table = tables['TABLE.json']
    rows = table.get('rows') if isinstance(table, dict) else table
    need(isinstance(g4, dict) and isinstance(rows, list) and rows, 'G4 recheck inputs missing', 'F2')
    outcome, digest = step6e(out, g4, rows, gate=gate)
    return dict(outcome=outcome, sha256=digest)


def _card_category(category):
    """Session failures must carry a card category (ledger.py:304, :1241); author 2026-11-11: F1 -> F3."""
    if category in ledger.FAIL_CATEGORIES:
        return category
    return 'F3' if category == 'F1' else 'F4'


def formal_entry(args):
    """Formal D11 entry (README_D1_FIX §2): gates, one run, G4_FINAL or G4_RECHECK, DONE/FAILED."""
    stage = args.stage
    need(stage in FORMAL_STAGES, 'D11 does not write this stage', 'F4', stage=stage)
    ledger.card_seals()
    ledger.verify_pins(PINNED)
    audit_loaded()
    ledger.formal_ready(stage)           # author gate before the chain reads TEST_LOG (README_D1_FIX 2)
    chain, anchor, rows = _formal_chain(Path(args.ledger).parent)
    inputs = chain.fixed_inputs(stage, rows, chain.void)
    ledger.verify_open_binding(chain, args.record, anchor=anchor, stage=stage, inputs=inputs)
    gate = gate_for(stage, rows, chain=chain)
    session = ledger.begin_stage(chain, stage, anchor=anchor, inputs=inputs, run_dir=Path(args.run_dir),
                                 program=Path(__file__).resolve())
    gate.attach(session.run_dir/'COST.json')
    gate.write('RUNNING')
    try:
        by_role = {item['role']: item for item in inputs}
        need(all(role in by_role for role in FORMAL_STAGES[stage]), 'D11 fixed inputs missing',
             missing=[r for r in FORMAL_STAGES[stage] if r not in by_role])
        tables = load_stage_tables(by_role)
        if stage == 'STEP5_G4':
            reader = d2.TestReader(formal=True, stage=stage, chain=chain, record=args.record,
                                   anchor=anchor, inputs=inputs, run_dir=session.run_dir)
            result = run_step5_stage(session.run_dir, reader, tables, gate=gate)
            reader.write_reads(session.run_dir/'READS.json')
            name = 'G4_FINAL.json'
        else:
            result = run_step6e_stage(session.run_dir, tables, gate=gate)
            # STEP6 reads no test data; ledger.py:1209-1210 requires READS, as in STEP0_CLOSE (:1312).
            ledger.write_new(session.run_dir/'READS.json', [])
            name = 'G4_RECHECK.json'
        write_manifest(session.run_dir, {name: result['sha256']})
        session.done([(name, session.run_dir/name)])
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
                         dict(stage=stage, category=category,
                              message=str(exc), details=details))
        if not (session.run_dir/'MANIFEST.json').exists():
            ledger.write_new(session.run_dir/'MANIFEST.json', dict(schema='OPENING_RUN_MANIFEST_V1',
                                                                   stage=stage, mode='formal', status='FAILED'))
        if not (session.run_dir/'READS.json').exists():
            ledger.write_new(session.run_dir/'READS.json', [])
        os.rename(session.run_dir, session.run_dir.with_name(session.run_dir.name+'_FAILED'))
        session.failed()
        raise


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='D11 G4 final check')
    parser.add_argument('--unit', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--formal', action='store_true')
    parser.add_argument('--stage', default='STEP5_G4')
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
        out = ROOT/'m1/runs'/(stamp+'_D11_G4_SMOKE')
        out.mkdir(parents=False, exist_ok=False)
        print('RUN', out, flush=True)
        payload, failure = dict(), None
        try:
            unit = unit_tests()
            payload['unit'] = dict(passed=unit.passed, tests=len(unit.rows), failed=[r for r in unit.rows if not r['ok']])
            need(unit.passed, 'Unit tests failed', 'F4')
            payload.update(smoke(out))
        except Exception as exc:     # the failure belongs in the run directory (OPENING_CARD:125,135)
            failure = failure_record(exc)
            print('FAILED', failure['message'], flush=True)
        payload['failure'] = failure
        G3.dump_new(out/'SMOKE.json', payload)
        write_manifest(out, {})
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
