"""D3 smoke on real training/validation files (OPENING_CARD:281-282); no test path is opened.

    python -B -c "import ast,pathlib,sys;p=pathlib.Path('execution_stage3/opening/test_forward.py').resolve();t=ast.parse(p.read_text(encoding='utf-8'));ns=dict(__file__=str(p));exec(compile(ast.Module(body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='launch_smoke'],type_ignores=[]),'d3-launch','exec'),ns);sys.exit(ns['launch_smoke']())"

Run from the project root.  A new directory m1/runs/<UTC>_D3_FORWARD_SMOKE is created.

Checks: card input against the stored path; D3 forward against the training kernel, bit for bit
(N4 and N64, every family/model whose checkpoint is on this machine); D3+D4 recomputation of the
best mc3 validation score against RESULT.json (hex; else relative difference <= 1e-12, recorded,
author decision Q14); B training loss against the calibration record; M3 drift against m3_dt.
"""
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# The launcher's stdlib preflight checks every pin (d3_d4_common included) before project code runs.
_entry = ROOT/'execution_stage3/opening/test_forward.py'
if os.environ.get('D3_SMOKE_PREFLIGHT') != hashlib.sha256(_entry.read_bytes()).hexdigest():
    raise RuntimeError('Launch through the -c command in the docstring (stdlib preflight, then D3)')
from execution_stage3.opening import d3_d4_common as d34             # noqa: E402 (hash checked)
from execution_stage3.opening import test_forward as d3                # noqa: E402
from execution_stage3.m3_dt import m3_dt                               # noqa: E402
from execution_stage3.d3 import d3_model                               # noqa: E402
from main_benchmark import b_numba as bn                               # noqa: E402
from main_benchmark import learning_numba                              # noqa: E402
from main_benchmark.b_calibration_data import root_budget              # noqa: E402
from main_benchmark.b_checkpoint_verify import checkpoints as b_checkpoints  # noqa: E402
from main_benchmark.learning_models import torch_evaluate, initialize  # noqa: E402

d2, np, GD, G3 = d3.d2, d3.np, d3.GD, d3.G3
ledger, need, sha = d3.ledger, d3.need, d3.sha
P = d2.SMOKE_PURPOSE
M3_SMOKE = ROOT/'execution_stage3/m3_dt/smoke_20261107-063715/SMOKE.json'
M3_SMOKE_SHA = '9f208817fba05079ddf45ca6e0e5785a10e18168984d690178af7776b8c0d3f3'
LOCAL_PAIRS = (('main', 'GRU'), ('main', 'window'), ('main', 'RNO'), ('main', 'e2'),
               ('F0', 'GRU'), ('F0', 'RNO'), ('F0', 'D3'), ('Fx', 'D3'), ('M3', 'GRU'), ('M3', 'RNO'))
B_PAIRS = (('main', 'B1'), ('main', 'B2'), ('main', 'B3'), ('F0', 'B2'), ('Fx', 'B2'))
NOT_LOCAL = (('S1', 'GRU'), ('S1', 'RNO'), ('S1', 'e2'), ('F0', 'e2'), ('Fx', 'GRU'), ('Fx', 'RNO'), ('Fx', 'e2'))
REL_LIMIT = 1e-12     # OPENING_CARD:282, author decision Q14
VARIANT_SAMPLES = (('main', 'RNO', ('M_rno025', 'JOINT')), ('main', 'e2', ('M_e2refine', 'M_e2tight', 'JOINT')),
                   ('F0', 'D3', ('M_d3_025', 'M_d3_0125', 'JOINT')), ('main', 'B1', ('M_bhalf', 'M_btight', 'JOINT')),
                   ('main', 'B2', ('M_bhalf', 'M_btight', 'JOINT')), ('main', 'B3', ('M_bhalf', 'M_btight', 'JOINT')),
                   ('M3', 'RNO', ('M_rno025',)))
REFUSED = (('M1/main/ID/00', 'M1/main'), ('M1/main/axis_UT/11', 'M1/main'), ('M1/S1/new_prefix/00', 'M1/main'),
           ('M1/S2/axis/11', 'M1/S2/F0'), ('M3/main/ID/00', 'M3/main'), ('M3/main/H_el/03', 'M3/main'))


def bits_equal(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.array_equal(a.view(np.uint64), b.view(np.uint64)))


def first_seed(family, model, n):
    if family == 'Fx' and model == 'D3' and n == 64:
        return 21            # seed 20 has no selectable checkpoint (OPENING_CARD:342)
    return d3.SEEDS[family][0]


def training_kernel(cell, path, modules):
    """The kernel exactly as the training Objective calls it, on the stored path."""
    model, theta, norm = cell['model'], cell['theta'], cell['norm']
    if model in ('GRU', 'window'):
        return torch_evaluate(modules.get(model), theta, path, norm, gradient=False)[2]
    if model in ('RNO', 'e2'):
        return learning_numba.evaluate(model, theta, path, norm, False, None, True)[2]
    if model == 'D3':
        return d3_model.evaluate(theta, path, norm, False, None, False)[2]
    rms = norm
    budget = root_budget(model, theta, rms, path['duration'], path['nodes'])
    return bn.simulate(model, theta, bn.prepare_path(path['table']), budget)['left']


def check_card(path, card):
    return dict(t=bits_equal(path['t'], card['t']), x=bits_equal(path['x'], card['x']),
                xr=bits_equal(path['xr'], card['xr']))


def smoke_rows(reader, data, n):
    train = reader.training.rows(data, n)[0]['relative_path']
    val = reader.training.validation_rows(data, 'mc3')[0]['relative_path']
    return ((train, 'train'), (val, 'validation'))


def get_cell(family, model, n, seed, reader):
    cell = d3.load_cell(family, model, n, seed, reader.training)
    if model in d3.B_MODELS and cell['status'] == 'OK':
        cell['norm'] = reader.training.norm(d3.FAMILY_DATA[family], n)['rms']
    return cell


def path_entries(rels):
    return [dict(path_key=rel, relative_path=rel, axis='ID', value=i) for i, rel in enumerate(rels)]


def kernel_comparison(reader, specs, scope, modules):
    rows = []
    for family, model in LOCAL_PAIRS+B_PAIRS:
        data = d3.FAMILY_DATA[family]
        for n in (4, 64):
            seed = None if model in d3.B_MODELS else first_seed(family, model, n)
            cell = get_cell(family, model, n, seed, reader)
            need(cell['status'] == 'OK', 'Local cell failed to load', 'F4', family=family, model=model, n=n)
            for rel, role in smoke_rows(reader, data, n):
                scope.admit(rel)
                path = reader.training.load(data, rel, P)
                card = d3.card_input(specs[rel])
                inputs_ok = check_card(path, card)
                y_card = d3.run_kernel(cell, card, 'base', modules, reader.training)
                y_train = training_kernel(cell, path, modules)
                rows.append(dict(family=family, model=model, N=n, seed=seed, path=rel, role=role, inputs=inputs_ok,
                                 bitwise=bits_equal(y_card, y_train), nodes=int(card['nodes'])))
                print('KERNEL', family, model, n, role, rows[-1]['bitwise'], flush=True)
    return rows


def mc3_recompute(reader, specs, scope, modules, out):
    """OPENING_CARD:282: predictions written by D3, read back and scored by D4."""
    results, all_rows = [], []
    folder = out/'mc3_predictions'
    folder.mkdir()
    for family, model in LOCAL_PAIRS:
        data = d3.FAMILY_DATA[family]
        for n in (4, 64):
            seed = first_seed(family, model, n)
            cell = get_cell(family, model, n, seed, reader)
            rels = [r['relative_path'] for r in reader.training.validation_rows(data, 'mc3')]
            index = d3.forward_cell(cell, 'base', path_entries(rels), folder, specs=specs, scope=scope,
                                    modules=modules, inputs=reader.training)
            need(all(r['status'] == 'OK' for r in index), 'Validation forward failed', 'F4', family=family, model=model, n=n)
            all_rows.extend(index)
            scores, term_rows = [], []
            for row in index:
                path = reader.training.load(data, row['relative_path'], P)
                t, y = d34.prediction_arrays(folder, row)
                need(bits_equal(t, path['t']), 'Prediction grid differs from the validation grid', 'F4')
                result = d34.relative_error(y, path['target'])
                need(isinstance(result['e'], float), 'Undefined validation error', 'F4')
                scores.append(result['e'])
                term_rows.append(dict(path=row['relative_path'], e=result['e']))
            score = math.fsum(scores)/len(scores)
            task = d3.TASKS[family, model]
            result_json = json.loads((task[0]/task[1].format(n=n, s=seed)/'RESULT.json').read_text(encoding='utf-8'))
            recorded = float.fromhex(result_json['state']['mc3']['best']['hex'])
            bitwise = score.hex() == recorded.hex()
            relative = abs(score-recorded)/abs(recorded)
            results.append(dict(family=family, model=model, N=n, seed=seed, recomputed=score, recorded=recorded,
                                recomputed_hex=score.hex(), recorded_hex=recorded.hex(), bitwise=bitwise,
                                relative_difference=relative, within_limit=relative <= REL_LIMIT,
                                paths=len(scores), terms=term_rows))
            print('MC3', family, model, n, seed, bitwise, relative, flush=True)
    # The written index must pass D4's own reader (OPENING_CARD:254; README_D4 约定 1-3).
    digest = d3.write_index(out/'PRED_INDEX.json', all_rows, stage='SMOKE', mode='smoke')
    _, loaded, loaded_sha = d34.load_index(out/'PRED_INDEX.json')
    need(loaded_sha == digest and len(loaded) == len(all_rows)
         and all(a['value'] == b['value'] and type(a['value']) is int for a, b in zip(loaded, all_rows)),
         'D4 did not read back the D3 index', 'F4')
    return results, dict(rows=len(loaded), sha256=digest, read_by_d4=True)


def b_loss_recompute(reader, specs, scope, modules):
    """N4 B cells: D3 forward + the training path loss against the calibration's best loss."""
    rows = []
    for family, model in B_PAIRS:
        data = d3.FAMILY_DATA[family]
        cell = get_cell(family, model, 4, None, reader)
        rms = reader.training.norm(data, 4)['rms']
        losses = []
        for r in reader.training.rows(data, 4, None):
            rel = r['relative_path']
            scope.admit(rel)
            path = reader.training.load(data, rel, P)
            y = d3.run_kernel(cell, d3.card_input(specs[rel]), 'base', modules, reader.training)
            denominator = np.linalg.norm(path['target']/rms)
            losses.append(float(np.linalg.norm((y-path['target'])/rms)/denominator))
        score = math.fsum(losses)/len(losses)
        recorded = float(d3.b_groups(data)[str((data, model, 4))]['best']['loss'])
        relative = abs(score-recorded)/abs(recorded)
        rows.append(dict(family=family, model=model, N=4, start=cell['start'], valid_starts=cell['valid_starts'],
                         recomputed_hex=score.hex(), recorded_hex=recorded.hex(), bitwise=score.hex() == recorded.hex(),
                         relative_difference=relative, within_limit=relative <= REL_LIMIT))
        print('BLOSS', family, model, rows[-1]['bitwise'], relative, flush=True)
    return rows


def b_source_check():
    """Selected B parameters read by D3 are those b_checkpoint_verify.checkpoints() reads."""
    bad = []
    for row in b_checkpoints():
        family = 'main' if row['family'] == 'M1/main' else 'F0'
        cell = d3.b_cell(family, row['model'], row['N'])
        if not (bits_equal(cell['theta'], row['theta']) and cell['start'] == row['start']):
            bad.append(row['key'])
    return dict(rows=20, mismatches=bad)


def m3_check(reader, specs, modules):
    """Drift: constructed hold card and untrained models, as m3_dt's own smoke does."""
    raw = M3_SMOKE.read_bytes()
    need(sha(raw) == M3_SMOKE_SHA, 'm3_dt smoke evidence SHA differs', 'F4')
    evidence = {r['model']: r for r in json.loads(raw)['constructed_card']}
    norm = reader.training.norm('M3/main', 4)
    rows = []
    spec_h = dict(material='M3', key='constructed/h', phases=[(0., 0.), (1., .01), (1.+7.3, .01)], metadata=dict(T=7.3, prefix='H_el'))
    card = d3.card_input(spec_h)
    d = m3_dt.d_grid(spec_h)
    grid_equal = bits_equal(card['t'], d['t']) and bits_equal(card['x'], d['x']) and card['hold_start'] == d['start']
    for model in ('GRU', 'RNO'):
        theta = initialize(model, 0, 1.)
        cell = dict(family='M3', model=model, N=4, seed=0, theta=theta, norm=norm)
        row = d3.drift_row(cell, 'H_el', 7.3, 'constructed', card, 'base', modules, reader.training)
        module = modules.get(model) if model == 'GRU' else None
        y_d = m3_dt.forward(model, module, theta, d, norm)
        direct = float(np.max(np.abs(y_d[d['start']+1:]-y_d[d['start']])))/100.
        recorded = float.fromhex(evidence[model]['drift_formal_D']['hex'])
        rows.append(dict(model=model, grid_equal=grid_equal, D3_hex=row['drift_formal_D'].hex(),
                         m3_dt_recomputed_hex=direct.hex(), m3_dt_smoke_hex=recorded.hex(),
                         equal_recomputed=row['drift_formal_D'].hex() == direct.hex(),
                         equal_smoke=row['drift_formal_D'].hex() == recorded.hex()))
        print('DRIFT', model, rows[-1]['equal_recomputed'], rows[-1]['equal_smoke'], flush=True)
    return rows


def m3_stored_grids(reader, specs, scope):
    """Card rule for the M3 random walk (README_D3 约定 3) on all M3 train/validation paths."""
    data = 'M3/main'
    rels = sorted({r['relative_path'] for n in d3.NS for r in reader.training.rows(data, n)} |
                  {r['relative_path'] for p in ('mc2', 'mc3') for r in reader.training.validation_rows(data, p)})
    bad = []
    for rel in rels:
        scope.admit(rel)
        path = reader.training.load(data, rel, P)
        result = check_card(path, d3.card_input(specs[rel]))
        if not all(result.values()):
            bad.append(rel)
    return dict(paths=len(rels), mismatches=bad)


def m1_stored_grids(reader, specs, scope):
    """main/F0/Fx: every train and validation path of each family, against the card table."""
    out = {}
    for data in ('M1/main', 'M1/S2/F0', 'M1/S2/Fx'):
        rels = sorted({r['relative_path'] for n in d3.NS for r in reader.training.rows(data, n)} |
                      {r['relative_path'] for p in ('mc2', 'mc3') for r in reader.training.validation_rows(data, p)})
        bad = []
        for rel in rels:
            scope.admit(rel)
            path = reader.training.load(data, rel, P)
            result = check_card(path, d3.card_input(specs[rel]))
            if not all(result.values()):
                bad.append(rel)
        out[data] = dict(paths=len(rels), mismatches=bad)
    return out


def variant_samples(reader, specs, scope, modules):
    rows = []
    for family, model, variants in VARIANT_SAMPLES:
        data = d3.FAMILY_DATA[family]
        seed = None if model in d3.B_MODELS else first_seed(family, model, 4)
        cell = get_cell(family, model, 4, seed, reader)
        rel = reader.training.validation_rows(data, 'mc3')[0]['relative_path']
        scope.admit(rel)
        card = d3.card_input(specs[rel])
        base = d3.run_kernel(cell, card, 'base', modules, reader.training)
        for variant in variants:
            y = d3.run_kernel(cell, card, variant, modules, reader.training)
            rows.append(dict(family=family, model=model, variant=variant, finite=bool(np.all(np.isfinite(y))),
                             differs_from_base=not bits_equal(base, y),
                             max_abs_difference=float(np.max(np.abs(y-base)))))
            print('VARIANT', family, model, variant, rows[-1]['finite'], rows[-1]['differs_from_base'], flush=True)
    return rows


def rejection(reader, specs, scope):
    rows = []
    for relative, family in REFUSED:
        record = dict(relative=relative, scope=None, reader=None)
        try:
            scope.admit(relative)
        except d3.OpeningFailure as exc:
            record['scope'] = exc.category
        try:
            reader.read_training(relative, family, 'MANIFEST.json')
        except d3.OpeningFailure as exc:
            record['reader'] = exc.category
        try:
            d3.forward_cell(d3.missing_cell('main', 'GRU', 4, 0, 'constructed'), 'base',
                            [dict(path_key='x', relative_path=relative, axis='ID', value=0)], '.',
                            specs=specs, scope=scope, modules=None, inputs=None)
            record['forward_cell'] = 'NOT_REFUSED'
        except d3.OpeningFailure as exc:
            record['forward_cell'] = exc.category
        rows.append(record)
    return rows


def catalog_checks(reader, specs):
    """TEST_LOCK catalogue and card metadata only: no test file is opened, no model is run."""
    lock = list(reader.catalog.tests.values())
    entries = {(r['material'], r['key']): d3.path_entry(r, specs[r['relative_path']]) for r in lock}
    counts = {}
    for e in entries.values():
        counts[e['axis']] = counts.get(e['axis'], 0)+1
    a = d3.plan('STEP2A_FORWARD', lock)
    c = d3.plan('STEP2C_REPORT', lock)
    rows_a, rows_c = sum(len(x) for _, x in a), sum(len(x) for _, x in c)
    pick = {'main/axis_UT/11': ('UT', 200), 'S2/axis/11': ('S2axis', 200), 'S1/new_prefix/00': ('S1', 200)}
    keys = {k: (entries['M1', k]['axis'], entries['M1', k]['value']) for k in pick}
    types = {k: type(entries['M1', k]['value']).__name__ for k in pick}
    expected = dict(ID=16, UT=13, order=4, amplitude=5, cycles=3, S1=1, S2axis=13, M3_ID=16, M3_H_el=11, M3_H_pl=11)
    need(counts == expected and rows_a == 7520 and rows_c == 3530 and keys == pick and set(types.values()) == {'int'},
         'Catalogue or plan differs from the card', 'F4', counts=counts, rows_a=rows_a, rows_c=rows_c, keys=keys)
    return dict(axis_counts=counts, step2a_rows=rows_a, step2a_cells=len(a), step2c_rows=rows_c, step2c_cells=len(c),
                drift_rows=len(d3.drift_plan())*22, keys=keys, value_types=types, test_files_opened=0)


def not_local(reader):
    """Checkpoint availability of the returned groups, read the way D3 reads them (README_D3 :73-74).

    The npz of these groups live in m1/retrieved_checkpoints/<run>/... (d3.retrieved_dir); the run
    record stays in the task directory.  2026-11-10: all five groups are bound and complete.
    """
    rows = []
    for family, model in NOT_LOCAL:
        entry = d3.TASKS[family, model]
        if entry is None:
            rows.append(dict(family=family, model=model, status='未完成，待训练并取回（运行目录未绑定）'))
            continue
        statuses = {}
        npz_dir = d3.retrieved_dir(entry[0])
        for n in d3.NS:
            for seed in d3.SEEDS[family]:
                ck = GD.read_checkpoint(entry[0]/entry[1].format(n=n, s=seed), family=d3.FAMILY_DATA[family],
                                        model=model, n=n, seed=seed, npz_dir=npz_dir)
                statuses[ck['status']] = statuses.get(ck['status'], 0)+1
        if statuses.get('OK') == sum(statuses.values()):
            status = '已取回，全部可读'
        elif statuses.get('OK'):
            status = '部分在本机'
        else:
            status = '未完成，待取回'
        rows.append(dict(family=family, model=model, status=status, counts=statuses,
                         npz_dir=None if npz_dir is None else str(npz_dir.relative_to(ROOT))))
    return rows


# ------------------------------------------------------------------ failure gates (OPENING_CARD:123)
def _bad(rows, predicate):
    return [r for r in rows if predicate(r)]


FAILURES = {
    'rejection': lambda v: _bad(v, lambda r: {r['scope'], r['reader'], r['forward_cell']} != {'F10'}),
    'b_source_check': lambda v: list(v['mismatches']),
    'm1_stored_grids': lambda v: [dict(family=k, paths=x['mismatches']) for k, x in v.items() if x['mismatches']],
    'm3_stored_grids': lambda v: list(v['mismatches']),
    'kernel_comparison': lambda v: _bad(v, lambda r: not (r['bitwise'] and all(r['inputs'].values()))),
    'mc3': lambda v: _bad(v, lambda r: not r['within_limit']),   # author decision Q14
    'drift': lambda v: _bad(v, lambda r: not (r['grid_equal'] and r['equal_recomputed'] and r['equal_smoke'])),
}
INJECT = {
    'rejection': lambda v: v[0].update(scope=None),
    'b_source_check': lambda v: v['mismatches'].append('injected'),
    'm1_stored_grids': lambda v: v['M1/main']['mismatches'].append('injected'),
    'm3_stored_grids': lambda v: v['mismatches'].append('injected'),
    'kernel_comparison': lambda v: v[0].update(bitwise=False),
    'mc3': lambda v: v[0].update(within_limit=False),
    'drift': lambda v: v[0].update(equal_smoke=False),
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
    good = dict(rejection=[dict(scope='F10', reader='F10', forward_cell='F10')],
                b_source_check=dict(mismatches=[]), m1_stored_grids={'M1/main': dict(mismatches=[])},
                m3_stored_grids=dict(mismatches=[]),
                kernel_comparison=[dict(bitwise=True, inputs=dict(t=True))],
                mc3=[dict(within_limit=True, bitwise=False)],
                drift=[dict(grid_equal=True, equal_recomputed=True, equal_smoke=True)])
    rows = []
    for name in FAILURES:
        passed_good = not FAILURES[name](json.loads(json.dumps(good[name])))
        bad = json.loads(json.dumps(good[name]))
        INJECT[name](bad)
        stopped = False
        try:
            gate({name: bad}, name, None)
        except d3.OpeningFailure as exc:
            stopped = exc.category == 'F4'
        rows.append(dict(name=name, passes_good=passed_good, stops_bad=stopped))
    need(all(r['passes_good'] and r['stops_bad'] for r in rows), 'Gate self-test failed', 'F4', rows=rows)
    return rows


def main(inject=None):
    need(inject is None or inject in INJECT, 'Unknown injection', 'F4', inject=inject)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    out = ROOT/'m1/runs'/(stamp+'_D3_FORWARD_SMOKE'+('' if inject is None else '_INJECT_'+inject))
    out.mkdir(parents=False, exist_ok=False)
    started = time.process_time()
    report, failure = dict(), None
    print('RUN', out, flush=True)
    reader = d2.TestReader(stage='SMOKE')
    try:
        unit = d3.unit_tests()
        report['unit'] = dict(passed=unit.passed, tests=len(unit.rows), failed=[r for r in unit.rows if not r['ok']])
        G3.dump_new(out/'UNIT.json', dict(rows=unit.rows))
        need(unit.passed, 'Unit tests failed', 'F4')
        specs = GD.registry()
        scope = d3.Scope('smoke', tests=reader.catalog.tests, whitelist=reader.catalog.whitelist)
        modules = d3.Modules()
        GD.thread_setup()
        report['gate_selftest'] = gate_selftest()
        report['rejection'] = rejection(reader, specs, scope)
        gate(report, 'rejection', inject)
        report['catalog'] = catalog_checks(reader, specs)
        report['b_source_check'] = b_source_check()
        gate(report, 'b_source_check', inject)
        report['m1_stored_grids'] = m1_stored_grids(reader, specs, scope)
        gate(report, 'm1_stored_grids', inject)
        report['m3_stored_grids'] = m3_stored_grids(reader, specs, scope)
        gate(report, 'm3_stored_grids', inject)
        report['kernel_comparison'] = kernel_comparison(reader, specs, scope, modules)
        gate(report, 'kernel_comparison', inject)
        report['mc3'], report['index_through_d4'] = mc3_recompute(reader, specs, scope, modules, out)
        gate(report, 'mc3', inject)
        report['b_loss'] = b_loss_recompute(reader, specs, scope, modules)   # recorded only: README_D3 观察
        report['drift'] = m3_check(reader, specs, modules)
        gate(report, 'drift', inject)
        report['variants'] = variant_samples(reader, specs, scope, modules)
        report['not_local'] = not_local(reader)
        index_rows = []
        for item in sorted((out/'mc3_predictions').glob('*.npz')):
            index_rows.append(item.name)
        report['prediction_files'] = len(index_rows)
    except Exception as exc:          # kept: the failure belongs in the run directory (OPENING_CARD:125)
        failure = dict(type=type(exc).__name__, category=getattr(exc, 'category', None), message=str(exc),
                       details=getattr(exc, 'details', None), traceback=traceback.format_exc())
        print('FAILED', failure['message'], flush=True)
    test_entries = [r for r in reader.reads+reader.training.reads
                    if r.get('path', '').rsplit('/', 1)[0] in reader.catalog.tests]
    if test_entries and failure is None:
        failure = dict(type='OpeningFailure', category='F10', message='Test path in READS',
                       details=dict(entries=test_entries), traceback='')
    summary = reader.summary()
    report['reads'] = summary
    report['failure'] = failure
    report['cpu_seconds'] = time.process_time()-started
    G3.dump_new(out/'READS.json', reader.reads+reader.training.reads)
    G3.dump_new(out/'SMOKE.json', report)
    manifest = dict(schema='OPENING_RUN_MANIFEST_V1', stage='SMOKE', mode='TRAIN_VALIDATION_SMOKE',
                    card=dict(d3.CARD),
                    program={str(p.relative_to(ROOT).as_posix()): sha(p.read_bytes())
                             for p in (Path(d3.__file__), Path(__file__))},
                    pinned=dict(d3.PINNED), loaded_project_modules=d3.audit_loaded(d3.PINNED),
                    command='python -B -c "'+d3.SMOKE_LAUNCH_CODE+'"', cwd=str(Path.cwd()),
                    utc=dt.datetime.now(dt.timezone.utc).isoformat(), python=sys.version, numpy=np.__version__,
                    threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                            'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')},
                    test_read_entries=len(test_entries))
    G3.dump_new(out/'MANIFEST.json', manifest)
    if failure:
        target = out.with_name(out.name+'_FAILED')     # kept, OPENING_CARD:135
        out.rename(target)
        print('STOPPED', target, failure['category'], failure['message'], flush=True)
        return 1
    print('DONE', out, 'ok', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
