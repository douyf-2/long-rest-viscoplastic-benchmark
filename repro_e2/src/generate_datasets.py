"""封存主核心/S1/S2/S3真解生成；numpy + stdlib，禁止训练。

python -B generate_datasets.py --workers 13
python -B generate_datasets.py --dry-run
python -B generate_datasets.py --timed-sample 3 --workers 3
python -B generate_datasets.py --a3-two-path-check --workers 2

默认输出固定在 data/main_A1_A2，便于跨会话续跑。计时样本另存 m1/runs。
--e-min / --time-error-min 用于未来实际误差更小时收紧预算并重新生成。
本程序只验收数据数值精度；主稿§7.3涉及模型/基线的判定稳定性仍待固定检查点。
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import subprocess
from pathlib import Path
import platform
import stat
import time
import traceback
import numpy as np
from execution_stage1.common import (ROOT, GateFailure, bit_equal, convergence,
    csv_write, geometric, linear_grid, rel, sha, verify)
from execution_stage1.dataset_paths import all_core_specs, fingerprint
from execution_stage1.m1_continuous_reference import constant_amplitude
from m1 import m1_model as old
from m1s.m1s_adapter import (Adapter, COARSE_H, event_table, output_table,
                            substeps, simulate)
from m1s.m1s_reference import ve
from m1s.a2_gates import refinement, sensitivity, rest_indices, time_tolerance, tstar
from m3.m3_model import run as m3_run
from m3.m3_reference import reference as m3_reference

M1_FILES = ['EVENTS.json', 'ACCURACY.csv', 'Y0_TSTAR.csv', 'SENSITIVITY.csv',
            'SOLVERS.json', 'truth.npz', 'MANIFEST.json']
M3_FILES = ['ACCURACY.csv', 'INTERVALS.csv', 'truth.npz', 'MANIFEST.json']
TOP_FILES = ['PLAN.json', 'MANIFEST.json', 'MANIFEST.sha256', 'RUN.log',
             'VP_HR_SUMMARY.json', 'FLOAT_LIMIT_SUMMARY.json', '.generation.lock']
# Fixed before any sample output; no result-dependent selection/replacement.
SAMPLES = [('M1', 'main/axis_UT/00'), ('M1', 'main/train/00'),
           ('M3', 'main/train/00')]
# Fixed Stage 1d check. Old 11 failed A2 accuracy, not float adjacency; keep it.
A3_SAMPLES = [('M1', 'main/train/06'), ('M1', 'main/train/11')]
STAGE1E_SAMPLES = A3_SAMPLES + [('M1', 'main/axis_UT/09')]
CHANGE_REASON = 'A6'
A3_REUSE_POLICY = 'regenerate all 7 pre-A3 PASSED paths; archive originals with _MISMATCH; keep every _FAILED'
# A4 item 5: the only pre-A4 entry whose PASSED paths may be reused.
STAGE1E_ENTRY_SHA256 = 'd5126f05a43e149780cdaf1cc7e286c96a4a3ee5c46a850c5ba63e36744c85f0'
STAGE1E_CHANGE_REASON = 'A2 范围实现更正'
A4_FILE = 'AMENDMENT_A4_S4_Y0_SCOPE.md'
A4_REUSE_POLICY = ('reuse Stage 1e-entry PASSED paths when spec/params/numerical code/'
    'G/time_error_min/file set/file hashes match; only entry hash, change reason and '
    'the A4 seal row may differ; all other paths and failures regenerate with A4 entry')
# Rolling-scheduler entry: A4 numerics and records unchanged; only the launch order
# of independent child processes changed (no per-batch barrier).
A4_ENTRY_SHA256 = 'ce6f535a93b6d43028f8f052f950b781ae51b1d5261613bc1ccb7b6393d77d8b'
A4_CHANGE_REASON = 'A4'
ROLLING_ENTRY_SHA256 = '48b0788c2a41a516c762191f0cdf41e88671f90606e83875e5e1661cc194360a'
ROLLING_CHANGE_REASON = A4_CHANGE_REASON
ROLLING_FILE = 'execution_stage2/A4_ROLLING_SCHEDULER.md'
ROLLING_REUSE_POLICY = ('reuse A4-entry PASSED paths when spec/params/numerical code/'
    'G/time_error_min/file set/file hashes match; only the entry hash and the '
    'rolling-scheduler note seal row (if sealed) may differ')
SCHEDULER = 'rolling: keep up to --workers children busy, pending order, dependency check before each launch'
A6_FILE = 'AMENDMENT_A6_Y0_USE_SCOPE_S_FLOOR.md'
A6_REUSE_POLICY = ('A6 item 5: reuse registered Stage 1e/A4/rolling PASSED paths via '
    'the rolling dependency base; only entry hash, registered change_reason and '
    'route-specific A4/A5/A6 seal/protocol rows may differ; specs, budgets, all '
    'other dependencies, file sets and file hashes must match exactly')


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def stamp():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def dump(path, value):
    path = Path(path)
    if path.exists():
        path.chmod(stat.S_IREAD | stat.S_IWRITE)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                    allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def planned_files(spec):
    return M1_FILES if spec['material'] == 'M1' else M3_FILES


def designated_starts(spec, events, table):
    """Sealed scientific uses only; ordinals are zero-based rest numbers."""
    indices = rest_indices(events, table)
    key = spec['key']
    ordinals = []
    basis = '无封存判定使用；全部起点仅诊断'
    if key.startswith('main/axis_UT/') and spec['metadata']['UT'] >= 5.:
        ordinals = [0]
        basis = 'MAIN_PREDICTIONS §0.2 τ_slow/t*_ref；主协议 §6'
    elif key.startswith('S1/new_prefix/'):
        ordinals = [0]
        basis = 'S1 §0.4 第一周卸载后'
    elif key.startswith('S2/axis/'):
        ordinals = list(range(len(indices))) if spec['metadata']['UT'] in (20.,50.,200.,1000.) else [0]
        basis = 'S2 §0.7 D1a 首休止；UT200另有 §0.4/0.5/0.7；U3全部休止另由 S3 §0.5 P-S3.3 指定'
    return dict(rest_ordinals_zero_based=ordinals,
        output_indices=[indices[j] for j in ordinals],
        times=[float(table['t'][indices[j]]) for j in ordinals], basis=basis)


def a6_start_sets(spec, designated):
    """Derive uses without changing the sealed spec or designated set."""
    u3 = (spec['key'].startswith('S2/axis/') and
          spec['metadata']['UT'] in (20., 50., 200., 1000.))
    def subset(band):
        positions = [i for i, ordinal in enumerate(designated['rest_ordinals_zero_based'])
                     if (u3 if band else not u3 or ordinal == 0)]
        return {k: [designated[k][i] for i in positions] for k in
                ('rest_ordinals_zero_based', 'output_indices', 'times')}
    return subset(False), subset(True)


def a6_records(dep, specs):
    precision_specs = []; band_specs = []
    for spec in specs:
        if spec['material'] != 'M1': continue
        designated = spec.get('y0_designated_starts')
        if designated is None:
            events = event_table(spec['phases'])
            designated = designated_starts(spec, events, output_table(events, spec['phases']))
        precision, band = a6_start_sets(spec, designated)
        for collection, starts in ((precision_specs, precision), (band_specs, band)):
            collection.append(dict(material='M1', key=spec['key'], **starts))
    seal, = [r for r in dep['seals'] if r['file'] == A6_FILE and r['passed']]
    return dict(a6_policy=dict(clause_I='adopted: precision by use; all P-S3.3 starts require band robustness',
        clause_II='adopted: ordinary s=max(tau*1800,10*ulp(kappa1_init)); tight factor .01'),
        a6_seal_sha256=seal['actual'],
        a6_precision_starts=dict(count=sum(len(s['output_indices']) for s in precision_specs),
                                 per_spec=precision_specs),
        a6_band_starts=dict(count=sum(len(s['output_indices']) for s in band_specs), per_spec=band_specs),
        a6_reuse_policy=A6_REUSE_POLICY,
        a6_reused_paths={route: [] for route in ('stage1e', 'a4', 'rolling')})


def a6_reused_paths(results):
    return {route: [dict(material=r['material'], key=r['key'], path=r['path'], **r['reuse_basis'])
                   for r in results if r.get('reuse_basis', {}).get('route') == route]
            for route in ('stage1e', 'a4', 'rolling')}


def scope_y0_refinement(rows, starts, designated, precision=None):
    selected = set((precision if precision is not None else designated)['output_indices'])
    for row in rows:
        if row['variable'] == 'y0_over_Ty':
            row.update(variable='y0_over_Ty_all_rest_diagnostic', gated=False,
                       diagnostic_passed=row['passed'], passed=True)
    chosen = []
    for item in starts:
        T = item['T_y']
        ds = [item[f'y_abs_d{i}']/T if T else
              (0. if all(item[f'y_L{j}'] == 0. for j in range(3)) else float('inf'))
              for i in range(2)]
        cv = convergence(ds, 1.)
        item.update(designated=item['output_index'] in designated['output_indices'],
            y0_E_use_over_Ty=cv['use_estimate'], y0_E_finest_over_Ty=cv['finest_estimate'],
            y0_diagnostic_passed=cv['passed'] and cv['use_estimate'] <= 1.)
        if item['output_index'] in selected: chosen.append(ds)
    ds = [max((d[i] for d in chosen), default=0.) for i in range(2)]
    cv = convergence(ds, 1.)
    rows.append(dict(variable='y0_over_Ty', gated=bool(chosen), gate=1.,
        designated_count=len(chosen), d0=ds[0], d1=ds[1],
        E_use=cv['use_estimate'], E_finest=cv['finest_estimate'],
        p_min=cv['p_min'], empirical=cv['empirical'],
        passed=(cv['passed'] and cv['use_estimate'] <= 1.) if chosen else True))


def scope_y0_sensitivity(rows, designated, precision=None):
    """A6 precision gates; retain original designation and full diagnostics."""
    selected = set((precision if precision is not None else designated)['output_indices'])
    for row in rows:
        if row['variable'] != 'y0_over_Ty':
            continue
        row['designated'] = row['output_index'] in designated['output_indices']
        if row['output_index'] not in selected:
            row.update(variable='y0_over_Ty_nonprecision_diagnostic', gated=False,
                       diagnostic_passed=row['passed'], passed=True)


def scope_y0_band(rows, starts, sensitivity_rows, precision, band):
    """Check all five variants; zero has no positive band coverage."""
    selected = set(band['output_indices'])
    tight = {}
    for row in sensitivity_rows:
        if row['variable'].startswith('y0_over_Ty'):
            key = (row['output_index'], row['hierarchy_level'])
            tight.setdefault(key, []).append(row.get('tstar_tight'))
    checked = []
    for item in starts:
        idx = item['output_index']
        uses = (['precision'] if idx in precision['output_indices'] else [])
        if idx in selected: uses.append('band')
        item.update(a6_use='+'.join(uses) or 'diagnostic', a6_band_m=None,
                    a6_band_delta=None, a6_band_membership=None, a6_band_passed=None)
        if idx not in selected: continue
        variants = {f'ordinary_L{i+1}': item.get(f'tstar_L{i}') for i in range(3)}
        for level in (2, 3):
            values = tight.get((idx, level), [])
            variants[f'tight_L{level}'] = values[0] if len(values) == 1 else None
        use = variants['ordinary_L2']
        positive_use = use is not None and math.isfinite(use) and use > 0.
        m = min(math.log10(use)+7., 3.-math.log10(use)) if positive_use else None
        complete = all(v is not None for v in variants.values())
        positive = complete and all(math.isfinite(v) and v > 0. for v in variants.values())
        delta = max(abs(math.log10(v)-math.log10(use)) for v in variants.values()) if positive else None
        inside = positive and all(1e-7 <= v <= 1e3 for v in variants.values())
        exact_zero = (complete and all(v == 0. for v in variants.values()) and
                      all(item.get(f'y_L{i}') == 0. for i in range(3)))
        membership = ('missing-variant' if not complete else
                      'exact-zero-no-positive-coverage' if exact_zero else
                      'nonpositive-or-nonfinite' if not positive else
                      'inside' if inside else 'outside')
        passed = bool(inside and delta <= m/10.)
        saved = {k: str(v) if v is not None and not math.isfinite(v) else v
                 for k, v in variants.items()}
        item.update(a6_band_m=m, a6_band_delta=delta, a6_band_passed=passed,
                    a6_band_membership=json.dumps(dict(membership=membership, variants=saved),
                                                 sort_keys=True, allow_nan=False))
        checked.append(item)
    if selected:
        rows.append(dict(variable='a6_tstar_band_robustness', gated=True,
            band_start_count=len(selected), checked_start_count=len(checked),
            gate='all five variants in [1e-7,1e3] s; delta <= m/10',
            passed=(len(checked) == len(selected) and
                    {x['output_index'] for x in checked} == selected and
                    all(x['a6_band_passed'] for x in checked))))


def y0_diagnostic_summary(base, results):
    """Full S4 y0 diagnostics outside precision uses, over PASSED paths."""
    paths = 0; starts = 0; ys = []; worst = 0.; zero = 0
    for r in results:
        path = base/r['path']/'SENSITIVITY.csv'
        if r['status'] != 'PASSED' or r['material'] != 'M1' or not path.exists():
            continue
        with path.open(encoding='utf-8-sig', newline='') as handle:
            rows = [x for x in csv.DictReader(handle)
                    if x['variable'] in ('y0_over_Ty_nondesignated_diagnostic',
                                         'y0_over_Ty_nonprecision_diagnostic')
                    and x['diagnostic_passed'] == 'False']
        if rows:
            paths += 1
        for x in rows:
            starts += 1; ys.append(float(x['fixed_y_ref']))
            d = float(x['difference'])
            if math.isinf(d): zero += 1
            else: worst = max(worst, d)
    return dict(paths_over_diagnostic_gate=paths, rows_over_diagnostic_gate=starts,
        y_ref_range=[min(ys), max(ys)] if ys else None,
        max_finite_difference_over_Ty=worst, zero_branch_rows=zero,
        scope='A4 §0 第3项及A6条款I；level 2/3 各计一行；旧复用路径仅按原已存诊断行计入',
        note='仅诊断，不否决路径；不进入任何封存判定')


def safe_output(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve()) or path == ROOT.resolve():
        raise GateFailure('输出必须位于项目根目录之下')
    return path


def log(base, message):
    line = utc() + ' ' + message
    print(line, flush=True)
    path = base/'RUN.log'
    if path.exists():
        path.chmod(stat.S_IREAD | stat.S_IWRITE)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(line + '\n')


def dependencies():
    seals = verify()
    if not all(r['passed'] for r in seals):
        raise GateFailure('封存/冻结指纹不一致，停止')
    gates = {}
    for material in ('m1s', 'm3'):
        candidates = []
        directories = [ROOT/material/'runs']
        if material == 'm1s':
            directories.append(ROOT/'m1/runs')
        for directory in directories:
            for path in directory.glob('*/MANIFEST.json'):
                manifest = json.loads(path.read_text(encoding='utf-8'))
                if manifest.get('material') == material:
                    candidates.append((manifest.get('start_utc', ''), path, manifest))
        if not candidates:
            raise GateFailure(material + '无准入记录')
        _, path, manifest = max(candidates, key=lambda x: x[0])
        if manifest.get('status') != 'PASSED':
            raise GateFailure(material + '最新全门未通过')
        if material == 'm1s':
            names = ['S0', 'S1_original_V4_V6', 'S1_bitwise', 'S2', 'S3', 'S4', 'S5']
            if manifest.get('change_reason') != 'A3' or not all(
                    manifest.get('gates', {}).get(k, {}).get('passed') for k in names):
                raise GateFailure('须有A3从S0完整通过的M1-S（A1/A2仍适用）')
        # Frozen physics/reference/verification bytes must match their accepted run.
        # common.py's Run directory bookkeeping changed after old M3; M3's own
        # numerical modules and parameter card remain byte-identical.
        for filename, expected in manifest['code_sha256'].items():
            normalized = filename.replace('\\', '/')
            relevant = normalized.startswith(material + '/') or (
                material == 'm1s' and normalized.startswith('m1/'))
            if relevant and sha(ROOT/normalized) != expected:
                raise GateFailure('准入数值代码已变化：' + filename)
        if sha(ROOT/manifest['parameter_card']) != manifest['parameter_sha256']:
            raise GateFailure('准入参数卡变化')
        gates[material] = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path))
    code_paths = [Path(__file__), ROOT/'execution_stage1/common.py',
        ROOT/'execution_stage1/check_seals.py', ROOT/'execution_stage1/dataset_paths.py',
        ROOT/'execution_stage1/m1_continuous_reference.py', ROOT/'m2/verification_paths.py']
    code_paths += [ROOT/f for f in ('m1/m1_model.py', 'm1/m1_reference.py',
        'm1s/m1s_adapter.py', 'm1s/m1s_reference.py', 'm1s/a2_gates.py',
        'm1s/run_verification.py', 'm1s/a3_solvers.py', 'm3/m3_model.py', 'm3/m3_reference.py')]
    return dict(seals=seals, gates=gates, change_reason=CHANGE_REASON,
        runtime=dict(python=platform.python_version(), numpy=np.__version__,
                     implementation=platform.python_implementation(), platform=platform.platform(),
                     executable=sys.executable, byteorder=sys.byteorder),
        code_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in code_paths},
        parameters={f: sha(ROOT/f) for f in ('m1/params_d12hr_55C.json',
                                           'm1s/params_m1s.json', 'm3/params_p2.json')},
        protocol_hashes=[{k: r[k] for k in ('file', 'actual')} for r in seals])


def coarse_steps(table):
    return sum(int(math.ceil((float(b)-float(a))/
        (COARSE_H-16*max(math.ulp(float(a)), math.ulp(float(b))))))
        for a, b in zip(table['t'], table['t'][1:]))


def integrate(P, events, table, level, scale, gate, tight, records, path, label):
    """Same stepping; apply the A6 s floor before the ordinary/tight factor."""
    N = 3*coarse_steps(table)*2**level
    model = Adapter(P, scale, N, tight)
    C = max(1., 2e5*scale/1800.)
    tau = min(3e-15, .01*gate/N)
    s_original = tau*1800.
    s_floor = 10*math.ulp(float(P['kappa1_init']))
    s_effective = max(s_original, s_floor)
    factor = .01 if tight else 1.
    model.tols = tuple(factor*x for x in
                       (tau*scale/C, tau*scale/C, s_effective))
    nodes = [model.node()]; rights = []; flags = []
    passed = False
    try:
        for i, (a, b) in enumerate(zip(table['t'], table['t'][1:])):
            model.cursor = int(table['event'][i]); model.jump_done = False
            model.jump(float(table['qR'][i])); rights.append(model.node())
            qa, qb = map(float, (table['qR'][i], table['qL'][i+1]))
            counts = [0, 0, 0, 0]
            for ta, tb in substeps(float(a), float(b), COARSE_H, level):
                q0 = qa if ta == a else qa+(qb-qa)*(ta-a)/(b-a)
                q1 = qb if tb == b else qa+(qb-qa)*(tb-a)/(b-a)
                flag = model.step(ta, tb, q0, q1)
                for k in range(3):
                    counts[k] += int(flag[k])
                counts[3] += int(flag[0] and flag[1])
            model.cursor = int(table['event'][i+1]); model.jump_done = False
            nodes.append(model.node()); flags.append(counts)
        model.jump(float(table['qR'][-1])); rights.append(model.node())
        arrays = [np.array(nodes), np.array(rights), np.array(flags)]
        if not all(np.isfinite(a).all() for a in arrays):
            raise GateFailure('非有限数值')
        if not bit_equal(arrays[0][:, 6], arrays[0][:, 0]+arrays[0][:, 1]):
            raise GateFailure('总应变组成不一致')
        passed = True
        return model, *arrays
    finally:
        records.append(dict(label=label, level=level, tight=tight, N_budget=N,
            tau=tau, physical_tolerances=model.tols,
            s_ordinary_original=s_original, s_ordinary_effective=s_effective,
            s_floor=s_floor, s_floor_applied=s_original < s_floor,
            s_nominal_N_budget_over_G=N*s_effective/1800./gate,
            completed=passed, stats=model.stats))
        dump(path/'SOLVERS.json', records)
        print(str(path.relative_to(ROOT))+' '+label+
              (' completed' if passed else ' FAILED'), flush=True)


def m1_truth(spec, path, gate, time_min, sample):
    P = old.load_params(ROOT/'m1/params_d12hr_55C.json')
    events = event_table(spec['phases']); table = output_table(events, spec['phases'])
    dump(path/'EVENTS.json', dict(phases=spec['phases'], metadata=spec['metadata'],
        event_hex=[[float(x).hex() for x in event] for event in events],
        output_hex={k: [float(x).hex() for x in v] for k, v in table.items() if k != 'event'},
        event_index=table['event'].tolist()))
    records = []
    _, setup, _, _ = integrate(P, events, table, 3, .01, gate, False,
                              records, path, 'scale_setup_not_accepted')
    nonzero = [float(np.sqrt(np.mean(setup[:, k]**2))) for k in (0, 1, 2, 6)
               if np.any(setup[:, k])]
    if not nonzero:
        raise GateFailure('训练输出零尺度，停止；不加epsilon')
    scale = min(nonzero)
    solutions = []; rights = []; flag_arrays = []
    for level in (1, 2, 3):
        _, a, ar, flags = integrate(P, events, table, level, scale, gate, False,
                                    records, path, 'ordinary_L'+str(level))
        solutions.append(a); rights.append(ar); flag_arrays.append(flags)
    rows, starts = refinement(spec['key'], events, table, solutions, rights, gate, time_min)
    designated = designated_starts(spec, events, table)
    precision, band = a6_start_sets(spec, designated)
    scope_y0_refinement(rows, starts, designated, precision)
    # A2 helper's local L0,L1,L2 correspond to actual hierarchy L1,L2,L3.
    for item in starts:
        item['hierarchy_levels_for_local_L0_L1_L2'] = '1,2,3'
        item['UT'] = next(float(b-a) for (a, _, qa), (b, qb, _) in
            zip(events, events[1:]) if a == item['t'] and qa == qb == 0.)
        for i in range(3):
            ts = item['tstar_L'+str(i)]
            item['UT_over_tstar_L'+str(i)] = item['UT']/ts if ts else 'undefined-zero'
        item['positive_tstar_in_S3_band'] = (1e-7 <= item['tstar_L1'] <= 1e3
                                              if item['tstar_L1'] > 0 else None)
    exact = constant_amplitude(events, table, P)
    if exact is not None:
        for row in rows:
            if row['variable'] == 'eps_total':
                row['self_convergence_passed'] = row['passed']
                row['direct_E_use'] = rel(solutions[1][:, 6], exact['eps_total'])
                row['direct_E_finest'] = rel(solutions[2][:, 6], exact['eps_total'])
                row['passed'] = row['direct_E_use'] <= gate and row['direct_E_finest'] <= gate
                row['reference'] = 'independent constant-amplitude PCF+VE; direct error preferred'
    ve_error = max(rel(solutions[1][:, 0], ve(events, table, P)),
                   rel(rights[1][:, 0], ve(events, table, P, 'right')))
    rows.append(dict(card=spec['key'], variable='VE_independent', E_use=ve_error,
                     gate=gate, passed=ve_error <= gate))
    tight_data = {}
    sens = []
    for level in (2, 3):
        _, a, ar, flags = integrate(P, events, table, level, scale, gate, True,
                                    records, path, 'tight_L'+str(level))
        tight_data[level] = (a, ar, flags)
        additions = sensitivity(spec['key'], events, table, solutions[level-1],
                                rights[level-1], a, ar, gate, time_min)
        # Fixed finest y_r/T_y also for the actual-use-level sensitivity.
        rho = gate if time_min is None else min(gate, .01*time_min)
        for row in additions:
            row['hierarchy_level'] = level
            if row['variable'] == 'y0_over_Ty':
                idx = row['output_index']
                yr = float(rights[-1][idx, 1]-rights[-1][idx, 2])
                T = time_tolerance(yr, rho)
                delta = row['absolute_difference']
                row.update(T_y=T, fixed_y_ref=yr,
                    difference=delta/T if T else (0. if delta == 0 else float('inf')),
                    passed=delta <= .01*T)
        sens.extend(additions)
    # S2-D1's independent first-rest extension: same fixed physical diagnostic
    # times for all levels. Other B/model inequalities await their checkpoints.
    diagnostic_arrays = {}
    if spec['key'].startswith('S2/axis/'):
        idx = rest_indices(events, table)[0]
        y_use = float(rights[1][idx, 1]-rights[1][idx, 2])
        ts = tstar(y_use)
        times = np.array(sorted(set([.02,.05,.1,.2,.5,1.,2.,5.,10.,20.,50.,200.,1000.,
                                     .1*ts, ts, 2*ts])))
        decay = np.exp(-np.outer(times, np.asarray(P['lambda'])))
        def extend(a):
            return a[idx, 1] + decay @ (-P['g1']*np.asarray(P['D'])*a[idx, 7:])
        values = [extend(a) for a in rights]
        den = float(np.sqrt(np.mean(solutions[-1][:, 6]**2)))
        diffs = [float(np.max(np.abs(a-b)))/den for a, b in zip(values, values[1:])]
        cv = convergence(diffs, gate)
        rows.append(dict(variable='S2_D1_first_rest_pointwise_output_scale',
            d0=diffs[0], d1=diffs[1], E_use=cv['use_estimate'],
            E_finest=cv['finest_estimate'], gate=gate,
            passed=cv['passed'] and cv['use_estimate'] <= gate))
        for level in (2, 3):
            delta = float(np.max(np.abs(extend(tight_data[level][1])-values[level-1])))/den
            sens.append(dict(variable='S2_D1_first_rest_pointwise_output_scale',
                hierarchy_level=level, difference=delta, gate=.01*gate,
                passed=delta <= .01*gate))
        diagnostic_arrays = dict(D1_times=times, D1_truth_levels=np.array(values),
            D1_tight_use=extend(tight_data[2][1]), D1_tight_finest=extend(tight_data[3][1]))
    scope_y0_sensitivity(sens, designated, precision)
    scope_y0_band(rows, starts, sens, precision, band)
    csv_write(path/'ACCURACY.csv', rows)
    csv_write(path/'Y0_TSTAR.csv', starts)
    csv_write(path/'SENSITIVITY.csv', sens)
    if not all(r['passed'] for r in rows+sens):
        raise GateFailure('逐路径精度/派生量/收紧门失败；不换路径、不放门')
    crosscheck = None
    if sample and gate == 1e-4:
        mm, aa, rr, ff = simulate(P, events, table, 1, scale)
        crosscheck = (bit_equal(aa, solutions[0]) and bit_equal(rr, rights[0]) and
                      bit_equal(ff, flag_arrays[0][:, :3]) and mm.stats == records[1]['stats'])
        if not crosscheck:
            raise GateFailure('新预算包装器与已通过M1-S的原包装器逐位不一致', 'software-defect')
    payload = dict(**table, left=solutions[1], right=rights[1], flags=flag_arrays[1],
        actual_dt=np.diff(table['t']),
        t_hex=np.array([float(x).hex() for x in table['t']]),
        event_hex=np.array([[float(x).hex() for x in event] for event in events]),
        state_fields=np.array(['h','p','qvp','k1','evp','kappa','eps_total']+
                              ['w'+str(i) for i in range(len(P['lambda']))]),
        flag_fields=np.array(['VP','HR_trigger','HR_update','VP_and_HR_same_internal_interval']),
        units=np.array('kPa; s; compression positive; dimensionless strain'),
        version=np.array('sealed M1 v3 equations + A1 h_use=6.25e-5 + A2 + A3 root layer'),
        hierarchy_levels=np.array([1,2,3]), **diagnostic_arrays)
    for i, level in enumerate((1,2,3)):
        payload.update({f'left_L{level}':solutions[i], f'right_L{level}':rights[i],
                        f'flags_L{level}':flag_arrays[i]})
    for level, (a, ar, flags) in tight_data.items():
        payload.update({f'tight_left_L{level}':a, f'tight_right_L{level}':ar,
                        f'tight_flags_L{level}':flags})
    np.savez(path/'truth.npz', **payload)
    return dict(nodes=len(table['t']), duration=float(table['t'][-1]),
        physical_work_units=34*coarse_steps(table), use_level=2, h_use=COARSE_H/4,
        steps=records[2]['stats']['steps'], wrapper_bitwise_crosscheck=crosscheck,
        min_dt=float(np.min(np.diff(table['t']))), max_dt=float(np.max(np.diff(table['t']))),
        scientific_stability='pending fixed model/baseline checkpoints and actual e_min; MAIN §7.3',
        y0_starts=len(starts), y0_designated_starts=designated)


def m3_truth(spec, path, gate):
    p = json.loads((ROOT/'m3/params_p2.json').read_text(encoding='utf-8'))
    knots = spec['phases']; hold = 'prefix' in spec['metadata']
    arrays = []; rows = []; ordinary_intervals = None
    # Holds: sealed 10/20/40 prefix divisions; random walk: native 100 steps,
    # plus 2/4 subdivisions without removing any reversal knot.
    divisions = (10,20,40) if hold else (1,2,4)
    for i, divisions_here in enumerate(divisions):
        if hold:
            t, e = linear_grid(knots[:2], pieces=divisions_here)
            tail = geometric(1., 1.+spec['metadata']['T'])
            # All fixed output nodes retained; finest hold intervals bisected.
            if i == 2:
                refined = []; a = 1.
                for b in tail:
                    refined.extend([a+(b-a)/2, b]); a = b
                tail = refined
            t = np.concatenate([t, tail])
            e = np.concatenate([e, np.full(len(tail), knots[1][1])])
        else:
            t, e = linear_grid(knots, pieces=divisions_here)
        if not np.all(np.diff(t) > 0):
            raise GateFailure('M3时间表示失败')
        _, a, intervals = m3_run(t, e, p)
        ref = m3_reference(knots, t, e, p)
        errors = {k:float(np.max(np.abs(a[k]-ref[k])))/
                  max(.02, float(np.max(np.abs(ref[k]))))
                  for k in ('epl','alpha','ahat')}
        error = rel(a['sigma'], ref['sigma'])
        finite = all(np.isfinite(x).all() for x in a.values())
        health = True
        for j, diag in enumerate(intervals, 1):
            Y = p['sy']+p['Hhat']*a['ahat'][j]
            dg = diag['dgamma']; f = a['f'][j]
            health &= (f <= .01*gate*Y and abs(dg*f) <= .01*gate*Y*max(dg,.02)
                and diag['D_raw'] >= -.01*gate*diag['Pstar']
                and abs(diag['D_raw']-diag['D_pos']) <= .01*gate*diag['Pstar'])
        hold_equal = True
        if hold:
            ix = np.flatnonzero(t >= 1.)
            hold_equal = all(bit_equal(a[k][ix], np.full_like(a[k][ix], a[k][ix[0]]))
                for k in ('eps','epl','alpha','ahat','sigma','psi','f'))
        rows.append(dict(level=i, divisions=divisions_here, sigma_error=error,
            **errors, finite=finite, KKT_dissipation=bool(health), hold_bitwise=hold_equal,
            passed=error <= gate and max(errors.values()) <= gate and finite and health and hold_equal))
        arrays.append((t,e,a))
        use = 1 if hold else 0
        if i == use:
            ordinary_intervals = intervals
    csv_write(path/'ACCURACY.csv', rows)
    csv_write(path/'INTERVALS.csv', ordinary_intervals)
    if not all(r['passed'] for r in rows):
        raise GateFailure('M3闭式/状态/KKT/保持门失败')
    use = 1 if hold else 0
    t,e,a = arrays[use]
    payload = dict(input_t=t, input_eps=e, **a, actual_dt=np.diff(t),
        t_hex=np.array([float(x).hex() for x in t]),
        eps_hex=np.array([float(x).hex() for x in e]),
        event_index=np.array([int(np.flatnonzero(t == x[0])[0]) for x in knots]),
        units=np.array('MPa,s,dimensionless strain; energy density MPa'),
        version=np.array('sealed P2; native random walk / 20-division hold prefix'))
    for i, (tt, ee, nodes) in enumerate(arrays):
        payload.update({f't_L{i}':tt, f'eps_L{i}':ee})
        payload.update({f'{k}_L{i}':v for k,v in nodes.items()})
    np.savez(path/'truth.npz', **payload)
    return dict(nodes=len(t), duration=float(t[-1]), steps=len(t)-1,
        min_dt=float(np.min(np.diff(t))), max_dt=float(np.max(np.diff(t))),
        physical_work_units=sum(len(tt)-1 for tt, _, _ in arrays),
        scientific_stability='pending fixed model checkpoints; MAIN §7.3')


def trigger_summary(path):
    if not (path/'SOLVERS.json').exists():
        return dict(flagged=False, levels=[], float_limit=solver_summary([]))
    records = json.loads((path/'SOLVERS.json').read_text(encoding='utf-8'))
    levels = [{k:r[k] for k in ('label','level','tight','completed')} |
              {k:r['stats'][k] for k in ('simultaneous_count','simultaneous_duration',
                  'first_trigger','last_trigger','trigger_count','trigger_duration')}
              for r in records]
    return dict(flagged=any(r['simultaneous_count'] > 0 for r in levels), levels=levels,
        float_limit=solver_summary(records),
        note='核验卡同步次数0；实际路径出现同步须标记，不声称原UMAT同步段已验证')


def solver_summary(records):
    distribution = [dict(label=r['label'], level=r['level'], tight=r['tight'],
        completed=r['completed'], counts={k:r['stats']['solvers'][k]['stop_float_limit']
                                         for k in 'Rrs'}) for r in records]
    counts = {k:sum(r['counts'][k] for r in distribution) for k in 'Rrs'}
    return dict(counts=counts, total_stops=sum(counts.values()), distribution=distribution,
        scope='recorded setup/ordinary/tight solves; failed paths may be incomplete; per-stop endpoints/residuals in SOLVERS.json')


def failed_checks(path):
    rows = []
    for name in ('ACCURACY.csv','SENSITIVITY.csv'):
        if (path/name).exists():
            with (path/name).open(encoding='utf-8-sig', newline='') as handle:
                rows.extend(dict(file=name, **r) for r in csv.DictReader(handle)
                            if r.get('passed') == 'False')
    return rows


def worker(spec, base, dep, gate, time_min, sample):
    base = Path(base); path = base/spec['material']/spec['key']
    path.mkdir(parents=True, exist_ok=False)
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    mf = dict(status='RUNNING', spec=spec, change_reason=CHANGE_REASON, dependency_sha256=digest(dep), dependencies=dep,
        **a6_records(dep, [spec]),
        gate=gate, time_error_min=time_min, threads=1, start_utc=utc(),
        sample=sample, process_id=os.getpid(), spawn_method='independent subprocess + files', command=[sys.executable, '-B']+sys.argv,
        python=platform.python_version(), numpy=np.__version__,
        numpy_runtime_config=str(np.__config__.CONFIG),
        thread_environment={k:os.environ[k] for k in os.environ if k.endswith('NUM_THREADS')})
    dump(path/'MANIFEST.json', mf)
    try:
        result = m1_truth(spec,path,gate,time_min,sample) if spec['material']=='M1' else m3_truth(spec,path,gate)
        mf.update(status='PASSED', summary=result)
    except Exception as ex:
        mf.update(status='FAILED', error=str(ex), failed_checks=failed_checks(path),
                  category=getattr(ex,'category','numerical-solver-failure' if isinstance(ex,old.SolverFailure) else 'software-defect'))
        (path/'DIAGNOSIS_ZH.md').write_text('# 数据路径失败\n\n'+str(ex)+
            '\n\n失败保留，不替换路径、不调整门。失败检查：\n\n```json\n'+
            json.dumps(mf['failed_checks'],ensure_ascii=False,indent=2)+'\n```\n\n'+traceback.format_exc(), encoding='utf-8')
    mf.update(vp_hr=trigger_summary(path))
    mf['float_limit'] = mf['vp_hr']['float_limit']
    mf['files_sha256'] = {p.name:sha(p) for p in sorted(path.iterdir())
                         if p.is_file() and p.name != 'MANIFEST.json'}
    if mf['status']=='PASSED' and set(mf['files_sha256']) != set(planned_files(spec))-{'MANIFEST.json'}:
        mf.update(status='FAILED', error='计划文件集合不完整', category='software-defect')
        (path/'DIAGNOSIS_ZH.md').write_text('# 数据路径失败\n\n计划文件集合不完整；失败保留。\n',encoding='utf-8')
        mf['files_sha256']['DIAGNOSIS_ZH.md'] = sha(path/'DIAGNOSIS_ZH.md')
    mf.update(end_utc=utc(), wall_seconds=time.perf_counter()-start_wall,
              cpu_seconds=time.process_time()-start_cpu, cpu_seconds_known=True)
    dump(path/'MANIFEST.json', mf)
    if mf['status'] != 'PASSED':
        target = path.with_name(path.name+'_'+stamp()+'_FAILED')
        assert path.resolve().is_relative_to(base.resolve())
        assert target.resolve().is_relative_to(base.resolve())
        path.rename(target)
        path = target
    return dict(material=spec['material'], key=spec['key'], path=path.relative_to(base).as_posix(),
                manifest_sha256=sha(path/'MANIFEST.json'), **mf)


def without_a4_record(dep):
    """Dependency view with only A4-registered changes removed (A4 item 5)."""
    view = json.loads(json.dumps(dep))
    view['code_sha256'].pop('generate_datasets.py', None)
    view.pop('change_reason', None)
    view['seals'] = [r for r in view['seals'] if r.get('file') not in (A4_FILE, ROLLING_FILE)]
    view['protocol_hashes'] = [r for r in view['protocol_hashes']
                               if r.get('file') not in (A4_FILE, ROLLING_FILE)]
    return view


def without_entry(dep):
    """Dependency view with only the rolling-scheduler entry change removed."""
    view = json.loads(json.dumps(dep))
    view['code_sha256'].pop('generate_datasets.py', None)
    view['seals'] = [r for r in view['seals'] if r.get('file') != ROLLING_FILE]
    view['protocol_hashes'] = [r for r in view['protocol_hashes'] if r.get('file') != ROLLING_FILE]
    return view


def a4_entry_compatible(old, dep):
    """Only A4-entry results; every other dependency must match exactly."""
    return (old.get('change_reason') == A4_CHANGE_REASON == dep.get('change_reason')
        and old.get('code_sha256', {}).get('generate_datasets.py') == A4_ENTRY_SHA256
        and dep['code_sha256'].get('generate_datasets.py') != A4_ENTRY_SHA256
        and without_entry(old) == without_entry(dep))


def stage1e_compatible(old, dep):
    """Only Stage 1e-entry results; every other dependency must match exactly."""
    return (dep.get('change_reason') == A4_CHANGE_REASON
        and old.get('change_reason') == STAGE1E_CHANGE_REASON
        and old.get('code_sha256', {}).get('generate_datasets.py') == STAGE1E_ENTRY_SHA256
        and not any(r.get('file') == A4_FILE for r in old.get('seals', []))
        and any(r.get('file') == A4_FILE and r.get('passed') for r in dep['seals'])
        and without_a4_record(old) == without_a4_record(dep))


def a6_compatible(manifest, dep):
    """One dependency rule for resume and final audit; return the reuse route."""
    old = manifest.get('dependencies', {})
    if (manifest.get('status') != 'PASSED' or dep.get('change_reason') != CHANGE_REASON
            or manifest.get('dependency_sha256') != digest(old)
            or manifest.get('change_reason') != old.get('change_reason')):
        return None
    if old == dep:
        return 'current'
    entry = old.get('code_sha256', {}).get('generate_datasets.py')
    registered = {STAGE1E_ENTRY_SHA256: ('stage1e', STAGE1E_CHANGE_REASON),
                  A4_ENTRY_SHA256: ('a4', A4_CHANGE_REASON),
                  ROLLING_ENTRY_SHA256: ('rolling', ROLLING_CHANGE_REASON)}
    if entry not in registered:
        return None
    route, reason = registered[entry]
    if old.get('change_reason') != reason:
        return None
    # First remove only the A6 transition, then apply the original A4/A5 chain.
    def rolling_view(value):
        view = json.loads(json.dumps(value))
        view['code_sha256']['generate_datasets.py'] = ROLLING_ENTRY_SHA256
        view['change_reason'] = ROLLING_CHANGE_REASON
        for field in ('seals', 'protocol_hashes'):
            view[field] = [r for r in view[field] if r.get('file') != A6_FILE]
        return view
    base = rolling_view(dep)
    prior = json.loads(json.dumps(old))
    for field in ('seals', 'protocol_hashes'):
        prior[field] = [r for r in prior[field] if r.get('file') != A6_FILE]
    compatible = (rolling_view(old) == base if route == 'rolling' else
                  a4_entry_compatible(prior, base) if route == 'a4' else
                  stage1e_compatible(prior, base))
    return route if compatible else None


def reusable(path, spec, dep, gate, time_min):
    reasons = []
    try:
        mf = json.loads((path/'MANIFEST.json').read_text(encoding='utf-8'))
        if mf.get('status') != 'PASSED': reasons.append('status')
        if mf.get('spec') != json.loads(json.dumps(spec)): reasons.append('spec')
        route = a6_compatible(mf, dep)
        if route is None:
            reasons.append('dependency')
        elif route != 'current':
            old = mf['dependencies']
            mf = dict(mf, reuse_basis=dict(policy=A6_REUSE_POLICY, route=route,
                old_entry_sha256=old['code_sha256']['generate_datasets.py'],
                old_change_reason=old['change_reason'],
                current_entry_sha256=dep['code_sha256']['generate_datasets.py'],
                original_manifest_sha256=sha(path/'MANIFEST.json')))
            if route == 'stage1e':
                mf['reuse_basis']['a4_entry_sha256'] = A4_ENTRY_SHA256
        if mf.get('gate') != gate or mf.get('time_error_min') != time_min: reasons.append('budget')
        if set(mf.get('files_sha256',{})) != set(planned_files(spec))-{'MANIFEST.json'}:
            reasons.append('file-set')
        for name, expected in mf.get('files_sha256',{}).items():
            if Path(name).name != name or not (path/name).is_file() or sha(path/name) != expected:
                reasons.append(name)
        if not reasons: return mf, []
    except (OSError, ValueError, KeyError) as ex:
        reasons.append(type(ex).__name__)
    return None, reasons


def resume_inventory(base, specs, dep, gate, time_min):
    """Read-only preview; no renames or solving in dry-run."""
    canonical = []; historical_failed = []
    existing_keys = set()
    for spec in specs:
        path = base/spec['material']/spec['key']
        if not path.exists():
            continue
        mf, reasons = reusable(path,spec,dep,gate,time_min)
        existing_keys.add((spec['material'],spec['key']))
        basis = (mf or {}).get('reuse_basis', {})
        route = basis.get('route')
        canonical.append(dict(material=spec['material'], key=spec['key'],
            path=path.relative_to(base).as_posix(), reuse_basis=basis,
            action='SKIP' if mf else 'REGENERATE', reasons=reasons,
            A4_compatible=route == 'stage1e', rolling_compatible=route == 'a4',
            A6_compatible=route in ('stage1e', 'a4', 'rolling')))
    keys = {(s['material'],s['key']) for s in specs}
    for path in sorted(base.glob('**/*_FAILED/MANIFEST.json')):
        mf = json.loads(path.read_text(encoding='utf-8'))
        spec = mf.get('spec',{})
        key = (spec.get('material'),spec.get('key'))
        if key in keys:
            historical_failed.append(dict(material=key[0],key=key[1],
                                          path=path.parent.relative_to(base).as_posix()))
            existing_keys.add(key)
    return dict(policy=A4_REUSE_POLICY, rolling_policy=ROLLING_REUSE_POLICY, canonical=canonical,
        a6_reuse_policy=A6_REUSE_POLICY, a6_reused_paths=a6_reused_paths(canonical),
        a6_reused_counts={route: sum(r['action']=='SKIP' and r['reuse_basis'].get('route')==route
                                   for r in canonical) for route in ('stage1e', 'a4', 'rolling')},
        skip_by_A4_compatibility=sum(r['action']=='SKIP' and r.get('A4_compatible') for r in canonical),
        skip_by_rolling_compatibility=sum(r['action']=='SKIP' and r.get('rolling_compatible') for r in canonical),
        skip=sum(r['action']=='SKIP' for r in canonical),
        regenerate_existing=sum(r['action']=='REGENERATE' for r in canonical),
        preserved_failed_results=historical_failed,
        first_generation_paths=len(specs)-len(existing_keys))


def archive_control_files(base):
    names = [n for n in TOP_FILES if n != '.generation.lock' and (base/n).is_file()]
    if not names:
        return None
    target = base/'.history'/stamp()
    target.mkdir(parents=True,exist_ok=False)
    for name in names:
        (target/name).write_bytes((base/name).read_bytes())
    return target.relative_to(base).as_posix()


def process_failure(base, spec, dep, gate, time_min, code):
    """An abnormal child is one failed path; retain evidence and continue."""
    path = base/spec['material']/spec['key']
    path.mkdir(parents=True,exist_ok=True)
    if (path/'MANIFEST.json').exists():
        (path/'MANIFEST_BEFORE_PROCESS_FAILURE.json').write_bytes((path/'MANIFEST.json').read_bytes())
    error = '子进程异常退出或结果不一致：exit='+str(code)
    (path/'DIAGNOSIS_ZH.md').write_text('# 数据路径失败\n\n'+error+
        '\n\n无可用的最终CPU计时，CPU汇总只给下界；保留日志和失败路径，继续其他路径。\n',encoding='utf-8')
    diagnostics = trigger_summary(path)
    mf = dict(status='FAILED', spec=spec, change_reason=CHANGE_REASON, error=error,
        category='worker-process-failure', dependency_sha256=digest(dep), dependencies=dep,
        gate=gate, time_error_min=time_min, cpu_seconds=0., cpu_seconds_known=False,
        wall_seconds=0., wall_seconds_known=False, vp_hr=diagnostics,
        float_limit=diagnostics['float_limit'], end_utc=utc(), process_exit_code=code)
    mf['files_sha256'] = {p.name:sha(p) for p in sorted(path.iterdir())
                         if p.is_file() and p.name != 'MANIFEST.json'}
    dump(path/'MANIFEST.json',mf)
    target = path.with_name(path.name+'_'+stamp()+'_FAILED')
    assert path.resolve().is_relative_to(base.resolve()) and target.resolve().is_relative_to(base.resolve())
    path.rename(target)
    return dict(material=spec['material'],key=spec['key'],path=target.relative_to(base).as_posix(),
                manifest_sha256=sha(target/'MANIFEST.json'), **mf)


def plan(dep, gate=1e-4):
    specs, audit, source = all_core_specs()
    keys = [(s['material'], s['key']) for s in specs]
    if len(keys) != len(set(keys)):
        raise GateFailure('文件键重复')
    seen = {}
    for s in specs:
        fp = (s['material'], fingerprint(s['phases']))
        if fp in seen:
            raise GateFailure('完整路径重复：'+seen[fp]+' / '+s['key'])
        seen[fp] = s['key']
    counts = {m:sum(s['material']==m for s in specs) for m in ('M1','M3')}
    if counts != {'M1':271,'M3':110}:
        raise GateFailure('封存核心路径数不符合271 M1 + 110 M3')
    resolution_risks = []
    initial_kappa = json.loads((ROOT/'m1/params_d12hr_55C.json').read_text(encoding='utf-8'))['kappa1_init']
    for s in specs:
        if s['material'] != 'M1': continue
        events = event_table(s['phases'])
        table = output_table(events,s['phases'])
        s['y0_designated_starts'] = designated_starts(s, events, table)
        N = 3*coarse_steps(table)*8
        tau = min(3e-15,.01*gate/N)
        margin = tau*1800./math.ulp(initial_kappa)
        if margin < 10:
            resolution_risks.append(dict(key=s['key'], N_finest_budget=N,
                tau=tau, kappa_physical_tolerance=tau*1800.,
                tolerance_over_initial_kappa_ulp=margin,
                interpretation='原普通s预算低于起始κ的10 ulp；A6条款II在integrate中设置固定下限；account的10倍分辨率门及整体精度门保留'))
    files = [s['material']+'/'+s['key']+'/'+f for s in specs for f in planned_files(s)]+TOP_FILES
    files += ['.jobs/'+s['material']+'/'+s['key']+'/'+f for s in specs
              for f in ('JOB.json','RESULT.json','stdout.log','stderr.log')]
    return dict(specs=specs, audit=audit, pilot_source=source, dependencies=dep,
        **a6_records(dep, specs),
        change_reason=CHANGE_REASON, A3_item4_choice=A3_REUSE_POLICY,
        A4_reuse_policy=A4_REUSE_POLICY, rolling_reuse_policy=ROLLING_REUSE_POLICY,
        scheduler=SCHEDULER,
        y0_scope='A6条款I：细化与S4 y0精度门仅用于a6_precision_starts；a6_band_starts逐起点检查五变体带内稳健性；全部休止完整诊断保留',
        counts=counts, physical_paths=len(specs), planned_files=files,
        root_resolution_risks=resolution_risks,
        planned_file_count=len(files), pilot_full_duplicates=0,
        pilot_prefix_overlap=sum(r['pilot_prefix_overlap'] for r in audit),
        S3='严格复用S2两族144训练/验证+13测试，新增物理路径0',
        disabled='M2/速率斜坡/其他材料轴等条件扩展未启用',
        budgets='G=min(1e-4,.01 e_min); rho_t=min(G,.01 e_t,min) if supplied',
        judgment_stability='数据只验收数值门；模型/基线/谱及§7.3的最终阈值、分组、秩稳定性待未来检查点')


def estimate(specs, results):
    estimates = {}
    total = 0.
    for material in ('M1','M3'):
        samples = [r for r in results if r['material']==material and r['status']=='PASSED']
        planned_work = 0
        for s in specs:
            if s['material'] != material: continue
            if material == 'M1':
                table = output_table(event_table(s['phases']), s['phases'])
                planned_work += 34*coarse_steps(table)
            elif 'prefix' in s['metadata']:
                n = len(geometric(1.,1.+s['metadata']['T']))
                planned_work += 10+20+40+4*n
            else:
                planned_work += 7*(len(s['phases'])-1)
        if not samples:
            estimates[material] = dict(available=False, planned_work=planned_work); continue
        rates = [r['cpu_seconds']/r['summary']['physical_work_units'] for r in samples]
        point = sum(r['cpu_seconds'] for r in samples)/sum(r['summary']['physical_work_units'] for r in samples)*planned_work
        estimates[material] = dict(available=True, planned_work=planned_work,
            cpu_seconds=point, cpu_range_seconds=[min(rates)*planned_work,max(rates)*planned_work])
        total += point
    complete = all(v['available'] for v in estimates.values())
    return dict(materials=estimates, estimated_total_cpu_seconds=total if complete else None,
        estimated_wall_seconds_workers13=total/13 if complete else None,
        caveat='样本按内步工作量外推；长休止求根负担、调度/IO与13进程竞争可能改变成本，不是上界。样本包装器交叉检查额外CPU也计入。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=13)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--timed-sample', type=int, choices=(1,2,3))
    mode.add_argument('--a3-two-path-check', action='store_true')
    mode.add_argument('--stage1e-three-path-check', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--plan-json', type=Path)
    parser.add_argument('--e-min', type=float)
    parser.add_argument('--time-error-min', type=float)
    parser.add_argument('--_worker-job', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._worker_job:
        job = json.loads(args._worker_job.read_text(encoding='utf-8'))
        if dependencies() != job['dependencies']:
            raise GateFailure('子进程来源指纹变化，停止')
        result = worker(job['spec'],job['base'],job['dependencies'],job['gate'],
                        job['time_error_min'],job['sample'])
        dump(job['result_path'],result)
        return 0 if result['status']=='PASSED' else 1
    if not 1 <= args.workers <= 13: parser.error('--workers须为1..13')
    for value in (args.e_min,args.time_error_min):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error('误差尺度须为正有限值')
    gate = min(1e-4,.01*args.e_min) if args.e_min is not None else 1e-4
    dep = dependencies(); registry = plan(dep,gate)
    if args.dry_run:
        registry['resume_inventory'] = resume_inventory(
            safe_output(args.out or ROOT/'data/main_A1_A2'),registry['specs'],dep,gate,args.time_error_min)
        registry['a6_reused_paths'] = registry['resume_inventory']['a6_reused_paths']
    if args.plan_json:
        target = safe_output(args.plan_json); target.parent.mkdir(parents=True,exist_ok=True)
        dump(target,registry)
    if args.dry_run:
        for filename in registry['planned_files']: print(filename)
        print(json.dumps({k:registry[k] for k in ('counts','physical_paths','planned_file_count',
            'pilot_full_duplicates','pilot_prefix_overlap','root_resolution_risks','S3','disabled',
            'A3_item4_choice','A4_reuse_policy','rolling_reuse_policy','scheduler','y0_scope','resume_inventory',
            'change_reason','a6_policy','a6_seal_sha256','a6_precision_starts','a6_band_starts',
            'a6_reuse_policy','a6_reused_paths')},ensure_ascii=False))
        return 0
    sample = args.timed_sample is not None or args.a3_two_path_check or args.stage1e_three_path_check
    sample_pairs = (STAGE1E_SAMPLES if args.stage1e_three_path_check else
                    A3_SAMPLES if args.a3_two_path_check else SAMPLES[:args.timed_sample])
    selected = [s for pair in sample_pairs for s in registry['specs']
                if (s['material'],s['key']) == pair] if sample else registry['specs']
    base = safe_output(args.out or (ROOT/'m1/runs'/(stamp()+'_TIMED_SAMPLE') if sample
                                   else ROOT/'data/main_A1_A2'))
    if sample and base == (ROOT/'data/main_A1_A2').resolve():
        raise GateFailure('计时样本不可写入正式目录')
    base.mkdir(parents=True,exist_ok=True)
    if (base/'PLAN.json').exists():
        previous = json.loads((base/'PLAN.json').read_text(encoding='utf-8'))
        if previous.get('sample') != sample:
            raise GateFailure('正式数据和计时样本不得混用输出目录')
    # OS-held lock releases even after process termination; no stale-PID guesses.
    lock = (base/'.generation.lock').open('a+b')
    if os.name == 'nt':
        import msvcrt
        lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started = time.perf_counter(); results = []; pending = []; active = []
    try:
        plan_record = dict(registry, selected=[(s['material'],s['key']) for s in selected],
            previous_batch_archive=archive_control_files(base),
            sample=sample, gate=gate, time_error_min=args.time_error_min,
            actual_e_min=args.e_min, gate_basis='pilot approximation only; final actual-error budget pending' if args.e_min is None else 'supplied actual e_min')
        dump(base/'PLAN.json',plan_record)
        for s in selected:
            path = base/s['material']/s['key']
            mf, reasons = reusable(path,s,dep,gate,args.time_error_min) if path.exists() else (None,['missing'])
            if mf:
                results.append(dict(material=s['material'],key=s['key'],
                    path=path.relative_to(base).as_posix(),manifest_sha256=sha(path/'MANIFEST.json'),reused=True,**mf))
                log(base,'SKIP SHA256全部匹配 '+s['material']+'/'+s['key'])
            else:
                if path.exists():
                    target = path.with_name(path.name+'_'+stamp()+'_MISMATCH')
                    assert path.resolve().is_relative_to(base.resolve())
                    assert target.resolve().is_relative_to(base.resolve())
                    path.rename(target)
                log(base,'REGENERATE '+s['material']+'/'+s['key']+' reasons='+','.join(reasons))
                pending.append(s)
        plan_record['a6_reused_paths'] = a6_reused_paths(results)
        dump(base/'PLAN.json',plan_record)
        skipped_count = len(results)
        failed = False
        # No multiprocessing pipes/semaphores: this managed Windows environment
        # denies named-pipe opens. Independent Python processes exchange files.
        # Rolling pool: refill a free slot at once instead of waiting for a batch.
        queue = list(pending); active = []; changed = False
        while queue or active:
            while queue and len(active) < args.workers and not changed:
                if results[skipped_count:] and dependencies() != dep:
                    changed = True; break
                s = queue.pop(0)
                jobdir = base/'.jobs'/s['material']/s['key']
                if jobdir.exists():
                    previous = jobdir.with_name(jobdir.name+'_'+stamp()+'_PREVIOUS')
                    assert jobdir.resolve().is_relative_to(base.resolve())
                    assert previous.resolve().is_relative_to(base.resolve())
                    jobdir.rename(previous)
                jobdir.mkdir(parents=True,exist_ok=False)
                result_path = jobdir/'RESULT.json'
                dump(jobdir/'JOB.json',dict(spec=s,base=str(base),dependencies=dep,
                    gate=gate,time_error_min=args.time_error_min,sample=sample,
                    result_path=str(result_path)))
                flags = {'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
                with (jobdir/'stdout.log').open('w',encoding='utf-8') as output, (jobdir/'stderr.log').open('w',encoding='utf-8') as errors:
                    process = subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),
                        '--_worker-job',str(jobdir/'JOB.json')],cwd=ROOT,stdin=subprocess.DEVNULL,
                        stdout=output,stderr=errors,**flags)
                active.append((process,result_path,s))
            for process,result_path,s in active[:]:
                code = process.poll()
                if code is None: continue
                try:
                    r = json.loads(result_path.read_text(encoding='utf-8'))
                    if r['status']=='PASSED' and code != 0:
                        r = process_failure(base,s,dep,gate,args.time_error_min,code)
                except (OSError,ValueError,KeyError):
                    r = process_failure(base,s,dep,gate,args.time_error_min,code)
                results.append(r); active.remove((process,result_path,s))
                failed |= r['status'] != 'PASSED' or code != 0
                log(base,f"[{len(results)}/{len(selected)}] {r['material']}/{r['key']} "+
                    r['status']+f" CPU={r['cpu_seconds']:.3f}s wall={r['wall_seconds']:.3f}s")
                dump(base/'MANIFEST.json',dict(status='RUNNING',results=results))
            if active: time.sleep(.25)
            if changed and not active: break
        if changed or dependencies() != dep:
            raise GateFailure('运行中协议/代码/参数变化，停止补位；已启动子进程跑完并记录；单路径失败不触发此全局停止')
        completed_keys = {(r['material'],r['key']) for r in results}
        not_run = [(s['material'],s['key']) for s in selected
                   if (s['material'],s['key']) not in completed_keys]
        triggered = [dict(material=r['material'],key=r['key'],status=r['status'],**r['vp_hr'])
                     for r in results if r['vp_hr']['flagged']]
        dump(base/'VP_HR_SUMMARY.json',dict(flagged_paths=triggered,
            flagged_path_count=len(triggered), evaluated_paths=len(results),
            note='凡任一实际细化/收紧/尺度预计算出现VP且HR同一内步触发均列出；不宣称原核验卡覆盖同步段'))
        float_paths = [dict(material=r['material'],key=r['key'],status=r['status'],
            **r.get('float_limit',solver_summary([]))) for r in results]
        float_counts = {k:sum(r['counts'][k] for r in float_paths) for k in 'Rrs'}
        dump(base/'FLOAT_LIMIT_SUMMARY.json',dict(counts=float_counts,
            total_stops=sum(float_counts.values()), paths=float_paths,
            note='所有已记录预计算/普通/收紧求解；失败路径可仅有部分记录；无豁免精度门'))
        if dependencies() != dep:
            raise GateFailure('运行期间协议/数值代码/参数/准入记录改变，禁止发布')
        for r in results:
            if r['status'] != 'PASSED': continue
            s = next(s for s in selected if (s['material'],s['key'])==(r['material'],r['key']))
            mf,reasons = reusable(base/r['path'],s,dep,gate,args.time_error_min)
            if not mf or sha(base/r['path']/'MANIFEST.json') != r['manifest_sha256']:
                raise GateFailure('最终逐路径整体哈希复核失败：'+r['key']+str(reasons))
        excluded = {'MANIFEST.json','MANIFEST.sha256','RUN.log','.generation.lock'}
        files = {p.relative_to(base).as_posix():sha(p) for p in sorted(base.rglob('*'))
                 if p.is_file() and not (p.parent==base and p.name in excluded)}
        whole_hash = hashlib.sha256(''.join(f'{f}\t{h}\n' for f,h in sorted(files.items())).encode('utf-8')).hexdigest()
        total = dict(status='FAILED' if failed or not_run else ('TIMED_SAMPLE_PASSED' if sample else 'PASSED'),
            **{k: v for k, v in registry.items() if k.startswith('a6_') and k != 'a6_reused_paths'},
            a6_reused_paths=a6_reused_paths(results),
            change_reason=CHANGE_REASON, A3_item4_choice=A3_REUSE_POLICY,
            A4_reuse_policy=A4_REUSE_POLICY,
            rolling_reuse_policy=ROLLING_REUSE_POLICY, scheduler=SCHEDULER,
            A4_reused_paths=[dict(material=r['material'],key=r['key'],path=r['path'],**r['reuse_basis'])
                             for r in results if r.get('reuse_basis',{}).get('route')=='stage1e'],
            rolling_reused_paths=[dict(material=r['material'],key=r['key'],path=r['path'],**r['reuse_basis'])
                                  for r in results if r.get('reuse_basis',{}).get('route')=='a4'],
            S4_y0_nondesignated_diagnostics=y0_diagnostic_summary(base,results),
            float_limit_counts=float_counts, float_limit_total=sum(float_counts.values()),
            mode='timed_sample_not_formal_data' if sample else 'formal_ground_truth',
            expected_paths=len(selected), accepted_paths=sum(r['status']=='PASSED' for r in results),
            results=results, failures=[dict(material=r['material'],key=r['key'],error=r.get('error'))
                                     for r in results if r['status']!='PASSED'], not_run=not_run,
            dependencies=dep, files_sha256=files, dataset_sha256=whole_hash,
            excluded_hash_files=sorted(excluded), whole_manifest_verified=True,
            readonly=not(failed or not_run), sample_cost_estimate=estimate(registry['specs'],results) if sample else None,
            wall_seconds=time.perf_counter()-started, cpu_seconds=sum(r['cpu_seconds'] for r in results if not r.get('reused')),
            cpu_seconds_is_lower_bound=any(not r.get('cpu_seconds_known',True) for r in results),
            dataset_generation_cpu_seconds=sum(r['cpu_seconds'] for r in results),
            workers=args.workers, threads_per_worker=1, vp_hr_flagged_paths=triggered,
            S3=registry['S3'], command=[sys.executable,'-B']+sys.argv,
            resumed=skipped_count,
            scientific_judgment='NOT_RUN; no training/calibration/model errors; final §7.3 and actual e_min pending',
            completed_utc=utc())
        log(base,'整体文件哈希复核 '+total['status']+'；同步路径数='+str(len(triggered)))
        dump(base/'MANIFEST.json',total)
        checksum = base/'MANIFEST.sha256'
        if checksum.exists(): checksum.chmod(stat.S_IREAD|stat.S_IWRITE)
        checksum.write_text(sha(base/'MANIFEST.json')+'\n',encoding='ascii')
        if checksum.read_text().strip()!=sha(base/'MANIFEST.json') or any(
                sha(base/f)!=h for f,h in files.items()):
            raise GateFailure('整体MANIFEST最终复核失败')
        if not failed and not not_run:
            for path in base.rglob('*'):
                if path.is_file() and path.name != '.generation.lock':
                    path.chmod(stat.S_IREAD)
                    if path.stat().st_mode & stat.S_IWRITE:
                        raise GateFailure('只读标记失败：'+str(path))
        print(str(base),flush=True)
        if sample: print(json.dumps(total['sample_cost_estimate'],ensure_ascii=False),flush=True)
        return 1 if failed or not_run else 0
    except Exception as ex:
        log(base,'FAILED '+str(ex))
        (base/'DIAGNOSIS_ZH.md').write_text('# 数据生成阶段失败\n\n'+str(ex)+
            '\n\n不放宽预算、不删除失败；修复或授权前不得宣称整体完成。\n\n'+
            traceback.format_exc(),encoding='utf-8')
        dump(base/'MANIFEST.json',dict(status='FAILED',error=str(ex),readonly=False,
            change_reason=CHANGE_REASON,
            **{k: v for k, v in registry.items() if k.startswith('a6_') and k != 'a6_reused_paths'},
            a6_reused_paths=a6_reused_paths(results),
            whole_manifest_verified=False,results=results,dependencies=dep,
            command=[sys.executable,'-B']+sys.argv,ended_utc=utc()))
        checksum = base/'MANIFEST.sha256'
        if checksum.exists(): checksum.chmod(stat.S_IREAD|stat.S_IWRITE)
        checksum.write_text(sha(base/'MANIFEST.json')+'\n',encoding='ascii')
        return 1
    finally:
        # Do not release the output lock while an already-started numerical
        # process can still write, including after a parent-side exception.
        for process, _, _ in active:
            if process.poll() is None:
                process.wait()
        lock.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as ex:
        print('STOP '+str(ex),file=sys.stderr,flush=True)
        raise

