"""A8 checkpoint verification only: sealed A/B cards, never optimize or open data.

python -B -m main_benchmark.b_checkpoint_verify --run
One new run directory retains all per-checkpoint accuracy and FD diagnostics.
"""
from .g3_common import (ROOT, G, COLS, NS, Budget, require, utc, environment, sha_file,
                        dump_new, event_output_table, step_tables, digest, PARAM_HASH, table_record)
from .b_calibration_data import TrainingInputs
from .b_calibrate import decode
from .b_path_parallel import A9_HASH, require_certificate
from .engineering_record import log, hashes
from . import b_numba as nb
from .g3_verify import precision_gate, gradient_difference, relative_difference, norm_gate
import argparse
import ast
import datetime
import hashlib
import json
import math
import time
import traceback
import numpy as np
import numba

SOURCE = ROOT/'m1/runs/20261029-153356-780337_B_CALIBRATION_FAILED/SUMMARY.json'


def checkpoints():
    selected = decode(json.loads(SOURCE.read_bytes()))['groups']
    wanted = {(f,m,n) for f,models in (('M1/main',('B1','B2','B3')),
                                     ('M1/S2/F0',('B2',))) for m in models for n in NS}
    require({ast.literal_eval(k) for k in selected} == wanted, 'Selected checkpoint matrix')
    rows = []
    for key,record in sorted(selected.items()):
        family,model,n = ast.literal_eval(key)
        theta = np.asarray(record['best']['theta'],dtype=np.float64)
        require(theta.shape == (len(COLS[model]),) and np.all(np.isfinite(theta)),
                'Selected theta dimension/finiteness')
        rows.append(dict(key=key,family=family,model=model,N=n,start=record['start'],
                         theta=theta,source_incomplete=record['incomplete']))
    return rows


def checkpoint_budget(row, inputs, count, tier):
    p = dict(zip(COLS[row['model']], np.exp(row['theta'])))
    rms = inputs.norm(row['family'],row['N'])
    k = float(p.get('a_K',0.))
    coupling = max(1.,float(p['c_H'])*rms/k) if row['model'] == 'B1' else 1.
    upper = {'B1':3,'B2':1,'B3':0}[row['model']]*count
    tau = min(3e-15,.01*G/upper) if upper else 0.
    scale = 1. if tier == 'ordinary' else .01
    require(rms > 0 and (upper == 0 or tau*rms/coupling > 0),
            'Cannot form checkpoint root budget','precision_insufficient')
    return Budget(upper,tau*scale,rms,k,coupling,tau*rms/coupling*scale,
                  tau*rms/coupling*scale,tau*k*scale,tier,
                  f'G2 NORMALIZATION {row["family"]} N={row["N"]}; base checkpoint frozen across FD')


def evaluate(row, theta, arrays, b):
    result = nb.simulate(row['model'],theta,arrays,b,record_branches=True)
    require(result['root_audit'][:,:6].sum() <= b.upper, 'Root-call upper bound')
    loss,gradient = nb.loss_and_grad(result['left'],result['jacobian'])
    require(math.isfinite(loss) and np.all(np.isfinite(gradient)),
            'Nonfinite checkpoint loss/gradient','nonfinite')
    result.update(loss=loss,gradient=gradient,
                  signature=hashlib.sha256(result['branches'].tobytes()).hexdigest())
    return result


def error_record(exc):
    category = getattr(exc,'category','software_failure')
    return dict(passed=False,category=category,message=str(exc),
                failure_class='precision' if category in ('precision_insufficient',
                    'domain_failure','solver_failure','solver_exhaustion_200','nonfinite')
                    else 'implementation',details=getattr(exc,'details',{}),
                traceback=traceback.format_exc())


def gradient_check(row,arrays,b):
    theta = row['theta']
    base = evaluate(row,theta,arrays,b)
    eta = np.finfo(float).eps**(1/3)*np.maximum(1.,np.abs(theta))
    probes,checks = [],[]
    for factor in (1.,.5):
        fd, crossings = np.zeros_like(theta),[]
        for j in range(len(theta)):
            delta = float(factor*eta[j])
            plus,minus = theta.copy(),theta.copy()
            plus[j] += delta
            minus[j] -= delta
            require(plus[j] != theta[j] and minus[j] != theta[j], 'FD displacement representability')
            pos,neg = evaluate(row,plus,arrays,b),evaluate(row,minus,arrays,b)
            fd[j] = (pos['loss']-neg['loss'])/(2*delta)
            changed = (pos['branches'] != base['branches']) | (neg['branches'] != base['branches'])
            cross = bool(np.any(changed))
            crossings.append(cross)
            probes.append(dict(coordinate=j,column=COLS[row['model']][j],factor=factor,
                eta=delta,positive=float(plus[j]),negative=float(minus[j]),
                displacement_positive=float(plus[j]-theta[j]),displacement_negative=float(minus[j]-theta[j]),
                L_positive=pos['loss'],L_negative=neg['loss'],FD=fd[j],
                positive_signature=pos['signature'],negative_signature=neg['signature'],
                crossing=cross,crossing_steps=np.flatnonzero(changed),
                positive_roots=pos['root_audit'],negative_roots=neg['root_audit']))
        gate = gradient_difference(base['gradient'],fd)
        # Also report coordinate gates; the protocol norm gate remains decisive.
        coordinate_gates = [gradient_difference(a,c) for a,c in zip(base['gradient'],fd)]
        checks.append(dict(factor=factor,FD=fd,gate=gate,coordinate_gates=coordinate_gates,
                           crossings=crossings,smooth=not any(crossings),
                           passed=gate['passed'] and not any(crossings)))
    return dict(passed=all(c['passed'] for c in checks),AD=base['gradient'],L=base['loss'],
                base_signature=base['signature'],base_roots=base['root_audit'],
                eta=eta,checks=checks,probes=probes,
                implementation='AD: b_numba accepted-root implicit forward log tangents (torch-verified); '
                               'FD: central differences of b_numba full-card zero-target mean square/.01^2',
                crossing_policy='G3 boundary/copy merge; diagnostic only, no smooth credit')


def verify_group(row,inputs,tables,steps,arrays,directory):
    summary = dict(**row,cards={},passed=True,failures=[])
    raw = {}
    started = time.perf_counter()
    for card in ('A','B'):
        record = dict(accuracy=None,gradient={},domain_finite=True)
        values = {}
        budgets = {tier:checkpoint_budget(row,inputs,len(steps[card][2]),tier)
                   for tier in ('ordinary','tight')}
        for tier in ('ordinary','tight'):
            try:
                for level in range(3):
                    r = evaluate(row,row['theta'],arrays[card][level],budgets[tier])
                    values[tier,level] = r
                    prefix = f'{card}_{tier}_level{level}'
                    raw[prefix+'_left'],raw[prefix+'_branches'] = r['left'],r['branches']
                    raw[prefix+'_jacobian'] = r['jacobian']
                record['gradient'][tier] = gradient_check(row,arrays[card][1],budgets[tier])
                if not record['gradient'][tier]['passed']:
                    checks = record['gradient'][tier]['checks']
                    category = ('gradient_mismatch' if any(not c['gate']['passed'] for c in checks)
                                else 'branch_crossing_no_smooth_credit')
                    summary['failures'].append(dict(card=card,tier=tier,
                        category=category,failure_class='implementation'))
            except Exception as exc:
                failure = error_record(exc)
                record['gradient'][tier] = failure
                record['domain_finite'] = False
                summary['failures'].append(dict(card=card,tier=tier,**failure))
        if len(values) == 6:
            precision = precision_gate(values,G)
            precision['E_use'] = {r['tier']:r['estimate'] for r in precision['tiers']}
            precision['budgets'] = {k:vars(v) for k,v in budgets.items()}
            # A fourth level is diagnostic when the first usable-order test fails.
            # It cannot erase a failed coarse observed order or change h0.
            if any(r['order'] is not None and r['order'] < .9 for r in precision['tiers']):
                levels4,records4 = step_tables(tables[card],refinements=3)
                diagnostic = {}
                for tier in ('ordinary','tight'):
                    b4 = checkpoint_budget(row,inputs,len(levels4[3]),tier)
                    fine = evaluate(row,row['theta'],nb.prepare(tables[card],levels4[3]),b4)
                    # Re-evaluate all levels under the same finest-call budget.
                    series = [evaluate(row,row['theta'],nb.prepare(tables[card],s),b4)
                              for s in levels4[:3]]+[fine]
                    diffs = [relative_difference(series[k]['left'],series[k+1]['left'],fine['left'])
                             for k in range(3)]
                    diagnostic[tier] = dict(adjacent=diffs,budget=vars(b4),
                        orders=[math.log2(diffs[k]['value']/diffs[k+1]['value'])
                                if diffs[k]['value'] and diffs[k+1]['value'] else None for k in range(2)])
                    raw[f'{card}_{tier}_h0_quarter_left'] = fine['left']
                precision['h0_quarter_diagnostic'] = dict(tiers=diagnostic,steps=records4,
                    changes_use_level=False,changes_original_gate=False)
            record['accuracy'] = precision
            if not precision['passed']:
                summary['failures'].append(dict(card=card,category='precision_insufficient',
                                                failure_class='precision'))
        else:
            record['accuracy'] = dict(passed=False,category='incomplete_accuracy')
        summary['cards'][card] = record
        print('CHECKPOINT',row['key'],card,'accuracy',record['accuracy'].get('passed'),
              'E_use',record['accuracy'].get('E_use'),'gradient',
              {t:r['passed'] for t,r in record['gradient'].items()},flush=True)
    summary['passed'] = not summary['failures'] and all(
        c['accuracy']['passed'] for c in summary['cards'].values())
    summary['wall_seconds'] = time.perf_counter()-started
    stem = row['family'].replace('/','_')+'_'+row['model']+f'_N{row["N"]}'
    with (directory/(stem+'.npz')).open('xb') as f:
        np.savez_compressed(f,**raw)
    dump_new(directory/(stem+'.json'),summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True)
    parser.parse_args()
    inputs,rows = TrainingInputs(),checkpoints()
    require_certificate(1)
    require(numba.__version__ == '0.68.1', 'Numba version must remain 0.68.1')
    require(sha_file(ROOT/'m1/params_d12hr_55C.json') == PARAM_HASH,'M1 parameter-card hash')
    env = environment()
    tables = {c:event_output_table(c) for c in ('A','B')}
    built = {c:step_tables(t) for c,t in tables.items()}
    steps = {c:b[0] for c,b in built.items()}
    arrays = {c:[nb.prepare(tables[c],s) for s in steps[c]] for c in tables}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    directory = ROOT/'m1/runs'/(stamp+'_B_CHECKPOINT_VERIFICATION')
    directory.mkdir(exist_ok=False)
    dump_new(directory/'MANIFEST.json',dict(stage='B selected-checkpoint verification only',
        utc=utc(),environment=env,numba=numba.__version__,code_sha256=hashes(),
        input_sha256={str(SOURCE.relative_to(ROOT)):sha_file(SOURCE),
                      'm1/params_d12hr_55C.json':PARAM_HASH},
        science_seals=inputs.seals,A9_sha256=A9_HASH,lock_payload_sha256=inputs.hashes,
        whitelist_sha256=inputs.whitelist_hash,selected=rows,
        cards={c:digest(table_record(t)) for c,t in tables.items()},step_records={c:b[1] for c,b in built.items()},
        G=G,G4_provisional='G=min(1e-4,.01*e_min) MUST be rechecked once e_min is known',
        model_use_step='h0 unchanged',path_workers=1,data_policy='A/B cards only; no dataset path opened',
        gradients='b_numba implicit log tangents and b_numba FD; frozen base root budgets',
        precision='g3_verify.precision_gate; h0/4 only for failed observed-order diagnostic'))
    log('开始 B 最优检查点核验；20 组；目录 `'+str(directory.relative_to(ROOT))+
        '`；G=1e-4 暂用，e_min 已知后重查 min(1e-4,.01e_min)。',hashes())
    started,cpu = time.perf_counter(),time.process_time()
    # Warm compilation outside pilot steady-state timing, then conservative cost
    # from all selected points, both cards and tight tier (no parameter search).
    nb.simulate(rows[0]['model'],rows[0]['theta'],arrays['A'][1],
                checkpoint_budget(rows[0],inputs,len(steps['A'][2]),'tight'),record_branches=True)
    pilots=[]
    for row in rows:
        for card in ('A','B'):
            begin=time.perf_counter()
            try:
                evaluate(row,row['theta'],arrays[card][1],
                         checkpoint_budget(row,inputs,len(steps[card][2]),'tight'))
                failure=None
            except Exception as exc:
                failure=error_record(exc)
            pilots.append(dict(key=row['key'],card=card,seconds=time.perf_counter()-begin,failure=failure,
                               dimension=len(row['theta'])))
    estimate=4*sum(p['seconds']*(10+8*p['dimension']) for p in pilots)
    dump_new(directory/'TIMING_PREFLIGHT.json',dict(pilots=pilots,conservative_seconds=estimate,
        method='4x h0 tight pilots*(10+8*dimension); includes all selected points/cards; no fitting'))
    print('ESTIMATE_SECONDS',estimate,'RUN_DIRECTORY',str(directory),flush=True)
    if estimate > 3600:
        dump_new(directory/'SUMMARY.json',dict(status='NOT_STARTED_COST_LIMIT',estimate_seconds=estimate))
        log('B 检查点完整矩阵未启动：保守估计 '+str(estimate)+' s 超过约1h；仅固定点计时，待报告。')
        return
    summaries=[]
    for row in rows:
        try:
            summaries.append(verify_group(row,inputs,tables,steps,arrays,directory))
        except Exception as exc:
            failure = dict(**row,**error_record(exc),cards={},failures=[error_record(exc)])
            summaries.append(failure)
            stem = row['family'].replace('/','_')+'_'+row['model']+f'_N{row["N"]}'
            dump_new(directory/(stem+'_FAILED.json'),failure)
            print('CHECKPOINT_EXCEPTION',row['key'],failure['category'],str(exc),flush=True)
    passed=all(r['passed'] for r in summaries)
    dump_new(directory/'SUMMARY.json',dict(status='PASSED' if passed else 'FAILED',groups=summaries,
        passed=passed,G=G,science_G4='provisional; e_min-dependent gate must be rechecked',
        wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,
        reads=inputs.reads,no_test_paths_opened=True,no_calibration_or_training=True))
    require(not inputs.reads,'Verification unexpectedly opened a dataset path')
    log('结束 B 检查点核验：'+('通过' if passed else '失败')+'；'+
        str(sum(r['passed'] for r in summaries))+'/20 组；每组 JSON/NPZ 保留；不得改步长/门限补救科学精度失败。')
    print('RESULT',str(directory),passed,flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
