"""Reserved B calibration runner; default dry-run times fixed points and writes nothing.

python -B -m main_benchmark.b_calibrate --dry-run
--run is a future execution entry point requiring author authorization.
"""
from .g3_common import (ROOT, NS, LOCK_HASH, G3Failure, require, utc, environment,
                        PARAM_HASH, sha_file, dump_new, encode, event_output_table)
from .b_calibration_data import TrainingInputs, Objective, FAMILIES, root_budget
from .b_optimizer import Settings, optimize, select_start
from . import b_numba as nb
from .b_path_parallel import topology, concurrency, require_certificate, A9_HASH
import argparse
import collections
import datetime
import json
import multiprocessing as mp
import os
import time
import numpy as np


def tasks(inputs, families):
    return [(family, model, n, start, theta) for family in families
            for model in FAMILIES[family] for n in NS
            for start, theta in enumerate(inputs.starts(family, n, model), 1)]


def dry_run(inputs, families, workers=1,rest_exact=True):
    """Fixed-parameter card timings extrapolated by verified training duration.

    Bounds are budget estimates, not predictions of optimizer convergence. Includes
    all starts; no model-error data, validation data or test data are read.
    """
    environment()
    cards = [(c, nb.prepare_path(event_output_table(c)), event_output_table(c)) for c in ('A', 'B')]
    durations = {}
    for family in families:
        cumulative = 0.
        for row in inputs.rows(family, 64):
            relative = row['relative_path']
            e = json.loads(inputs.read(relative, family, 'EVENTS.json'))
            cumulative += float.fromhex(e['output_hex']['t'][-1])
            index = row['index']+1
            if index in NS:
                durations[family, index] = cumulative
    first = tasks(inputs, families)[0]
    family, model, n, start, theta = first
    _, arrays, table = cards[0]
    b = root_budget(model, theta, inputs.norm(family, n), table['nodes'][-1].t, len(table['nodes']))
    nb.simulate(model, theta, arrays, b,rest_exact=rest_exact)  # Exclude JIT.
    rows = []
    for family, model, n, start, theta in tasks(inputs, families):
        elapsed, duration, failures, timings = 0., 0., [], []
        for card, arrays, table in cards:
            b = root_budget(model, theta, inputs.norm(family, n), table['nodes'][-1].t,
                            len(table['nodes']))
            t = time.process_time()
            reps = 0
            try:
                # Windows process CPU clocks are coarse; batch fixed-point evaluations.
                while reps < 64 and (reps == 0 or time.process_time()-t < .15):
                    nb.simulate(model, theta, arrays, b,rest_exact=rest_exact)
                    reps += 1
            except G3Failure as exc:
                failures.append(dict(card=card, category=exc.category, details=exc.details))
            card_seconds = (time.process_time()-t)/max(reps,1)
            timings.append(dict(card=card, repetitions=reps, cpu_seconds=card_seconds))
            elapsed += card_seconds
            duration += table['nodes'][-1].t
        estimate = elapsed/duration*durations[family, n] if not failures else None
        rows.append(dict(family=family, model=model, N=n, start=start,
                         evaluation_seconds=estimate, timing_failures=failures, card_timings=timings))
    print('Fixed card A/B CPU timing; duration extrapolation; excludes I/O/JIT/logging and contention.')
    print('Serial-path duration extrapolation; path-parallel speedups are NOT inferred here.')
    if rest_exact:
        print('R1 rest/load proportions differ by path: this legacy duration extrapolation is only a proxy. '
              'Use rest_check --section r1-cost for actual Fx prefixes/all 60 starts.')
    print(f'family model N Adam_CPU_h cap_CPU_h cap_wall{workers}_h longest_start_h valve')
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row['family'], row['model'], row['N']].append(row)
    for key, group in groups.items():
        if any(r['evaluation_seconds'] is None for r in group):
            print(*key, 'TIMING_FAILURE', flush=True)
            continue
        seconds = [r['evaluation_seconds'] for r in group]
        adam = sum(seconds)*300/3600
        maximum = sum(seconds)*4300/3600
        longest = max(seconds)*4300/3600
        print(*key, f'{adam:.4f}', f'{maximum:.4f}', f'{max(maximum/workers,longest):.4f}',
              f'{longest:.4f}', 'EXCEEDS' if longest > 12 else 'within', flush=True)
    complete = [r for r in rows if r['evaluation_seconds'] is not None]
    total = sum(r['evaluation_seconds'] for r in complete)*4300/3600
    longest = max(r['evaluation_seconds'] for r in complete)*4300/3600
    print(f'TOTAL cap CPU-h {total:.4f}; ideal wall/{workers} {total/workers:.4f}; '
          f'critical-path bound {max(total/workers,longest):.4f}; failures {len(rows)-len(complete)}')
    print('PER_START_JSON '+json.dumps(rows, sort_keys=True))
    return rows


def worker(directory, family, model, n, start, theta, deadline, path_workers=1,rest_exact=True):
    """A worker owns exactly one start; every evaluation and accepted point is journaled."""
    directory = ROOT/directory
    started, cpu_started = time.monotonic(), time.process_time()
    objective = None
    try:
        inputs = TrainingInputs()
        env = environment()
        require_certificate(path_workers)
        objective = Objective(inputs, family, n, model, deadline=deadline,path_workers=path_workers,rest_exact=rest_exact)
        dump_new(directory/'INPUTS.json', dict(environment=env, reads=inputs.reads,
                 lock_sha256=LOCK_HASH, whitelist_sha256=inputs.whitelist_hash,
                 path_workers=path_workers,machine=topology(),A9_sha256=A9_HASH))
        with (directory/'JOURNAL.jsonl').open('x', encoding='utf-8') as log:
            def callback(row):
                log.write(json.dumps(encode(row), sort_keys=True, allow_nan=False)+'\n')
                log.flush()
            result = optimize(objective, theta, callback=callback, deadline=deadline)
        result.update(start=start, family=family, model=model, N=n)
        result['optimization_cpu_seconds'] = result['cpu_seconds']
        result['optimization_wall_seconds'] = result['wall_seconds']
    except BaseException as exc:
        result = dict(start=start, family=family, model=model, N=n, best=None,
                      status=getattr(exc, 'category', 'software_failure'), message=repr(exc))
    finally:
        if objective is not None:
            objective.close()
    result.update(cpu_seconds=time.process_time()-cpu_started, wall_seconds=time.monotonic()-started)
    result['path_workers'] = path_workers
    dump_new(directory/'RESULT.json', result)


def run(inputs, families, workers, path_workers=1,rest_exact=True):
    """No resume or overwrite; retain failures. Parent enforces a hard 12h wall valve."""
    resources = concurrency(workers,path_workers)
    require_certificate(path_workers)
    require(sha_file(ROOT/'m1/params_d12hr_55C.json') == PARAM_HASH, 'Parameter card SHA256')
    env = environment()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    directory = ROOT/'m1/runs'/f'{stamp}_B_CALIBRATION'
    directory.mkdir(parents=True, exist_ok=False)
    jobs = tasks(inputs, families)
    dump_new(directory/'MANIFEST.json', dict(stage='B calibration', utc=utc(),
        science_seals=inputs.seals, lock_sha256=LOCK_HASH, payload_sha256=inputs.hashes,
        whitelist_sha256=inputs.whitelist_hash, settings=vars(Settings()), environment=env,
        code_sha256={p.name: sha_file(p) for p in sorted((ROOT/'main_benchmark').glob('*.py'))},
        parameter_card_sha256=sha_file(ROOT/'m1/params_d12hr_55C.json'), families=families,
        concurrency=workers,path_workers=path_workers,resources=resources,A9_sha256=A9_HASH,rest_exact=rest_exact,
        cpu_reporting='process_time includes all path threads; 12h remains wall time; CPU budget varies with width',
        jobs=[dict(family=f, model=m, N=n, start=s, theta=t)
                                  for f,m,n,s,t in jobs],
        data_policy='train only; no validation/test; no automatic resume',
        loss='mean path-relative L2; left outputs including t0; current-N training statistics'))
    context = mp.get_context('spawn')
    pending, active, completed = list(jobs), [], []
    aborted = False
    try:
        while pending or active:
            while pending and len(active) < workers:
                f,m,n,s,t = pending.pop(0)
                sub = directory/(f.replace('/', '_')+f'_{m}_N{n}_LHS{s:02d}')
                sub.mkdir(exist_ok=False)
                dump_new(sub/'START.json', dict(family=f, model=m, N=n, start=s, theta=t,
                                               utc=utc(), cumulative_valve_seconds=43200,
                                               path_workers=path_workers))
                deadline = time.monotonic()+43200
                process = context.Process(target=worker, args=(str(sub.relative_to(ROOT)),
                                           f,m,n,s,t,deadline,path_workers,rest_exact))
                process.start()
                active.append((process, sub, deadline, f,m,n,s))
            for job in list(active):
                process, sub, deadline, f,m,n,s = job
                if process.is_alive() and time.monotonic() < deadline:
                    continue
                if process.is_alive():
                    process.terminate()
                    process.join()
                else:
                    process.join()
                path = sub/'RESULT.json'
                if not path.exists():
                    dump_new(path, dict(start=s, family=f, model=m, N=n, best=None,
                        status='budget_truncation' if time.monotonic() >= deadline else 'software_failure',
                        message='Parent stopped worker or worker exited without result'))
                # RESULT uses the exact-float encoder; decode only for summary selection.
                completed.append(decode(json.loads(path.read_bytes())))
                active.remove(job)
            time.sleep(.1)
    except BaseException:
        aborted = True
        for process, *_ in active:
            if process.is_alive():
                process.terminate()
            process.join()
        raise
    finally:
        grouped = collections.defaultdict(list)
        for result in completed:
            grouped[result['family'],result['model'],result['N']].append(result)
        summary = {}
        for key, results in grouped.items():
            try:
                summary[str(key)] = select_start(results)
            except G3Failure as exc:
                summary[str(key)] = dict(incomplete=True, failure=str(exc))
        status = 'ABORTED' if aborted else 'FAILED' if (len(completed) != len(jobs) or
                 any(v.get('incomplete') for v in summary.values())) else 'COMPLETE'
        dump_new(directory/'SUMMARY.json', dict(status=status, groups=summary,
            completed_starts=len(completed), expected_starts=len(jobs), utc=utc(),
            cpu_seconds=sum(r.get('cpu_seconds',0) for r in completed),
            cpu_hours=sum(r.get('cpu_seconds',0) for r in completed)/3600,
            task_wall_seconds=sum(r.get('wall_seconds',0) for r in completed),
            path_workers=path_workers,resources=resources,
            valve_counts_by_family={f:sum(r.get('status') == 'budget_truncation'
                for r in completed if r['family'] == f) for f in families}))
        if status != 'COMPLETE':
            directory.rename(directory.with_name(directory.name+'_'+status))


def decode(value):
    if isinstance(value, dict):
        if set(value) == {'value', 'hex'}:
            return float.fromhex(value['hex'])
        return {k: decode(v) for k,v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--dry-run', action='store_true')
    group.add_argument('--run', action='store_true')
    parser.add_argument('--family', action='append', choices=tuple(FAMILIES))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--path-workers', type=int, default=1)
    parser.add_argument('--legacy-h0',action='store_true',help='Regression: disable B2/B3 exact rest steps')
    args = parser.parse_args()
    machine = topology()
    slots_per_task = args.path_workers
    if args.workers is None:
        args.workers = min(13,(machine['concurrency_limit']-1)//max(1,slots_per_task))
    resources = concurrency(args.workers,args.path_workers,machine)
    require_certificate(args.path_workers)
    print('A9_RESOURCES',resources,flush=True)
    inputs = TrainingInputs()
    families = args.family or list(FAMILIES)
    require(len(families) == len(set(families)), 'Duplicate family')
    if args.run:
        run(inputs, families, args.workers,args.path_workers,rest_exact=not args.legacy_h0)
    else:
        dry_run(inputs, families,args.workers,rest_exact=not args.legacy_h0)


if __name__ == '__main__':
    main()
