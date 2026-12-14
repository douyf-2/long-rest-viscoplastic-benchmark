"""Write-free timings and estimates for the amended G3 scope."""
import io
import json
import math
import time
import numpy as np
from .g3_common import encode, require, environment, step_tables, G3Failure


class MemoryRecords:
    """Encode records into a bounded in-memory stream."""
    def __init__(self):
        self.stream = io.StringIO()
        self.rows = self.characters = 0

    def __call__(self, kind, row):
        text = json.dumps(dict(kind=kind, record=encode(row)), sort_keys=True,
                          ensure_ascii=False, allow_nan=False)+'\n'
        self.stream.write(text)
        self.rows += 1
        self.characters += len(text)
        self.stream.seek(0)
        self.stream.truncate(0)


def perturbations(theta, count):
    from .g3_verify import actual_perturbation
    eta = (2.**-52)**(1/3)*np.maximum(1., np.abs(theta))
    return np.stack([actual_perturbation(theta, j//2, float(eta[j//2]),
                                       1 if j % 2 == 0 else -1)[0] for j in range(count)])


def estimate(context, samples):
    from .g3_verify import gradient_coordinates, RUN2_TASKS, DIAGNOSTIC_TASK
    rows = []
    for point in context.points:
        if point.task not in RUN2_TASKS:
            continue
        key = point.model if point.model != 'e2' else 'e2_'+point.group
        sample = samples[key]
        totals = []
        for clock in ('cpu_seconds', 'wall_seconds'):
            total = 0.
            for unit in (u for u in context.units if u['task'] == point.task):
                kind, card = unit['kind'], unit.get('card', 'B')
                scale = len(context.steps[card][unit['level']])/sample['steps']
                fwd, ad = sample['forward'][clock], sample['AD'][clock]
                if kind == 'V1':
                    total += scale*(fwd+sample['numpy'][clock])
                elif kind == 'V2':
                    total += scale*(fwd+samples['B2']['forward'][clock]*sample['steps']/samples['B2']['steps'])
                elif kind == 'V3':
                    total += scale*fwd
                elif kind == 'V5':
                    d = len(gradient_coordinates(point, card))
                    total += scale*(fwd+ad+math.ceil(2*d/sample['lanes'])*sample['batch'][clock])
                elif kind == 'V4':
                    total += (sample['single_forward'][clock]+sample['single_AD'][clock]
                              +math.ceil(2*point.dimension/sample['lanes'])*sample['single_batch'][clock])
                else:
                    # Base AD; each side resolves branches, takes a VJP and two FD primals.
                    total += sample['single_AD'][clock]+2*point.dimension*(
                        2*sample['single_AD'][clock]+2*sample['single_forward'][clock])
                    if unit['position'] == 'iii':
                        prefix = next(n.t for n in context.tables['B']['nodes'] if n.jump and n.event == 2)
                        total += fwd*prefix/context.tables[sample['card']]['nodes'][-1].t
            totals.append(total)
        rows.append(dict(task=point.task, estimated_CPU_seconds=totals[0],
                         estimated_wall_seconds=totals[1], expected_over_12h=totals[1] > 43200))
    sample = samples['e2_Q']
    counts = [len(steps) for card in ('A', 'B') for steps in context.steps[card][1:]]
    # h0/4 is one more exact bisection of h0/2.
    steps = sum(counts)+sum(len(context.steps[c][2])*2 for c in ('A', 'B'))
    cpu, wall = [steps/sample['steps']*sample['forward'][clock]
                 for clock in ('cpu_seconds', 'wall_seconds')]
    rows.append(dict(task=DIAGNOSTIC_TASK, estimated_CPU_seconds=cpu,
                     estimated_wall_seconds=wall, expected_over_12h=wall > 43200,
                     trajectories=6, gates=0))
    total = sum(r['estimated_CPU_seconds'] for r in rows)
    longest = max(rows, key=lambda r: r['estimated_wall_seconds'])
    over = sum(r['expected_over_12h'] for r in rows)
    require(over == 0, 'Estimated task exceeds 12-hour valve')
    return dict(per_task=rows, total_CPU_seconds=total, longest_task=longest,
                ideal_wall_seconds=max(total/13, longest['estimated_wall_seconds']), tasks_over_12h=over,
                assumptions=['LHS costs use measured centres; tiers and levels scale by realized step counts',
                             'e2 full-card timings use retained card B; B models use card A',
                             'FD uses measured batches of at most 8 lanes, charging a full partial batch',
                             'V6 side cost extrapolated from directly timed single forward/AD; prefix scales by duration',
                             'Record encoding is included via StringIO; disk, contention and retries unmeasured',
                             'All units charged independently; estimate only, no scientific gates'])


def dry_run(context):
    from .g3_verify import (timed, trajectory, single, artificial, batch_evaluate,
                            endpoint_check, amendment_registry)
    started = time.perf_counter()
    print('dry-run: timing/software checks only; no formal G3 verdict; no writes', flush=True)
    print(json.dumps(dict(planned_count_table=context.planned, tasks=6,
                          seals=context.inputs.seals, environment=environment(),
                          amendment_registry=amendment_registry())), flush=True)
    diagnostic_preflight = []
    for card in ('A', 'B'):
        try:
            levels, _ = step_tables(context.tables[card], refinements=3)
            row = dict(card=card, representable=True, steps=[len(s) for s in levels[1:]])
        except G3Failure as exc:
            row = dict(card=card, representable=False, classification=exc.category,
                       message=str(exc), details=exc.details)
        diagnostic_preflight.append(row)
    print(json.dumps(dict(diagnostic_step_preflight=encode(diagnostic_preflight))), flush=True)
    samples, retained_endpoints = {}, 0
    for point in (p for p in context.points if p.label == 'centre' or p.model == 'e2'):
        key = point.model if point.model != 'e2' else 'e2_'+point.group
        theta = context.coordinates(point)
        card = 'B' if point.model == 'e2' else 'A'
        lanes = min(8, 2*point.dimension)
        xs = perturbations(theta, lanes)
        sample = dict(card=card, steps=len(context.steps[card][1]), lanes=lanes)
        def sink(kind, row):
            nonlocal retained_endpoints
            if (point.model == 'B1' and kind == 'root' and row['kind'] == 'r'
                    and point.classical()['S1'] < 1 and row['accepted'] > 0
                    and row['accepted'] == row['initial_bracket'][1]):
                retained_endpoints += 1
            memory(kind, row)
        memory = MemoryRecords()
        result, sample['forward'] = timed(key+'_forward_'+card, lambda: trajectory(
            context, point, theta, card, 1, 'ordinary', sink=sink))
        del result
        if point.model.startswith('B'):
            result, sample['numpy'] = timed(key+'_numpy_'+card, lambda: trajectory(
                context, point, theta, card, 1, 'ordinary', backend='numpy', sink=memory))
            del result
        result, sample['AD'] = timed(key+'_AD_'+card, lambda: trajectory(
            context, point, theta, card, 1, 'ordinary', grad=True, sink=sink))
        del result
        result, sample['batch'] = timed(key+'_FD_batch_'+card, lambda: batch_evaluate(
            context, point, xs, 'ordinary', card=card, sink=memory))
        del result
        frozen = artificial(context, point, 'load', 1)
        result, sample['single_forward'] = timed(key+'_single_forward', lambda: single(
            context, point, theta, frozen, 'ordinary', sink=sink))
        del result
        result, sample['single_AD'] = timed(key+'_single_AD', lambda: single(
            context, point, theta, frozen, 'ordinary', grad=True, sink=sink))
        del result
        result, sample['single_batch'] = timed(key+'_single_FD_batch', lambda: batch_evaluate(
            context, point, xs, 'ordinary', frozen=frozen, sink=memory))
        del result
        samples[key] = sample
    endpoint, endpoint_time = timed('separate_positive_endpoint_root_VJP', lambda: endpoint_check(context))
    print(json.dumps(dict(endpoint=encode(endpoint), timing=endpoint_time,
                          retained_matrix_endpoint_observed=bool(retained_endpoints),
                          retained_endpoint_records=retained_endpoints,
                          coverage_note='Retained timing samples only; full retained matrix reach is unestablished. Local check completed separately.')), flush=True)
    costs = estimate(context, samples)
    costs['diagnostic_step_preflight'] = diagnostic_preflight
    costs['diagnostic_cost_conditional'] = 'Six-trajectory estimate only; unrepresentable h0/4 stops the diagnostic task'
    costs['separate_endpoint_timing'] = endpoint_time
    for row in costs['per_task']:
        print(json.dumps(dict(task_estimate=row)), flush=True)
    print(json.dumps(dict(cost_summary={k: v for k, v in costs.items() if k != 'per_task'},
                          dry_run_wall_seconds=time.perf_counter()-started)), flush=True)
    print('No formal G3 gates evaluated; endpoint software check separate; no files written', flush=True)
    return samples, costs


if __name__ == '__main__':
    import sys
    from .g3_verify import Context, read_only_audit
    sys.addaudithook(read_only_audit)
    require(not sys.argv[1:], 'Use the amended short dry-run without extra arguments')
    dry_run(Context())
