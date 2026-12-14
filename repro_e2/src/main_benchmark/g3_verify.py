"""Sealed G3 matrix. Default is a stdout-only timing dry-run.

python -B -m main_benchmark.g3_verify --dry-run
Formal mode requires separate author authorization; never implied by a dry-run.
"""
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
             'OMP_THREAD_LIMIT'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
if __package__ in (None, ''):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = 'main_benchmark'
import argparse
import copy
import datetime as dt
import itertools
import json
import math
import subprocess
import time
import traceback
from pathlib import Path
from dataclasses import asdict, dataclass
from .g3_common import (ROOT, G, H0, G2, Inputs, Audit, G3Failure, budget, require,
                        event_output_table, step_tables, table_record, digest, encode,
                        sha_file, dump_new, utc, environment, AMEND2_HASH)
import numpy as np
from . import b_numpy as bn
from . import b_torch as bt
from . import b_batch as bb
import torch

RUN2_TASKS = ('B1_centre', 'B1_N4_LHS01', 'B1_N64_LHS12', 'B2_centre', 'e2_Z')
DIAGNOSTIC_TASK = 'e2_Q_precision_diagnostic'
COMPLETE_RUN1_TASKS = ('B2_N4_LHS01', 'B2_N64_LHS12', 'B3_centre', 'B3_N4_LHS01', 'B3_N64_LHS12')
EXPECTED = dict(V1=8, V2=2, V3=36, V4=10, V5=9, V6=9, V6_B3=0)
TIERS = ('ordinary', 'tight')
LEVELS = (1, 2)


def matrix(points):
    units = []
    for p in points:
        if p.task not in RUN2_TASKS:
            continue
        if p.model.startswith('B'):
            units += [dict(task=p.task, kind='V1', card=c, level=l, tier=t)
                      for c, l, t in itertools.product(('A', 'B'), (1,), ('ordinary',))]
        if p.group == 'Z':
            units += [dict(task=p.task, kind='V2', card=c, level=l, tier=t)
                      for c, l, t in itertools.product(('A', 'B'), (1,), ('ordinary',))]
        if p.label == 'centre' or p.model == 'e2':
            units += [dict(task=p.task, kind='V3', card=c, level=l, tier=t)
                      for c, l, t in itertools.product(('A', 'B'), range(3), TIERS)]
        units += [dict(task=p.task, kind='V4', initial=c, level=l, tier=t)
                  for c, l, t in itertools.product(('load', 'rest'), (1,), ('ordinary',))]
        units += [dict(task=p.task, kind='V5', card=c, level=1, tier=t)
                  for c, t in itertools.product(('B',) if p.model == 'e2' else ('A', 'B'),
                                                ('ordinary',))]
        positions = ('iii',) if p.model == 'B3' else ('i', 'ii', 'iii')
        kind = 'V6_B3' if p.model == 'B3' else 'V6'
        if p.label == 'centre' or p.group == 'Z':
            units += [dict(task=p.task, kind=kind, position=c, level=l, tier=t)
                      for c, l, t in itertools.product(positions, (1,), ('ordinary',))]
    counts = {k: sum(u['kind'] == k for u in units) for k in EXPECTED}
    require(counts == EXPECTED and len(points) == 11, 'Sealed matrix count mismatch', counts=counts)
    for index, unit in enumerate(units):
        unit['id'] = f'{unit["task"]}:{unit["kind"]}:{index:05d}'
    return units, counts


def gradient_coordinates(point, card=None):
    if card is None or point.model != 'e2':
        return np.arange(point.dimension)
    indices = list(range(12))+list(range(1260, 1326))
    if point.group == 'Q':
        indices += [12+(159*k)//9 for k in range(10)]
    return np.asarray(indices, dtype=int)


def planned_counts(points, units):
    lookup = {p.task: p for p in points}
    rows = []
    for kind in ('V1', 'V2', 'V3', 'V4', 'V5', 'V6'):
        cells = [u for u in units if (u['kind'].startswith('V6') if kind == 'V6'
                                      else u['kind'] == kind)]
        coords = sum(len(gradient_coordinates(lookup[u['task']], u.get('card') if kind == 'V5' else None))
                     for u in cells) if kind in ('V4', 'V5', 'V6') else None
        checks = (len(cells)//6*2+len(cells)//2+len(cells) if kind == 'V3'
                  else 2*coords if kind == 'V6' else len(cells))
        rows.append(dict(gate=kind, cells=len(cells), checks=checks, coordinates=coords))
    require([(r['cells'], r['checks']) for r in rows] ==
            [(8, 8), (2, 2), (36, 66), (10, 10), (9, 9), (9, 8124)],
            'Amendment 2 count mismatch')
    require(rows[3]['coordinates'] == 2772 and rows[4]['coordinates'] == 198,
            'Amendment 2 coordinate count mismatch')
    require(sum(r['cells'] for r in rows) == 74 and sum(r['checks'] for r in rows) == 8219,
            'Amendment 2 total count mismatch')
    return dict(rows=rows, cells=sum(r['cells'] for r in rows),
                checks=sum(r['checks'] for r in rows), separate_endpoint_checks=1,
                diagnostic_trajectories=6, diagnostic_gates=0)


def amendment_registry():
    classes = [
        'Each B model: remaining 58 of 61 points; all e2-C configurations',
        'V1/V2: h0/2, tight tier and their cross configurations',
        'Accuracy: all non-centre B points',
        'V4 gradients: h0/2, tight tier, eta/2 and their cross configurations',
        'V5: tight tier, eta/2; e2-Z/Q card A; card B unselected coordinates (Q 1238, Z 1248)',
        'V6: non-centre B points, e2-Q, h0/2, tight tier, eta/2 and their cross configurations']
    return dict(status='not executed by amendment', passed=False, classes=classes,
                rule='Union of original configurations outside scope items 3-8; overlapping classes are not additive',
                decision='After cost estimates and code review, before formal G3 results; G4 proportionality')


def network_arrays():
    require(np.__version__ == '2.4.4', 'E1 requires numpy 2.4.4')
    rng = np.random.Generator(np.random.PCG64(0))
    values, columns = [], []
    for layer, (ni, no) in enumerate(((5, 32), (32, 32), (32, 2)), 1):
        bound = 1/math.sqrt(ni)
        w = rng.uniform(-bound, bound, size=(no, ni)).astype(np.float64)
        b = rng.uniform(-bound, bound, size=no).astype(np.float64)
        values += [w.ravel(order='C'), b]
        columns += [f'W{layer}[{j},{i}]' for j in range(no) for i in range(ni)]
        columns += [f'b{layer}[{j}]' for j in range(no)]
    q = np.concatenate(values)
    z = q.copy()
    z[-66:] = 0.
    require(len(q) == len(columns) == 1314 and len(q)+12 == 1326, 'e2 parameter count mismatch')
    return dict(Q=q, Z=z, C=z, columns=columns, rng='numpy 2.4.4 Generator(PCG64(0)); c=1',
                hex={k: [float(x).hex() for x in v] for k, v in dict(Q=q, Z=z).items()},
                hashes={k: digest(v) for k, v in dict(Q=q, Z=z).items()})


class Context:
    def __init__(self, gate=G):
        require(torch.get_num_threads() == torch.get_num_interop_threads() == 1,
                'Torch runtime is not single-threaded')
        self.inputs = Inputs()
        self.points = self.inputs.points()
        self.units, self.counts = matrix(self.points)
        self.planned = planned_counts(self.points, self.units)
        self.gate = gate
        self.tables, self.steps, self.step_records = {}, {}, {}
        for card in ('A', 'B'):
            table = event_output_table(card)
            self.tables[card] = table
            self.steps[card], self.step_records[card] = step_tables(table)
        self.networks = network_arrays()

    def coordinates(self, point):
        base = np.log(np.asarray(point.physical, dtype=np.float64))
        if point.group in ('Z', 'Q'):
            base = np.concatenate((base, self.networks[point.group]))
        require(len(base) == point.dimension, 'Coordinate count mismatch')
        return base

    def weights(self, point, theta):
        if point.model != 'e2':
            return None
        return theta[12:] if len(theta) == 1326 else bt.tensor(self.networks['Z'])

    def budget(self, point, tier, card=None):
        count = len(self.steps[card][2]) if card else 1
        return budget(point, self.inputs, count, tier, self.gate)

    def manifest(self):
        return dict(inputs=self.inputs.provenance, gate=self.gate,
                    code_sha256={p.name: sha_file(p) for p in sorted((ROOT/'main_benchmark').glob('*.py'))},
                    environment=environment(), torch=torch.__version__,
                    torch_threads=torch.get_num_threads(), torch_interop=torch.get_num_interop_threads(),
                    matrix_counts=self.counts, matrix_sha256=digest(self.units),
                    planned_counts=self.planned, amendment_registry=amendment_registry(),
                    task_count=len(RUN2_TASKS)+1, tasks=[asdict(p) for p in self.points if p.task in RUN2_TASKS],
                    amendment_2=dict(sha256=AMEND2_HASH, nature='post-run-1 amendment; report as run 2',
                                     run_1='m1/runs/20261029-120429-515779_G3_FAILED',
                                     run_1_status='FAILED', not_rerun=list(COMPLETE_RUN1_TASKS),
                                     diagnostic_task=DIAGNOSTIC_TASK, diagnostic_gates=0),
                    event_output_sha256={c: digest(table_record(t)) for c, t in self.tables.items()},
                    steps=self.step_records, networks_sha256=self.networks['hashes'],
                    normalization_sha256=self.inputs.hashes['NORMALIZATION.json'],
                    array_rule=self.networks['rng'],
                    applicability='G3 A/B only; main 114 T-event and full M1-S admission remain later gates',
                    exclusions=['MC2', 'training', 'calibration', 'test data', 'spectra', 'checkpoints'],
                    amendment_disclosure='Implementation-time clarification of floating-point step cap semantics')


@dataclass
class Frozen:
    old: dict
    q: float
    width: float
    kstar: float
    ellstar: float
    source: dict


def artificial(context, point, initial, level):
    classical = point.classical()
    k = classical.get('a_K', 0.)
    state = dict(w=bt.tensor([0.]*7 if initial == 'load' else [G2*600]*7))
    if point.model != 'B3':
        state['p'] = bt.tensor(0. if initial == 'load' else .01)
        kval = k if initial == 'load' else .8*k
        if point.model == 'e2':
            state.update(ell=bt.tensor(math.log(kval)), z=bt.tensor(0.))
        else:
            state['K'] = bt.tensor(kval)
    if point.model == 'B1':
        state['r'] = bt.tensor(0. if initial == 'load' else .002)
    return Frozen(state, 1000. if initial == 'load' else 0., H0/(2**(level-1)),
                  k, math.log(k) if k else 0.,
                  dict(kind='V4', initial=initial, frozen_independent_state=True,
                       h_start='recomputed from perturbed D/q/fixed w',
                       K_init='perturbed coefficient; initial-bound gate belongs to V3 trajectories'))


def v6_state(context, point, position, level, tier, sink=None, deadline=None):
    theta = bt.tensor(context.coordinates(point))
    p = bt.parameters(point.model, theta)
    k = point.classical().get('a_K', 0.)
    if position == 'iii':
        with torch.no_grad():
            result = bt.simulate(point.model, theta, context.tables['B'], context.steps['B'][level],
                                 context.budget(point, tier, 'B'), context.weights(point, theta),
                                 context.inputs.norm(64), sink, deadline, stop_right_event=2)
        old, q = result['state'], result['q']
        source = dict(card='B', event=2, t=result['t'], qleft=0., qright=300.,
                      point=point.task, level=level, tier=tier,
                      prefix_audit=result['audit'].summary(), prefix_gradient='frozen/excluded')
    else:
        require(point.model != 'B3', 'B3 has only amplitude-side V6')
        old = bt.frozen_state(bt.initial(point.model, p))
        if point.model == 'e2':
            old['ell'] = bt.tensor(math.log(k))
        else:
            old['K'] = bt.tensor(k)
        classic = point.classical()
        q = classic['a0']/classic['a1'] if position == 'i' else 0.
        source = dict(position=position, threshold_q=q, from_zero=True,
                      switch_identity='vp_switch_i' if position == 'i' else None,
                      prefix_gradient='not applicable')
    return Frozen(old, q, H0/(2**(level-1)), k, math.log(k) if k else 0., source)


def single(context, point, coordinates, frozen, tier, grad=False, sink=None,
           deadline=None, force=None, primal=None):
    if force is not None and primal is None:
        primal = single(context, point, coordinates, frozen, tier, sink=sink, deadline=deadline)
    theta = bt.tensor(coordinates, grad=grad)
    p = bt.parameters(point.model, theta)
    audit = Audit(context.budget(point, tier), sink, deadline)
    audit.step_index = 0
    def side_sink(kind, row):
        if sink:
            sink('side_limit_'+kind, dict(force=force, **row))
    if force is not None:
        audit = Audit(context.budget(point, tier), side_sink if sink else None, deadline)
        audit.step_index = 0
    new = bt.step(point.model, p, frozen.old, frozen.q, frozen.q, frozen.width, audit,
                  context.weights(point, theta), context.inputs.norm(64),
                  bt.tensor(frozen.ellstar), force=force)
    side_scalar = bt.single_scalar(point.model, p, new, frozen.q, frozen.kstar, frozen.ellstar)
    derivative = None
    if grad:
        derivative = torch.autograd.grad(side_scalar, theta)[0].detach().numpy()
        require(np.all(np.isfinite(derivative)), 'Non-finite AD single-step vector', 'nonfinite')
    return dict(loss=primal['loss'] if force is not None else bt.value(side_scalar),
                gradient=derivative, state=primal['state'] if force is not None else bt.state_values(new),
                audit=primal['audit'] if force is not None else audit,
                side_loss=bt.value(side_scalar),
                side_state=bt.state_values(new))


def trajectory(context, point, coordinates, card, level, tier, backend='torch', grad=False,
               sink=None, deadline=None):
    table, steps, b = context.tables[card], context.steps[card][level], context.budget(point, tier, card)
    if backend == 'numpy':
        require(point.model != 'e2' and not grad, 'Invalid reference request')
        result = bn.simulate(point.model, coordinates, table, steps, b, sink, deadline)
    elif grad:
        fixed = bt.tensor(context.networks['Z']) if point.group == 'C' else None
        result = bt.path_gradient(point.model, coordinates, table, steps, b, fixed,
                                  context.inputs.norm(64), sink, deadline)
    else:
        theta = bt.tensor(coordinates)
        with torch.no_grad():
            result = bt.simulate(point.model, theta, table, steps, b, context.weights(point, theta),
                                 context.inputs.norm(64), sink, deadline)
    result['loss'] = bt.value(result['loss'])
    for key in ('left', 'right', 'gradient'):
        if key in result and isinstance(result[key], torch.Tensor):
            result[key] = result[key].detach().numpy()
    return result


def actual_perturbation(theta, index, width, multiplier):
    shifted = theta.copy()
    shifted[index] = theta[index]+multiplier*width
    require(shifted[index] != theta[index], 'FD displacement not representable',
            'representation_failure')
    return shifted, dict(index=index, baseline=float(theta[index]), eta=width,
                         multiplier=multiplier, coordinate=float(shifted[index]),
                         displacement=float(shifted[index]-theta[index]))


def relative_difference(a, b, reference=None):
    a, b = np.asarray(a), np.asarray(b)
    numerator = float(np.linalg.norm(a-b))
    denominator = float(np.linalg.norm(b if reference is None else reference))
    if denominator == 0:
        return dict(value=None, absolute=numerator, denominator=0.,
                    exact_zero=bool(np.all(a == 0) and np.all(b == 0)))
    return dict(value=numerator/denominator, absolute=numerator, denominator=denominator,
                exact_zero=False)


def norm_gate(difference, tolerance):
    return difference['exact_zero'] if difference['value'] is None else difference['value'] <= tolerance


def gradient_difference(ad, fd):
    ad, fd = np.atleast_1d(ad), np.atleast_1d(fd)
    distance = float(np.linalg.norm(ad-fd))
    threshold = 1e-7+1e-4*max(float(np.linalg.norm(ad)), float(np.linalg.norm(fd)))
    return dict(difference=distance, threshold=threshold,
                passed=math.isfinite(distance) and distance <= threshold)


def endpoint_check(context, sink=None):
    """Fixed tolerance endpoint fixture; no added model point or trajectory."""
    point = next(p for p in context.points if p.task == 'B1_centre')
    p, b = point.classical(), context.budget(point, 'ordinary')
    yvalue = b.r/2
    require(0 < p['S1'] < 1 and H0*p['Gamma_s']*yvalue**p['S1'] > yvalue,
            'Endpoint fixture cannot select the positive upper tolerance endpoint')
    y, gamma, exponent, width, ko, ki, coupling, s3 = [bt.tensor(v, True) for v in
        (yvalue, p['Gamma_s'], p['S1'], H0, .8*p['a_K'], p['a_K'], p['c_H'], p['S3'])]
    audit = Audit(b, sink)
    dr = bt.RecoveryRoot.apply(y, gamma, exponent, width, b.r, audit)
    inputs = (y, gamma, exponent, width)
    dy = torch.autograd.grad(dr, inputs, retain_graph=True, allow_unused=True)
    recovery = np.array([0. if v is None else bt.value(v) for v in dy])
    kval = bt.HardeningRoot.apply(ko, dr, ki, coupling, s3, b.k, audit)
    derivatives = torch.autograd.grad(kval, inputs+(ko, ki, coupling, s3), allow_unused=True)
    chain = np.array([0. if v is None else bt.value(v) for v in derivatives])
    x, old, initial, c, s = map(bt.value, (kval, ko, ki, coupling, s3))
    power = (x/initial)**s
    den = 1+c*yvalue*s/initial*(x/initial)**(s-1)
    expected = np.array([-c*power/den, 0., 0., 0., 1/den,
                         c*yvalue*s*power/initial/den, -yvalue*power/den,
                         -c*yvalue*power*math.log(x/initial)/den])
    root = audit.root_rows[0] if sink is None else None
    passed = (bt.value(dr) == yvalue and np.array_equal(recovery, [1., 0., 0., 0.])
              and np.allclose(chain, expected, rtol=1e-14, atol=0.))
    result = dict(planned_checks=1, completed=True, passed=bool(passed),
                  construction='y=ordinary single-step tol_r/2; |F(hi)|<|F(lo)|; original tolerance-endpoint rule',
                  y=yvalue, delta_r=bt.value(dr), S1=p['S1'], root=root,
                  independent_parameters=['y', 'Gamma_s', 'S1', 'width'], recovery_VJP=recovery,
                  K_chain=chain, expected_K_chain=expected,
                  K_chain_parameters=['y', 'Gamma_s', 'S1', 'width', 'K_old', 'K_init', 'c_H', 'S3'])
    if sink:
        sink('separate_positive_endpoint_check', result)
    require(passed, 'Positive endpoint local root/VJP software check failed')
    return result


def audit_signature(result):
    return result['audit'].summary()['crossing_sequence_sha256']


def jump_difference(loss, state, side_loss, side_state, b, model):
    def difference(a, c, tolerance):
        a, c = np.asarray(a, dtype=np.float64), np.asarray(c, dtype=np.float64)
        require(a.shape == c.shape, 'Side-limit state shape mismatch')
        equal = a.view(np.uint64) == c.view(np.uint64)
        delta = c-a
        changed = np.abs(delta) > tolerance if tolerance is not None else ~equal
        return dict(difference=delta, bitwise_equal=equal, tolerance=tolerance,
                    changed=bool(np.any(changed)))
    loss_row = difference(loss, side_loss, None)
    require(state.keys() == side_state.keys(), 'Side-limit state keys mismatch')
    tolerances = dict(p=b.p, r=b.r, K=b.k)
    if model != 'B3':
        tolerances['eps'] = b.p
    rows = {k: difference(state[k], side_state[k], tolerances.get(k)) for k in state}
    return dict(loss_difference=loss_row, state_differences=rows,
                jump=loss_row['changed'] or any(r['changed'] for r in rows.values()))


def batch_evaluate(context, point, xs, tier, card=None, frozen=None, sink=None, deadline=None):
    if card is None:
        f = frozen
        from .g3_common import RATES
        x = bt.tensor(RATES)*f.width
        phi = torch.where(x < 1e-8, 1-x/2+x*x/6, -torch.expm1(-x)/x)
        schedule = [(0, f.q, f.q, f.width, torch.exp(-x), G2*(f.q-f.q)*phi)]
        options = dict(old=f.old, q=f.q, width=f.width, kstar=f.kstar, ellstar=f.ellstar)
    else:
        if not hasattr(context, 'batch_schedules'):
            context.batch_schedules = {}
        if card not in context.batch_schedules:
            context.batch_schedules[card] = bb.prepared(context.tables[card], context.steps[card][1])
        schedule = context.batch_schedules[card]
        options = dict(table=context.tables[card])
    with torch.no_grad(), torch.jit.optimized_execution(False):
        return bb.evaluate(point.model, xs, context.budget(point, tier, card), schedule,
                           weights=context.networks['Z'], normalization=context.inputs.norm(64),
                           sink=sink, deadline=deadline, **options)


def gradient_unit(context, point, frozen, tier, card=None, gates=True, sink=None, deadline=None):
    theta = context.coordinates(point)
    indices = gradient_coordinates(point, card)
    counter = 0

    def evaluate(x, gradient=False):
        nonlocal counter
        counter += 1
        evaluation = f'eval_{counter:05d}'

        def tagged(kind, row):
            if sink:
                sink(kind, dict(evaluation=evaluation, **row))
        result = (single(context, point, x, frozen, tier, gradient, tagged if sink else None, deadline)
                  if card is None else trajectory(context, point, x, card, 1, tier, grad=gradient,
                                                   sink=tagged if sink else None, deadline=deadline))
        if sink:
            sink('evaluation', dict(evaluation=evaluation, coordinates=x, loss=result['loss'],
                                    gradient=result.get('gradient'), audit=result['audit'].summary()))
        return result

    base = evaluate(theta)
    ad = evaluate(theta, True)
    eta = (2.**-52)**(1/3)*np.maximum(1., np.abs(theta))
    fd, records, signatures, stops = [], [], [], []
    for factor in (1.,):
        vector, crossed = [], False
        perturbations, metadata = [], []
        for i in indices:
            delta = eta[i]*factor
            plus, rp = actual_perturbation(theta, i, float(delta), 1)
            minus, rm = actual_perturbation(theta, i, float(delta), -1)
            perturbations.extend((plus, minus))
            metadata.append((rp, rm))
        samples, summaries = [], []
        for first in range(0, len(perturbations), bb.BATCH_SIZE):
            xs = np.stack(perturbations[first:first+bb.BATCH_SIZE])
            identifiers = [f'eval_{counter+i+1:05d}' for i in range(len(xs))]
            counter += len(xs)

            def batch_sink(kind, row):
                if sink:
                    sink(kind, dict(evaluations=identifiers, **row))
            result = batch_evaluate(context, point, xs, tier, card, frozen,
                                    batch_sink if sink else None, deadline)
            samples.extend(result['loss'])
            summaries.extend(result['summaries'])
            if sink:
                sink('batch_evaluations', dict(evaluations=identifiers, coordinates=xs,
                                               losses=result['loss'], audits=result['summaries'],
                                               state=result['state'], left=result['left'], right=result['right']))
        for j, i in enumerate(indices):
            delta = eta[i]*factor
            rp, rm = metadata[j]
            pos, neg = samples[2*j:2*j+2]
            pa, na = summaries[2*j:2*j+2]
            estimate = (pos-neg)/(2*delta)
            vector.append(estimate)
            change = (pa['crossing_sequence_sha256'] != audit_signature(base) or
                      na['crossing_sequence_sha256'] != audit_signature(base))
            crossed |= change
            row = dict(coordinate=i, factor=factor, positive=rp, negative=rm,
                       L_positive=float(pos), L_negative=float(neg), fd=float(estimate),
                       branch_change=change, positive_audit=pa, negative_audit=na)
            records.append(row)
            if sink:
                sink('central_fd', row)
        fd.append(np.asarray(vector))
        signatures.append(crossed)
    result = dict(L=base['loss'], AD=ad['gradient'][indices], coordinates=indices, FD=fd, eta=eta,
                  actual_perturbations=records, branch_crossings=signatures,
                  base_audit=base['audit'].summary(), AD_audit=ad['audit'].summary(),
                  evaluations=counter, frozen=None if frozen is None else
                  dict(source=frozen.source, q=frozen.q, dt=frozen.width,
                       old=bt.state_values(frozen.old), Kstar=frozen.kstar, ellstar=frozen.ellstar))
    if gates:
        result['checks'] = [dict(**gradient_difference(ad['gradient'][indices], f),
                                 smooth=not cross) for f, cross in zip(fd, signatures)]
        result['passed'] = all(r['passed'] and r['smooth'] for r in result['checks'])
    return result


def v6_unit(context, point, frozen, tier, gates=True, sink=None, deadline=None):
    theta = context.coordinates(point)
    executed_branches = []

    def base_sink(kind, row):
        if kind == 'branch':
            executed_branches.append(row)
        if sink:
            sink(kind, row)
    base = single(context, point, theta, frozen, tier, grad=True, sink=base_sink, deadline=deadline)
    if sink:
        sink('executed_branch_AD', dict(gradient=base['gradient'], branches=executed_branches,
                                       audit=base['audit'].summary(), loss=base['loss']))
    eta = (2.**-52)**(1/3)*np.maximum(1., np.abs(theta))
    rows = []
    for i in range(len(theta)):
        for sign in (1, -1):
            record = dict(coordinate=i, sign=sign, convention='coordinate-positive derivative',
                          eta=float(eta[i]), L0=base['loss'])
            try:
                probe = bt.tensor(theta, grad=True)
                force, info = bt.directional_branches(point.model, probe, frozen.old,
                    frozen.q, frozen.width, context.budget(point, tier), i, sign,
                    context.weights(point, probe), context.inputs.norm(64), bt.tensor(frozen.ellstar),
                    frozen.source.get('switch_identity'))
                limit = single(context, point, theta, frozen, tier, True, sink, deadline, force, primal=base)
                differences = jump_difference(base['loss'], base['state'], limit['side_loss'],
                                              limit['side_state'], context.budget(point, tier), point.model)
                record.update(side_AD=float(limit['gradient'][i]), side_L=limit['side_loss'],
                              branch_limit=info, finite_limit=True,
                              **differences,
                              limit_state=limit['side_state'], execution_state=base['state'])
                estimates = []
                for factor in (1.,):
                    d = float(eta[i]*factor)
                    first, p1 = actual_perturbation(theta, i, d, sign)
                    second, p2 = actual_perturbation(theta, i, d, 2*sign)
                    one = single(context, point, first, frozen, tier, sink=sink, deadline=deadline)
                    two = single(context, point, second, frozen, tier, sink=sink, deadline=deadline)
                    fd = sign*(-3*base['loss']+4*one['loss']-two['loss'])/(2*d)
                    cross = audit_signature(one) != audit_signature(two)
                    row = dict(factor=factor, FD=fd, perturbations=[p1, p2],
                               L1=one['loss'], L2=two['loss'], crossing=cross,
                               first_audit=one['audit'].summary(), second_audit=two['audit'].summary())
                    if gates:
                        row['gate'] = gradient_difference(record['side_AD'], fd)
                        row['smooth'] = not cross and not record['jump']
                    estimates.append(row)
                record['FD'] = estimates
                record['classification'] = 'nondifferentiable_jump' if record['jump'] else 'finite_side'
                record['finite_limit'] = not record['jump']
                if gates:
                    record['passed'] = all(r['gate']['passed'] and r['smooth'] for r in estimates)
            except G3Failure as exc:
                if exc.category in ('domain_failure', 'nondifferentiable'):
                    record.update(classification='infeasible_direction' if exc.category == 'domain_failure'
                                  else 'nondifferentiable', reason=str(exc), details=exc.details,
                                  finite_limit=False,
                                  FD=[dict(factor=f, status='not_evaluated', reason=str(exc))
                                      for f in (1.,)])
                else:
                    raise
            rows.append(record)
            if sink:
                sink('one_sided_coordinate', record)
    result = dict(L=base['loss'], executed_AD=base['gradient'],
                  executed_branches=executed_branches, executed_audit=base['audit'].summary(),
                  slots=rows, frozen_source=frozen.source,
                  frozen_old=bt.state_values(frozen.old), q=frozen.q, dt=frozen.width,
                  scalar_Kstar=frozen.kstar, scalar_ellstar=frozen.ellstar)
    if gates:
        result['passed'] = all(r.get('passed', False) for r in rows)
        result['finite_sides'] = sum(r['finite_limit'] for r in rows)
        result['classified_sides'] = len(rows)
    return result


def precision_gate(values, gate):
    reference = values[('ordinary', 2)]['left']
    tier_rows = []
    passed = True
    for tier in TIERS:
        d0 = relative_difference(values[(tier, 0)]['left'], values[(tier, 1)]['left'], reference)
        d1 = relative_difference(values[(tier, 1)]['left'], values[(tier, 2)]['left'], reference)
        a, b = d0['value'], d1['value']
        row = dict(tier=tier, adjacent=[d0, d1], order=None, estimate=None)
        if a is not None and b is not None and a > 0 and b > 0 and not (a <= gate and b <= gate):
            order = math.log2(a/b)
            estimate = b/(1-2**(-order)) if order > 0 else None
            ok = order >= .9 and b < a and estimate is not None and estimate <= gate
            row.update(order=order, estimate=estimate,
                       finest_estimate=b/(2**order-1) if order > 0 else None,
                       method='usable-order/use-level')
        else:
            ok = norm_gate(d0, gate) and norm_gate(d1, gate)
            row.update(estimate=b, method='empirical adjacent differences; no usable order')
        row['passed'] = bool(ok)
        tier_rows.append(row)
        passed &= ok
    tightening = []
    for level in range(3):
        d = relative_difference(values[('ordinary', level)]['left'], values[('tight', level)]['left'])
        ok = norm_gate(d, .01*gate)
        tightening.append(dict(level=level, difference=d, passed=bool(ok)))
        passed &= ok
    return dict(tiers=tier_rows, ordinary_tight=tightening, passed=bool(passed))


def diagnostic_estimates(left, gate):
    d01 = relative_difference(left[0], left[1], left[2])
    d12 = relative_difference(left[1], left[2], left[2])
    a, b = d01['value'], d12['value']
    order = math.log2(a/b) if a is not None and b is not None and a > 0 and b > 0 else None
    usable = order is not None and order >= .9 and b < a and not (a <= gate and b <= gate)
    candidates = []
    for label, d in (('h0', d01), ('h0/2', d12)):
        estimate = d['value']/(1-2**(-order)) if usable else None
        candidates.append(dict(candidate=label, estimate=estimate, G=gate,
                               within_G=estimate <= gate if usable else None,
                               adjacent_difference=d))
    return dict(d01=d01, d12=d12, p=order, usable_order=usable, candidates=candidates,
                method='usable-order' if usable else 'empirical adjacent differences; no usable order',
                empirical_within_G=(norm_gate(d01, gate) and norm_gate(d12, gate)) if not usable else None,
                gate=False, changes_use_level=False)


def precision_diagnostic(context, sink, deadline):
    point = next(p for p in context.points if p.group == 'Q')
    diagnostic = copy.copy(context)
    diagnostic.steps, diagnostic.step_records = {}, {}
    cards = []
    for card in ('A', 'B'):
        levels, records = step_tables(context.tables[card], refinements=3)
        diagnostic.steps[card], diagnostic.step_records[card] = levels[1:], records[1:]
        sink('diagnostic_steps', dict(card=card, records=records[1:],
                                     budget=asdict(diagnostic.budget(point, 'ordinary', card))))
        left = []
        for level, label in enumerate(('h0', 'h0/2', 'h0/4')):
            def tagged(kind, row):
                sink(kind, dict(card=card, level=label, **row))
            result = trajectory(diagnostic, point, diagnostic.coordinates(point), card, level,
                                'ordinary', sink=tagged, deadline=deadline)
            left.append(result['left'])
            sink('diagnostic_trajectory', dict(card=card, level=label, left=result['left'],
                 right=result['right'], loss=result['loss'], audit=result['audit'].summary()))
        row = dict(card=card, **diagnostic_estimates(left, context.gate))
        sink('precision_diagnostic', row)
        cards.append(row)
    return dict(status='complete', passed=None, gate=False, trajectories=6, cards=cards,
                original_card_A_failure_unchanged=True, changes_use_level=False)


def timed(name, fn):
    wall, cpu = time.perf_counter(), time.process_time()
    result = fn()
    repetitions = 1
    while repetitions < 4096 and (time.perf_counter()-wall < .1 or time.process_time()-cpu < .03125):
        result = fn()
        repetitions += 1
    total_wall, total_cpu = time.perf_counter()-wall, time.process_time()-cpu
    measurement = dict(kind=name, wall_seconds=total_wall/repetitions,
                       cpu_seconds=total_cpu/repetitions, timing_repetitions=repetitions,
                       total_wall_seconds=total_wall, total_cpu_seconds=total_cpu)
    print(json.dumps(measurement), flush=True)
    return result, measurement


def raw_print(name, result):
    print(json.dumps(dict(kind=name, raw=encode(result)), ensure_ascii=False), flush=True)


def dry_run(context):
    from .g3_timing import dry_run as measured_dry_run
    return measured_dry_run(context)


class JsonLines:
    def __init__(self, path):
        self.stream = Path(path).open('x', encoding='utf-8', newline='\n')

    def __call__(self, kind, row):
        self.stream.write(json.dumps(dict(kind=kind, record=encode(row)), sort_keys=True,
                                     ensure_ascii=False, allow_nan=False)+'\n')

    def close(self):
        self.stream.close()


class TaskRunner:
    def __init__(self, context, point, sink, remaining):
        self.context, self.point, self.sink = context, point, sink
        self.deadline = time.monotonic()+remaining
        self.cache, self.prefixes, self.sources = {}, {}, {}
        self.results, self.coverage = [], set()

    def forward(self, card, level, tier, backend='torch', b2_pair=False):
        key = (card, level, tier, backend, b2_pair)
        if key not in self.cache:
            point = self.point
            if b2_pair:
                point = next(p for p in self.context.points if p.model == 'B2' and p.label == 'centre')
            evaluation = ':'.join(map(str, key))

            def tagged(kind, row):
                self.sink(kind, dict(evaluation=evaluation, **row))
            result = trajectory(self.context, point, self.context.coordinates(point), card,
                                level, tier, backend, sink=tagged, deadline=self.deadline)
            self.cache[key] = result
            self.sources[key] = evaluation
            self.sink('trajectory', dict(source=evaluation, point=point.task, card=card,
                                         level=level, tier=tier, backend=backend,
                                         left=result['left'], right=result['right'],
                                         loss=result['loss'], audit=result['audit'].summary()))
        return self.cache[key]

    def execute(self, units):
        point, ctx = self.point, self.context
        for unit in units:
            started = time.monotonic()
            record = dict(unit=unit, utc=utc())
            try:
                require(time.monotonic() < self.deadline, 'Task exceeded cumulative 12h',
                        'budget_truncation')
                kind, tier, level = unit['kind'], unit['tier'], unit['level']

                def sink(k, row):
                    self.sink(k, dict(unit_id=unit['id'], **row))
                if kind in ('V1', 'V2'):
                    card = unit['card']
                    torch_result = self.forward(card, level, tier)
                    reference = self.forward(card, level, tier, 'numpy' if kind == 'V1' else 'torch',
                                             b2_pair=kind == 'V2')
                    difference = relative_difference(torch_result['left'], reference['left'])
                    record.update(difference=difference, passed=norm_gate(difference, 1e-6),
                                  torch_source=self.sources[(card, level, tier, 'torch', False)],
                                  reference_source=self.sources[(card, level, tier,
                                      'numpy' if kind == 'V1' else 'torch', kind == 'V2')])
                elif kind == 'V3':
                    result = self.forward(unit['card'], level, tier)
                    record.update(source=self.sources[(unit['card'], level, tier, 'torch', False)],
                                  domain_checked=True, passed=True,
                                  note='Accuracy is aggregated over all six configurations below')
                elif kind == 'V4':
                    frozen = artificial(ctx, point, unit['initial'], level)
                    result = gradient_unit(ctx, point, frozen, tier, gates=True,
                                           sink=sink, deadline=self.deadline)
                    sink('gradient_unit', result)
                    record.update(checks=result['checks'], passed=result['passed'])
                    if result['passed']:
                        self.coverage.add(unit['initial'])
                elif kind == 'V5':
                    result = gradient_unit(ctx, point, None, tier, card=unit['card'], gates=True,
                                           sink=sink, deadline=self.deadline)
                    sink('gradient_unit', result)
                    record.update(checks=result['checks'], passed=result['passed'])
                else:
                    position = unit['position']
                    key = (position, level, tier)
                    if key not in self.prefixes:
                        self.prefixes[key] = v6_state(ctx, point, position, level, tier,
                                                     sink, self.deadline)
                    frozen = self.prefixes[key]
                    result = v6_unit(ctx, point, frozen, tier, gates=True,
                                     sink=sink, deadline=self.deadline)
                    record.update(passed=result['passed'], finite_sides=result['finite_sides'],
                                  classified_sides=result['classified_sides'])
                if not record['passed']:
                    record['classification'] = (
                        'smooth_gradient_verification_failure' if kind in ('V4', 'V5') else
                        'one_sided_gradient_verification_failure' if kind.startswith('V6') else
                        'forward_implementation_verification_failure')
            except G3Failure as exc:
                record.update(passed=False, classification=exc.category, message=str(exc),
                              details=exc.details)
                if exc.category == 'budget_truncation':
                    self.sink('unit', record)
                    self.results.append(record)
                    break
            except Exception as exc:
                category = ('nonfinite' if isinstance(exc, (OverflowError, FloatingPointError))
                            else 'software_failure')
                record.update(passed=False, classification=category,
                              message=str(exc), traceback=traceback.format_exc())
            record['wall_seconds'] = time.monotonic()-started
            self.sink('unit', record)
            self.results.append(record)
        accuracy = []
        for card in (('A', 'B') if any(u['kind'] == 'V3' for u in units) else ()):
            wanted = {(tier, level): self.cache.get((card, level, tier, 'torch', False))
                      for tier in TIERS for level in range(3)}
            if all(v is not None for v in wanted.values()):
                check = precision_gate(wanted, ctx.gate)
                if not check['passed']:
                    check['classification'] = 'precision_insufficient'
            else:
                check = dict(passed=False, classification='incomplete_accuracy_coverage')
            accuracy.append(check)
            self.sink('precision_gate', dict(card=card, **check))
        complete = len(self.results) == len(units)
        smooth_coverage = self.coverage == {'load', 'rest'}
        ok = complete and smooth_coverage and all(r.get('passed', False) for r in self.results)
        ok &= all(r['passed'] for r in accuracy)
        endpoint = None
        if point.task == 'B1_centre':
            require(time.monotonic() < self.deadline, 'Task exceeded cumulative 12h',
                    'budget_truncation')
            endpoint = endpoint_check(ctx, sink=self.sink)
            ok &= endpoint['passed']
        return dict(status='complete' if ok else 'failed' if complete else 'aborted',
                    passed=bool(ok), complete=complete, planned_units=len(units),
                    recorded_units=len(self.results), precision=accuracy,
                    smooth_loading_rest_coverage=sorted(self.coverage),
                    failures=[dict(unit=r['unit'], classification=r.get('classification'))
                              for r in self.results if not r.get('passed', False)],
                    no_smooth_credit_for_inapplicable_sides=True, separate_endpoint_check=endpoint)


def plain_json(path):
    """Read our exact JSON records, retaining their numeric value representation."""
    def decode(v):
        if isinstance(v, dict):
            if set(v) == {'value', 'hex'}:
                return float.fromhex(v['hex'])
            return {k: decode(x) for k, x in v.items()}
        if isinstance(v, list):
            return [decode(x) for x in v]
        return v
    return decode(json.loads(Path(path).read_text(encoding='utf-8')))


def read_only_audit(event, args):
    if event == 'open':
        mode = args[1] or ''
        flags = args[2] or 0
        write = any(c in mode for c in ('w', 'a', 'x', '+')) if isinstance(mode, str) else False
        write |= bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        require(not write, 'Dry-run attempted a filesystem write', path=str(args[0]))
    require(event not in ('os.mkdir', 'os.remove', 'os.rename', 'os.rmdir', 'os.truncate',
                           'os.link', 'os.symlink', 'subprocess.Popen', 'os.system'),
            'Dry-run attempted a filesystem/process mutation', event=event)


def worker(context, task, outdir, remaining):
    """Only called by explicit --run subprocesses; writes into a new task directory."""
    require(task in RUN2_TASKS or task == DIAGNOSTIC_TASK, 'Worker outside amendment 2 scope')
    point = next(p for p in context.points if p.task == ('e2_Q' if task == DIAGNOSTIC_TASK else task))
    path = Path(outdir).resolve()
    require(path.parent.name.endswith('_G3') and path.parent.parent == (ROOT/'m1/runs').resolve(),
            'Worker output is outside the new G3 run')
    path.mkdir(exist_ok=False)
    start_wall, start_cpu = time.monotonic(), time.process_time()
    sink = JsonLines(path/'RECORDS.jsonl')
    summary = None
    try:
        sink('task_start', dict(task=task, point=asdict(point), utc=utc(),
                                remaining_wall_seconds=remaining, environment=environment(),
                                coordinates=context.coordinates(point),
                                column_order=list(point.columns)+(context.networks['columns']
                                    if point.dimension == 1326 else [])))
        units = [u for u in context.units if u['task'] == task]
        summary = (precision_diagnostic(context, sink, time.monotonic()+remaining)
                   if task == DIAGNOSTIC_TASK else TaskRunner(context, point, sink, remaining).execute(units))
    except BaseException as exc:
        summary = dict(status='aborted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                       passed=False, classification=getattr(exc, 'category', 'software_failure'),
                       message=str(exc), details=getattr(exc, 'details', {}), traceback=traceback.format_exc())
    finally:
        sink.close()
    if task == DIAGNOSTIC_TASK:
        summary['gate'] = False
    summary.update(task=task, utc_end=utc(), wall_seconds=time.monotonic()-start_wall,
                   cpu_seconds=time.process_time(), kernel_cpu_seconds=time.process_time()-start_cpu)
    dump_new(path/'SUMMARY.json', summary)
    if summary['status'] != 'complete':
        path.rename(path.with_name(path.name+('_ABORTED' if summary['status'] == 'aborted' else '_FAILED')))
    return 0 if summary['status'] == 'complete' else 1


def prepare_formal(context, args):
    selected = list(args.task) if args.task else list(RUN2_TASKS)
    if DIAGNOSTIC_TASK not in selected:
        selected.append(DIAGNOSTIC_TASK)
    require(len(set(selected)) == len(selected), 'Duplicate selected task')
    require(set(selected) <= set(RUN2_TASKS) | {DIAGNOSTIC_TASK}, 'Task outside amendment 2 run scope')
    manifest = context.manifest()
    cumulative, inherited = {}, {}
    if args.resume_from:
        previous = Path(args.resume_from).resolve()
        require(previous.parent == (ROOT/'m1/runs').resolve(), 'Resume source outside m1/runs')
        old = plain_json(previous/'MANIFEST.json')
        for key in ('code_sha256', 'inputs', 'gate', 'matrix_sha256', 'networks_sha256',
                    'event_output_sha256', 'steps', 'normalization_sha256', 'torch',
                    'torch_threads', 'torch_interop'):
            require(old[key] == manifest[key], 'Resume provenance mismatch', key=key)
        require(old['environment']['numpy'] == manifest['environment']['numpy'] and
                old['environment']['python'] == manifest['environment']['python'] and
                old['environment']['blas'] == manifest['environment']['blas'],
                'Resume runtime mismatch')
        ledger = plain_json(previous/'LEDGER.json')
        cumulative = ledger['cumulative_wall_seconds']
        inherited = ledger['completed']
        selected = [task for task in selected if task not in inherited]
        manifest['resume_from'] = str(previous)
        manifest['resume_manifest_sha256'] = sha_file(previous/'MANIFEST.json')
        manifest['resume_ledger_sha256'] = sha_file(previous/'LEDGER.json')
    require(bool(selected), 'No pending selected tasks')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')+'_G3'
    path = ROOT/'m1/runs'/stamp
    require(not path.exists(), 'Formal run directory exists')
    path.mkdir(exist_ok=False)
    manifest.update(selected_tasks=selected, workers=args.workers, start_utc=utc(),
                    prior_cumulative_wall_seconds=cumulative, inherited_complete_tasks=inherited,
                    final_costs_and_UTC='LEDGER.json and MANIFEST_FINAL.json',
                    authorization='Explicit --run invocation; operator must hold separate author authorization')
    arrays = dict(rule=context.networks['rng'], columns=context.networks['columns'],
                  Q=context.networks['Q'], Z=context.networks['Z'], hex=context.networks['hex'],
                  hashes=context.networks['hashes'])
    tables = {card: dict(event_output=table_record(context.tables[card]),
                        levels=[[vars(s) for s in steps] for steps in context.steps[card]],
                        audit=context.step_records[card]) for card in ('A', 'B')}
    scales = {p.task: {label: asdict(context.budget(p, tier, card))
                      for label, card, tier in [('single:'+t, None, t) for t in TIERS]
                      + [(c+':'+t, c, t) for c in ('A', 'B') for t in TIERS]}
              for p in context.points}
    dump_new(path/'NETWORKS.json', arrays)
    dump_new(path/'TABLES.json', tables)
    dump_new(path/'SCALES.json', scales)
    manifest['record_sha256'] = {name: sha_file(path/name)
                                for name in ('NETWORKS.json', 'TABLES.json', 'SCALES.json')}
    manifest['scales_sha256'] = digest(scales)
    manifest['parameter_card_sha256'] = context.inputs.provenance['parameter_sha256']
    dump_new(path/'MANIFEST.json', manifest)
    return path, selected, cumulative, inherited


def run_formal(context, args):
    path, pending, cumulative, completed = prepare_formal(context, args)
    start, cpu_start = time.monotonic(), time.process_time()
    pending = list(pending)
    live, results = {}, {}
    interrupted = False
    try:
        while pending or live:
            while pending and len(live) < args.workers:
                task = pending.pop(0)
                allowance = 12*3600-cumulative.get(task, 0.)
                if allowance <= 0:
                    results[task] = dict(status='aborted', classification='budget_truncation',
                                         wall_seconds=0., cpu_seconds=0.)
                    dump_new(path/(task+'_ABORTED.json'), results[task])
                    continue
                log = (path/(task+'_console.txt')).open('x', encoding='utf-8')
                flags = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
                command = [sys.executable, '-B', '-m', 'main_benchmark.g3_verify', '--run',
                           '--_worker', task, '--_outdir', str(path/task),
                           '--_remaining', repr(allowance)]
                if args.e_min is not None:
                    command += ['--e-min', repr(args.e_min)]
                process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           env=os.environ.copy(), **flags)
                live[task] = dict(process=process, log=log, started=time.monotonic(),
                                  allowance=allowance, command=command)
            for task, item in list(live.items()):
                proc = item['process']
                elapsed = time.monotonic()-item['started']
                if proc.poll() is None and elapsed < item['allowance']:
                    continue
                timed_out = proc.poll() is None
                if timed_out:
                    proc.terminate()
                    proc.wait(timeout=30)
                item['log'].close()
                choices = [path/task, path/(task+'_FAILED'), path/(task+'_ABORTED')]
                summary_path = next((p/'SUMMARY.json' for p in choices if (p/'SUMMARY.json').exists()), None)
                if summary_path:
                    summary = plain_json(summary_path)
                else:
                    summary = dict(status='aborted' if timed_out else 'failed',
                                   classification='budget_truncation' if timed_out else 'software_failure',
                                   returncode=proc.returncode, wall_seconds=elapsed, cpu_seconds=None)
                    child = path/task
                    if child.exists():
                        child.rename(path/(task+('_ABORTED' if timed_out else '_FAILED')))
                    dump_new(path/(task+'_PROCESS_FAILURE.json'), summary)
                results[task] = summary
                cumulative[task] = cumulative.get(task, 0.)+elapsed
                if summary['status'] == 'complete':
                    completed[task] = str(summary_path.relative_to(path))
                del live[task]
                print(task, summary['status'], flush=True)
            time.sleep(.1)
    except BaseException:
        interrupted = True
        for task, item in live.items():
            item['process'].terminate()
            item['process'].wait(timeout=30)
            item['log'].close()
            elapsed = time.monotonic()-item['started']
            cumulative[task] = cumulative.get(task, 0.)+elapsed
            child = path/task
            if child.exists():
                child.rename(path/(task+'_ABORTED'))
            results[task] = dict(status='aborted', wall_seconds=elapsed,
                                 classification='operator_or_scheduler_abort')
        dump_new(path/'SCHEDULER_ABORT.json', dict(traceback=traceback.format_exc(), pending=pending))
    ledger = dict(completed=completed, cumulative_wall_seconds=cumulative,
                  results=results, pending=pending, end_utc=utc(),
                  scheduler_wall_seconds=time.monotonic()-start,
                  scheduler_cpu_seconds=time.process_time()-cpu_start,
                  task_CPU_seconds=sum(r.get('cpu_seconds') or 0. for r in results.values()),
                  missing_CPU_tasks=[t for t, r in results.items() if r.get('cpu_seconds') is None],
                  full_matrix_complete=set(completed) == set(RUN2_TASKS) | {DIAGNOSTIC_TASK},
                  amendment_registry=amendment_registry(),
                  endpoint_coverage='Requires separate_endpoint_check.passed in B1_centre summary')
    dump_new(path/'LEDGER.json', ledger)
    final_manifest = dict(initial_manifest_sha256=sha_file(path/'MANIFEST.json'),
                          costs_and_status=ledger, end_utc=ledger['end_utc'],
                          ledger_sha256=sha_file(path/'LEDGER.json'),
                          record_sha256={str(p.relative_to(path)): sha_file(p)
                                         for p in sorted(path.rglob('*')) if p.is_file()})
    dump_new(path/'MANIFEST_FINAL.json', final_manifest)
    aborted = interrupted or pending or any(r['status'] == 'aborted' for r in results.values())
    failed = any(r['status'] == 'failed' for r in results.values())
    if aborted or failed:
        new = path.with_name(path.name+('_ABORTED' if aborted else '_FAILED'))
        path.rename(new)
        path = new
    print(str(path), flush=True)
    return 1 if aborted or failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='stdout only; default; no gates')
    mode.add_argument('--run', action='store_true', help='formal run; requires separate authorization')
    parser.add_argument('--task', action='append', default=[], help='model x point task ID; repeatable')
    parser.add_argument('--workers', type=int, default=13)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--e-min', type=float, help='future comparison error; G=min(1e-4,.01*e_min)')
    parser.add_argument('--_worker', help=argparse.SUPPRESS)
    parser.add_argument('--_outdir', help=argparse.SUPPRESS)
    parser.add_argument('--_remaining', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    require(1 <= args.workers <= 13, 'Concurrency must be between 1 and 13')
    require(not args.resume_from or args.run, 'Resume is available only in explicit formal mode')
    require(not args._worker or args.run, 'Worker invocation requires explicit --run')
    require(args.e_min is None or math.isfinite(args.e_min) and args.e_min > 0,
            'e_min must be positive finite')
    gate = G if args.e_min is None else min(G, .01*args.e_min)
    if not args.run:
        sys.addaudithook(read_only_audit)
    context = Context(gate)
    if args._worker:
        require(args._outdir and args._remaining and 0 < args._remaining <= 12*3600,
                'Invalid worker time allowance/output')
        return worker(context, args._worker, args._outdir, args._remaining)
    if args.run:
        return run_formal(context, args)
    require(not args.task, 'Dry-run uses its sealed representative subset; task selection is formal only')
    dry_run(context)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except G3Failure as exc:
        print(json.dumps(dict(error=str(exc), classification=exc.category,
                              details=encode(exc.details))), file=sys.stderr)
        raise SystemExit(2)
