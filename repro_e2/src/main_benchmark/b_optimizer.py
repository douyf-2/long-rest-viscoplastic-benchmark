"""NumPy Adam then L-BFGS with bounded strong-Wolfe search, protocol §5.1."""
from .g3_common import G3Failure, require
import math
import time
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Settings:
    adam_iterations: int = 300
    lbfgs_iterations: int = 200
    history: int = 100
    line_evaluations: int = 25
    lbfgs_evaluations: int = 4000
    seconds: float = 12*3600


def adam_step(x, g, m, v, iteration):
    m = .9*m+.1*g
    v = .999*v+.001*g*g
    return x-.05*(m/(1-.9**iteration))/(np.sqrt(v/(1-.999**iteration))+1e-8), m, v


def two_loop(g, history):
    q = g.copy()
    coefficients = []
    for s, y in reversed(history):
        rho = 1/np.dot(y, s)
        alpha = rho*np.dot(s, q)
        q -= alpha*y
        coefficients.append((rho, alpha))
    if history:
        s, y = history[-1]
        q *= np.dot(s, y)/np.dot(y, y)
    for (s, y), (rho, alpha) in zip(history, reversed(coefficients)):
        q += s*(alpha-rho*np.dot(y, q))
    return -q


def converged(g, xold=None, x=None, fold=None, f=None, stable=0):
    if np.max(np.abs(g)) <= 1e-7:
        return 'gradient_converged', stable
    if xold is not None:
        small = (np.max(np.abs(x-xold)) <= 1e-9 and
                 abs(f-fold) <= 1e-9*max(1., abs(f)))
        stable = stable+1 if small else 0
    return ('increment_converged' if stable >= 3 else None), stable


def strong_wolfe(evaluate, x, f, g, direction, max_evaluations=25):
    """Bracketing + bisection zoom; initial step 1, c1=1e-4, c2=.9."""
    slope0 = float(g@direction)
    require(math.isfinite(slope0) and slope0 < 0, 'Non-descent L-BFGS direction',
            'optimization_failure')
    previous, previous_f, alpha = 0., f, 1.
    lo, hi, flo = 0., None, f
    for iteration in range(max_evaluations):
        trial = x+alpha*direction
        try:
            ft, gt = evaluate(trial)
        except G3Failure as exc:
            # Author decision 2026-10-29: trial-point overflow is a line-search failure (listed
            # separately, start not valid); the start still ends here.
            if exc.category != 'nonfinite':
                raise
            raise G3Failure('line_search_failure', 'Line-search trial overflow',
                            cause=exc.category, original=str(exc), evaluations=iteration+1,
                            alpha=alpha)
        slope = float(gt@direction)
        armijo = ft <= f+1e-4*alpha*slope0
        if armijo and abs(slope) <= -.9*slope0:
            return trial, ft, gt, alpha, iteration+1
        if hi is None:
            if not armijo or (iteration > 0 and ft >= previous_f):
                lo, hi, flo = previous, alpha, previous_f
            elif slope >= 0:
                lo, hi, flo = alpha, previous, ft
            else:
                previous, previous_f, alpha = alpha, ft, 2*alpha
                continue
        else:
            if not armijo or ft >= flo:
                hi = alpha
            else:
                if slope*(hi-lo) >= 0:
                    hi = lo
                lo, flo = alpha, ft
        alpha = lo+(hi-lo)/2
        if alpha == lo or alpha == hi:
            break
    raise G3Failure('line_search_failure', 'Strong Wolfe failed within evaluation cap',
                    evaluations=iteration+1)


def optimize(objective, initial, settings=Settings(), callback=None, deadline=None):
    """All accepted points retained; rejected trials never compete for best loss."""
    started, cpu = time.monotonic(), time.process_time()
    deadline = min(deadline if deadline is not None else math.inf, started+settings.seconds)
    x = np.asarray(initial, dtype=np.float64).copy()
    m, v = np.zeros_like(x), np.zeros_like(x)
    history, accepted = [], []
    counts = dict(adam=0, lbfgs=0, accepted=0, outer_iterations=0)
    failure_counts = {}
    attempted_theta = None
    best = None
    f, g, initial_loss = None, None, None
    phase, status, failure, stable = 'adam', 'iteration_cap', None, 0

    def evaluate(z):
        nonlocal initial_loss, attempted_theta
        attempted_theta = z.copy()
        require(time.monotonic() < deadline, '12h per-start valve', 'budget_truncation')
        if phase == 'lbfgs':
            require(counts['lbfgs'] < settings.lbfgs_evaluations,
                    'L-BFGS total evaluation cap', 'evaluation_cap')
        counts[phase] += 1
        try:
            loss, gradient = objective(z)
        except G3Failure as exc:
            if callback:
                callback(dict(event='evaluation_failure', phase=phase, counts=counts.copy(),
                              theta=z.copy(), category=exc.category, details=exc.details))
            raise
        loss, gradient = float(loss), np.asarray(gradient, dtype=np.float64)
        require(math.isfinite(loss) and gradient.shape == x.shape and np.all(np.isfinite(gradient)),
                'Non-finite objective/gradient', 'nonfinite')
        require(time.monotonic() < deadline, '12h per-start valve', 'budget_truncation')
        if initial_loss is None:
            initial_loss = loss
        if callback:
            callback(dict(event='evaluation', phase=phase, counts=counts.copy(),
                          theta=z.copy(), loss=loss, gradient=gradient.copy(),
                          root_audit=getattr(objective, 'last_audit', [])))
        return loss, gradient

    def accept(z, loss, gradient, step=None):
        nonlocal best
        row = dict(theta=z.copy(), loss=loss, gradient_inf=float(np.max(np.abs(gradient))),
                   phase=phase, step=step, counts=counts.copy())
        accepted.append(row)
        counts['accepted'] += 1
        if best is None or loss < best['loss']:
            best = row.copy()
        if callback:
            callback(dict(event='accepted', **row))

    try:
        # 300 Adam evaluations/updates; the last updated point is the first LBFGS evaluation.
        for iteration in range(1, settings.adam_iterations+1):
            f, g = evaluate(x)
            accept(x, f, g)
            x, m, v = adam_step(x, g, m, v, iteration)
        phase = 'lbfgs'
        f, g = evaluate(x)
        accept(x, f, g)
        status, stable = converged(g)
        if status is None:
            status = 'iteration_cap'
            for iteration in range(settings.lbfgs_iterations):
                direction = two_loop(g, history)
                if float(direction@g) >= 0:
                    history = []
                    direction = -g
                xn, fn, gn, alpha, evaluations = strong_wolfe(
                    evaluate, x, f, g, direction, settings.line_evaluations)
                accept(xn, fn, gn, alpha)
                counts['outer_iterations'] += 1
                reason, stable = converged(gn, x, xn, f, fn, stable)
                s, y = xn-x, gn-g
                curvature = float(s@y)
                if math.isfinite(curvature) and curvature > 0:
                    history.append((s, y))
                    history = history[-settings.history:]
                x, f, g = xn, fn, gn
                if reason:
                    status = reason
                    break
    except G3Failure as exc:
        status = exc.category
        failure_counts[status] = failure_counts.get(status, 0)+1
        failure = dict(message=str(exc), details=exc.details)
    except Exception as exc:
        status = 'software_failure'
        failure_counts[status] = failure_counts.get(status, 0)+1
        failure = dict(message=repr(exc))
    final = accepted[-1] if accepted else None
    return dict(status=status, converged=status in ('gradient_converged', 'increment_converged'),
                initial_theta=np.asarray(initial), initial_loss=initial_loss, final=final,
                best=best, accepted=accepted, counts=counts, failure=failure,
                failure_counts=failure_counts, attempted_theta=attempted_theta,
                wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu)


def select_start(results):
    """Exact loss ties use smaller locked start number, §5.1."""
    eligible = [r for r in results if r.get('best') is not None]
    require(bool(eligible), 'No valid accepted point', 'optimization_failure')
    chosen = min(eligible, key=lambda r: (r['best']['loss'], r['start']))
    valid = sum(r.get('best') is not None and r['status'] in (
        'gradient_converged', 'increment_converged', 'iteration_cap', 'evaluation_cap') for r in results)
    return dict(start=chosen['start'], best=chosen['best'], valid_starts=valid,
                incomplete=valid != 12 or len(results) != 12)
