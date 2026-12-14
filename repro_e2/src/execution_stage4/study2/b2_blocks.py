"""64-interval step tables with B2 state carried at the original nodes."""

from hashlib import sha256
import inspect
from pathlib import Path

import numpy as np

from execution_stage3.opening_v2.kernels import b_flat, bn, level
from execution_stage3.opening_v2.precision import from_outputs
from main_benchmark.b_checkpoint_verify import checkpoint_budget
from main_benchmark.g3_common import event_output_table


BLOCK_INTERVALS = 64
B_NUMBA_SHA256 = "42f272df954574c06932304aa1f05fcda04aac33dc94faa2eb6bd3f4349e3463"


def _block_kernel():
    # Like V1 D1A, bind a local copy of the pinned kernel. Edit only the
    # state lifetime and terminal-node handling. The step loop is unchanged.
    if sha256(Path(bn.__file__).read_bytes()).hexdigest() != B_NUMBA_SHA256:
        raise ValueError("B 前向原核 SHA256 不一致")
    source = inspect.getsource(bn._simulate.py_func)
    edits = (
        ("def _simulate(", "def _simulate_block("),
        ("branches=None,rest_exact=False,rest_audit=None):",
         "branches, rest_exact, rest_audit, scalars, w, dp, dr_, dK, first, last):"),
        ("    w = np.zeros(7)\n"
         "    p, r, K = 0., 0., aK\n"
         "    dp, dr_, dK = np.zeros(NP), np.zeros(NP), np.zeros(NP)\n"
         "    dK[2] = aK\n",
         "    if first:\n"
         "        p, r, K = 0., 0., aK\n"
         "        dK[2] = aK\n"
         "    else:\n"
         "        p, r, K = scalars\n"),
        ("    for index in range(n):\n        if jump[index]:",
         "    for index in range(n):\n"
         "        if index == n-1 and not last:\n"
         "            break\n"
         "        if jump[index]:"),
        ("    return left, dleft, OK, cursor\n",
         "    scalars[0], scalars[1], scalars[2] = p, r, K\n"
         "    return left, dleft, OK, cursor\n"),
    )
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("B 前向状态交接位置已变化")
        source = source.replace(old, new, 1)
    namespace = dict(vars(bn))
    exec(compile(source, bn.__file__, "exec"), namespace)
    return namespace["_simulate_block"]


_simulate = _block_kernel()


def block_ranges(node_count):
    """Inclusive end. The shared node's jump belongs to the next block."""
    for start in range(0, node_count - 1, BLOCK_INTERVALS):
        yield start, min(start + BLOCK_INTERVALS, node_count - 1)


def step_block(table, start, stop, r):
    return b_flat(dict(nodes=table["nodes"][start:stop + 1]), r)


def evaluate_b2(theta, table, budget, r, *, rest_exact=True):
    """Same left outputs, log-Jacobian and diagnostics as the flat B2 kernel."""
    level(r, 4, "B")
    theta = np.asarray(theta, dtype=np.float64)
    columns = len(bn.COLS["B2"])
    bn.require(theta.shape == (columns,), "Compiled parameter dimension")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        physical = np.exp(theta)
    bn.require(np.all(np.isfinite(physical)) and np.all(physical > 0),
               "Invalid compiled log parameters", "nonfinite")
    full = np.zeros(bn.NP)
    full[:columns] = theta
    scalars = np.zeros(3)
    w = np.zeros(7)
    dp, dr_, dK = np.zeros(bn.NP), np.zeros(bn.NP), np.zeros(bn.NP)
    n = len(table["nodes"])
    bn.require(n >= 1, "B2 needs a node")
    left = np.zeros(n)
    jac = np.zeros((n, columns))
    rest_audit = np.zeros(n - 1, dtype=np.int8)
    audit = np.zeros((3, 7))
    times = np.empty(0)
    steps = 0
    for start, stop in block_ranges(n):
        arrays = step_block(table, start, stop, r)
        y, dy, status, count = _simulate(
            2, full, *arrays, budget.p, budget.r, budget.k, bn.RATE_ARRAY, times,
            audit, None, rest_exact, rest_audit[start:stop], scalars, w, dp, dr_, dK,
            start == 0, stop == n - 1)
        del arrays
        if status != bn.OK:
            raise bn.G3Failure(_FAILURES[status], "Compiled trajectory failed",
                               step=steps + count,
                               cause="accepted_K_zero" if status == bn.K_ZERO else "state_or_root",
                               root_audit=audit.tolist())
        left[start + 1:stop + 1] = y[1:]
        jac[start + 1:stop + 1] = dy[1:, :columns]
        steps += count
    bn.require(np.all(np.isfinite(left)) and np.all(np.isfinite(jac)),
               "Non-finite compiled output/tangent", "nonfinite")
    bn.require(audit[:, :6].sum() <= budget.upper, "B 根调用预算超限")
    return dict(left=left, jacobian=jac, root_audit=audit, steps=steps,
                rest_intervals=np.flatnonzero(rest_audit == 1).tolist(),
                rest_fallback_intervals=np.flatnonzero(rest_audit == -1).tolist())


_FAILURES = {
    bn.SOLVER_FAILURE: "solver_failure", bn.DOMAIN_FAILURE: "domain_failure",
    bn.EXHAUSTED: "solver_exhaustion_200", bn.NONFINITE: "nonfinite", bn.K_ZERO: "domain_failure",
}


def checkpoint_count(table, r):
    """Count the finest schedule one block at a time for the V2 common budget."""
    return sum(len(step_block(table, start, stop, r)[6])
               for start, stop in block_ranges(len(table["nodes"])))


def compute_b2_checkpoint_card(row, card, use_r, gate, inputs):
    """Study 2 B2 equivalent of V2 compute_b_card, on the fixed A/B geometry."""
    if row["model"] != "B2" or use_r not in (2, 3):
        raise ValueError("B2 检查点模型或使用级无效")
    table = event_output_table(card)
    budget = checkpoint_budget(row, inputs, checkpoint_count(table, use_r + 1), "ordinary")
    y = [evaluate_b2(row["theta"], table, budget, r)["left"]
         for r in range(use_r - 1, use_r + 2)]
    evidence = from_outputs(*y, y[-1], gate)
    return dict(tier="ordinary", d1=evidence["d1"], d2=evidence["d2"])
