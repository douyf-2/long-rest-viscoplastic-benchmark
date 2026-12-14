"""SUPP_M3_DT_V1 entry: M3 hold drift with the hold output step restricted to [.02, .1] s (D').

Sealed 2026-11-06T15:11:57Z.  Section 0 6ba6b1fb...1391 (9883 B), protocol section b27ec1e8...be65
(5198 B); both re-hashed at start by unique whole-line delimiters.

    python -B execution_stage3/m3_dt/m3_dt.py --unit
    python -B execution_stage3/m3_dt/m3_dt.py --smoke --out <new dir>
    python -B execution_stage3/m3_dt/m3_dt.py --engineering --out <new dir>   (author authorization)
    python -B execution_stage3/m3_dt/m3_dt.py --formal                        (refused, see README)

No mode opens a test path or runs a model on a test card.  The 22 fixed hold cards are built from
the sealed path registry (card parameters only) for the 1.2 node checks.  Generic parts (seal and
import hash checks, checkpoint reading, G2 reader, MANIFEST writing) are imported read-only from
execution_stage3/gru_dt/gru_dt.py (SUPP_M3_DT_V1 1.5); discretization, drift and decisions are here.
"""
import os
import sys

sys.dont_write_bytecode = True
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))
# g3_common sets every BLAS/OMP thread variable to 1 before numpy/torch are imported.
from main_benchmark.g3_common import ROOT, require, G3Failure, sha_file, sha_bytes, encode, dump_new, utc
import argparse
import ast
import importlib.util
import itertools
import json
import math
import struct
import time
import numpy as np
import torch

GRU_DT_PATH = ROOT/'execution_stage3/gru_dt/gru_dt.py'
GRU_DT_SHA = 'd449d833569dc4ac41a4175569a1e13ed813c6d21c2de5ca5e23b58fee82cd8c'
require(sha_file(GRU_DT_PATH) == GRU_DT_SHA, 'gru_dt.py differs from the pinned version; refusing to import')
_spec = importlib.util.spec_from_file_location('gru_dt', GRU_DT_PATH)
gd = importlib.util.module_from_spec(_spec)
sys.modules['gru_dt'] = gd
_spec.loader.exec_module(gd)
# Generic, discretization-independent parts only (1.5).
from gru_dt import (verify_seals, verify_imports, verify_binding_code, read_json, read_checkpoint,
                    thread_setup, SuppInputs, write_manifest)
from main_benchmark.learning_models import NeuralModel, torch_evaluate, initialize
from main_benchmark import learning_numba
from main_benchmark.learning_numba import evaluate as numba_evaluate
from execution_stage1.common import geometric, linear_grid
from execution_stage1.dataset_paths import all_core_specs
import m2.verification_paths   # loaded lazily by all_core_specs; imported here so it is hash-checked

HERE = Path(__file__).resolve().parent
ENTRY = Path(__file__).resolve()
PROTOCOL = ROOT/'SUPP_M3_DT_V1_DRAFT.md'
SEALS = (
    ('section0', '## 0. 预测、判定规则与范围',
     '-----8<----- SUPP_M3_DT_V1 第 0 节结束 -----8<-----', 9883,
     '6ba6b1fb20d7f963d09b1a8967b27958916bd21faefa9cf0486d3555fb1a1391'),
    ('protocol', '## 1. 协议正文',
     '-----8<----- SUPP_M3_DT_V1 协议节结束 -----8<-----', 5198,
     'b27ec1e802437ef108796521c467d7e96b9a9dc8ef1dba84d9c06248636fbe65'))
PURPOSE = 'supp_m3_dt'
P13 = PURPOSE+':1.3 forward'
FORMAL_ENABLED = False   # constant; this version always refuses --formal (test set not opened)
UNDEF = '不可定义'
MISSING = 'MISSING'
NS = (4, 8, 16, 32, 64)
SEEDS = (0, 1, 2, 3, 4)
TS = (.1, .2, .5, 1, 2, 5, 10, 20, 50, 200, 1000)
PREFIXES = {'H_el': .004, 'H_pl': .02}
FAMILY = 'M3/main'
FORMAL_RUN = ROOT/'m1/runs/20261031-061224-575372_FORMAL'
TASKS = {'GRU': 'M3_main_GRU_N{n:02d}_seed{s:02d}_c09', 'RNO': 'M3_main_RNO_N{n:02d}_seed{s:02d}_c05'}
# 0.4: sealed decimals are used for decisions (author 2026-11-07: "用条文印出的值").
DELTA = {'GRU': 0.112, 'RNO': 0.180}
DELTA_PER_N = {'GRU': (.065, .120, .089, .112, .210), 'RNO': (.023, .028, .180, .185, .238)}
DELTA_GAMMA = max(DELTA['GRU'], DELTA['RNO'])            # 0.180
MERGE_MIN, STEP_MIN, STEP_MAX = .02, .02, .1
PREFIX_PIECES = 20
RNO_CAP = .05
# 1.6: T -> (steps D, steps D', min width, max width, C nodes, RNO substeps D, RNO substeps D').
TABLE_16 = {.1: (6, 3, '.0225', '.0423', 3, 6, 3), .2: (9, 6, '.0225', '.0493', 6, 9, 6),
            .5: (12, 10, '.0225', '.0931', 10, 16, 14), 1: (15, 17, '.0225', '.0931', 13, 27, 28),
            2: (18, 28, '.0225', '.0947', 16, 49, 50), 5: (24, 64, '.0225', '.0947', 22, 109, 122),
            10: (34, 124, '.0225', '.0947', 32, 210, 242), 20: (54, 244, '.0225', '.0947', 52, 410, 482),
            50: (114, 604, '.0225', '.0947', 112, 1010, 1202),
            200: (414, 2404, '.0225', '.0947', 412, 4011, 4802),
            1000: (2014, 12004, '.0225', '.0947', 2012, 20012, 24002)}
TOTALS_16 = dict(steps_D=2714, steps_Dp=15508, sub_D=25869, sub_Dp=30953,
                 gru_model_D=5468, gru_model_Dp=31056, rno_model_D=51778, rno_model_Dp=61946)
GENERATOR = ROOT/'generate_datasets.py'
GENERATOR_SHA = '9cbaeb26a8aec30d312d168e98129278118ab29a020f3fb318a94017b8cc0597'
GENERATOR_LINES = {547: '    divisions = (10,20,40) if hold else (1,2,4)',
                   548: '    for i, divisions_here in enumerate(divisions):',
                   553: '            if i == 2:',
                   550: '            t, e = linear_grid(knots[:2], pieces=divisions_here)',
                   551: "            tail = geometric(1., 1.+spec['metadata']['T'])",
                   558: '            t = np.concatenate([t, tail])',
                   559: "            e = np.concatenate([e, np.full(len(tail), knots[1][1])])"}
CLASSIFY = ROOT/'reviews/m3_dt_rule_check_2026-11-06/classify_m3.py'
CLASSIFY_SHA = '332dd154aa23158be66d9049d1366367826b9a03ccfcc9063b4d62edd13fb2b4'
PINNED = dict(gd.PINNED)
PINNED.update({
    'execution_stage3/gru_dt/gru_dt.py': GRU_DT_SHA,
    'main_benchmark/learning_numba.py': '3c21b6044a317eabfa0607e7a8a74bb06bdb918e09d2b059ae1754a54149c551',
})


# ------------------------------------------------------------------ small helpers (local by 1.5)
def bits(x):
    return struct.unpack('<q', struct.pack('<d', float(x)))[0]


def bit_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.all(a.view(np.int64) == b.view(np.int64))) if a.dtype == np.float64 else bool(np.array_equal(a, b))


def median_odd(values):
    """Medians here are over 25 models, 5 seeds or 55 combinations: always odd, so an element (+-inf safe)."""
    v = sorted(values)
    require(len(v) % 2 == 1, 'Median over an even count is not defined by the protocol', n=len(v))
    return v[len(v)//2]


def ext_ratio(num, den):
    """0.5(A) extended reals: x/0 = +inf (x > 0), 0/x = 0, 0/0 undefined."""
    if num == UNDEF or den == UNDEF:
        return UNDEF
    require(num >= 0 and den >= 0, 'Ratio of negative drift medians')
    if den == 0:
        return UNDEF if num == 0 else math.inf
    return num/den


def ext_log10(x):
    if x == UNDEF:
        return UNDEF
    return -math.inf if x == 0 else math.inf if x == math.inf else math.log10(x)


def new_dir(path):
    out = Path(path).resolve()
    require(not out.exists(), 'Output directory must be new', path=str(out))
    out.mkdir(parents=True)
    CREATED.append(out)
    return out


CREATED = []


def record_failure(exc):
    if CREATED and not (CREATED[-1]/'FAILURE.json').exists():
        dump_new(CREATED[-1]/'FAILURE.json', dict(utc=utc(), failure=getattr(exc, 'category', type(exc).__name__),
                 message=str(exc), details=getattr(exc, 'details', None), command=[sys.executable, '-B']+sys.argv,
                 entry_sha256=sha_file(ENTRY)))


# ------------------------------------------------------------------ discretization (0.3, 1.2)
def d_grid(spec):
    """D: generator main level (generate_datasets.py 547-559, divisions 20): linear prefix + geometric hold."""
    knots = spec['phases']
    T = spec['metadata']['T']
    t, e = linear_grid(knots[:2], pieces=PREFIX_PIECES)
    tail = geometric(1., 1.+T)
    t = np.concatenate([t, tail])
    e = np.concatenate([e, np.full(len(tail), knots[1][1])])
    start = PREFIX_PIECES
    require(t[start] == 1. and bits(t[-1]) == bits(knots[2][0]), 'Hold start/end')
    return dict(t=t, x=e, start=start)


def merge_ends(hold):
    """Rules 1-2 on D hold nodes hold[0] = start ... hold[-1] = end; returns indices of kept ends.

    Accumulated width is the float64 node difference; the decision must not depend on whether the
    widths are summed instead (stops otherwise: would need an author decision)."""
    ends, a = [], 0
    for k in range(1, len(hold)):
        w = hold[k]-hold[a]
        s = math.fsum(hold[j]-hold[j-1] for j in range(a+1, k+1))
        require((w >= MERGE_MIN) == (s >= MERGE_MIN), 'Merge decision depends on summation rounding', k=k, w=w, s=s)
        if w >= MERGE_MIN:
            ends.append(k)
            a = k
    if not ends:
        ends = [len(hold)-1]                 # rule 2: a single interval is not folded
    elif ends[-1] != len(hold)-1:
        ends[-1] = len(hold)-1               # rule 2: short tail folded into the previous merged interval
    return ends


def subdivide(a, b):
    """Rule 3: w > .1 -> n = ceil(w/.1) equal parts, a+(b-a)*j/n, j = n -> b; n += 1 until all float64
    node differences lie in [.02, .1]."""
    w = b-a
    if not w > STEP_MAX:
        return [b], 1
    n = math.ceil(w/STEP_MAX)
    while True:
        pts = [b if j == n else a+(b-a)*j/n for j in range(1, n+1)]
        ws = np.diff(np.array([a]+pts))
        if np.all((ws >= STEP_MIN) & (ws <= STEP_MAX)):
            return pts, n
        n += 1
        require(n <= 10*math.ceil(w/STEP_MAX)+10, 'Subdivision did not terminate')


def dprime_hold(hold):
    ends = merge_ends(hold)
    nodes, a, parts = [hold[0]], hold[0], []
    for k in ends:
        pts, n = subdivide(a, hold[k])
        nodes.extend(pts)
        parts.append(n)
        a = hold[k]
    ws = np.diff(np.array(nodes))
    require(bool(np.all((ws >= STEP_MIN) & (ws <= STEP_MAX))), "Rule 4: a D' step lies outside [.02, .1] s",
            min=float(ws.min()), max=float(ws.max()))
    return nodes, ends


def dprime_grid(d):
    s = d['start']
    hold = d['t'][s:].tolist()
    nodes, ends = dprime_hold(hold)
    t = np.concatenate([d['t'][:s], np.array(nodes)])
    x = np.concatenate([d['x'][:s], np.full(len(nodes), d['x'][s])])
    require(bool(np.all(np.diff(t) > 0)), "D' not increasing")
    return dict(t=t, x=x, start=s, ends=ends)


def common_hold(d, dp):
    """C: hold nodes (excluding the hold start) whose float64 times are bitwise equal in D and D'."""
    s = d['start']
    where = {bits(x): j for j, x in enumerate(dp['t']) if j > s}
    pairs = [(i, where[bits(d['t'][i])]) for i in range(s+1, len(d['t'])) if bits(d['t'][i]) in where]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def card_stats(spec):
    """1.2 checks and the 1.6 row for one hold card (card parameters only)."""
    d = d_grid(spec)
    dp = dprime_grid(d)
    s = d['start']
    require(bit_equal(d['t'][:s+1], dp['t'][:s+1]) and bit_equal(d['x'][:s+1], dp['x'][:s+1]), 'Prefix differs')
    c_d, c_dp = common_hold(d, dp)
    kept = [s+k for k in dp['ends']]
    require(c_d == kept, 'C must be exactly the D nodes kept by merging (retained D nodes unchanged)')
    hold_d, hold_dp = np.diff(d['t'][s:]), np.diff(dp['t'][s:])
    return d, dp, dict(steps_D=len(hold_d), steps_Dp=len(hold_dp), min_w=f'{hold_dp.min():.4f}'.lstrip('0'),
                       max_w=f'{hold_dp.max():.4f}'.lstrip('0'), C=len(c_d),
                       sub_D=int(sum(math.ceil(w/RNO_CAP) for w in hold_d)),
                       sub_Dp=int(sum(math.ceil(w/RNO_CAP) for w in hold_dp)),
                       removed=[float(d['t'][i]-1.) for i in range(s+1, len(d['t'])) if i not in set(c_d)])


def verify_generator_text():
    """1.2(a): the D builder mirrors generate_datasets.py main level; the generator is read as text only."""
    require(sha_file(GENERATOR) == GENERATOR_SHA, 'generate_datasets.py differs from pinned SHA')
    lines = GENERATOR.read_text(encoding='utf-8').replace('\r\n', '\n').split('\n')
    for n, text in GENERATOR_LINES.items():
        require(lines[n-1] == text, 'Generator line differs', line=n, actual=lines[n-1])
    return dict(sha256=GENERATOR_SHA, lines=sorted(GENERATOR_LINES), main_level_divisions=PREFIX_PIECES)


def registry():
    specs, _, _ = all_core_specs()
    out = {}
    for s in specs:
        rel = s['material']+'/'+s['key']
        require(rel not in out, 'Duplicate spec key')
        out[rel] = s
    return out


def hold_cards(reg):
    rows = []
    for label, amp in PREFIXES.items():
        for i, T in enumerate(TS):
            rel = f'M3/main/{label}/{i:02d}'
            s = reg[rel]
            require(s['material'] == 'M3' and s['metadata']['T'] == T and s['metadata']['prefix'] == label and
                    [tuple(p) for p in s['phases']] == [(0., 0.), (1., amp), (1.+T, amp)], 'Hold card', rel=rel)
            rows.append((rel, label, T, s))
    require(len(rows) == 22, '22 hold cards')
    return rows


def check_cards(reg):
    """1.2: all 22 cards; D, D' and C against 1.6, and the 1.6 table recomputed."""
    gen = verify_generator_text()
    out, tot = [], dict.fromkeys(('steps_D', 'steps_Dp', 'sub_D', 'sub_Dp'), 0)
    for rel, label, T, s in hold_cards(reg):
        d, dp, st = card_stats(s)
        want = TABLE_16[T]
        got = (st['steps_D'], st['steps_Dp'], st['min_w'], st['max_w'], st['C'], st['sub_D'], st['sub_Dp'])
        require(got == want, 'Card differs from 1.6', rel=rel, got=got, want=want)
        out.append(dict(card=rel, prefix=label, T=T, nodes_D=len(d['t']), nodes_Dp=len(dp['t']), **st))
        if label == 'H_el':
            for k in tot:
                tot[k] += st[k]
    require((tot['steps_D'], tot['steps_Dp'], tot['sub_D'], tot['sub_Dp']) ==
            (TOTALS_16['steps_D'], TOTALS_16['steps_Dp'], TOTALS_16['sub_D'], TOTALS_16['sub_Dp']), '1.6 totals', tot=tot)
    model = dict(gru_model_D=2*(tot['steps_D']+PREFIX_PIECES), gru_model_Dp=2*(tot['steps_Dp']+PREFIX_PIECES),
                 rno_model_D=2*(tot['sub_D']+PREFIX_PIECES), rno_model_Dp=2*(tot['sub_Dp']+PREFIX_PIECES))
    require(all(model[k] == TOTALS_16[k] for k in model), '1.6 per-model totals', model=model)
    return dict(generator=gen, cards=out, totals=dict(tot, **model))


# ------------------------------------------------------------------ forward (1.3) and drift (0.3)
def path_of(grid):
    n = len(grid['t'])
    return dict(t=grid['t'], x=grid['x'], xr=grid['x'].copy(), nodes=n, duration=float(grid['t'][-1]),
                target=np.ones(n))      # RNO outputs do not depend on target (rno_kernel); loss is discarded


def forward(model, module, theta, grid, norm):
    """GRU: learning_models NeuralModel forward; RNO: learning_numba.evaluate (Euler, ceil(dt/.05) substeps)."""
    path = path_of(grid)
    if model == 'GRU':
        module.set_theta(theta)
        with torch.no_grad():
            y = module(path, norm).detach().numpy().copy()
    else:
        _, _, y = numba_evaluate('RNO', theta, path, norm, gradient=False)
    require(y.shape == grid['t'].shape and np.all(np.isfinite(y)), 'Non-finite model output', 'nonfinite')
    return y


def drift_over(pred, start, idx):
    """P-Q2.5 / §6: max |sigma_pred(t) - sigma_pred(start)| / 100 MPa over the given nodes."""
    return float(np.max(np.abs(pred[np.asarray(idx)]-pred[start])))/100.


def card_drifts(model, module, theta, d, dp, norm):
    y_d = forward(model, module, theta, d, norm)
    y_dp = forward(model, module, theta, dp, norm)
    s = d['start']
    require(bit_equal(y_d[:s+1], y_dp[:s+1]), 'Prefix outputs must be identical in D and D-prime')
    c_d, c_dp = common_hold(d, dp)
    return dict(drift_C_D=drift_over(y_d, s, c_d), drift_C_Dp=drift_over(y_dp, s, c_dp),
                drift_formal_D=drift_over(y_d, s, range(s+1, len(y_d))),
                drift_all_Dp_descriptive=drift_over(y_dp, s, range(s+1, len(y_dp))), nodes_C=len(c_d))


# ------------------------------------------------------------------ decision rules (0.5)
TIERS = ('Δt 无影响', 'Δt 有部分贡献', '主要来自 Δt')


def tier_from_log(lr, delta):
    if lr == UNDEF:
        return UNDEF
    a = abs(lr)
    return TIERS[0] if a <= delta else TIERS[1] if a <= 2*delta else TIERS[2]


def direction(R):
    """R < 1 '降', R > 1 '升'.  R == 1 exactly is not covered by the text: labelled '持平' (convention)."""
    if R == UNDEF:
        return UNDEF
    return '降' if R < 1 else '升' if R > 1 else '持平'


def summarize_prefix(tiers):
    """0.5(A): >= 9 of the 11 T in one tier; undefined T in no tier, denominator stays 11."""
    require(len(tiers) == 11, '11 T per prefix')
    counts = {t: sum(1 for x in tiers.values() if x == t) for t in TIERS}
    top = [t for t in TIERS if counts[t] >= 9]
    return dict(verdict=top[0] if top else '混合', counts=counts, undefined=sum(1 for x in tiers.values() if x == UNDEF))


def gamma_conclusion(G):
    return 'GRU 漂移更大' if G > DELTA_GAMMA else 'RNO 漂移更大' if G < -DELTA_GAMMA else '无明显差别'


def combo_stats(drifts, key):
    """(B) on one discretization: drifts[(model, N, seed, T)] -> drift_C^max; k, k_rev, g per (N, T)."""
    rows, missing = [], False
    for n in NS:
        for T in TS:
            gv = [drifts.get(('GRU', n, s, T), MISSING) for s in SEEDS]
            rv = [drifts.get(('RNO', n, s, T), MISSING) for s in SEEDS]
            if MISSING in gv or MISSING in rv:
                missing = True
                rows.append(dict(N=n, T=T, k=MISSING, k_rev=MISSING, g=MISSING, log10g=MISSING))
                continue
            k = sum(1 for a, b in zip(gv, rv) if a > b)
            kr = sum(1 for a, b in zip(gv, rv) if b > a)
            g = ext_ratio(median_odd(gv), median_odd(rv))
            rows.append(dict(N=n, T=T, k=k, k_rev=kr, g=g, log10g=ext_log10(g)))
    if missing:
        return dict(rows=rows, K=MISSING, K_rev=MISSING, Gamma=MISSING, missing=True, key=key)
    K = sum(1 for r in rows if r['k'] >= 4)
    Kr = sum(1 for r in rows if r['k_rev'] >= 4)
    logs = [r['log10g'] for r in rows]
    G = UNDEF if UNDEF in logs else median_odd(logs)
    return dict(rows=rows, K=K, K_rev=Kr, Gamma=G, passes=K >= 44, missing=False, key=key)


def key_decision(G, K, Kr, Gp, Kp, Krp, missing=False):
    """(B) order: reversal -> keep -> weaken when D shows a difference; keep / appears otherwise."""
    if missing or G == UNDEF or Gp == UNDEF:
        return dict(result='不可判定', notes=[])
    c, cp = gamma_conclusion(G), gamma_conclusion(Gp)
    P, Pp = K >= 44, Kp >= 44
    if c == '无明显差别':
        if cp == '无明显差别' and P == Pp:
            return dict(result='保持', notes=[])
        return dict(result='出现差别', notes=[], direction=dict(conclusion_Dp=cp, pass_D=P, pass_Dp=Pp))
    if c == 'GRU 漂移更大':
        rev = Gp < -DELTA_GAMMA or Krp >= 44
    else:
        rev = Gp > DELTA_GAMMA or Kp >= 44
    if rev:
        return dict(result='反转', notes=[])
    keep = cp == c and abs(Gp) >= abs(G)-DELTA_GAMMA and not (P and not Pp)
    if keep:
        notes = []
        if not P and Pp:
            notes.append('增强（D 下不通过、D′ 下通过）')
        if abs(Gp) > abs(G):
            notes.append('增强（|Γ′| > |Γ|）')
        return dict(result='保持', notes=notes)
    weak = (P and not Pp) or abs(Gp) < abs(G)-DELTA_GAMMA or cp == '无明显差别'
    require(weak, 'Key decision fell through all categories', G=G, Gp=Gp, K=K, Kp=Kp)
    return dict(result='减弱', notes=[])


def decide(table_rows):
    """TABLE rows (model, N, seed, prefix, T, drift_C_D, drift_C_Dp, ...) -> DECISION (0.5)."""
    out = dict(delta=DELTA, delta_Gamma=DELTA_GAMMA, A={}, B={})
    by = {(r['model'], r['N'], r['seed'], r['prefix'], r['T']): r for r in table_rows}
    require(len(by) == len(table_rows), 'Duplicate TABLE rows')
    for m in ('GRU', 'RNO'):
        for p in PREFIXES:
            per_t = {}
            for T in TS:
                rows = [by.get((m, n, s, p, T)) for n in NS for s in SEEDS]
                vals_d = [MISSING if r is None else r['drift_C_D'] for r in rows]
                vals_p = [MISSING if r is None else r['drift_C_Dp'] for r in rows]
                if MISSING in vals_d or MISSING in vals_p:
                    per_t[T] = dict(R='缺模型（条文未定，需作者决定）', tier=UNDEF, direction=UNDEF)
                    continue
                md, mp = median_odd(vals_d), median_odd(vals_p)
                R = ext_ratio(mp, md)
                lr = ext_log10(R)
                per_t[T] = dict(median_drift_C_D=md, median_drift_C_Dp=mp, R=R, log10R=lr,
                                tier=tier_from_log(lr, DELTA[m]), direction=direction(R),
                                margins=UNDEF if lr == UNDEF else {'|log10R|-delta': abs(lr)-DELTA[m],
                                                                    '|log10R|-2delta': abs(lr)-2*DELTA[m]})
            out['A'][f'{m}/{p}'] = dict(per_T=per_t, summary=summarize_prefix({T: per_t[T]['tier'] for T in TS}))
    drifts = {}
    for key in ('D', 'Dp'):
        col = 'drift_C_D' if key == 'D' else 'drift_C_Dp'
        dm = {}
        for m in ('GRU', 'RNO'):
            for n in NS:
                for s in SEEDS:
                    for T in TS:
                        vals = [by.get((m, n, s, p, T)) for p in PREFIXES]
                        dm[(m, n, s, T)] = MISSING if None in vals or any(v[col] == MISSING for v in vals) \
                            else max(v[col] for v in vals)
        drifts[key] = combo_stats(dm, key)
    b, bp = drifts['D'], drifts['Dp']
    out['B'] = dict(D=b, Dp=bp)
    out['B']['conclusion_D'] = MISSING if b['missing'] or b['Gamma'] == UNDEF else gamma_conclusion(b['Gamma'])
    out['B']['conclusion_Dp'] = MISSING if bp['missing'] or bp['Gamma'] == UNDEF else gamma_conclusion(bp['Gamma'])
    out['B']['key_decision'] = key_decision(b['Gamma'], b['K'], b['K_rev'], bp['Gamma'], bp['K'], bp['K_rev'],
                                            missing=b['missing'] or bp['missing'])
    out['notes'] = ['Direction label "持平" for R == 1 exactly is an implementation convention (not in the sealed text).',
                    'Missing models in (A) are not covered by the text and are flagged for the author; (B) follows '
                    'P-Q2.5 (missing seeds -> 不可判定).']
    return out


# ------------------------------------------------------------------ delta recomputation (0.4)
def delta_from_results():
    out = {}
    for m, task in TASKS.items():
        per_n = {}
        for n in NS:
            vals = []
            for s in SEEDS:
                r = read_json(FORMAL_RUN/task.format(n=n, s=s)/'RESULT.json')
                require(r['family'] == FAMILY and r['model'] == m and r['N'] == n and r['seed'] == s, 'RESULT identity')
                vals.append(float.fromhex(r['state']['mc3']['best']['hex']))
            per_n[n] = math.log10(max(vals)/min(vals))
        full = sorted(per_n.values())[2]
        out[m] = dict(per_N=per_n, full=full, printed=DELTA[m], rounded=f'{full:.3f}',
                      per_N_rounded=[f'{per_n[n]:.3f}' for n in NS],
                      matches=f'{full:.3f}' == f'{DELTA[m]:.3f}' and
                      [f'{per_n[n]:.3f}' for n in NS] == [f'{x:.3f}' for x in DELTA_PER_N[m]])
    out['delta_Gamma'] = dict(value=max(out['GRU']['full'], out['RNO']['full']), printed=DELTA_GAMMA)
    return out


# ------------------------------------------------------------------ unit tests (constructed only)
def load_classify():
    """reviews/m3_dt_rule_check_2026-11-06/classify_m3.py: only its `d`, `concl`, `rules` are executed."""
    raw = CLASSIFY.read_bytes()
    require(sha_bytes(raw) == CLASSIFY_SHA, 'classify_m3.py differs from pinned SHA')
    tree = ast.parse(raw.decode('utf-8'))
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ('concl', 'rules')) or
            (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'd' for t in n.targets))]
    ns = {'math': math, 'itertools': itertools}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(CLASSIFY), 'exec'), ns)
    require(ns['d'] == DELTA_GAMMA, 'classify_m3 delta')
    return ns['rules']


def unit_tests():
    log = []

    def ok(name, cond, **info):
        require(bool(cond), 'Unit test failed: '+name, **info)
        log.append(dict(test=name, passed=True, **info))

    def raises(fn, category=None):
        try:
            fn()
        except G3Failure as exc:
            return category is None or exc.category == category
        return False
    # D' from card parameters: the 1.6 table, all 11 T and both prefixes (no registry, no data).
    for amp in PREFIXES.values():
        tot = dict.fromkeys(('steps_D', 'steps_Dp', 'sub_D', 'sub_Dp'), 0)
        for T in TS:
            spec = dict(phases=[(0., 0.), (1., amp), (1.+T, amp)], metadata=dict(T=T))
            d, dp, st = card_stats(spec)
            got = (st['steps_D'], st['steps_Dp'], st['min_w'], st['max_w'], st['C'], st['sub_D'], st['sub_Dp'])
            ok('1.6 row T=%g amp=%g' % (T, amp), got == TABLE_16[T], got=list(got))
            for k in tot:
                tot[k] += st[k]
            rm = st['removed']
            ok('removed nodes at offsets .01 and ~.038 (T=%g)' % T,
               abs(rm[0]-.01) < 1e-12 and abs(rm[1]-.038125) < 1e-12 and len(rm) == (3 if T in (.1, .2) else 2))
        ok('1.6 totals amp=%g' % amp, (tot['steps_D'], tot['steps_Dp'], tot['sub_D'], tot['sub_Dp']) ==
           (2714, 15508, 25869, 30953))
    # Rules 1-3 on constructed holds.
    ok('rule 2: short tail folded into the previous merged interval', merge_ends([0., .0225, .05, .06]) == [1, 3])
    ok('rule 2: a single short interval is not folded', merge_ends([0., .01]) == [1])
    ok('rule 4: single interval < .02 stops', raises(lambda: dprime_hold([0., .01])))
    ok('rule 1: exactly .02 closes a merged interval', merge_ends([0., .01, .02, .05]) == [2, 3])
    for a, b in ((0., .5), (500., 500.5), (1., 1.25), (2.3, 2.75)):
        pts, n = subdivide(a, b)
        n0 = math.ceil((b-a)/.1)
        def fails(k):
            q = [b if j == k else a+(b-a)*j/k for j in range(1, k+1)]
            w = np.diff(np.array([a]+q))
            return not np.all((w >= .02) & (w <= .1))
        ok('rule 3: n is the first n >= ceil(w/.1) with all widths in [.02,.1] (%g->%g)' % (a, b),
           n >= n0 and all(fails(k) for k in range(n0, n)) and not fails(n) and pts[-1] == b and
           pts == [a+(b-a)*j/n for j in range(1, n)]+[b], n=n, ceil=n0)
    ok('rule 3: w <= .1 not split', subdivide(1., 1.09) == ([1.09], 1))
    ok('rule 3: float64 width 1.1-1 > .1 is split', subdivide(1., 1.1)[1] == 2)
    # Ratios, logs, tiers, direction.
    ok('ratio 0/0 undefined', ext_ratio(0., 0.) == UNDEF)
    ok('ratio x/0 = +inf', ext_ratio(.1, 0.) == math.inf)
    ok('ratio 0/x = 0', ext_ratio(0., .1) == 0.)
    dG = DELTA['GRU']
    for lr, want in ((0., TIERS[0]), (dG, TIERS[0]), (-dG, TIERS[0]), (np.nextafter(dG, 1.), TIERS[1]),
                     (2*dG, TIERS[1]), (-2*dG, TIERS[1]), (np.nextafter(2*dG, 1.), TIERS[2]),
                     (math.inf, TIERS[2]), (-math.inf, TIERS[2]), (UNDEF, UNDEF)):
        ok('tier(log10R=%r)' % (lr,), tier_from_log(float(lr) if lr != UNDEF else lr, dG) == want)
    ok('R = 0 -> major, down', tier_from_log(ext_log10(0.), dG) == TIERS[2] and direction(0.) == '降')
    ok('R = +inf -> major, up', tier_from_log(ext_log10(math.inf), dG) == TIERS[2] and direction(math.inf) == '升')
    ok('R = 1 -> none, 持平 (convention)', tier_from_log(ext_log10(1.), dG) == TIERS[0] and direction(1.) == '持平')
    # Prefix summary >= 9 of 11.
    base = {T: TIERS[0] for T in TS}
    ok('summary 11/11', summarize_prefix(base)['verdict'] == TIERS[0])
    two = dict(base); two[.1] = TIERS[1]; two[.2] = UNDEF
    ok('summary 9/11 with one undefined', summarize_prefix(two)['verdict'] == TIERS[0])
    three = dict(two); three[.5] = TIERS[2]
    ok('summary 8/11 mixed', summarize_prefix(three)['verdict'] == '混合')
    # Key decision against the existing rule-check script (exhaustive grid and examples, same inputs).
    rules = load_classify()
    names = {'G': 'GRU 漂移更大', 'R': 'RNO 漂移更大', '0': '无明显差别'}
    vals = [-math.inf, -1, -.181, -.18, -.179, -0.05, 0, .05, .179, .18, .181, .3, .5, 1, math.inf]
    ks = [0, 11, 43, 44, 55]
    n_cmp = 0
    for G, Gp in itertools.product(vals, vals):
        for K, Kr, Kp, Krp in itertools.product(ks, ks, ks, ks):
            if K+Kr > 55 or Kp+Krp > 55:
                continue
            ref = rules(G, K, Kr, Gp, Kp, Krp)[1]
            mine = key_decision(G, K, Kr, Gp, Kp, Krp)['result']
            require(mine == ref, 'Key decision differs from classify_m3', G=G, K=K, Kr=Kr, Gp=Gp, Kp=Kp, Krp=Krp,
                    mine=mine, ref=ref)
            n_cmp += 1
    ok('key decision equals classify_m3 on the exhaustive grid', n_cmp == 44100, combinations=n_cmp)
    ex = [(.5, 50, 0, .5, 50, 0, '保持'), (.5, 40, 0, .6, 50, 0, '保持'), (.5, 50, 0, .5, 40, 0, '减弱'),
          (.8, 50, 0, .5, 50, 0, '减弱'), (.8, 50, 0, .7, 50, 0, '保持'), (.5, 50, 0, -.5, 0, 50, '反转'),
          (.5, 40, 0, .5, 0, 44, '反转'), (.5, 50, 0, .1, 30, 0, '减弱'), (.1, 20, 0, .05, 20, 0, '保持'),
          (.1, 20, 0, .5, 50, 0, '出现差别'), (-.5, 0, 50, -.5, 44, 0, '反转'), (-.5, 0, 50, -.6, 0, 50, '保持'),
          (.5, 50, 0, UNDEF, 50, 0, '不可判定'), (.5, 50, 0, .9, 50, 0, '保持'), (.5, 50, 0, math.inf, 55, 0, '保持')]
    for G, K, Kr, Gp, Kp, Krp, want in ex:
        ref = rules(G, K, Kr, None if Gp == UNDEF else Gp, Kp, Krp)[1]
        mine = key_decision(G, K, Kr, Gp, Kp, Krp)['result']
        ok('classify_m3 example %r' % ((G, K, Kr, Gp, Kp, Krp),), mine == ref == want, mine=mine)
    ok('missing seeds -> undecidable', key_decision(.5, 50, 0, .5, 50, 0, missing=True)['result'] ==
       rules(.5, 50, 0, .5, 50, 0, True)[1] == '不可判定')
    ok('增强 notes', key_decision(.5, 40, 0, .6, 50, 0)['notes'] == ['增强（D 下不通过、D′ 下通过）', '增强（|Γ′| > |Γ|）'])
    # combo_stats: strict counts, medians of 5, 0/0 -> Gamma undefined, RNO median 0 -> +inf.
    dr = {}
    for n in NS:
        for s in SEEDS:
            for T in TS:
                dr[('GRU', n, s, T)] = .02 if s < 4 else .01
                dr[('RNO', n, s, T)] = .01
    st = combo_stats(dr, 'D')
    ok('ties are not counted (k = 4 strict)', st['K'] == 55 and st['K_rev'] == 0 and st['rows'][0]['k'] == 4)
    ok('g = median ratio = 2', st['rows'][0]['g'] == 2. and abs(st['Gamma']-math.log10(2.)) < 1e-15)
    dr0 = dict(dr)
    for s in SEEDS:
        dr0[('GRU', 4, s, .1)] = 0.
        dr0[('RNO', 4, s, .1)] = 0.
    ok('one 0/0 combination -> Gamma undefined -> undecidable', combo_stats(dr0, 'D')['Gamma'] == UNDEF and
       key_decision(UNDEF, 0, 0, .5, 50, 0)['result'] == '不可判定')
    drinf = dict(dr)
    for s in SEEDS:
        drinf[('RNO', 4, s, .1)] = 0.
    ok('RNO median 0 -> g = +inf, Gamma finite', combo_stats(drinf, 'D')['rows'][0]['g'] == math.inf and
       math.isfinite(combo_stats(drinf, 'D')['Gamma']))
    drm = dict(dr); del drm[('RNO', 4, 0, .1)]
    ok('missing seed -> K, Gamma MISSING', combo_stats(drm, 'D')['missing'])
    # decide() on a constructed TABLE.
    rows = []
    for m in ('GRU', 'RNO'):
        for n in NS:
            for s in SEEDS:
                for p in PREFIXES:
                    for T in TS:
                        base_d = (.05 if m == 'GRU' else .005)*(1+s/100)*(1+T/1000)
                        rows.append(dict(model=m, N=n, seed=s, prefix=p, T=T, drift_C_D=base_d, drift_C_Dp=base_d*1.1))
    dec = decide(rows)
    ok('decide constructed: R = 1.1 none, up', all(v['summary']['verdict'] == TIERS[0] for v in dec['A'].values()) and
       dec['A']['GRU/H_el']['per_T'][.1]['direction'] == '升')
    ok('decide constructed: GRU larger kept', dec['B']['conclusion_D'] == 'GRU 漂移更大' and
       dec['B']['key_decision']['result'] == '保持' and dec['B']['D']['K'] == 55)
    ok('median over even count refused', raises(lambda: median_odd([1., 2.])))
    ok('formal: FORMAL_ENABLED is the constant False', FORMAL_ENABLED is False)
    ok('formal: gate refuses', raises(lambda: formal_gate(argparse.Namespace()), 'formal_refused'))
    return log


# ------------------------------------------------------------------ modes
def setup():
    env = thread_setup()
    seals = verify_seals(PROTOCOL, SEALS)
    entry_sha = sha_file(ENTRY)
    imported = verify_imports(PINNED, exclude=[ENTRY])
    return env, seals, entry_sha, imported


def checkpoints(models_filter=None):
    rows = []
    for m, task in TASKS.items():
        for n in NS:
            for s in SEEDS:
                if models_filter is not None and (m, n, s) not in models_filter:
                    continue
                ck = read_checkpoint(FORMAL_RUN/task.format(n=n, s=s), family=FAMILY, model=m, n=n, seed=s)
                require(ck['status'] == 'OK', 'Checkpoint missing', task=ck['task'])
                rows.append(dict(model=m, N=n, seed=s, **ck))
    return rows


def model_norm(inputs, n, ck):
    require(inputs.normalization[FAMILY][str(n)] == ck['binding']['normalization'],
            'Normalization differs from checkpoint binding')
    return inputs.norm(FAMILY, n)


def check_forward(reg, modules, ck, path, norm, gradient_too=False):
    """1.3: entry forward from the card (no truth) vs the training code on the stored path, bitwise."""
    spec = reg[path['relative']]
    t = np.array([float(p[0]) for p in spec['phases']])
    x = np.array([float(p[1]) for p in spec['phases']])
    require(bit_equal(t, path['t']) and bit_equal(x, path['x']) and bit_equal(path['xr'], path['x']),
            'Card does not reproduce stored M3 path (A7 native nodes)', path=path['relative'])
    grid = dict(t=t, x=x, start=0)
    m = ck['model']
    mine = forward(m, modules.get(m), ck['theta'], grid, norm)
    if m == 'GRU':
        ref = torch_evaluate(modules['GRU'], ck['theta'], path, norm, gradient=False)[2]
    else:
        ref = numba_evaluate('RNO', ck['theta'], path, norm, False)[2]
    row = dict(path=path['relative'], model=m, N=ck['N'], seed=ck['seed'], equal_eval=bit_equal(mine, ref))
    if gradient_too:
        ref2 = torch_evaluate(modules['GRU'], ck['theta'], path, norm, gradient=True)[2] if m == 'GRU' else \
            numba_evaluate('RNO', ck['theta'], path, norm, True)[2]
        row['equal_train_mode'] = bit_equal(mine, ref2)
    require(all(v for k, v in row.items() if k.startswith('equal')), 'Entry forward differs from main code', **row)
    return row


def rejection_check(inputs):
    rejected = []
    for rel in ('M3/main/H_el/05', 'M3/main/H_pl/10', 'M3/main/ID/00'):
        try:
            inputs.read(rel, FAMILY, 'truth.npz', P13)
        except G3Failure as exc:
            rejected.append(dict(path=rel, message=str(exc)))
        else:
            raise RuntimeError('test path was not rejected')
    require(not inputs.reads and len(rejected) == 3, 'Test rejection check')
    return rejected


def manifest(out, mode, seals, entry_sha, imported, cks, extra=None):
    return write_manifest(out, mode=mode, seals=seals, entry_sha=entry_sha, imported=imported,
                          checkpoints=[dict(model=c['model'], N=c['N'], seed=c['seed'], file=c['file'],
                                            sha256=c['sha256'], best_epoch=c['best_epoch'],
                                            best_epoch_snapshot=c['best_epoch_snapshot']) for c in cks],
                          extra=extra, protocol=PROTOCOL, entry=ENTRY, pinned=PINNED)


def smoke(args):
    env, seals, entry_sha, imported = setup()
    out = new_dir(args.out)
    t0 = time.process_time()
    report = dict(unit=unit_tests())
    inputs = SuppInputs((P13,))
    report['test_rejection'] = rejection_check(inputs)
    reg = registry()
    report['cards'] = check_cards(reg)                       # 1.2 in full: card parameters only
    cks = checkpoints({('GRU', 4, 0), ('RNO', 4, 0)})
    report['binding_code'] = [dict(task=c['task'], **verify_binding_code(c['binding'], imported)) for c in cks]
    modules = {'GRU': NeuralModel('GRU')}
    fwd = []
    for ck in cks:
        norm = model_norm(inputs, ck['N'], ck)
        for row in inputs.rows(FAMILY, ck['N'])[:2]:
            path = inputs.load(FAMILY, row['relative_path'], P13)
            fwd.append(check_forward(reg, modules, ck, path, norm, gradient_too=True))
    report['forward_sample'] = fwd
    # Constructed hold card (not one of the 22) with UNTRAINED models (initialize(model, 0, 1)), so no
    # trained-model behaviour on a hold is produced before the test set is opened; exercises D vs D' drift.
    spec = dict(phases=[(0., 0.), (1., .01), (1.+7.3, .01)], metadata=dict(T=7.3))
    d = d_grid(spec)
    dp = dprime_grid(d)
    report['constructed_card'] = []
    norm = inputs.norm(FAMILY, 4)
    for m in ('GRU', 'RNO'):
        theta0 = initialize(m, 0, 1.)
        report['constructed_card'].append(dict(model=m, theta='initialize(%s, seed 0, c 1), untrained' % m,
                                               card='[(0,0),(1,.01),(8.3,.01)]', norm='M3/main N4',
                                               nodes_D=len(d['t']), nodes_Dp=len(dp['t']),
                                               **card_drifts(m, modules.get(m), theta0, d, dp, norm)))
    report['delta'] = delta_from_results()
    require(report['delta']['GRU']['matches'] and report['delta']['RNO']['matches'],
            'Recomputed delta differs from the sealed decimals', delta=report['delta'])
    report['cpu_seconds'] = time.process_time()-t0
    report['reads_by_purpose'] = inputs.reads_by_purpose()
    report['test_paths_opened'] = sum(1 for r in inputs.reads if r['path'].rsplit('/', 1)[0] in inputs.tests)
    dump_new(out/'READS.json', inputs.reads)
    dump_new(out/'SMOKE.json', report)
    manifest(out, 'smoke', seals, entry_sha, imported, cks)
    return report


def engineering(args):
    """1.2 and 1.3 in full (training data only).  Needs author authorization (README)."""
    env, seals, entry_sha, imported = setup()
    out = new_dir(args.out)
    t0, w0 = time.process_time(), time.monotonic()
    report = dict(unit=unit_tests())
    inputs = SuppInputs((P13,))
    report['test_rejection'] = rejection_check(inputs)
    reg = registry()
    report['cards'] = check_cards(reg)
    cks = checkpoints()
    require(len(cks) == 50, '50 models')
    report['binding_code'] = [dict(task=c['task'], **verify_binding_code(c['binding'], imported)) for c in cks]
    modules = {'GRU': NeuralModel('GRU')}
    loaded, fwd = {}, []
    for ck in cks:
        norm = model_norm(inputs, ck['N'], ck)
        for k, row in enumerate(inputs.rows(FAMILY, ck['N'])):
            rel = row['relative_path']
            if rel not in loaded:
                loaded[rel] = inputs.load(FAMILY, rel, P13)
            fwd.append(check_forward(reg, modules, ck, loaded[rel], norm, gradient_too=(k == 0)))
    report['forward'] = dict(models=len(cks), paths='own N training prefix', forwards=len(fwd), rows=fwd)
    report['delta'] = delta_from_results()
    require(report['delta']['GRU']['matches'] and report['delta']['RNO']['matches'],
            'Recomputed delta differs from the sealed decimals')
    report['cpu_seconds'], report['wall_seconds'] = time.process_time()-t0, time.monotonic()-w0
    report['reads_by_purpose'] = inputs.reads_by_purpose()
    report['test_paths_opened'] = sum(1 for r in inputs.reads if r['path'].rsplit('/', 1)[0] in inputs.tests)
    dump_new(out/'READS.json', inputs.reads)
    dump_new(out/'ENGINEERING.json', report)
    manifest(out, 'engineering', seals, entry_sha, imported, cks)
    return report


def formal_gate(args):
    """1.4: the formal run belongs to the test-opening flow; this version refuses unconditionally."""
    require(FORMAL_ENABLED, 'Formal mode refused', 'formal_refused', reasons=[
        '本版本不开放正式模式（FORMAL_ENABLED = False）：正式运行属于测试集打开流程（1.4 第 3 步，'
        '须在 P-Q2.5 正式漂移算完之后）', '启用须另出版本并复审'])


def formal(args):
    formal_gate(args)                       # raises in this version; code below is not run
    env, seals, entry_sha, imported = setup()
    out = new_dir(ROOT/'m1/runs'/(time.strftime('%Y%m%d-%H%M%S', time.gmtime())+'_SUPP_M3_DT'))
    inputs = SuppInputs((P13,))
    reg = registry()
    check_cards(reg)
    cks = checkpoints()
    for c in cks:
        verify_binding_code(c['binding'], imported)
    modules = {'GRU': NeuralModel('GRU')}
    rows = []
    for rel, label, T, spec in hold_cards(reg):
        d = d_grid(spec)
        dp = dprime_grid(d)
        for ck in cks:
            norm = model_norm(inputs, ck['N'], ck)
            try:
                dr = card_drifts(ck['model'], modules.get(ck['model']), ck['theta'], d, dp, norm)
            except G3Failure as exc:
                if exc.category != 'nonfinite':
                    raise
                dr = dict(drift_C_D=MISSING, drift_C_Dp=MISSING, drift_formal_D=MISSING,
                          drift_all_Dp_descriptive=MISSING, failure=str(exc))
            rows.append(dict(model=ck['model'], N=ck['N'], seed=ck['seed'], prefix=label, T=T, card=rel, **dr))
    dump_new(out/'TABLE.json', dict(rows=rows))
    dump_new(out/'DECISION.json', decide(rows))
    dump_new(out/'READS.json', inputs.reads)
    manifest(out, 'formal', seals, entry_sha, imported, cks)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--unit', action='store_true')
    g.add_argument('--smoke', action='store_true')
    g.add_argument('--engineering', action='store_true')
    g.add_argument('--formal', action='store_true')
    p.add_argument('--out')
    args = p.parse_args(argv)
    if args.formal:
        formal(args)
        return 0
    if args.unit:
        thread_setup()
        verify_seals(PROTOCOL, SEALS)
        verify_imports(PINNED, exclude=[ENTRY])
        rows = unit_tests()
        print(json.dumps(dict(unit_tests=len(rows), all_passed=True), ensure_ascii=False))
        return 0
    require(args.out, '--out is required')
    report = smoke(args) if args.smoke else engineering(args)
    print(json.dumps(dict(mode='smoke' if args.smoke else 'engineering', unit_tests=len(report['unit']),
                          cpu_seconds=report['cpu_seconds'], reads=report['reads_by_purpose'],
                          test_paths_opened=report['test_paths_opened']), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except G3Failure as exc:
        record_failure(exc)
        print(json.dumps(dict(failure=exc.category, message=str(exc), details=encode(exc.details)),
                         ensure_ascii=False, default=str))
        sys.exit(2)
    except Exception as exc:
        record_failure(exc)
        raise
