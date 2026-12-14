"""SUPP_GRU_DT_V1 entry: GRU long-rest error with the output step capped at Delta t_max.

Sealed 2026-11-06T08:31:34Z.  Section 0 0b65f67f...a467 (8244 B), protocol section
8f9bc228...8341 (4557 B); both re-hashed at start by unique whole-line delimiters.

    python -B execution_stage3/gru_dt/gru_dt.py --unit
    python -B execution_stage3/gru_dt/gru_dt.py --smoke --out <new dir>
    python -B execution_stage3/gru_dt/gru_dt.py --engineering --out <new dir>   (author authorization)
    python -B execution_stage3/gru_dt/gru_dt.py --s1-list --out <new file>
    python -B execution_stage3/gru_dt/gru_dt.py --formal ...                     (refused, see README)

No mode opens a test path, a test truth file, or runs a model on a test card.  Test cards are
built from the sealed path registry (card parameters only) for node counts.  Section 0.8
(tau at Delta t_max) waits for the main spectrum program (author decision 2026-11-07).
"""
import os
import sys

sys.dont_write_bytecode = True
from pathlib import Path, PurePosixPath

ROOT_PATH = Path(__file__).resolve().parents[2]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))
# g3_common sets every BLAS/OMP thread variable to 1 before numpy/torch are imported.
from main_benchmark.g3_common import (ROOT, require, G3Failure, sha_bytes, sha_file, sealed_range,
                                      encode, dump_new, environment, utc)
import argparse
import io
import json
import math
import platform
import struct
import time
import numpy as np
import torch
from main_benchmark import learning_data
from main_benchmark.learning_data import LearningInputs, MODELS
from main_benchmark.learning_models import NeuralModel, torch_evaluate, initialize
from execution_stage1.dataset_paths import all_core_specs
import m2.verification_paths   # loaded lazily inside all_core_specs; imported here so the start-up hash check covers it
from execution_stage1.common import geometric
from m1s.m1s_adapter import event_table, output_table
from m1s.run_verification import square

HERE = Path(__file__).resolve().parent
ENTRY = Path(__file__).resolve()
PROTOCOL = ROOT/'SUPP_GRU_DT_V1_DRAFT.md'
SEALS = (
    ('section0', '## 0. 预测、判定规则与范围',
     '-----8<----- SUPP_GRU_DT_V1 第 0 节结束 -----8<-----', 8244,
     '0b65f67fdd5f4db2ef4837a9b6a54df900f8ed0e01ab6220b1394130b4f4a467'),
    ('protocol', '## 1. 协议正文',
     '-----8<----- SUPP_GRU_DT_V1 协议节结束 -----8<-----', 4557,
     '8f9bc22889d3facaa1c2ba99ac4c87df376b51f0774b759042e64c5a4dc38341'))
PURPOSE = 'supp_gru_dt'
FORMAL_ENABLED = False   # constant; this version always refuses --formal (author: tests not opened, 0.8 paused)
# READS purpose = protocol clause the read serves (train/validation only; tests are rejected).
P12, P13, PSMOKE, PFORMAL = (PURPOSE+':1.2 nodes', PURPOSE+':1.3 forward',
                              PURPOSE+':smoke error pipeline', PURPOSE+':1.4 formal test truth')
DT_MAX_HEX = '0x1.6bcc41e900000p-2'          # 0.3: .01 x 1.25^16 by the generator's chain
UNDEF = '不可定义'
NS = (4, 8, 16, 32, 64)
# 0.4: sealed decimals are used for decisions (author 2026-11-07: "用条文印出的值").
DELTA = {'main': 0.125, 'F0': 0.180, 'S1': 0.212}
BOOLEAN_UT = (5, 20, 50, 200, 1000)          # 0.5 overall verdict; UT 10 descriptive only
FORMAL_RUN = ROOT/'m1/runs/20261031-061224-575372_FORMAL'
S1_RETURN = ROOT/'S1_PHASE1_RETURN_20261103/20261103-071511-485516_S1_TRAIN_PHASE1'
FAMILIES = {
    'main': dict(data='M1/main', seeds=tuple(range(0, 5)), run=FORMAL_RUN,
                 task='M1_main_GRU_N{n:02d}_seed{s:02d}_c10',
                 tests={5: 'main/axis_UT/07', 10: 'main/axis_UT/08', 20: 'main/axis_UT/09',
                        50: 'main/axis_UT/10', 200: 'main/axis_UT/11', 1000: 'main/axis_UT/12'}),
    'F0': dict(data='M1/S2/F0', seeds=tuple(range(20, 25)), run=FORMAL_RUN,
               task='M1_S2_F0_GRU_N{n:02d}_seed{s:02d}_c10',
               tests={5: 'S2/axis/07', 10: 'S2/axis/08', 20: 'S2/axis/09',
                      50: 'S2/axis/10', 200: 'S2/axis/11', 1000: 'S2/axis/12'}),
    # S1 checkpoints stay on the new machine; JOURNAL/RESULT/MANIFEST are local (1.1).
    'S1': dict(data='M1/main', seeds=tuple(range(10, 15)), run=S1_RETURN,
               task='M1_main_GRU_S1_N{n:02d}_seed{s:02d}_c10',
               tests={200: 'S1/new_prefix/00'}),
}
# 1.6 per-rest step counts D / D' and per-path totals.
TABLE_16 = {5: (24, 27), 10: (34, 41), 20: (54, 69), 50: (114, 153), 200: (414, 576), 1000: (2014, 2827)}
TOTALS_16 = dict(axis=(57880, 78660), S1=(9880, 13120))
# Project files this entry imports (read-only), pinned when the entry was written.
PINNED = {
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
    'main_benchmark/g3_common.py': '0a6852a3f100d319f88927340b14f0ece45d72a6a22e41e40496797f2a24d0c3',
    'main_benchmark/learning_data.py': '29696ac40197b78cb6b909a14189ac6e92fd45262b409bb47cd2a72f42b2f3b9',
    'main_benchmark/learning_models.py': '29b090bb1c962a1e2184e53b8d2fd19fd9facc7a2540a7989dfd15f9381b1f9b',
    'm2/verification_paths.py': '90262244187edd7a16a889173f9ea546080e2070fe5894ecc25db6dda63a70c7',
}


# ------------------------------------------------------------------ generic (m3_dt may import)
def verify_seals(protocol, seals):
    """Whole-line unique delimiters, UTF-8, CRLF->LF, inclusive, LF-joined plus final LF."""
    out = {}
    for key, start, end, size, expected in seals:
        row = sealed_range(protocol, start, end, expected)
        require(row['bytes'] == size, 'Sealed-range byte count mismatch', key=key, bytes=row['bytes'])
        out[key] = dict(row, start=start, end=end, expected_bytes=size)
    return out


def project_modules(exclude=()):
    """Every loaded module whose source file lies inside the project root."""
    rows = {}
    skip = {Path(p).resolve() for p in exclude}
    for mod in list(sys.modules.values()):
        f = getattr(mod, '__file__', None)
        if not f or not os.path.isabs(f):
            continue
        p = Path(f).resolve()
        if p.is_relative_to(ROOT) and p not in skip:
            rows[p.relative_to(ROOT).as_posix()] = sha_file(p)
    return rows


def verify_imports(pinned, exclude=()):
    """Refuse to run if any imported project file is unpinned or changed."""
    actual = project_modules(exclude)
    unpinned = sorted(set(actual)-set(pinned))
    changed = sorted(k for k in actual if k in pinned and actual[k] != pinned[k])
    require(not unpinned and not changed, 'Imported project file not pinned or changed; refusing to run',
            unpinned=unpinned, changed=changed)
    return actual


def verify_binding_code(binding, imported):
    """main_benchmark files imported here must equal the code hashes bound into the run MANIFEST."""
    bound = binding['code_sha256']
    rows = {}
    for rel, digest in imported.items():
        if rel.startswith('main_benchmark/'):
            name = rel.split('/', 1)[1]
            if name in bound:
                require(bound[name] == digest, 'Imported main_benchmark file differs from run MANIFEST',
                        file=rel, manifest=bound[name], actual=digest)
                rows[rel] = digest
    unbound = sorted(r for r in imported if r.startswith('main_benchmark/') and r not in rows)
    require(not unbound, 'Imported main_benchmark file absent from run MANIFEST code_sha256; refusing to run',
            unbound=unbound)
    return dict(checked=rows)


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_checkpoint(task_dir, *, family, model, n, seed, npz_dir=None):
    """Best-validation parameters (best_theta) of a formal task, hash-checked against JOURNAL.

    task_dir holds RESULT.json and checkpoints/{JOURNAL.jsonl, MANIFEST.json}; npz files are
    read from npz_dir (same layout) when given, e.g. for checkpoints retrieved from the new machine.
    """
    task_dir = Path(task_dir)
    ck = task_dir/'checkpoints'
    npz_ck = (Path(npz_dir)/task_dir.name/'checkpoints') if npz_dir is not None else ck
    journal = [json.loads(x) for x in (ck/'JOURNAL.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    finals = [r for r in journal if r['event'] == 'final']
    require(len(finals) == 1 and journal[-1] is finals[0], 'Exactly one final checkpoint, last in JOURNAL')
    final = finals[0]
    binding = read_json(ck/'MANIFEST.json')
    require((binding['family'], binding['model'], binding['N'], binding['seed']) == (family, model, n, seed),
            'Checkpoint binding identity mismatch', task=str(task_dir))
    result = read_json(task_dir/'RESULT.json')
    state = result['state']
    require(result['family'] == family and result['model'] == model and result['N'] == n
            and result['seed'] == seed, 'RESULT identity mismatch', task=str(task_dir))
    best_epoch = state['best_epoch']
    path = npz_ck/final['file']
    if not path.is_file():
        return dict(status='MISSING', file=str(path), expected_sha256=final['sha256'],
                    best_epoch=best_epoch, task=task_dir.name, binding=binding)
    raw = path.read_bytes()
    digest = sha_bytes(raw)
    require(digest == final['sha256'], 'Checkpoint SHA256 differs from JOURNAL', file=str(path))
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        meta = json.loads(z['metadata'].tobytes())
        best = z['best_theta'].copy()
        theta = z['theta'].copy()
    require(meta['binding'] == binding, 'Checkpoint metadata binding differs from MANIFEST')
    require(meta['event'] == 'final' and meta['best_epoch'] == best_epoch, 'Final checkpoint best epoch')
    require(np.array_equal(theta, best), 'Final theta is not the restored best_theta')
    mc3 = state['mc3']['best']
    require(mc3 is not None and float.fromhex(mc3['hex']) == meta['mc3']['best'],
            'RESULT mc3 best differs from checkpoint')
    require(best.dtype == np.float64 and np.all(np.isfinite(best)), 'Invalid best_theta')
    # Cross-check: the snapshot written at best_epoch carries the same parameters.
    cross = [r for r in journal if r['epoch'] == best_epoch and r['event'] in ('epoch', 'epoch0')]
    require(len(cross) == 1, 'Best-epoch snapshot missing from JOURNAL')
    cross_path = npz_ck/cross[0]['file']
    cross_row = dict(file=cross[0]['file'], sha256=cross[0]['sha256'], status='MISSING')
    if cross_path.is_file():
        raw2 = cross_path.read_bytes()
        require(sha_bytes(raw2) == cross[0]['sha256'], 'Best-epoch snapshot SHA256 differs from JOURNAL')
        with np.load(io.BytesIO(raw2), allow_pickle=False) as z:
            require(np.array_equal(z['theta'], best), 'best_theta differs from best-epoch snapshot theta')
        cross_row['status'] = 'EQUAL'
    return dict(status='OK', theta=best, file=final['file'], sha256=digest, best_epoch=best_epoch,
                mc3_best=meta['mc3']['best'], binding=binding, best_epoch_snapshot=cross_row,
                task=task_dir.name, path=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))


def device():
    """Machine fingerprint for MANIFEST (same fields as the S1 entry, no extra imports)."""
    cpu = None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    except (OSError, ImportError):
        pass
    return dict(node=platform.node(), cpu=cpu, os=platform.platform(), python=sys.version,
                numpy=np.__version__, torch=torch.__version__, torch_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(),
                torch_cpu_capability=torch.backends.cpu.get_cpu_capability())


def thread_setup():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, 'Torch threads must be 1')
    torch.set_default_dtype(torch.float64)
    env = environment()
    require(all(env['threads'].get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS')), 'Thread environment variables must be 1')
    return env


def write_manifest(out, *, mode, seals, entry_sha, imported, checkpoints, extra=None,
                   protocol=PROTOCOL, entry=ENTRY, pinned=PINNED):
    """MANIFEST.json; re-checks imports at write time so lazily loaded project files are covered."""
    final = verify_imports(pinned, exclude=[entry])
    require(sha_file(entry) == entry_sha, 'Entry changed during the run')
    payload = dict(utc=utc(), mode=mode, protocol=Path(protocol).relative_to(ROOT).as_posix(),
                   seals=seals, entry=dict(path=Path(entry).relative_to(ROOT).as_posix(), sha256=entry_sha),
                   imported_sha256=final, imported_at_start=sorted(imported), checkpoints=checkpoints,
                   environment=environment(), device=device(), command=[sys.executable, '-B']+sys.argv)
    if extra:
        payload.update(extra)
    dump_new(Path(out)/'MANIFEST.json', payload)
    return payload


class SuppInputs(LearningInputs):
    """G2-whitelist reader that admits validation paths for one supplement purpose.

    learning_data's own rule (validation only for mc2/mc3) is unchanged; this subclass keeps the
    test rejection index, the whitelist and the per-file SHA256 check, and records the purpose.
    """
    def __init__(self, purposes):
        super().__init__()
        self.supp_purposes = frozenset(purposes)

    def role(self, relative, family, purpose='train'):
        if purpose not in self.supp_purposes:
            return super().role(relative, family, purpose)
        require(relative not in self.tests and relative in self.whitelist,
                'Dataset path rejected before opening')
        r = self.whitelist[relative]
        parts = PurePosixPath(relative).parts
        require('..' not in parts and not PurePosixPath(relative).is_absolute()
                and r['family'] == family and family in MODELS and r['role'] in ('train', 'validation'),
                'Unsafe family/path/role')
        return r

    def reads_by_purpose(self):
        out = {}
        for r in self.reads:
            out[r['purpose']] = out.get(r['purpose'], 0)+1
        return out


def bits(x):
    return struct.unpack('<q', struct.pack('<d', float(x)))[0]


def bit_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and bool(np.all(a.view(np.int64) == b.view(np.int64))) \
        if a.dtype == np.float64 else (a.shape == b.shape and bool(np.array_equal(a, b)))


def median(values):
    v = sorted(values)
    n = len(v)
    require(n > 0, 'Empty median')
    return v[n//2] if n % 2 else (v[n//2-1]+v[n//2])/2


def ext_ratio(num, den):
    """Extended reals (author 2026-11-07, as SUPP_M3_DT 0.5(A)): x/0=+inf, 0/x=0, 0/0 undefined."""
    if num == UNDEF or den == UNDEF:
        return UNDEF
    require(num >= 0 and den >= 0, 'Ratio of negative error medians')
    if den == 0:
        return UNDEF if num == 0 else math.inf
    return num/den


def ext_log10(x):
    if x == UNDEF:
        return UNDEF
    return -math.inf if x == 0 else math.inf if x == math.inf else math.log10(x)


def spearman(x, y):
    """Main protocol §6: ties average rank, +inf ties share the maximum rank; constant ranks undefined."""
    def ranks(v):
        n = len(v)
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.]*n
        i = 0
        while i < n:
            j = i
            while j+1 < n and v[order[j+1]] == v[order[i]]:
                j += 1
            value = float(j+1) if v[order[i]] == math.inf else (i+j+2)/2
            for k in range(i, j+1):
                r[order[k]] = value
            i = j+1
        return r
    require(len(x) == len(y) and all(a != UNDEF for a in x+y), 'Spearman input')
    if len(x) < 2:
        return UNDEF
    rx, ry = ranks(list(x)), ranks(list(y))
    if len(set(rx)) == 1 or len(set(ry)) == 1:
        return UNDEF
    mx, my = math.fsum(rx)/len(rx), math.fsum(ry)/len(ry)
    sxy = math.fsum((a-mx)*(b-my) for a, b in zip(rx, ry))
    sxx = math.fsum((a-mx)**2 for a in rx)
    syy = math.fsum((b-my)**2 for b in ry)
    return sxy/math.sqrt(sxx*syy)


# ------------------------------------------------------------------ discretization (0.3, 1.2)
def dt_max():
    step = .01
    for _ in range(16):
        step = min(.5, step*1.25)          # same chain as execution_stage1.common.geometric
    require(step.hex() == DT_MAX_HEX, 'Delta t_max chain hex mismatch', hex=step.hex())
    return step


def geometric_cap(start, end, cap):
    """Line-by-line execution_stage1.common.geometric with the rest cap .5 as a parameter."""
    vals, local, step = [], 0.0, .01
    while local + step < end-start:
        local += step
        vals.append(start+local)
        step = min(cap, step*1.25)
    vals.append(end)
    require(all(b > a for a, b in zip([start]+vals[:-1], vals)), 'float64 node representation failure')
    return vals


def output_table_cap(events, phases, cap):
    """Line-by-line m1s.m1s_adapter.output_table with geometric -> geometric_cap(.., cap).

    Also returns the per-segment node index lists used for L and C.
    """
    times = [0.]; left = [events[0][1]]; right = [events[0][2]]; cursors = [0]
    segments = []
    for j, ((a, _, qa), (b, qb, qr)) in enumerate(zip(events, events[1:])):
        duration = float(phases[j][0]) if phases is not None else b-a
        rest = qa == qb == 0.
        if rest:
            local = geometric_cap(0., duration, cap)
            tail = [b if k == len(local)-1 else a+x for k, x in enumerate(local)]
        else:
            n = int(math.ceil(duration/.01))
            tail = [b if k == n else a+k*.01 for k in range(1, n+1)]
        first = len(times)
        for x in tail:
            q = qb if x == b else qa+(qb-qa)*(x-a)/(b-a)
            times.append(x); left.append(q); right.append(qr if x == b else q)
            cursors.append(j+1 if x == b else j)
        segments.append(dict(j=j, a=a, b=b, rest=rest, duration=duration, nodes=list(range(first, len(times)))))
    require(bool(np.all(np.diff(times) > 0)), 'output representation failure')
    return dict(t=np.array(times), qL=np.array(left), qR=np.array(right), event=np.array(cursors),
                segments=segments)


def discretizations(phases):
    events = event_table(phases)
    d = output_table_cap(events, phases, .5)
    dp = output_table_cap(events, phases, dt_max())
    return events, d, dp


def l_nodes(table):
    """0.3 L: nodes (a, b] of every loading segment immediately following a rest (author: (a, b])."""
    segs = table['segments']
    out = []
    for prev, seg in zip(segs, segs[1:]):
        if not seg['rest'] and prev['rest']:
            out.extend(seg['nodes'])
    return out


def l_nodes_test(table, ut):
    """Test cards: loading of cycles 2-20, each right after a rest of duration UT; checked."""
    segs = table['segments']
    loads = [s for s in segs if not s['rest']]
    require(len(segs) == 40 and len(loads) == 20, 'Test card must have 20 load/rest cycles')
    for k, seg in enumerate(loads[1:], start=1):
        prev = segs[seg['j']-1]
        require(prev['rest'] and prev['duration'] == float(ut), 'Cycle %d not preceded by UT rest' % (k+1))
    idx = l_nodes(table)
    require(idx == [i for s in loads[1:] for i in s['nodes']], 'L node set construction')
    return idx


def common_nodes(d, dp):
    """C: nodes whose float64 times are bitwise equal in D and D'; returns (D index, D' index)."""
    where = {bits(x): i for i, x in enumerate(d['t'])}
    pairs = [(where[bits(x)], j) for j, x in enumerate(dp['t']) if bits(x) in where]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def map_to_d(d, dp, idx_dp):
    """D' node indices -> D indices by bitwise time; every node must exist in D (L, C only)."""
    where = {bits(x): i for i, x in enumerate(d['t'])}
    require(all(bits(dp['t'][j]) in where for j in idx_dp), 'D-prime node absent from D grid')
    return [where[bits(dp['t'][j])] for j in idx_dp]


def rest_common_counts(d, dp):
    cd, _ = common_nodes(d, dp)
    cset = set(cd)
    rows = []
    for sd, sp in zip(d['segments'], dp['segments']):
        require(sd['j'] == sp['j'] and sd['rest'] == sp['rest'], 'Segment alignment')
        common = sum(1 for i in sd['nodes'] if i in cset)
        rows.append(dict(j=sd['j'], rest=sd['rest'], steps_D=len(sd['nodes']), steps_Dp=len(sp['nodes']),
                         common=common))
    return rows


# ------------------------------------------------------------------ forward and error (1.3, 0.3)
def table_path(table):
    return dict(t=table['t'], x=table['qL'], xr=table['qR'])


def gru_forward(module, theta, table, norm):
    """main_benchmark NeuralModel('GRU').forward on (x_k+, x_(k+1)-, log10 dt) from the node table."""
    module.set_theta(theta)
    with torch.no_grad():
        y = module(table_path(table), norm)
    out = y.detach().numpy().copy()
    require(out.shape == table['t'].shape and np.all(np.isfinite(out)), 'Non-finite GRU output', 'nonfinite')
    return out


def rel_l2(pred, target, rms):
    """§6 node relative L2, no time weight, no epsilon; same form as the training loss."""
    residual = (np.asarray(pred)-np.asarray(target))/rms
    den = float(np.linalg.norm(np.asarray(target)/rms))
    if den == 0:
        return UNDEF
    return float(np.linalg.norm(residual))/den


def cell_errors(pred_d, pred_dp, truth_d, d, dp, l_d, rms):
    """e_L(D), e_L(D'), e_C(D), e_C(D') for one model and one card.  Truth lives on the D grid."""
    l_bits = {bits(d['t'][i]) for i in l_d}
    l_dp = [j for j in range(len(dp['t'])) if bits(dp['t'][j]) in l_bits]
    l_from_dp = map_to_d(d, dp, l_dp)
    require(l_from_dp == l_d, 'L node set differs between D and D-prime')
    c_d, c_dp = common_nodes(d, dp)
    out = dict(
        e_L_D=rel_l2(pred_d[l_d], truth_d[l_d], rms),
        e_L_Dp=rel_l2(pred_dp[l_dp], truth_d[l_d], rms),
        e_C_D=rel_l2(pred_d[c_d], truth_d[c_d], rms),
        e_C_Dp=rel_l2(pred_dp[c_dp], truth_d[c_d], rms),
        nodes_L=len(l_d), nodes_C=len(c_d))
    return out


# ------------------------------------------------------------------ decision rules (0.5, 0.6)
TIERS = ('Δt 无影响', 'Δt 有部分贡献', '主要来自 Δt')
WORSE = '限制后变差'


def tier(R, delta):
    """0.5 three tiers plus the separately listed 'worse'; R from ext_ratio."""
    if R == UNDEF:
        return UNDEF
    hi, lo1, lo2 = 10.0**delta, 10.0**(-delta), 10.0**(-2*delta)
    if R > hi:
        return WORSE
    if R >= lo1:
        return TIERS[0]
    if R >= lo2:
        return TIERS[1]
    return TIERS[2]


def tier_margins(R, delta):
    lr = ext_log10(R)
    if lr == UNDEF:
        return UNDEF
    return {'log10R': lr, 'log10R-delta': lr-delta, 'log10R+delta': lr+delta, 'log10R+2delta': lr+2*delta}


def overall(tiers_by_ut, family):
    """0.5: >=4 of the 5 boolean UTs in one tier; S1 has only UT 200 and takes that tier."""
    if family == 'S1':
        require(set(tiers_by_ut) == {200}, 'S1 has only UT 200')
        return dict(verdict=tiers_by_ut[200], counts=None, by_ut={200: tiers_by_ut[200]})
    require(all(u in tiers_by_ut for u in BOOLEAN_UT), 'Missing boolean UT')
    counts = {t: sum(1 for u in BOOLEAN_UT if tiers_by_ut[u] == t) for t in TIERS}
    top = [t for t in TIERS if counts[t] >= 4]
    require(len(top) <= 1, 'Two tiers with >=4 of 5')
    return dict(verdict=top[0] if top else '混合', counts=counts,
                by_ut={u: tiers_by_ut[u] for u in BOOLEAN_UT})


def still_rising(m, delta):
    """0.6 on m(UT), UT in {5,20,50,200,1000}.  rho or ratio undefined -> '不确定' (author 2026-11-07)."""
    require(set(m) == set(BOOLEAN_UT), '0.6 needs the five boolean UTs')
    if any(m[u] == UNDEF for u in BOOLEAN_UT):
        return dict(result='不确定', rho=UNDEF, ratio=UNDEF, margins=UNDEF)
    rho = spearman([float(u) for u in BOOLEAN_UT], [m[u] for u in BOOLEAN_UT])
    ratio = ext_ratio(m[1000], m[5])
    lim = 10.0**delta
    margins = dict(rho_minus_0p8=UNDEF if rho == UNDEF else rho-.8,
                   log10ratio_minus_delta=UNDEF if ratio == UNDEF else ext_log10(ratio)-delta)
    if rho == UNDEF or ratio == UNDEF:
        result = '不确定'
    elif rho >= .8 and ratio >= lim:
        result = '仍上升'
    elif ratio < lim:
        result = '不再上升'
    else:
        result = '不确定'
    return dict(result=result, rho=rho, ratio=ratio, margins=margins)


def decide(table_rows, families):
    """TABLE rows -> DECISION (0.5, 0.6).  Rows: family, N, seed, UT, e_L_D, e_L_Dp, e_C_D, e_C_Dp."""
    out = {}
    for fam in families:
        delta = DELTA[fam]
        uts = sorted(FAMILIES[fam]['tests'])
        per_ut = {}
        for u in uts:
            rows = [r for r in table_rows if r['family'] == fam and r['UT'] == u]
            require(len(rows) == 25 and len({(r['N'], r['seed']) for r in rows}) == 25,
                    'Each family/UT needs all 25 models', family=fam, UT=u)
            def med(key):
                vals = [r[key] for r in rows]
                return UNDEF if any(v == UNDEF for v in vals) else median(vals)
            mL_D, mL_Dp, mC_D, mC_Dp = (med(k) for k in ('e_L_D', 'e_L_Dp', 'e_C_D', 'e_C_Dp'))
            R = ext_ratio(mL_Dp, mL_D)
            RC = ext_ratio(mC_Dp, mC_D)
            per_ut[u] = dict(median_e_L_D=mL_D, median_e_L_Dp=mL_Dp, median_e_C_D=mC_D, median_e_C_Dp=mC_Dp,
                             R=R, tier=tier(R, delta), margins=tier_margins(R, delta),
                             R_C_descriptive=RC, R_C_tier_descriptive=tier(RC, delta),
                             role='boolean' if u in BOOLEAN_UT else 'descriptive')
        fam_out = dict(delta=delta, per_UT=per_ut,
                       overall=overall({u: per_ut[u]['tier'] for u in uts if u in BOOLEAN_UT}, fam),
                       UT200_tier=per_ut[200]['tier'])
        if fam in ('main', 'F0'):
            fam_out['rising_Dp'] = still_rising({u: per_ut[u]['median_e_L_Dp'] for u in BOOLEAN_UT}, delta)
            fam_out['rising_D_descriptive'] = still_rising({u: per_ut[u]['median_e_L_D'] for u in BOOLEAN_UT}, delta)
        out[fam] = fam_out
    out['notes'] = ['Zero/inf/0-0 handling follows SUPP_M3_DT_V1 0.5(A) by author decision 2026-11-07; '
                    'not in the sealed SUPP_GRU_DT_V1 text.',
                    'Section 0.8 tau and D are produced in the main-spectrum step (pending main spectrum program).']
    return out


# ------------------------------------------------------------------ delta recomputation (0.4)
def delta_from_results(fam):
    """0.4: per N, log10(max/min) of the 5 seeds' best mc3 validation error; median over N."""
    spec = FAMILIES[fam]
    per_n = {}
    for n in NS:
        vals = []
        for s in spec['seeds']:
            r = read_json(spec['run']/spec['task'].format(n=n, s=s)/'RESULT.json')
            vals.append(float.fromhex(r['state']['mc3']['best']['hex']))
        per_n[n] = math.log10(max(vals)/min(vals))
    full = median(list(per_n.values()))
    return dict(per_N=per_n, full=full, printed=DELTA[fam], rounded=f'{full:.3f}',
                matches=f'{full:.3f}' == f'{DELTA[fam]:.3f}')


# ------------------------------------------------------------------ registry helpers
def registry():
    specs, _, _ = all_core_specs()
    out = {}
    for s in specs:
        rel = s['material']+'/'+s['key']          # = G2 relative_path
        require(rel not in out, 'Duplicate spec key')
        out[rel] = s
    return out


def same_phases(a, b):
    return len(a) == len(b) and all(len(x) == len(y) and all(bits(u) == bits(v) for u, v in zip(x, y))
                                    for x, y in zip(a, b))


def check_card_table(spec):
    """1.2c for one test card (card parameters only): D equals the generator's output table; counts."""
    phases = spec['phases']
    events, d, dp = discretizations(phases)
    ref = output_table(events, phases)
    for k in ('t', 'qL', 'qR', 'event'):
        require(bit_equal(d[k], ref[k]), 'D differs from generator output_table', key=spec['key'], array=k)
    rows = rest_common_counts(d, dp)
    return events, d, dp, rows


# ------------------------------------------------------------------ unit tests (constructed only)
def unit_tests():
    log = []
    def ok(name, cond, **info):
        require(bool(cond), 'Unit test failed: '+name, **info)
        log.append(dict(test=name, passed=True, **{k: v for k, v in info.items()}))
    # Delta t_max chain and the cap.
    dm = dt_max()
    ok('dt_max hex', dm.hex() == DT_MAX_HEX, value=dm)
    steps, s = [], .01
    for _ in range(20):
        steps.append(s); s = min(.5, s*1.25)
    ok('dt_max is the 17th step of the generator chain (.5 cap first reached at the 19th)',
       steps[16] == dm and steps[17] < .5 and steps[18] == .5)
    ok('geometric_cap(.., .5) reproduces execution_stage1.common.geometric',
       all(geometric_cap(0., u, .5) == geometric(0., u) for u in (.2, 2., 5., 200., 1000.))
       and geometric_cap(37.5, 237.5, .5) == geometric(37.5, 237.5))
    for dur in (.2, .7, 1.736, 2., 5., 200.):
        a, b = geometric_cap(0., dur, .5), geometric_cap(0., dur, dm)
        ok('first 17 rest nodes and the end are bitwise common, dur=%g' % dur,
           [bits(x) for x in a[:17]] == [bits(x) for x in b[:17]] and bits(a[-1]) == bits(b[-1]))
        widths = np.diff([0.]+b)
        # node differences carry float64 subtraction rounding; the generator step itself is <= cap
        ok("D' widths <= dt_max up to node rounding, dur=%g" % dur,
           bool(np.all(widths <= dm+4*np.spacing(dur))))
    # Training-range rests (UT <= 2 s): D' == D.
    for dur in (.2, .5, 1., 1.5, 2.):
        ok('UT<=2 s: D-prime equals D, dur=%g' % dur, geometric_cap(0., dur, dm) == geometric_cap(0., dur, .5))
    # Constructed 3-cycle card: L and C sets.
    phases = square(450., .3, 6.3, 3)
    events, d, dp = discretizations(phases)
    rows = rest_common_counts(d, dp)
    rest_rows = [r for r in rows if r['rest']]
    ok('constructed card: each rest has 17+1 common nodes', all(r['common'] == 18 for r in rest_rows), rows=rest_rows)
    ok('constructed card: all loading nodes common', all(r['common'] == r['steps_D'] == r['steps_Dp']
                                                         for r in rows if not r['rest']))
    l_d = l_nodes(d)
    ok('constructed card: L = cycles 2-3 loading nodes (a,b]', len(l_d) == 2*30 and
       all(d['t'][i] > d['segments'][2]['a'] for i in l_d[:30]))
    ok('L excludes the reload event node a', all(bits(d['t'][i]) != bits(d['segments'][2]['a']) for i in l_d))
    # Ratios and tiers, including zero, +inf, undefined and exact boundaries.
    ok('ratio 0/0 undefined', ext_ratio(0., 0.) == UNDEF)
    ok('ratio x/0 = +inf', ext_ratio(1e-3, 0.) == math.inf)
    ok('ratio 0/x = 0', ext_ratio(0., 1e-3) == 0.)
    ok('ratio undefined input', ext_ratio(UNDEF, 1.) == UNDEF)
    d0 = DELTA['main']
    cases = [(1., TIERS[0]), (10.0**d0, TIERS[0]), (np.nextafter(10.0**d0, 2.), WORSE),
             (10.0**(-d0), TIERS[0]), (np.nextafter(10.0**(-d0), 0.), TIERS[1]),
             (10.0**(-2*d0), TIERS[1]), (np.nextafter(10.0**(-2*d0), 0.), TIERS[2]),
             (0., TIERS[2]), (math.inf, WORSE), (UNDEF, UNDEF), (.5623, TIERS[2]), (.5624, TIERS[1])]
    for R, want in cases:
        ok('tier(%r)' % (R,), tier(float(R) if R != UNDEF else R, d0) == want, got=tier(R, d0))
    # Overall verdict.
    T0, T1, T2 = TIERS
    ok('overall 4 none + 1 partial', overall({5: T1, 20: T0, 50: T0, 200: T0, 1000: T0}, 'main')['verdict'] == T0)
    ok('overall 3+2 mixed', overall({5: T1, 20: T1, 50: T0, 200: T0, 1000: T0}, 'main')['verdict'] == '混合')
    ok('overall 4 worse is mixed (worse is not a tier)',
       overall({5: WORSE, 20: WORSE, 50: WORSE, 200: WORSE, 1000: T0}, 'main')['verdict'] == '混合')
    ok('overall undefined counts as no tier',
       overall({5: UNDEF, 20: T2, 50: T2, 200: T2, 1000: T2}, 'main')['verdict'] == T2)
    ok('overall 3 tiers + 2 undefined mixed',
       overall({5: UNDEF, 20: UNDEF, 50: T2, 200: T2, 1000: T2}, 'main')['verdict'] == '混合')
    ok('S1 takes its single UT', overall({200: WORSE}, 'S1')['verdict'] == WORSE)
    # Spearman and 0.6.
    ok('spearman monotone = 1', spearman([1., 2., 3., 4., 5.], [.1, .2, .3, .4, .5]) == 1.)
    # ranks y = (1.5, 1.5, 3, 4, 5): Pearson on ranks = 9.5/sqrt(10*9.5)
    ok('spearman ties average rank', abs(spearman([1., 2., 3., 4., 5.], [1., 1., 2., 3., 4.]) -
                                         9.5/math.sqrt(95.)) < 1e-15)
    # main §6 "∞并列最大秩": ranks y = (1, 2, 3, 5, 5); Pearson on ranks = 11/sqrt(10*12.8)
    ok('spearman +inf ties share the maximum rank',
       abs(spearman([1., 2., 3., 4., 5.], [.1, .2, .3, math.inf, math.inf])-11/math.sqrt(128.)) < 1e-15)
    ok('spearman constant undefined', spearman([1., 2., 3.], [1., 1., 1.]) == UNDEF)
    lim = 10.0**d0
    base = {5: .01, 20: .02, 50: .03, 200: .04, 1000: .05}
    ok('0.6 rising', still_rising(base, d0)['result'] == '仍上升')
    ok('0.6 ratio exactly 10^delta rising', still_rising({5: .01, 20: .011, 50: .012, 200: .013,
                                                         1000: .01*lim}, d0)['result'] in ('仍上升',))
    ok('0.6 flat -> not rising', still_rising({5: .01, 20: .02, 50: .01, 200: .012, 1000: .012}, d0)['result'] == '不再上升')
    ok('0.6 rho < .8 with large ratio -> uncertain',
       still_rising({5: .01, 20: .5, 50: .4, 200: .02, 1000: .3}, d0)['result'] == '不确定')
    ok('0.6 rho undefined (constant) -> uncertain', still_rising({u: .01 for u in BOOLEAN_UT}, d0)['result'] == '不确定')
    ok('0.6 ratio 0/0 -> uncertain', still_rising({5: 0., 20: 0., 50: 0., 200: .1, 1000: 0.}, d0)['result'] == '不确定')
    ok('0.6 m(5)=0 ratio +inf, rho 1 -> rising', still_rising({5: 0., 20: .1, 50: .2, 200: .3, 1000: .4}, d0)['result'] == '仍上升')
    ok('0.6 undefined m -> uncertain', still_rising({5: UNDEF, 20: .1, 50: .2, 200: .3, 1000: .4}, d0)['result'] == '不确定')
    # decide() on a constructed TABLE.
    rows = []
    for fam in ('main', 'F0', 'S1'):
        for u in FAMILIES[fam]['tests']:
            for n in NS:
                for s in FAMILIES[fam]['seeds']:
                    e = .01*(1+n/100+s/1000)*(1+u/1000)
                    rows.append(dict(family=fam, N=n, seed=s, UT=u, e_L_D=e, e_L_Dp=e*.9,
                                     e_C_D=e, e_C_Dp=e))
    dec = decide(rows, ('main', 'F0', 'S1'))
    ok('decide constructed: R=.9 -> no effect', dec['main']['overall']['verdict'] == T0 and
       dec['S1']['overall']['verdict'] == T0 and abs(dec['main']['per_UT'][5]['R']-.9) < 1e-12)
    ok('decide constructed: rising D-prime', dec['main']['rising_Dp']['result'] in ('仍上升', '不再上升', '不确定'))
    # Median of 25 and median with UNDEF.
    ok('median of 25 is the 13th', median(list(range(25))) == 12)
    # Hash-binding and formal refusal (Astra MUST_FIX 2026-11-07).
    imported = {'main_benchmark/learning_models.py': 'a'*64, 'main_benchmark/g3_common.py': 'b'*64, 'm1/x.py': 'c'*64}
    def raises(fn, category=None):
        try:
            fn()
        except G3Failure as exc:
            return category is None or exc.category == category
        return False
    ok('binding: file absent from MANIFEST code_sha256 is rejected',
       raises(lambda: verify_binding_code({'code_sha256': {'g3_common.py': 'b'*64}}, imported)))
    ok('binding: changed hash is rejected',
       raises(lambda: verify_binding_code({'code_sha256': {'g3_common.py': 'b'*64, 'learning_models.py': 'd'*64}}, imported)))
    ok('binding: all present and equal passes',
       verify_binding_code({'code_sha256': {'g3_common.py': 'b'*64, 'learning_models.py': 'a'*64}}, imported)['checked']
       == {k: v for k, v in imported.items() if k.startswith('main_benchmark/')})
    ok('formal: FORMAL_ENABLED is the constant False', FORMAL_ENABLED is False)
    ok('formal: gate refuses',
       raises(lambda: formal_gate(argparse.Namespace(test_open_record=None, tau_table=None, s1_checkpoints=None)),
              'formal_refused'))
    return log


# ------------------------------------------------------------------ modes
def setup(mode):
    env = thread_setup()
    seals = verify_seals(PROTOCOL, SEALS)
    entry_sha = sha_file(ENTRY)
    imported = verify_imports(PINNED, exclude=[ENTRY])
    return env, seals, entry_sha, imported


CREATED = []          # output directory created by this process (for FAILURE.json)


def new_dir(path):
    out = Path(path).resolve()
    require(not out.exists(), 'Output directory must be new', path=str(out))
    out.mkdir(parents=True)
    CREATED.append(out)
    return out


def record_failure(exc):
    """Failed runs are kept: write FAILURE.json into the directory this process created."""
    if CREATED and not (CREATED[-1]/'FAILURE.json').exists():
        dump_new(CREATED[-1]/'FAILURE.json', dict(utc=utc(), failure=getattr(exc, 'category', type(exc).__name__),
                 message=str(exc), details=getattr(exc, 'details', None), command=[sys.executable, '-B']+sys.argv,
                 entry_sha256=sha_file(ENTRY)))


def checkpoint_rows(fams, models_filter=None, s1_npz=None):
    rows = []
    for fam in fams:
        spec = FAMILIES[fam]
        for n in NS:
            for s in spec['seeds']:
                if models_filter is not None and (fam, n, s) not in models_filter:
                    continue
                task = spec['run']/spec['task'].format(n=n, s=s)
                ck = read_checkpoint(task, family=spec['data'], model='GRU', n=n, seed=s,
                                     npz_dir=s1_npz if fam == 'S1' else None)
                rows.append(dict(family=fam, N=n, seed=s, **ck))
    return rows


def model_norm(inputs, fam, n, ck):
    data = FAMILIES[fam]['data']
    require(inputs.normalization[data][str(n)] == ck['binding']['normalization'],
            'Normalization differs from checkpoint binding')
    return inputs.norm(data, n)


def s1_list(out):
    """POSTHOC_EPOCH_CAP_V1 1.4 method: files to retrieve from the new machine, with SHA256."""
    spec = FAMILIES['S1']
    rows = []
    for n in NS:
        for s in spec['seeds']:
            task = spec['run']/spec['task'].format(n=n, s=s)
            journal = [json.loads(x) for x in (task/'checkpoints/JOURNAL.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
            final = [r for r in journal if r['event'] == 'final']
            require(len(final) == 1, 'S1 final missing in JOURNAL')
            best = read_json(task/'RESULT.json')['state']['best_epoch']
            cross = [r for r in journal if r['epoch'] == best and r['event'] in ('epoch', 'epoch0')]
            require(len(cross) == 1, 'S1 best-epoch snapshot missing in JOURNAL')
            for r, use in ((final[0], 'best_theta (final)'), (cross[0], 'cross-check (best epoch)')):
                rows.append(dict(task=task.name, file='checkpoints/'+r['file'], sha256=r['sha256'], use=use))
    payload = dict(utc=utc(), source_run='m1/runs/20261103-071511-485516_S1_TRAIN_PHASE1 (new machine)',
                   local_journals=str(S1_RETURN.relative_to(ROOT)), files=rows,
                   layout='<dir>/<task>/checkpoints/<file>; pass --s1-checkpoints <dir>')
    out = Path(out).resolve()
    require(not out.exists(), 'Output file must be new')
    dump_new(out, payload)
    return payload


def smoke(args):
    env, seals, entry_sha, imported = setup('smoke')
    out = new_dir(args.out)
    t0 = time.process_time()
    report = dict(unit=unit_tests())
    inputs = SuppInputs((P12, P13, PSMOKE))
    reg = registry()
    # Test paths are rejected before any open, for every purpose this entry uses.
    rejected = []
    for rel, fam in (('M1/main/axis_UT/11', 'M1/main'), ('M1/S2/axis/11', 'M1/S2/F0'), ('M1/S1/new_prefix/00', 'M1/main')):
        for purpose in (P12, P13, PSMOKE):
            try:
                inputs.read(rel, fam, 'truth.npz', purpose)
            except G3Failure as exc:
                rejected.append(dict(path=rel, purpose=purpose, message=str(exc)))
            else:
                raise RuntimeError('test path was not rejected')
    require(not inputs.reads and len(rejected) == 9, 'Test rejection check')
    report['test_rejection'] = rejected
    # 1.2 (sample): two train + one validation path per family, both caps.
    nodes = []
    for fam in ('main', 'F0'):
        data = FAMILIES[fam]['data']
        rels = [r['relative_path'] for r in inputs.rows(data, 64)[:2]]
        rels.append(inputs.validation_rows(data, P12)[0]['relative_path'])
        for rel in rels:
            nodes.append(check_stored_path(inputs, reg, data, rel))
    report['nodes_sample'] = nodes
    # 1.2c: every test card from the registry (parameters only).
    report['cards'] = check_all_cards(reg)
    # Checkpoints: two local models; S1 locator only.
    cks = checkpoint_rows(('main', 'F0'), {('main', 4, 0), ('F0', 4, 20)})
    s1 = checkpoint_rows(('S1',), {('S1', 4, 10)})
    report['s1_checkpoint_status'] = [dict(task=r['task'], status=r['status'], file=r.get('file'),
                                           expected_sha256=r.get('expected_sha256')) for r in s1]
    report['binding_code'] = [dict(task=c['task'], **verify_binding_code(c['binding'], imported))
                              for c in cks+s1]
    # 1.3 (sample): entry forward vs main training code on two training paths, bitwise.
    module = NeuralModel('GRU')
    fwd = []
    for ck in cks:
        fam, n = ck['family'], ck['N']
        data = FAMILIES[fam]['data']
        norm = model_norm(inputs, fam, n, ck)
        for row in inputs.rows(data, n)[:2]:
            path = inputs.load(data, row['relative_path'], P13)
            fwd.append(check_forward(reg, module, ck, path, norm, gradient_too=True))
    report['forward_sample'] = fwd
    # Error pipeline on one validation path (D' == D there, so R == 1 exactly).
    ck = cks[0]
    norm = model_norm(inputs, 'main', 4, ck)
    vrel = inputs.validation_rows('M1/main', PSMOKE)[0]['relative_path']
    path = inputs.load('M1/main', vrel, PSMOKE)
    spec = reg[vrel]
    events, d, dp = discretizations(spec['phases'])
    require(bit_equal(d['t'], path['t']) and bit_equal(dp['t'], path['t']), 'Validation grid')
    pd_ = gru_forward(module, ck['theta'], d, norm)
    pdp = gru_forward(module, ck['theta'], dp, norm)
    l_d = l_nodes(d)
    e = cell_errors(pd_, pdp, path['target'], d, dp, l_d, norm['rms'])
    require(e['e_L_D'] == e['e_L_Dp'] and e['e_C_D'] == e['e_C_Dp'], 'Identical grids must give identical errors')
    report['validation_error_pipeline'] = dict(path=vrel, **e)
    # Constructed long-rest card with an untrained (seed 0) GRU and synthetic truth: D' != D.
    theta0 = initialize('GRU', 0, 1.)
    phases = square(450., .3, 6.3, 3)
    events, d, dp = discretizations(phases)
    truth = np.where(d['qL'] > 0, 1e-3*np.sin(d['t']), 1e-3*np.cos(d['t']))
    pd_ = gru_forward(module, theta0, d, norm)
    pdp = gru_forward(module, theta0, dp, norm)
    e = cell_errors(pd_, pdp, truth, d, dp, l_nodes(d), norm['rms'])
    require(len(dp['t']) > len(d['t']) and e['nodes_L'] == 60, 'Constructed card D-prime')
    report['constructed_card'] = dict(phases='square(450,.3,6.3,3)', nodes_D=len(d['t']), nodes_Dp=len(dp['t']),
                                      model='initialize(GRU, seed 0, c 1), untrained', **e)
    # delta recomputation (0.4; sealed decimals are used for decisions).
    report['delta'] = {fam: delta_from_results(fam) for fam in ('main', 'F0', 'S1')}
    require(all(v['matches'] for v in report['delta'].values()), 'Recomputed delta differs from the sealed decimals',
            delta=report['delta'])
    report['cpu_seconds'] = time.process_time()-t0
    report['reads_by_purpose'] = inputs.reads_by_purpose()
    report['test_paths_opened'] = sum(1 for r in inputs.reads if r['path'].rsplit('/', 1)[0] in inputs.tests)
    dump_new(out/'READS.json', inputs.reads)
    dump_new(out/'SMOKE.json', report)
    write_manifest(out, mode='smoke', seals=seals, entry_sha=entry_sha, imported=imported,
                   checkpoints=[dict(family=c['family'], N=c['N'], seed=c['seed'], file=c['file'],
                                     sha256=c['sha256'], best_epoch_snapshot=c['best_epoch_snapshot'])
                                for c in cks]+report['s1_checkpoint_status'])
    return report


def check_stored_path(inputs, reg, data, rel):
    """1.2a/b: rebuilt D (cap .5) and D' (cap dt_max) equal the stored truth.npz times bitwise."""
    path = inputs.load(data, rel, P12)      # reads MANIFEST, truth.npz, EVENTS.json (hash-checked)
    key = inputs.whitelist[rel]['key']
    spec = reg[rel]
    require(spec['key'] == key and spec['material'] == inputs.whitelist[rel]['material'], 'Registry/whitelist key')
    stored_phases = [tuple(float(x) for x in p) for p in path['table']['phases']]
    require(same_phases(stored_phases, [tuple(p) for p in spec['phases']]), 'Registry phases differ from EVENTS.json')
    events, d, dp = discretizations(spec['phases'])
    events_stored = [tuple(e) for e in path['table']['events']]
    require(same_phases(events_stored, [tuple(e) for e in events]), 'Event table differs from EVENTS.json')
    ev_idx = np.array([nd.event for nd in path['table']['nodes']])
    checks = dict(t_D=bit_equal(d['t'], path['t']), qL_D=bit_equal(d['qL'], path['x']),
                  qR_D=bit_equal(d['qR'], path['xr']), event_D=bit_equal(d['event'], ev_idx),
                  t_Dp=bit_equal(dp['t'], path['t']))
    require(all(checks.values()), 'Stored grid mismatch', path=rel, checks=checks)
    return dict(path=rel, role=inputs.whitelist[rel]['role'], nodes=len(d['t']),
                max_dt=float(np.max(np.diff(d['t']))), **checks)


def check_all_cards(reg):
    dm = dt_max()
    rows = []
    for fam, spec in FAMILIES.items():
        tot_d = tot_dp = 0
        for ut, key in spec['tests'].items():
            s = reg['M1/'+key]
            require(s['material'] == 'M1', 'Card material')
            _, d, dp, seg = check_card_table(s)
            rests = [r for r in seg if r['rest']]
            loads = [r for r in seg if not r['rest']]
            per_rest = {(r['steps_D'], r['steps_Dp'], r['common']) for r in rests}
            require(per_rest == {(TABLE_16[ut][0], TABLE_16[ut][1], 18)}, 'Rest counts differ from 1.6',
                    key=key, got=sorted(per_rest))
            require(all(r['common'] == r['steps_D'] == r['steps_Dp'] for r in loads), 'Loading nodes not all common')
            lt = {round(r['steps_D']) for r in loads}
            require(len(rests) == len(loads) == 20, '20 cycles')
            rest_idx = np.array([i for sg in dp['segments'] if sg['rest'] for i in sg['nodes']])
            rest_w = dp['t'][rest_idx]-dp['t'][rest_idx-1]
            excess = float(np.max(rest_w-dm))
            # Generator steps are <= dt_max; node differences carry float64 rounding of t (<= 4 ulp).
            require(excess <= 4*float(np.spacing(dp['t'][-1])), "D' rest width > dt_max", key=key, excess=excess)
            require(float(np.max(d['t'][1:]-d['t'][:-1])) > dm, 'D must contain widths above dt_max', key=key)
            l_d = l_nodes_test(d, ut)
            tot_d += len(d['t'])-1; tot_dp += len(dp['t'])-1
            rows.append(dict(family=fam, key=key, UT=ut, steps_D=len(d['t'])-1, steps_Dp=len(dp['t'])-1,
                             rest_steps=(TABLE_16[ut][0], TABLE_16[ut][1]), rest_common=18,
                             load_steps=sorted(lt), nodes_L=len(l_d), nodes_C=len(common_nodes(d, dp)[0])))
        want = TOTALS_16['S1' if fam == 'S1' else 'axis']
        require((tot_d, tot_dp) == want, 'Per-model total steps differ from 1.6', family=fam, got=(tot_d, tot_dp))
    return rows


def check_forward(reg, module, ck, path, norm, gradient_too=False):
    """1.3: entry forward (card -> nodes -> features) vs main training code on the stored path.

    The entry side uses only the registry card (no truth); the reference is
    learning_models.torch_evaluate on the hash-checked stored path, as in training.
    """
    rel = path['relative']
    spec = reg[rel]
    _, d, _ = discretizations(spec['phases'])
    c0 = time.process_time()
    mine = gru_forward(module, ck['theta'], d, norm)
    c1 = time.process_time()
    _, _, ref = torch_evaluate(module, ck['theta'], path, norm, gradient=False)
    row = dict(path=rel, family=ck['family'], N=ck['N'], seed=ck['seed'], steps=len(d['t'])-1,
               entry_cpu_seconds=c1-c0, equal_eval=bit_equal(mine, ref))
    if gradient_too:
        _, _, ref2 = torch_evaluate(module, ck['theta'], path, norm, gradient=True)
        row['equal_train_mode'] = bit_equal(mine, ref2)
    require(all(v for k, v in row.items() if k.startswith('equal')), 'Entry forward differs from main code', **row)
    return row


def engineering(args):
    """1.2 and 1.3 in full (train/validation only).  Needs author authorization (README)."""
    env, seals, entry_sha, imported = setup('engineering')
    out = new_dir(args.out)
    t0, w0 = time.process_time(), time.monotonic()
    report = dict(unit=unit_tests())
    inputs = SuppInputs((P12, P13))
    reg = registry()
    nodes = []
    for fam in ('main', 'F0'):
        data = FAMILIES[fam]['data']
        rels = [r['relative_path'] for r in inputs.rows(data, 64)]
        rels += [r['relative_path'] for r in inputs.validation_rows(data, P12)]
        require(len(rels) == 72, '64 train + 8 validation')
        for rel in rels:
            nodes.append(check_stored_path(inputs, reg, data, rel))
    report['nodes'] = nodes
    report['cards'] = check_all_cards(reg)
    fams = ('main', 'F0') + (('S1',) if args.s1_checkpoints else ())
    cks = checkpoint_rows(fams, s1_npz=Path(args.s1_checkpoints) if args.s1_checkpoints else None)
    missing = [c for c in cks if c['status'] != 'OK']
    require(not missing, 'Checkpoint files missing', missing=[c['task'] for c in missing])
    report['binding_code'] = [dict(task=c['task'], **verify_binding_code(c['binding'], imported)) for c in cks]
    module = NeuralModel('GRU')
    fwd = []
    # Each model on its own N training paths (the paths its training code evaluated);
    # stored paths are loaded once per family and reused (READS one entry per file).
    loaded = {}
    for ck in cks:
        fam, n = ck['family'], ck['N']
        data = FAMILIES[fam]['data']
        norm = model_norm(inputs, fam, n, ck)
        for k, row in enumerate(inputs.rows(data, n)):
            rel = row['relative_path']
            if rel not in loaded:
                loaded[rel] = inputs.load(data, rel, P13)
            fwd.append(check_forward(reg, module, ck, loaded[rel], norm, gradient_too=(k == 0)))
    report['forward'] = dict(models=len(cks), paths='own N training prefix', forwards=len(fwd), all_equal=all(
        all(v for kk, v in r.items() if kk.startswith('equal')) for r in fwd), rows=fwd)
    report['delta'] = {fam: delta_from_results(fam) for fam in ('main', 'F0', 'S1')}
    require(all(v['matches'] for v in report['delta'].values()), 'Recomputed delta differs from the sealed decimals')
    report['cpu_seconds'], report['wall_seconds'] = time.process_time()-t0, time.monotonic()-w0
    report['reads_by_purpose'] = inputs.reads_by_purpose()
    report['test_paths_opened'] = sum(1 for r in inputs.reads if r['path'].rsplit('/', 1)[0] in inputs.tests)
    dump_new(out/'READS.json', inputs.reads)
    dump_new(out/'ENGINEERING.json', report)
    write_manifest(out, mode='engineering', seals=seals, entry_sha=entry_sha, imported=imported,
                   checkpoints=[dict(family=c['family'], N=c['N'], seed=c['seed'], file=c['file'],
                                     sha256=c['sha256'], best_epoch_snapshot=c['best_epoch_snapshot'])
                                for c in cks])
    return report


# ------------------------------------------------------------------ formal (refused before test opening)
def formal_gate(args):
    """1.4: formal run belongs to the test-opening flow.  This version refuses unconditionally
    (FORMAL_ENABLED = False).  The checks after the refusal are for a later, re-reviewed version:
    test-opening record, section-0.8 tau table from the main spectrum step, retrieved S1 checkpoints."""
    # Refuse before touching any argument or file.
    require(FORMAL_ENABLED, 'Formal mode refused', 'formal_refused', reasons=[
        '本版本不开放正式模式（FORMAL_ENABLED = False）：正式运行属于测试集打开流程',
        '0.8 的 τ 未实现：主谱程序尚未编写（作者 2026-11-07 决定先写主谱程序）',
        'S1 检查点尚未取回', '启用须另出版本并复审'])
    reasons = []
    rec = Path(args.test_open_record) if args.test_open_record else None
    if rec is None or not rec.is_file():
        reasons.append('测试集尚未打开：缺测试集打开记录（--test-open-record）')
    else:
        r = read_json(rec)
        if r.get('status') != 'TEST_SET_OPENED' or not r.get('author_quote'):
            reasons.append('测试集打开记录无效')
    if not args.tau_table or not Path(args.tau_table).is_file():
        reasons.append('0.8 的 τ 表缺失：主谱程序尚未编写（作者 2026-11-07 决定先写主谱程序）')
    if args.s1_checkpoints is None:
        reasons.append('S1 检查点尚未取回（--s1-checkpoints）')
    require(not reasons, 'Formal mode refused', 'formal_refused', reasons=reasons)


def read_tau_table(path, cks):
    """0.8 tau per model from the main-spectrum step (schema provisional until that program exists):
    {"rows": [{"family", "N", "seed", "tau_dt_max": {"hex"}, "tau_0p5": {"hex"}}]}, exactly one row per model."""
    rows = read_json(path)['rows']
    out = {}
    for r in rows:
        key = (r['family'], r['N'], r['seed'])
        require(key not in out, 'Duplicate tau row', key=key)
        out[key] = dict(tau_dt_max=float.fromhex(r['tau_dt_max']['hex']), tau_0p5=float.fromhex(r['tau_0p5']['hex']))
    want = {(c['family'], c['N'], c['seed']) for c in cks}
    require(set(out) == want and len(want) == 75, 'tau table must cover exactly the 75 models')
    return out


def read_test_truth(inputs, relative):
    """Formal only: test truth.npz through the TEST_LOCK hash; READS purpose supp_gru_dt_formal."""
    require(relative in inputs.tests, 'Not a locked test path')
    lock = ROOT/'execution_stage3/g2_lock'
    raw = (lock/'TEST_LOCK.json').read_bytes()
    require(sha_bytes(raw) == inputs.hashes['TEST_LOCK.json'], 'TEST_LOCK hash')
    entry = {r['relative_path']: r for r in json.loads(raw)['paths']}[relative]

    def get(name, expected):
        path = inputs.dataset/relative/name
        require(path.resolve() == path.absolute(), 'Dataset links rejected')
        learning_data._ACCESS.allowed = path.absolute()
        try:
            data = path.read_bytes()
        finally:
            learning_data._ACCESS.allowed = None
        require(sha_bytes(data) == expected, 'Test file hash', file=name)
        inputs.reads.append(dict(path=relative+'/'+name, sha256=expected, role='test', purpose=PFORMAL))
        return data
    mf = json.loads(get('MANIFEST.json', entry['manifest_sha256']))
    require(mf['status'] == 'PASSED', 'Test truth path not passed')
    keys = inputs.normalization['M1/main']['64']['paths'][0]['keys']
    with np.load(io.BytesIO(get('truth.npz', entry['files_sha256']['truth.npz'])), allow_pickle=False) as z:
        fields = z[keys['fields']].tolist()
        require(fields[keys['output_column']] == keys['output_field'], 'Output mapping')
        return z[keys['time']].copy(), z[keys['output']][:, keys['output_column']].copy()


def formal(args):
    formal_gate(args)                                  # raises in this version
    env, seals, entry_sha, imported = setup('formal')  # pragma: unreachable before test opening
    out = new_dir(ROOT/'m1/runs'/(time.strftime('%Y%m%d-%H%M%S', time.gmtime())+'_SUPP_GRU_DT'))
    inputs = SuppInputs((P12, P13))
    reg = registry()
    cks = checkpoint_rows(('main', 'F0', 'S1'), s1_npz=Path(args.s1_checkpoints))
    require(all(c['status'] == 'OK' for c in cks), 'Checkpoint files missing')
    for c in cks:
        verify_binding_code(c['binding'], imported)
    module = NeuralModel('GRU')
    rows = []
    for fam, spec in FAMILIES.items():
        for ut, key in spec['tests'].items():
            _, d, dp, _ = check_card_table(reg['M1/'+key])
            t, truth = read_test_truth(inputs, 'M1/'+key)
            require(bit_equal(t, d['t']), 'Test truth grid differs from D')
            l_d = l_nodes_test(d, ut)
            for ck in [c for c in cks if c['family'] == fam]:
                norm = model_norm(inputs, fam, ck['N'], ck)
                e = cell_errors(gru_forward(module, ck['theta'], d, norm),
                                gru_forward(module, ck['theta'], dp, norm), truth, d, dp, l_d, norm['rms'])
                rows.append(dict(family=fam, N=ck['N'], seed=ck['seed'], UT=ut, card=key, **e))
    tau = read_tau_table(args.tau_table, cks)
    for r in rows:
        r.update(tau[(r['family'], r['N'], r['seed'])])
    dump_new(out/'TABLE.json', dict(rows=rows, tau_table=str(args.tau_table), tau_table_sha256=sha_file(args.tau_table)))
    dump_new(out/'DECISION.json', decide(rows, ('main', 'F0', 'S1')))
    dump_new(out/'READS.json', inputs.reads)
    write_manifest(out, mode='formal', seals=seals, entry_sha=entry_sha, imported=imported,
                   checkpoints=[dict(family=c['family'], N=c['N'], seed=c['seed'], file=c['file'],
                                     sha256=c['sha256']) for c in cks])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--unit', action='store_true')
    g.add_argument('--smoke', action='store_true')
    g.add_argument('--engineering', action='store_true')
    g.add_argument('--s1-list', action='store_true')
    g.add_argument('--formal', action='store_true')
    p.add_argument('--out')
    p.add_argument('--s1-checkpoints')
    p.add_argument('--test-open-record')
    p.add_argument('--tau-table')
    args = p.parse_args(argv)
    if args.unit:
        thread_setup()
        verify_seals(PROTOCOL, SEALS)
        verify_imports(PINNED, exclude=[ENTRY])
        rows = unit_tests()
        print(json.dumps(dict(unit_tests=len(rows), all_passed=True), ensure_ascii=False))
        return 0
    if args.formal:
        formal(args)
        return 0
    require(args.out, '--out is required')
    if args.s1_list:
        thread_setup(); verify_seals(PROTOCOL, SEALS); verify_imports(PINNED, exclude=[ENTRY])
        r = s1_list(args.out)
        print(json.dumps(dict(files=len(r['files'])), ensure_ascii=False))
        return 0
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
