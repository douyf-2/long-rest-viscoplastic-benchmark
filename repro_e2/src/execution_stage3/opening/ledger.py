"""D1: OPENING_CARD_V1 ledger, PRECHECK/OPEN drivers and TEST_LOG anchors.

Formal writes stop at unconfirmed implementation contracts; see README_D1_D2.md and README_D1_FIX.md.
Stage rows: begin_stage -> StageSession.done/failed; D1 drivers for STEP0_CLOSE, PROGRAM_UPDATE, F8 recovery
(ABORTED, or FAILED when the dead run had already written its FAILURE.json).
Constructed ledgers use these same integrity checks, never the project dataset.
Run: python -I -B execution_stage3/opening/ledger.py --precheck --dry-run
"""
import argparse
import datetime as dt
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'NUMBA_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT')
for _name in THREADS:
    os.environ[_name] = '1'
ROOT = Path(__file__).resolve().parents[2]
ENTRY = Path(__file__).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PINNED = {
    'execution_stage1/check_seals.py': 'dca248b25fef6417eee8f80964b14a04c21fc76b1fe0c71d46839a93bfdf9364',
    'main_benchmark/g3_common.py': '0a6852a3f100d319f88927340b14f0ece45d72a6a22e41e40496797f2a24d0c3',
}
CARD = dict(file='OPENING_CARD_V1_DRAFT.md',
    section0_sha256='11c30060d2dc9730ae806a121b56ef052ae59d2bf383c9ac3042acf94b6e6f13',
    protocol_sha256='e9354628d123600b030c35b88a483b21d70a02b9bb36f30759436656222aea24')
A2_COST_AMENDMENT = dict(
    file='AMENDMENT_OPENING_CARD_A2_COST.md',
    section0_sha256='0b4a34c547a06ab54e63ad40aa952ca6048c6159ea308db56ba1d7c84e67f217',
    protocol_sha256='7c7fdecb5b04fa553bb5c8be9cbe3c7824517775d88ec3f7cb910f5dc57265c0')
# Amendment A3 1.3: the one ABORTED (F8) entry a PROGRAM_UPDATE may resolve (STEP2B_ERRORS, ledger seq 12).
A3_COST_AMENDMENT = dict(
    file='AMENDMENT_OPENING_CARD_A3_COST_UNCAPPED.md',
    section0_sha256='4595233702d8d1e8fae0ae8bd30fdd4b6cb4f1e79d88a34781c4c38810872fa3',
    protocol_sha256='93224ef0875697771636126de5a688ddf294fd6b4e32b9ef66af54ca42935fb8')
A3_F8_ENTRY = '72f25a2a3235a7f6df8d59c458effe0e5e025fadc985dd81bc6a6b254d83c304'
# Amendment A4 1.2: the one ABORTED (F8) entry of STEP4_STABILITY (ledger seq 19), same conditions as A3 1.3.
A4_AMENDMENT = dict(
    file='AMENDMENT_OPENING_CARD_A4_STEP4_THREADS.md',
    section0_sha256='942977d241c2847a73ebc6d0e735d6e059ceb5777bba1e2fb3aa74d9f445e654',
    protocol_sha256='e63b0b74835781197c9305d2c27e18e54874c22fb497a6d8a0b6958271aa9ccd')
A4_F8_ENTRY = '9cd38a251c0bde673da3fccc2ed4c90b3f2f202044d069f6181a8682259ee615'
# Amendment A5 1.2: the ABORTED (F8) entry of STEP4_STABILITY at ledger seq 21, same conditions as A3 1.3.
A5_AMENDMENT = dict(
    file='AMENDMENT_OPENING_CARD_A5_STEP4_BTABLE_CACHE.md',
    section0_sha256='594c31055edc56baf591f70c535be01d48f42e9ac8f46fbe85f513dcaa67e38b',
    protocol_sha256='558b3f3214ff1463b2a08c031195bd15bc556ed9936d172232b0c6e5d17197b5')
A5_F8_ENTRY = 'c9f563b3074d0122cb674325b7bd56735aa4893e53878ec3031870ec15affe88'
# Amendment A7 1.1 (section0 7be25c940fbfbf673126d1868500d4b94429363cea9de1d178f0166bcf7fb187, protocol
# ae6569beaf0257f7088c95b7c3c18e76f9c24a3dc9b4349340aee93d927b4f74): the FAILED (F7) STEP5_G4 entry at ledger
# seq 26 may be resolved by a PROGRAM_UPDATE carrying amendment A6, same conditions as A3 1.3.
A6_AMENDMENT = dict(
    file='AMENDMENT_OPENING_CARD_A6_B_CHECKPOINT_G4.md',
    section0_sha256='20627928cee95e522c6b5fd7b61fe37a1c5581c14099fb7d195d3eb7471e7283',
    protocol_sha256='6e6de5aaa3df458172e22d883e787291006eb35b665fbf2e02de8e78efe02c6f')
A6_F7_ENTRY = '1e3bbd08fb6910bc28fb817e3a6c2d4f92fdd9a7fd279e38276a5fd1c06affef'
COST_AMENDMENTS = (A2_COST_AMENDMENT, A3_COST_AMENDMENT, A4_AMENDMENT, A5_AMENDMENT, A6_AMENDMENT)


def f8_amendments():
    """ABORTED (F8) entries a PROGRAM_UPDATE may resolve, with the amendment each must carry (A3 1.3, A4 1.2, A5 1.2)."""
    return {A3_F8_ENTRY: A3_COST_AMENDMENT, A4_F8_ENTRY: A4_AMENDMENT, A5_F8_ENTRY: A5_AMENDMENT}


def f7_amendments():
    """FAILED (F7) entries a PROGRAM_UPDATE may resolve, with the amendment each must carry (A7 1.1)."""
    return {A6_F7_ENTRY: A6_AMENDMENT}
# Amendment A3 1.1: F9 base of the remaining steps (CPU h); limit 100000 x 1.5 x 3600 = 540000000 s.
A3_ESTIMATE_CPU_H = 100000
A3_STAGES = ('STEP2B_ERRORS', 'STEP2C_REPORT', 'STEP3_DECIDE', 'STEP4_STABILITY', 'STEP5_G4', 'STEP6_GRU_DT',
             'STEP6_GRU_DT_TAU_D', 'STEP6_M3_DT', 'STEP6_TAU_INV', 'STEP6_G4_RECHECK', 'STEP7_FIGURES')


def cost_provenance(stage):
    """(source, cost_amendment) of OPENING_COST_V1 records: A3 for its stages (A3 1.1), else A2."""
    return ('A3', dict(A3_COST_AMENDMENT)) if stage in A3_STAGES else ('A2', dict(A2_COST_AMENDMENT))


def update_amendment(target):
    """Cost amendment a PROGRAM_UPDATE resolving `target` carries: A2 for F9, A3 for its one F8 entry, else None."""
    category = target['failure']['category']
    if target['status'] == 'FAILED' and category == 'F9':
        return A2_COST_AMENDMENT
    if target['status'] == 'ABORTED' and category == 'F8' and target['entry_sha256'] in f8_amendments():
        return f8_amendments()[target['entry_sha256']]
    if target['status'] == 'FAILED' and category == 'F7' and target['entry_sha256'] in f7_amendments():
        return f7_amendments()[target['entry_sha256']]
    return None


LOCK_PINS = {
    'TEST_LOCK.json': '636f52b1f96e8881b088b90d6232be9102d84704164d0215f8a4e4ac96357eaa',
    'LOCK_MANIFEST.json': '4678550b3d9a3da60494d28e9212777032248c225b0e074a35f91faa8b74205d',
    'PERMUTATIONS.npz': 'b770973c13c7b15d7dca6d2ca97195bbd022dfaa2215b32e0a6e49545d1a945e',
    'PERMUTATIONS_INDEX.json': '064eb36292aa4dd4a8212888a3ad442a9580dea78a97fa22a59a892e741818ea',
}
ZERO = '0'*64
# Author decision 2026-11-11 via advisor, author quote: 照建议. C2: output roles are the STAGE_FILES/FIXED_INPUTS basenames;
# C4: DONE/FAILED/PROGRAM_UPDATE/ABORTED accepted, REUSE stays refused (AUTHOR_REQUIRED);
# C5: D1A projections accepted, other SUPP projections stay refused (unused by formal stages).
PENDING_AUTHOR = ()
ANCHOR_PREFIX = b'OPENING_ANCHOR_V1 '
CONFIRM_PREFIX = b'OPENING_CONFIRM_V1 '
UPDATE_CONFIRM_PREFIX = b'OPENING_UPDATE_CONFIRM_V1 '
_DRIVER_TOKEN = object()
REQUIRES = {
    'PRECHECK': (), 'OPEN': ('PRECHECK',),
    'STEP0_SPECTRA': ('OPEN',), 'STEP0_GRU_DT_TAU': ('STEP0_SPECTRA',),
    'STEP0_TAU_INV_TABLE': ('STEP0_SPECTRA',), 'STEP0_M3_DRIFT': ('OPEN',),
    'STEP0_VARIANT_SPECTRA': ('OPEN',),
    'STEP0_CLOSE': ('STEP0_SPECTRA', 'STEP0_GRU_DT_TAU', 'STEP0_TAU_INV_TABLE',
                    'STEP0_M3_DRIFT', 'STEP0_VARIANT_SPECTRA'),
    'STEP1_TSTAR_MASKS': ('STEP0_CLOSE',), 'STEP2A_FORWARD': ('STEP1_TSTAR_MASKS',),
    'STEP2B_ERRORS': ('STEP2A_FORWARD',), 'STEP2C_REPORT': ('STEP2B_ERRORS',),
    'STEP3_DECIDE': ('STEP2B_ERRORS',), 'STEP4_STABILITY': ('STEP3_DECIDE',),
    'STEP5_G4': ('STEP4_STABILITY',),
    'STEP6_GRU_DT': ('STEP5_G4', 'STEP0_GRU_DT_TAU', 'STEP2B_ERRORS'),
    'STEP6_GRU_DT_TAU_D': ('STEP5_G4', 'STEP0_GRU_DT_TAU', 'STEP1_TSTAR_MASKS'),
    'STEP6_M3_DT': ('STEP5_G4', 'STEP0_M3_DRIFT', 'STEP3_DECIDE'),
    'STEP6_TAU_INV': ('STEP5_G4', 'STEP0_TAU_INV_TABLE', 'STEP4_STABILITY'),
    'STEP6_G4_RECHECK': ('STEP6_GRU_DT', 'STEP5_G4'),
    'STEP7_FIGURES': ('STEP6_GRU_DT', 'STEP6_GRU_DT_TAU_D', 'STEP6_M3_DT',
                      'STEP6_TAU_INV', 'STEP6_G4_RECHECK', 'STEP2C_REPORT'),
}
# Formal wire names: basenames are roles. C2 confirmed by the author on 2026-11-11.
SPECTRA = tuple(('STEP0_SPECTRA', 'SPECTRA_'+f+'.json') for f in ('main', 'S1', 'F0', 'Fx'))
FIXED_INPUTS = {s: () for s in REQUIRES}
FIXED_INPUTS.update({
    'OPEN': (('PRECHECK', 'PRECHECK.json'),),
    'STEP0_GRU_DT_TAU': SPECTRA, 'STEP0_TAU_INV_TABLE': (SPECTRA[0],),
    'STEP1_TSTAR_MASKS': SPECTRA,
    'STEP2B_ERRORS': (('STEP2A_FORWARD', 'PRED_INDEX.json'), ('STEP1_TSTAR_MASKS', 'TSTAR_REF.json')),
    'STEP2C_REPORT': (('STEP2A_FORWARD', 'PRED_INDEX.json'),),
    'STEP3_DECIDE': tuple(('STEP2B_ERRORS', x) for x in ('ERRORS.json', 'MEDIANS.json', 'D1A_INPUTS.json'))
        + SPECTRA + (('STEP1_TSTAR_MASKS', 'TSTAR_REF.json'), ('STEP1_TSTAR_MASKS', 'MASKS.json'),
                     ('STEP0_M3_DRIFT', 'DRIFT.json')),
    'STEP4_STABILITY': (('STEP1_TSTAR_MASKS', 'TSTAR_REF.json'), ('STEP1_TSTAR_MASKS', 'MASKS.json'),
                        ('STEP2B_ERRORS', 'D1A_INPUTS.json'), ('STEP2A_FORWARD', 'PRED_INDEX.json'),
                        ('STEP2B_ERRORS', 'ERRORS.json'), ('STEP2B_ERRORS', 'MEDIANS.json'),
                        ('STEP0_M3_DRIFT', 'DRIFT.json'),
                        ('STEP3_DECIDE', 'DECISIONS_MAIN.json'), ('STEP3_DECIDE', 'DECISIONS_SUPPL.json'))
        # 卡 :70 的变体谱（0e）：base 四族 + RNO .025、e2 两变体、JOINT 各四族（README_D10 开测前清单）。
        + tuple(('STEP0_SPECTRA', 'SPECTRA_%s.json' % f) for f in ('main', 'F0', 'Fx', 'S1'))
        + tuple(('STEP0_VARIANT_SPECTRA', 'SPECTRA_%s__%s.json' % (f, v))
                for v in ('M_rno025', 'M_e2refine', 'M_e2tight', 'JOINT') for f in ('main', 'F0', 'Fx', 'S1')),
    'STEP5_G4': (('STEP2B_ERRORS', 'ERRORS.json'), ('STEP4_STABILITY', 'STABILITY.json')),
    'STEP6_GRU_DT': (('STEP0_GRU_DT_TAU', 'TAU_TABLE.json'), ('STEP2A_FORWARD', 'PRED_INDEX.json')),
    'STEP6_GRU_DT_TAU_D': (('STEP0_GRU_DT_TAU', 'TAU_TABLE.json'), ('STEP1_TSTAR_MASKS', 'TSTAR_REF.json')),
    'STEP6_M3_DT': (('STEP0_M3_DRIFT', 'DRIFT.json'),),
    'STEP6_TAU_INV': (('STEP0_TAU_INV_TABLE', 'TABLE.json'), ('STEP3_DECIDE', 'PQ21_TABLE.json'),
                      ('STEP4_STABILITY', 'FINAL.json')),
    'STEP6_G4_RECHECK': (('STEP5_G4', 'G4_FINAL.json'), ('STEP6_GRU_DT', 'TABLE.json')),
    'STEP7_FIGURES': (
        ('STEP2B_ERRORS', 'ERRORS.json'), ('STEP2B_ERRORS', 'MEDIANS.json'),
        ('STEP2C_REPORT', 'ERRORS_REPORT.json'), ('STEP0_GRU_DT_TAU', 'TAU_TABLE.json'),
        ('STEP0_M3_DRIFT', 'DRIFT.json'), ('STEP1_TSTAR_MASKS', 'TSTAR_REF.json'),
        ('STEP1_TSTAR_MASKS', 'MASKS.json'), ('STEP3_DECIDE', 'DECISIONS_MAIN.json'),
        ('STEP3_DECIDE', 'DECISIONS_SUPPL.json'), ('STEP3_DECIDE', 'PQ21_TABLE.json'),
        ('STEP3_DECIDE', 'PQ22_TABLE.json'), ('STEP4_STABILITY', 'STABILITY.json'),
        ('STEP4_STABILITY', 'FINAL.json'), ('STEP5_G4', 'G4_FINAL.json'),
        ('STEP6_G4_RECHECK', 'G4_RECHECK.json'), ('STEP6_GRU_DT', 'TABLE.json'),
        ('STEP6_GRU_DT', 'DECISION.json'), ('STEP6_GRU_DT_TAU_D', 'MISMATCH.json'),
        ('STEP6_M3_DT', 'TABLE.json'), ('STEP6_M3_DT', 'DECISION.json'),
        ('STEP6_TAU_INV', 'DECISION.json'))
        + tuple(('STEP4_STABILITY', 'VARIANT_ERRORS_%s.json' % v) for v in (
            'T_L3', 'T_tight', 'M_rno025', 'M_e2refine', 'M_e2tight', 'M_bhalf', 'M_btight',
            'M_d3_025', 'M_d3_0125', 'JOINT')),
})


class OpeningFailure(RuntimeError):
    def __init__(self, category, message, **details):
        super().__init__(message)
        self.category, self.details = category, details


def need(condition, message, category='F2', **details):
    if not condition:
        raise OpeningFailure(category, message, **details)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    return sha(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def strict_json(raw):
    def pairs(items):
        out = {}
        for k, v in items:
            need(k not in out, 'Duplicate JSON key', key=k)
            out[k] = v
        return out
    def bad(x):
        raise OpeningFailure('F2', 'Non-finite JSON literal', literal=x)
    def finite(x):
        value = float(x)
        need(math.isfinite(value), 'Non-finite JSON number')
        return value
    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad, parse_float=finite)
    except (ValueError, UnicodeError) as exc:
        raise OpeningFailure('F2', 'Invalid UTF-8/JSON') from exc


def hash_value(value):
    need(isinstance(value, str) and re.fullmatch('[0-9a-fA-F]{64}', value) is not None,
         'SHA256 must have exactly 64 hexadecimal digits')
    return value


def check_sha_fields(value):
    if isinstance(value, dict):
        for k, v in value.items():
            if k == 'sha256' or k.endswith('_sha256'):
                hash_value(v)
            else:
                check_sha_fields(v)
    elif isinstance(value, list):
        for v in value:
            check_sha_fields(v)


def verify_pins(pins):
    for rel, expected in pins.items():
        hash_value(expected)
        need(digest_file(ROOT/rel) == expected, 'Read-only dependency changed', 'F4', path=rel)


class _PinnedFinder(importlib.abc.MetaPathFinder):
    """Check project source BEFORE its loader executes (also lazy imports)."""
    def __init__(self, pins):
        self.pins = pins

    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.origin and spec.origin.endswith('.py'):
            file = Path(spec.origin).resolve()
            if file.is_relative_to(ROOT):
                rel = file.relative_to(ROOT).as_posix()
                need(rel in self.pins, 'Unpinned project import', 'F4', path=rel)
                need(digest_file(file) == self.pins[rel], 'Project import changed', 'F4', path=rel)
        return None


def import_pinned(pins, names):
    verify_pins(pins)
    finder = _PinnedFinder(pins)
    sys.meta_path.insert(0, finder)
    try:
        modules = [importlib.import_module(name) for name in names]
    finally:
        sys.meta_path.remove(finder)
    return modules


# No project code executes before the full dependency hash check above.
_common, _seals = import_pinned(PINNED, ('main_benchmark.g3_common', 'execution_stage1.check_seals'))


def card_seals():
    out = {}
    for key, start, end, size in (
        ('section0_sha256', '## 0. 开测流程：顺序、门与失败处理',
         '-----8<----- OPENING_CARD_V1 第 0 节结束 -----8<-----', 16760),
        ('protocol_sha256', '## 1. 协议正文',
         '-----8<----- OPENING_CARD_V1 协议节结束 -----8<-----', 31804)):
        lines = (ROOT/CARD['file']).read_text(encoding='utf-8').replace('\r\n', '\n').splitlines()
        need(lines.count(start) == lines.count(end) == 1, 'Card delimiters not unique', 'F4')
        a, b = lines.index(start), lines.index(end)
        need(a < b, 'Reversed card range', 'F4')
        raw = ('\n'.join(lines[a:b+1])+'\n').encode('utf-8')
        need(len(raw) == size and sha(raw) == CARD[key], 'Card seal mismatch; stop', 'F4')
        out[key] = dict(sha256=sha(raw), bytes=len(raw))
    return out


def formal_ready(stage=None):
    card_seals()
    verify_pins(PINNED)
    need(stage == 'PRECHECK' or not PENDING_AUTHOR, 'Deferred contracts prevent opening',
         'AUTHOR_REQUIRED', pending=list(PENDING_AUTHOR))


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def check_utc(text):
    need(isinstance(text, str), 'UTC timestamp required')
    try:
        value = dt.datetime.fromisoformat(text.replace('Z', '+00:00'))
        need(value.utcoffset() == dt.timedelta(0), 'Timestamp must be UTC')
    except ValueError as exc:
        raise OpeningFailure('F2', 'Invalid ISO UTC timestamp') from exc
    return value


def write_new(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def file_row(path, role):
    path = Path(path).absolute()
    raw = path.read_bytes()
    return dict(role=role, path=str(path), sha256=sha(raw), bytes=len(raw))


def safe_artifact(path):
    """Ledger integrity scans must never turn an output/input claim into a dataset open."""
    p = Path(path).absolute()
    need(not p.is_relative_to(ROOT/'data'), 'Dataset cannot be a ledger artifact', 'F10')
    resolved = p.resolve()
    need(resolved == p and not resolved.is_relative_to(ROOT/'data'), 'Artifact links rejected', 'F10')
    return p


def verify_file(row, *, output=False):
    path = safe_artifact(row['path'])
    raw = path.read_bytes() if path.is_file() else None
    need(raw is not None and sha(raw) == hash_value(row['sha256']), 'Artifact missing or changed', path=str(path))
    if output:
        need(type(row['bytes']) is int and len(raw) == row['bytes'], 'Artifact byte count changed')


FIELDS = frozenset(('seq', 'stage', 'status', 'utc_start', 'utc_end', 'card', 'registry_sha256',
    'program', 'command', 'cwd', 'environment', 'run_dir', 'manifest_sha256', 'requires',
    'inputs', 'outputs', 'reads', 'cpu_seconds', 'wall_seconds', 'failure',
    'prev_entry_sha256', 'entry_sha256'))
STATUSES = ('DONE', 'FAILED', 'ABORTED', 'PROGRAM_UPDATE', 'REUSE')
# Card 0.6: F4 alone is resumable (PROGRAM_UPDATE then rerun); F8 is resumed by a rerun after ABORTED.
# F11 "照各 SUPP": a SUPP stop rule stops that stage and its downstream only, and no PROGRAM_UPDATE clears it
# (README_D1_FIX 待决定 1, 建议 2). Every other FAILED category says "不续跑/停下，交作者": an unresolved one
# stops every later row.
RESUMABLE = frozenset(('F4',))
LOCAL_STOP = frozenset(('F11',))
FAIL_CATEGORIES = frozenset(('F2', 'F3', 'F4', 'F6', 'F7', 'F9', 'F10', 'F11'))
# F11 is "SUPP 自带的停止规则": only stages run by the D12 SUPP entries can record it (card 0.3, 0.6).
SUPP_STAGES = ('STEP0_GRU_DT_TAU', 'STEP0_TAU_INV_TABLE', 'STEP6_GRU_DT', 'STEP6_GRU_DT_TAU_D', 'STEP6_M3_DT',
               'STEP6_TAU_INV')
WRITE_ONCE = ('PRECHECK', 'OPEN')           # card 0.3/1.3: written once by their D1 drivers, never rerun
CLAIM_ROLE = 'RUN_CLAIM.json'
RECORD_KEYS = frozenset(('category', 'message', 'recovered', 'source', 'stage', 'claim', 'claimed_run_dir',
    'kept_dir', 'renamed', 'inventory', 'reads_known', 'reads_source', 'forbidden_test_reads', 'cost_known',
    'cost_source', 'cost_cpu_seconds', 'claim_pid', 'claim_utc_start', 'utc'))
UPDATE_ROLES = ('PROGRAM_UPDATE.json', 'OLD_PROGRAMS.json', 'NEW_PROGRAMS.json', 'AUTHORIZATION.json',
                'OLD_SOURCES.json')
UPDATE_KEYS = frozenset(('schema', 'failed_entry_sha256', 'failed_stage', 'extra_stages', 'exclusions',
    'seed_stages', 'closure_stages', 'invalidated', 'affected_live_stages', 'changes', 'reason', 'author_quote',
    'author_quote_utc', 'author_quote_context', 'old_registry', 'new_registry', 'old_mapping', 'new_mapping',
    'authorization_sha256'))
UPDATE_F9_KEYS = UPDATE_KEYS | frozenset(('cost_amendment',))
AUTH_KEYS = frozenset(('schema', 'failed_entry_sha256', 'old_registry_sha256', 'new_registry_sha256',
    'extra_stages', 'exclusions', 'reason', 'author_quote', 'author_quote_utc', 'author_quote_context'))
AUTH_F9_KEYS = AUTH_KEYS | frozenset(('cost_amendment',))
UPDATE_CONFIRM_KEYS = frozenset(('schema', 'card', 'ledger_path', 'failed_entry_sha256', 'old_registry_sha256',
    'new_registry_sha256', 'authorization_sha256', 'author_quote', 'author_quote_utc', 'author_quote_context'))
UPDATE_CONFIRM_F9_KEYS = UPDATE_CONFIRM_KEYS | frozenset(('cost_amendment',))
NO_TEST_READ = ('PRECHECK', 'OPEN', 'STEP0_SPECTRA', 'STEP0_GRU_DT_TAU', 'STEP0_TAU_INV_TABLE', 'STEP0_M3_DRIFT',
    'STEP0_VARIANT_SPECTRA', 'STEP0_CLOSE', 'STEP2A_FORWARD', 'STEP3_DECIDE', 'STEP7_FIGURES', 'PROGRAM_UPDATE')
# Astra M1: D2's pure test-read policy (test_reader.py:56-73 STAGE_PURPOSE/STAGE_FILES/TSTAR_PATHS and
# :188-209 policy(), test_reader SHA 529ab841…5109), mirrored here because D2 imports D1. Every test read
# recorded in a READS file is checked against it; stages absent from the table (STEP6_TAU_INV, card :75,
# among them) may read no test file. check_d1_fix compares this mirror with D2's policy() case by case.
D2_STAGE_PURPOSE = {
    'STEP1_TSTAR_MASKS': 'opening:STEP1:tstar_state', 'STEP2B_ERRORS': 'opening:STEP2B:truth_output',
    'STEP2C_REPORT': 'opening:STEP2C:truth_output_report', 'STEP4_STABILITY': 'opening:STEP4:truth_variant',
    'STEP5_G4': 'opening:STEP5:accuracy', 'STEP6_GRU_DT': 'supp_gru_dt:1.4 formal test truth'}
# Authorized 2026-11-10 (SCHEME.md item 2): the 2B D1A state projection has its own purpose.
D2_STAGE_EXTRA_PURPOSE = {'STEP2B_ERRORS': 'opening:STEP2B:d1a_state'}
D2_STAGE_FILES = {
    'STEP1_TSTAR_MASKS': frozenset(('MANIFEST.json', 'EVENTS.json', 'Y0_TSTAR.csv', 'truth.npz')),
    'STEP2B_ERRORS': frozenset(('MANIFEST.json', 'truth.npz')), 'STEP2C_REPORT': frozenset(('MANIFEST.json', 'truth.npz')),
    'STEP4_STABILITY': frozenset(('MANIFEST.json', 'truth.npz')),
    'STEP5_G4': frozenset(('MANIFEST.json', 'ACCURACY.csv', 'SENSITIVITY.csv')),
    'STEP6_GRU_DT': frozenset(('MANIFEST.json', 'truth.npz'))}
D2_TSTAR_PATHS = frozenset({'M1/main/axis_UT/11', 'M1/S1/new_prefix/00'} | {'M1/S2/axis/'+n for n in ('09', '10', '11', '12')})


def test_read_allowed(stage, read):
    """True when one READS record of role 'test' passes D2's policy for `stage` (file, purpose, scope)."""
    path, purpose = read.get('path'), read.get('purpose')
    if not (isinstance(path, str) and '/' in path and '\\' not in path and ':' not in path
            and all(p not in ('', '.', '..') for p in path.split('/'))):
        return False
    relative, name = path.rsplit('/', 1)
    allowed_purposes = {D2_STAGE_PURPOSE[stage]} if stage in D2_STAGE_PURPOSE else set()
    if stage in D2_STAGE_EXTRA_PURPOSE:
        allowed_purposes.add(D2_STAGE_EXTRA_PURPOSE[stage])
    if stage not in D2_STAGE_FILES or name not in D2_STAGE_FILES[stage] or purpose not in allowed_purposes:
        return False
    if stage == 'STEP1_TSTAR_MASKS':
        return relative in D2_TSTAR_PATHS
    if stage == 'STEP2C_REPORT':
        return relative.startswith(('M1/main/axis_UT/', 'M3/main/ID/'))
    if stage == 'STEP2B_ERRORS':
        return relative.startswith(('M1/main/', 'M1/S1/new_prefix/', 'M1/S2/axis/'))
    if stage == 'STEP4_STABILITY':
        allowed = {'M1/main/axis_UT/'+n for n in ('07', '08', '09', '10', '11', '12')}
        allowed |= {'M1/S1/new_prefix/00'} | {'M1/S2/axis/'+n for n in ('07', '09', '10', '11', '12')}
        return relative.startswith('M1/main/ID/') or relative in allowed
    if stage == 'STEP6_GRU_DT':
        allowed = {'M1/main/axis_UT/'+n for n in ('07', '08', '09', '10', '11', '12')}
        allowed |= {'M1/S2/axis/'+n for n in ('07', '08', '09', '10', '11', '12')}
        return relative in allowed or relative == 'M1/S1/new_prefix/00'
    return True


def forbidden_reads(stage, reads):
    """Number of test reads in a READS list that D2's policy refuses for this stage (card F10)."""
    return sum(1 for x in reads if x.get('role') == 'test' and not test_read_allowed(stage, x))
# One writer (driver) per stage, from card 0.3 "程序" with file names from 1.6. STEP2C_REPORT is driven by
# test_errors.py calling D3's forward, STEP3_DECIDE by decide_main.py calling decide_supp in the same run
# directory (README_D1_FIX 待决定 7: review recommendation, awaiting the author).
_OP = 'execution_stage3/opening/'
STAGE_PROGRAMS = {
    'PRECHECK': (_OP+'ledger.py',), 'OPEN': (_OP+'ledger.py',), 'STEP0_CLOSE': (_OP+'ledger.py',),
    'STEP0_SPECTRA': (_OP+'spectra.py',), 'STEP0_VARIANT_SPECTRA': (_OP+'spectra.py',),
    'STEP0_GRU_DT_TAU': ('execution_stage3/gru_dt/gru_dt_tau_open.py',),
    'STEP0_TAU_INV_TABLE': ('execution_stage3/tau_inv/tau_inv_open.py',),
    'STEP0_M3_DRIFT': (_OP+'test_forward.py',), 'STEP1_TSTAR_MASKS': (_OP+'tstar_masks.py',),
    'STEP2A_FORWARD': (_OP+'test_forward.py',), 'STEP2B_ERRORS': (_OP+'test_errors.py',),
    'STEP2C_REPORT': (_OP+'test_errors.py',),
    'STEP3_DECIDE': (_OP+'decide_main.py',),
    'STEP4_STABILITY': (_OP+'stability.py',), 'STEP5_G4': (_OP+'g4_final.py',),
    'STEP6_GRU_DT': ('execution_stage3/gru_dt/gru_dt_open.py',),
    'STEP6_GRU_DT_TAU_D': ('execution_stage3/gru_dt/gru_dt_tau_open.py',),
    'STEP6_M3_DT': ('execution_stage3/m3_dt/m3_dt_open.py',),
    'STEP6_TAU_INV': ('execution_stage3/tau_inv/tau_inv_open.py',),
    'STEP6_G4_RECHECK': (_OP+'g4_final.py',), 'STEP7_FIGURES': (_OP+'figures.py',),
}
assert set(STAGE_PROGRAMS) == set(REQUIRES) and all(len(p) == 1 for p in STAGE_PROGRAMS.values())
PRODUCTION_PROGRAMS = dict({s: tuple(str(ROOT/p) for p in ps) for s, ps in STAGE_PROGRAMS.items()},
                           _D1=(str(ENTRY),))
_RESERVED = re.compile(r'(_FAILED|_ABORTED|_ABORT_RECORD(_[0-9]+)?)$')
_RECORD = re.compile(r'_ABORT_RECORD(_[0-9]+)?$')


def _recovered(row):
    """Rows D1's F8 recovery wrote: ABORTED, or FAILED transcribed from a dead run's FAILURE.json (M1)."""
    return row['status'] == 'ABORTED' or (row['status'] == 'FAILED' and _RECORD.search(Path(row['run_dir']).name)
                                          is not None)


def _lock(path):
    """Exclusive non-blocking OS lock; None when held elsewhere. The OS drops it when the holder dies (F8)."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        os.lseek(fd, 0, 0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _unlock(fd):
    try:
        os.lseek(fd, 0, 0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _wait_lock(path):
    """Ledger/TEST_LOG append lock (M2): waits for a live holder; a killed holder's lock is released by the OS.
    The lock file itself is kept: it carries no state, and deleting it would let two writers lock two files."""
    while True:
        fd = _lock(path)
        if fd is not None:
            return fd
        time.sleep(.05)


def registry_diff(old, new):
    return [dict(path=p, old_sha256=old.get(p), new_sha256=new.get(p))
            for p in sorted(set(old) | set(new)) if old.get(p) != new.get(p)]


def _mapping(value):
    need(isinstance(value, dict) and all(isinstance(k, str) for k in value), 'Registry mapping must be path->SHA')
    for h in value.values():
        hash_value(h)
    return value


class Ledger:
    """Low-level append-only chain. anchor is independently obtained, never read from LEDGER.

    expected_registry is a trusted path->SHA map, not a map derived from a chain row; after
    PROGRAM_UPDATE rows it is the map of the last update's new registry, and each earlier
    segment's map is the one that update recorded (README_D1_FIX).
    Custom plans are for isolated constructed fixtures only; formal callers use require_stage.
    Rows of plan stages other than PRECHECK/OPEN are written through begin_stage/StageSession,
    the PROGRAM_UPDATE/ABORTED drivers or commit_step0_close.
    """
    def __init__(self, path, *, registry_sha256, expected_registry, plan=None, inputs=None,
                 test_log=None, programs=None, require_claims=False, check_main=False, fixture_root=None,
                 _driver_token=None, _canonical=None):
        self.path = safe_artifact(path)
        self.canonical = self.path if _canonical is None else safe_artifact(_canonical)
        self.test_log = safe_artifact(test_log) if test_log is not None else None
        self._driver_token = _driver_token
        self.production = self.path.is_relative_to(ROOT)
        if self.production:
            need(plan is None and inputs is None and programs is None and fixture_root is None,
                 'Constructed plan in production rejected', 'F4')
            need(self.test_log == ROOT/'main_benchmark/TEST_LOG.md', 'Production TEST_LOG required', 'F2')
            programs, require_claims, check_main = PRODUCTION_PROGRAMS, True, True
            self.root = ROOT
        else:
            # A constructed C1 root (OPENING_PROGRAMS_V1 registries, OPEN record) outside the project, or None for
            # flat path->SHA registry fixtures.
            self.root = None if fixture_root is None else safe_artifact(fixture_root)
            need(self.root is None or not self.root.is_relative_to(ROOT), 'Constructed root inside the project', 'F4')
        self.registry_sha256 = hash_value(registry_sha256)
        self.registry = _mapping(dict(expected_registry))
        self.plan = REQUIRES if plan is None else plan
        self.inputs = FIXED_INPUTS if inputs is None else inputs
        self.programs, self.require_claims, self.check_main = programs, bool(require_claims), bool(check_main)
        self.void, self.superseded, self.read_violations = set(), {}, set()

    def _clone(self, path, registry):
        if self.production:
            return Ledger(path, registry_sha256=registry[0], expected_registry=registry[1],
                          test_log=self.test_log, _canonical=self.canonical)
        return Ledger(path, registry_sha256=registry[0], expected_registry=registry[1],
                      plan=None if self.plan is REQUIRES else self.plan,
                      inputs=None if self.inputs is FIXED_INPUTS else self.inputs, test_log=self.test_log,
                      programs=self.programs, require_claims=self.require_claims, check_main=self.check_main,
                      fixture_root=self.root, _canonical=self.canonical)

    # ---- replay -------------------------------------------------------------------------
    def verify(self, *, anchor, _pending=None, _token=None):
        # _pending: {(path, old SHA): byte copy} of programs a PROGRAM_UPDATE being written replaces; D1 only (建议 5).
        need(_pending is None or _token is _DRIVER_TOKEN, 'Pending program replacements are D1-internal', 'F2')
        raw = self.path.read_bytes() if self.path.exists() else b''
        need(not raw or raw.endswith(b'\n'), 'Truncated ledger line')
        need(b'\r' not in raw, 'Ledger must use LF')
        parsed, previous = [], ZERO
        for seq, line in enumerate(raw.splitlines(keepends=True)):
            row = strict_json(line)
            need(isinstance(row, dict) and set(row) == FIELDS, 'Invalid ledger fields')
            need(line == canonical(row)+b'\n', 'Noncanonical ledger bytes')
            need(type(row['seq']) is int and row['seq'] == seq, 'Nonconsecutive ledger seq')
            need(row['prev_entry_sha256'] == previous, 'Ledger chain broken')
            payload = {k: v for k, v in row.items() if k != 'entry_sha256'}
            need(row['entry_sha256'] == sha(canonical(payload)), 'Ledger entry hash mismatch')
            check_sha_fields(row)
            need(row['card'] == CARD, 'Card/registry binding mismatch')
            parsed.append(row)
            previous = row['entry_sha256']
        need(isinstance(anchor, dict) and set(anchor) == {'seq', 'stage', 'entry_sha256'},
             'Independent external head anchor required')
        need(anchor == head(parsed), 'External anchor differs: deletion, truncation or chain rewrite')
        updates = {i: self._update_record(r) for i, r in enumerate(parsed) if r['stage'] == 'PROGRAM_UPDATE'}
        order = sorted(updates)
        if order:
            current, mapping = updates[order[0]]['old_registry']['sha256'], updates[order[0]]['old_mapping']
            last = updates[order[-1]]
            need(last['new_registry']['sha256'] == self.registry_sha256 and last['new_mapping'] == self.registry,
                 'Trusted registry is not the last PROGRAM_UPDATE registry')
        else:
            current, mapping = self.registry_sha256, self.registry
        # (path, old SHA) -> [(update index, byte copy kept in that PROGRAM_UPDATE directory)] (待决定 4)
        superseded = {}
        for i in order:
            for item in updates[i]['_old_sources']:
                superseded.setdefault((item['path'], item['sha256']), []).append((i, item['copy']))
        for key, copy in (_pending or {}).items():   # the PROGRAM_UPDATE being written now
            superseded.setdefault(tuple(key), []).append((len(parsed), copy))
        rows, void = [], set()
        self.read_violations = set()
        for i, row in enumerate(parsed):
            if i in updates:
                rec = updates[i]
                need(rec['old_registry']['sha256'] == current and rec['old_mapping'] == mapping,
                     'PROGRAM_UPDATE does not continue the registry chain')
                current, mapping = rec['new_registry']['sha256'], rec['new_mapping']
            if row['stage'] == 'REUSE' or row['status'] == 'REUSE':
                raise OpeningFailure('AUTHOR_REQUIRED', 'C4 REUSE contract is not implemented')
            need(row['registry_sha256'] == current, 'Card/registry binding mismatch')
            program = row['program']
            need(mapping.get(program['path']) == program['sha256'], 'Program not in trusted registry')
            # A program replaced by a later PROGRAM_UPDATE has no bytes left at its path; the byte copy that
            # update kept is checked instead (README_D1_FIX 待决定 4).
            later = [copy for j, copy in superseded.get((program['path'], program['sha256']), ()) if j > i]
            verify_file(dict(path=later[0], sha256=program['sha256']) if later else program)
            self._check_program_role(row)
            need(check_utc(row['utc_end']) >= check_utc(row['utc_start']), 'Negative wall interval')
            need(isinstance(row['command'], list) and row['command']
                 and all(isinstance(x, str) for x in row['command']), 'argv list required')
            need(isinstance(row['cwd'], str) and isinstance(row['environment'], dict), 'Execution metadata')
            for k in ('cpu_seconds', 'wall_seconds'):
                need(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] >= 0, 'Invalid cost')
            stage, status = row['stage'], row['status']
            need(stage in self.plan or stage in ('PROGRAM_UPDATE', 'REUSE'), 'Unknown stage')
            need(status in STATUSES, 'Unknown status')
            if stage == 'REUSE' or status == 'REUSE':
                raise OpeningFailure('AUTHOR_REQUIRED', 'C4 REUSE contract is not implemented')
            if stage == 'PROGRAM_UPDATE':
                need(status == 'PROGRAM_UPDATE', 'Stage/status mismatch')
                void |= self._check_update(row, updates[i], rows, void)
            else:
                need(status in ('DONE', 'FAILED', 'ABORTED'), 'Stage/status mismatch')
                if _recovered(row):
                    # Written by D1's recovery for a run that started earlier: its predecessors were the
                    # live DONE rows then; recorded even after a stop (the failure already happened).
                    self._check_aborted(row, rows)
                else:
                    self._admissible(stage, rows, void)
                    need(row['requires'] == self.dependencies(stage, rows, void),
                         'Fixed predecessor list does not match ledger')
                    self.coverage(stage, rows, row['inputs'], void)
                self._check_claim(row)
            manifest = safe_artifact(Path(row['run_dir'])/'MANIFEST.json')
            verify_file(dict(path=str(manifest), sha256=row['manifest_sha256']))
            need(isinstance(row['reads'], dict) and type(row['reads'].get('test_files')) is int
                 and row['reads']['test_files'] >= 0 and isinstance(row['reads'].get('by_purpose'), dict),
                 'Invalid READS summary')
            verify_file(dict(path=str(Path(row['run_dir'])/'READS.json'), sha256=row['reads']['reads_sha256']))
            audit = strict_json((Path(row['run_dir'])/'READS.json').read_bytes())
            need(isinstance(audit, list) and all(isinstance(x, dict) and
                 {'path', 'sha256', 'role', 'stage', 'purpose'} <= set(x) for x in audit), 'READS schema mismatch')
            by_purpose = {}
            for read in audit:
                hash_value(read['sha256'])
                need(read['stage'] == stage, 'READS stage mismatch')
                by_purpose[read['purpose']] = by_purpose.get(read['purpose'], 0)+1
            need(row['reads']['test_files'] == sum(x['role'] == 'test' for x in audit)
                 and row['reads']['by_purpose'] == by_purpose, 'READS summary differs from records')
            if forbidden_reads(stage, audit):
                # 建议 6 / Astra M1: a failed or interrupted run whose test read D2's policy refuses (a stage that
                # may read no test file, or a file, purpose or path outside the stage's scope) is still recorded;
                # _stops then stops everything for good (card F10 "不续跑"). Never DONE.
                need(status in ('FAILED', 'ABORTED'), 'Forbidden test read in ledger', 'F10')
                self.read_violations.add(row['entry_sha256'])
            if status in ('DONE', 'PROGRAM_UPDATE'):
                need(row['failure'] is None, 'DONE cannot contain failure')
                need(isinstance(row['outputs'], list), 'Outputs list required')
                roles = [x['role'] for x in row['outputs']]
                need(len(roles) == len(set(roles)), 'Duplicate output role')
                # All DONE outputs, superseded ones included: 旧输出保留、不删 (card :123, 0.7).
                for output in row['outputs']:
                    verify_file(output, output=True)
            else:
                self._check_failure(row)
            rows.append(row)
        self.void = void
        self.superseded = {k: v[0][1] for k, v in superseded.items() if any(j < len(parsed) for j, _ in v)}
        return rows

    def _check_program_role(self, row):
        if self.programs is None:
            return
        key = '_D1' if row['stage'] == 'PROGRAM_UPDATE' or _recovered(row) else row['stage']
        need(row['program']['path'] in self.programs.get(key, ()), 'Program not allowed to write this stage',
             'F2', stage=row['stage'], program=row['program']['path'])

    def _stops(self, rows, void, resolving=None):
        out = []
        for r in rows:
            if r['entry_sha256'] in self.read_violations:
                out.append(r['entry_sha256'])          # F10: a forbidden test read is never undone (建议 6, M1)
            elif resolving is not None and r['entry_sha256'] == resolving:
                continue
            elif (r['status'] == 'FAILED' and r['entry_sha256'] not in void
                  and r['failure']['category'] not in RESUMABLE | LOCAL_STOP):
                out.append(r['entry_sha256'])
        return out

    def _admissible(self, stage, rows, void):
        stops = self._stops(rows, void)
        need(not stops, 'Unresolved failure: the card says stop and hand to the author', 'F2', entries=stops)
        live = [r for r in rows if r['stage'] == stage and r['entry_sha256'] not in void]
        need(not any(r['status'] == 'DONE' for r in live), 'Stage already recorded')
        need(not any(r['status'] == 'FAILED' and r['failure']['category'] in LOCAL_STOP for r in live),
             'F11: the SUPP stop rule stopped this stage; hand to the author', 'F2', stage=stage)
        need(not any(r['status'] == 'FAILED' for r in live), 'Unresolved F4 failure: PROGRAM_UPDATE first', 'F2',
             stage=stage)

    def closure(self, stages):
        out, todo = set(), list(stages)
        while todo:
            s = todo.pop()
            if s not in out:
                out.add(s)
                todo += [c for c, req in self.plan.items() if s in req]
        return out

    def _update_record(self, row):
        roles = [o['role'] for o in row['outputs']] if isinstance(row['outputs'], list) else None
        need(roles == list(UPDATE_ROLES), 'PROGRAM_UPDATE outputs mismatch')
        files = {o['role']: o for o in row['outputs']}
        for o in row['outputs']:
            verify_file(o, output=True)
        rec = strict_json(Path(files['PROGRAM_UPDATE.json']['path']).read_bytes())
        need(isinstance(rec, dict) and rec['schema'] == 'OPENING_PROGRAM_UPDATE_V1'
             and (set(rec) == UPDATE_KEYS or set(rec) == UPDATE_F9_KEYS), 'PROGRAM_UPDATE record schema')
        for key, role in (('old_registry', 'OLD_PROGRAMS.json'), ('new_registry', 'NEW_PROGRAMS.json')):
            need(isinstance(rec[key], dict) and set(rec[key]) == {'path', 'sha256'}
                 and rec[key]['sha256'] == files[role]['sha256'], 'PROGRAM_UPDATE registry copy binding')
        need(rec['new_registry']['sha256'] == row['registry_sha256'], 'PROGRAM_UPDATE row registry')
        need(rec['authorization_sha256'] == files['AUTHORIZATION.json']['sha256'], 'Authorization copy binding')
        _mapping(rec['old_mapping'])
        _mapping(rec['new_mapping'])
        auth = strict_json(Path(files['AUTHORIZATION.json']['path']).read_bytes())
        _check_update_auth(auth)
        if 'cost_amendment' in rec:
            need(rec['cost_amendment'] in COST_AMENDMENTS, 'Cost amendment mismatch', 'F2')
            need(auth.get('cost_amendment') == rec['cost_amendment'],
                 'Authorization cost amendment mismatch', 'F2')
        expected_auth = dict(schema='OPENING_PROGRAM_UPDATE_AUTH_V1', failed_entry_sha256=rec['failed_entry_sha256'],
             old_registry_sha256=rec['old_registry']['sha256'], new_registry_sha256=rec['new_registry']['sha256'],
             extra_stages=rec['extra_stages'], exclusions=rec['exclusions'], reason=rec['reason'],
             author_quote=rec['author_quote'], author_quote_utc=rec['author_quote_utc'],
             author_quote_context=rec['author_quote_context'])
        if 'cost_amendment' in rec:
            expected_auth['cost_amendment'] = rec['cost_amendment']
        need(auth == expected_auth, 'Author authorization differs from PROGRAM_UPDATE record')
        # 建议 1: the authorization is anchored by the author's confirmation line in TEST_LOG, as OPEN's is.
        need(self.test_log is not None, 'PROGRAM_UPDATE needs the TEST_LOG author confirmation', 'F2')
        need(_update_confirmation(rec, self.canonical) in machine_rows(self.test_log, UPDATE_CONFIRM_PREFIX),
             'PROGRAM_UPDATE lacks its author confirmation line in TEST_LOG', 'F2')
        # 待决定 4: byte copies of every replaced program, inside this PROGRAM_UPDATE directory.
        index = strict_json(Path(files['OLD_SOURCES.json']['path']).read_bytes())
        folder = Path(row['run_dir'])/'OLD_SOURCES'
        need(isinstance(index, list) and all(isinstance(x, dict) and set(x) == {'path', 'sha256', 'bytes', 'copy'}
             for x in index), 'OLD_SOURCES schema')
        for item in index:
            copy = safe_artifact(item['copy'])
            need(copy.parent == folder, 'Old source copy outside its PROGRAM_UPDATE directory')
            verify_file(dict(path=str(copy), sha256=item['sha256'], bytes=item['bytes']), output=True)
        need(sorted((x['path'], x['sha256']) for x in index)
             == sorted((c['path'], c['old_sha256']) for c in rec['changes'] if c['old_sha256'] is not None),
             'Old source copies differ from the replaced programs')
        return dict(rec, _old_sources=index)

    def update_plan(self, rows, void, failed_sha, extra_stages, exclusions, old_mapping, new_mapping):
        """Deterministic content of a PROGRAM_UPDATE at this point of the chain (card :123).

        Voided: the failed stage, the author's extra stages, and every live stage a changed program wrote
        (affected_live_stages, unless the author excludes it with a reason), with all their downstream stages
        (README_D1_FIX 待决定 3: review recommendation, awaiting the author).
        """
        failed = [r for r in rows if r['entry_sha256'] == failed_sha]
        a3_f8 = (len(failed) == 1 and failed[0]['status'] == 'ABORTED' and isinstance(failed[0].get('failure'), dict)
                 and failed[0]['failure']['category'] == 'F8' and failed_sha in f8_amendments())
        a7_f7 = (len(failed) == 1 and failed[0]['status'] == 'FAILED' and isinstance(failed[0].get('failure'), dict)
                 and failed[0]['failure']['category'] == 'F7' and failed_sha in f7_amendments())
        need(len(failed) == 1 and isinstance(failed[0].get('failure'), dict)
             and ((failed[0]['status'] == 'FAILED' and failed[0]['failure']['category'] in ('F4', 'F9')) or a3_f8 or a7_f7)
             and failed_sha not in void,
             'PROGRAM_UPDATE must resolve one unresolved F4 or F9 FAILED row, an A3/A4/A5 F8 entry or the A7 F7 entry', 'F2')
        stops = [s for s in self._stops(rows, void, resolving=failed_sha)]
        need(not stops, 'Unresolved non-resumable failure: no PROGRAM_UPDATE path in the card', 'F2', entries=stops)
        need(isinstance(extra_stages, list) and len(set(extra_stages)) == len(extra_stages)
             and all(s in self.plan and s not in WRITE_ONCE for s in extra_stages),
             'Extra rerun stages must be distinct plan stages other than PRECHECK/OPEN', 'F2')
        changes = registry_diff(old_mapping, new_mapping)
        if failed[0]['failure']['category'] == 'F4':
            need(changes, 'F4 PROGRAM_UPDATE must change program SHA')
        if a3_f8:
            need(changes, 'A3 1.3 / A4 1.2 / A5 1.2: the F8 PROGRAM_UPDATE must change program SHA', 'F2')
        if a7_f7:
            need(changes, 'A7 1.1: the F7 PROGRAM_UPDATE must change program SHA', 'F2')
        changed = {c['path'] for c in changes}
        live = [r for r in rows if r['entry_sha256'] not in void and r['stage'] in self.plan]
        affected = sorted({r['stage'] for r in live if r['status'] in ('DONE', 'FAILED')
                           and r['stage'] not in WRITE_ONCE and r['program']['path'] in changed})
        need(isinstance(exclusions, list) and all(isinstance(x, dict) and set(x) == {'stage', 'reason'}
             and isinstance(x['reason'], str) and x['reason'].strip() for x in exclusions),
             'Each exclusion needs a stage and the author\'s reason', 'F2')
        excluded = [x['stage'] for x in exclusions]
        need(len(set(excluded)) == len(excluded) and set(excluded) <= set(affected),
             'Only affected live stages can be excluded', 'F2', affected=affected, excluded=excluded)
        seeds = sorted({failed[0]['stage']} | set(extra_stages) | (set(affected)-set(excluded)))
        closure = self.closure(seeds)
        need(not set(excluded) & closure, 'An excluded stage is voided anyway as a downstream stage', 'F2',
             excluded=sorted(set(excluded) & closure))
        invalidated = [r for r in live if r['stage'] in closure]
        need(not any(r['status'] == 'FAILED' and r['failure']['category'] in LOCAL_STOP for r in invalidated),
             'A PROGRAM_UPDATE cannot void an F11 SUPP stop', 'F2')
        return dict(failed_stage=failed[0]['stage'], seed_stages=seeds, closure_stages=sorted(closure),
                    invalidated=[r['entry_sha256'] for r in invalidated], affected_live_stages=affected,
                    exclusions=exclusions, changes=changes)

    def _check_update(self, row, rec, rows, void):
        need(row['requires'] == [] and row['inputs'] == [], 'PROGRAM_UPDATE takes no predecessor/input rows')
        failed = next((r for r in rows if r['entry_sha256'] == rec['failed_entry_sha256']), None)
        need(failed is not None, 'PROGRAM_UPDATE failed entry missing', 'F2')
        need(isinstance(failed.get('failure'), dict), 'PROGRAM_UPDATE target has no failure record', 'F2')
        expected = update_amendment(failed)
        record_keys = set(rec) - {'_old_sources'}
        if expected is not None:
            need(record_keys == UPDATE_F9_KEYS and rec.get('cost_amendment') == expected,
                 'F9/A3-F8 PROGRAM_UPDATE requires its sealed cost amendment', 'F2')
        else:
            need(record_keys == UPDATE_KEYS, 'F4 PROGRAM_UPDATE schema mismatch', 'F2')
        plan = self.update_plan(rows, void, rec['failed_entry_sha256'], rec['extra_stages'], rec['exclusions'],
                                rec['old_mapping'], rec['new_mapping'])
        need(all(rec[k] == v for k, v in plan.items()), 'PROGRAM_UPDATE closure/changes differ from the ledger')
        return set(plan['invalidated'])

    def _check_aborted(self, row, rows):
        refs = row['requires']
        need(isinstance(refs, list) and [r.get('stage') for r in refs] == list(self.plan[row['stage']]),
             'ABORTED predecessor list')
        for ref in refs:
            need(set(ref) == {'stage', 'entry_sha256'} and any(r['entry_sha256'] == ref['entry_sha256']
                 and r['stage'] == ref['stage'] and r['status'] == 'DONE' for r in rows),
                 'ABORTED predecessor was not an earlier DONE row')
        for item in row['inputs']:
            verify_file(item)

    def _check_claim(self, row):
        claims = [i for i in row['inputs'] if i.get('role') == CLAIM_ROLE]
        if row['stage'] in ('PRECHECK', 'OPEN') or not (self.require_claims or claims or row['status'] == 'ABORTED'):
            return
        need(len(claims) == 1, 'Exactly one run claim required', 'F2')
        verify_file(claims[0])
        claim = strict_json(Path(claims[0]['path']).read_bytes())
        need(isinstance(claim, dict) and claim.get('schema') == 'OPENING_RUN_CLAIM_V1'
             and claim['stage'] == row['stage'] and claim['ledger_path'] == str(self.canonical)
             and claim['card'] == CARD, 'Run claim binding', 'F2')
        rd = Path(claim['run_dir'])
        recovered = _recovered(row)
        if recovered:
            ok = _is_abort_record(row['run_dir'], rd)
        else:
            ok = Path(row['run_dir']) in {'DONE': [rd], 'FAILED': [rd, rd.with_name(rd.name+'_FAILED')]}[row['status']]
        need(ok, 'Row run directory differs from its claim', 'F2')
        need(row['requires'] == claim['requires'] and row['inputs'] == claim['inputs']+[claims[0]],
             'Row predecessors/inputs differ from its claim', 'F2')
        if not recovered:
            need(row['program'] == claim['program'], 'Row program differs from its claim', 'F2')
            return
        path = Path(row['run_dir'])/'FAILURE.json'
        verify_file(dict(path=str(path), sha256=row['failure']['failure_json_sha256']))
        info = strict_json(path.read_bytes())
        need(isinstance(info, dict) and RECORD_KEYS <= set(info) and info['recovered'] is True
             and info['claim'] == claims[0] and info['claimed_run_dir'] == str(rd), 'Recovery record binding', 'F2')
        if row['status'] == 'FAILED':
            # M1: the dead run's own FAILURE.json, in its _FAILED directory, fixes category and message.
            src = info['source']
            need(isinstance(src, dict) and set(src) == {'path', 'sha256'}
                 and src['path'] == str(rd.with_name(rd.name+'_FAILED')/'FAILURE.json'), 'Recovered failure source', 'F2')
            verify_file(src)
            own = strict_json(Path(src['path']).read_bytes())
            need(isinstance(own, dict) and own.get('category') == row['failure']['category']
                 and own.get('message') == row['failure']['message'], 'Recovered failure differs from its source', 'F2')
        else:
            need(info['source'] is None, 'ABORTED rows have no failure source', 'F2')
        # 待决定 9: the run's last COST.json, or cost unknown (recorded as 0; stage_cost lists it).
        if info['cost_known'] is True:
            verify_file(info['cost_source'])
            need(row['cpu_seconds'] == info['cost_cpu_seconds'], 'Recovered cost differs from COST.json', 'F2')
        else:
            need(info['cost_known'] is False and row['cpu_seconds'] == 0, 'Unknown cost must be recorded as 0', 'F2')

    def _check_failure(self, row):
        f = row['failure']
        need(isinstance(f, dict) and set(f) == {'category', 'message', 'failure_json_sha256'},
             'Failure details required')
        path = Path(row['run_dir'])/'FAILURE.json'
        verify_file(dict(path=str(path), sha256=f['failure_json_sha256']))
        info = strict_json(path.read_bytes())
        need(isinstance(info, dict) and info.get('category') == f['category'] and info.get('message') == f['message']
             and isinstance(f['message'], str), 'FAILURE.json differs from ledger failure')
        if row['status'] == 'ABORTED':
            need(f['category'] == 'F8', 'ABORTED rows are F8')
        else:
            need(f['category'] in FAIL_CATEGORIES, 'Unknown failure category', found=f['category'])
            need(f['category'] not in LOCAL_STOP or row['stage'] in SUPP_STAGES, 'F11 belongs to SUPP stages only',
                 'F2', stage=row['stage'])

    def stage_cost(self, rows, stage):
        """F9 input (card 1.8): CPU seconds over every attempt of a stage. Attempts whose cost was lost with a
        killed process are listed; README_D1_FIX 待决定 9 has callers count them as the whole limit."""
        reset_after = -1
        for i, r in enumerate(rows):
            if r['stage'] != 'PROGRAM_UPDATE':
                continue
            rec = self._update_record(r)
            target = next((x for x in rows if x['entry_sha256'] == rec['failed_entry_sha256']), None)
            if target is None or target['failure']['category'] != 'F9':
                continue
            if target['stage'] == stage or (stage.startswith('STEP6_') and target['stage'].startswith('STEP6_')):
                reset_after = max(reset_after, i)
        seconds, unknown = 0., []
        for i, r in enumerate(rows):
            if i <= reset_after:
                continue
            if r['stage'] == stage and r['status'] in ('DONE', 'FAILED', 'ABORTED'):
                seconds += r['cpu_seconds']
                if _recovered(r) and strict_json((Path(r['run_dir'])/'FAILURE.json').read_bytes())['cost_known'] is not True:
                    unknown.append(r['entry_sha256'])
        return dict(cpu_seconds=seconds, unknown_cost_entries=unknown)

    # ---- queries ------------------------------------------------------------------------
    def _void_from(self, rows):
        void = set()
        for r in rows:
            if r['stage'] == 'PROGRAM_UPDATE':
                void |= set(self._update_record(r)['invalidated'])
        return void

    def live_done(self, rows, void=None):
        """Latest DONE of each stage not invalidated by a later PROGRAM_UPDATE (at most one by construction)."""
        void = self._void_from(rows) if void is None else void
        return {r['stage']: r for r in rows if r['status'] == 'DONE' and r['entry_sha256'] not in void}

    def dependencies(self, stage, rows, void=None):
        need(stage in self.plan, 'Unknown stage')
        void = self._void_from(rows) if void is None else void
        refs = []
        for required in self.plan[stage]:
            found = [r for r in rows if r['stage'] == required and r['status'] == 'DONE'
                     and r['entry_sha256'] not in void]
            need(len(found) == 1, 'Required DONE stage missing', stage=required)
            refs.append(dict(stage=required, entry_sha256=found[0]['entry_sha256']))
        return refs

    def coverage(self, stage, rows, inputs, void=None):
        void = self._void_from(rows) if void is None else void
        selected = {}
        for prior, role in self.inputs.get(stage, ()):
            found = [o for r in rows if r['stage'] == prior and r['status'] == 'DONE'
                     and r['entry_sha256'] not in void for o in r['outputs'] if o['role'] == role]
            need(len(found) == 1, 'Fixed predecessor output missing', stage=prior, role=role)
            o = found[0]
            need(any(all(i.get(k) == o[k] for k in ('role', 'path', 'sha256')) for i in inputs),
                 'Inputs omit fixed predecessor output', stage=prior, role=role)
            selected[(prior, role)] = o
        for item in inputs:
            verify_file(item)
        return selected

    def fixed_inputs(self, stage, rows, void=None, extras=()):
        """Input rows of a stage from the live DONE rows: FIXED_INPUTS, then caller extras."""
        void = self._void_from(rows) if void is None else void
        out = []
        for prior, role in self.inputs.get(stage, ()):
            found = [o for r in rows if r['stage'] == prior and r['status'] == 'DONE'
                     and r['entry_sha256'] not in void for o in r['outputs'] if o['role'] == role]
            need(len(found) == 1, 'Fixed predecessor output missing', 'F2', stage=prior, role=role)
            out.append(dict(role=found[0]['role'], path=found[0]['path'], sha256=found[0]['sha256']))
        return out+[dict(x) for x in extras]

    def require(self, stage, *, anchor, inputs):
        rows = self.verify(anchor=anchor)
        need(stage in self.plan, 'Unknown stage')
        self._admissible(stage, rows, self.void)
        refs = self.dependencies(stage, rows, self.void)
        selected = self.coverage(stage, rows, inputs, self.void)
        return dict(rows=rows, requires=refs, locked_inputs=selected, head=head(rows),
                    void=sorted(self.void), live=self.live_done(rows, self.void))

    # ---- write --------------------------------------------------------------------------
    def append(self, entry, *, anchor, _token=None, _next_registry=None, _pending=None):
        if self.production:
            need(self._driver_token is _DRIVER_TOKEN or _token is _DRIVER_TOKEN,
                 'Production appends belong to D1 drivers', 'F2')
            formal_ready(entry['stage'])
        need(_next_registry is None and _pending is None or _token is _DRIVER_TOKEN,
             'Registry changes are D1-internal', 'F2')
        # M2: OS locks; a writer killed while holding them no longer blocks recovery or later stages.
        fd = _wait_lock(self.path.with_name(self.path.name+'.append_lock'))
        log_fd = None
        try:
            if self.test_log is not None:
                log_fd = _wait_lock(self.test_log.with_name(self.test_log.name+'.opening_append_lock'))
                need(read_anchor(self.test_log, self.path) == anchor, 'TEST_LOG head changed', 'F2')
            rows = (self.verify(anchor=anchor) if _pending is None else
                    self.verify(anchor=anchor, _pending=_pending, _token=_DRIVER_TOKEN))
            row = dict(entry, seq=len(rows), prev_entry_sha256=head(rows)['entry_sha256'])
            row['entry_sha256'] = sha(canonical(row))
            need(set(row) == FIELDS, 'Ledger entry fields missing or extra')
            registry = _next_registry or (self.registry_sha256, self.registry)
            # Validate prospective bytes before committing: the full replay of a new isolated candidate.
            candidate = self.path.with_name(self.path.name+'.candidate')
            if candidate.exists():
                candidate.unlink()      # left by a writer killed under this lock; never part of the ledger
            old = self.path.read_bytes() if self.path.exists() else b''
            with candidate.open('xb') as stream:
                stream.write(old+canonical(row)+b'\n')
            try:
                self._clone(candidate, registry).verify(anchor=head(rows+[row]))
            finally:
                candidate.unlink()
            with self.path.open('ab') as stream:
                stream.write(canonical(row)+b'\n')
                stream.flush()
                os.fsync(stream.fileno())
            if self.test_log is not None:
                # Ledger first, external anchor second. Any crash in between leaves a
                # detectable unanchored tail; never auto-repair it from the ledger.
                append_anchor(self.test_log, self.path, row)
            self.registry_sha256, self.registry = registry[0], dict(registry[1])
            return row
        finally:
            if log_fd is not None:
                _unlock(log_fd)
            _unlock(fd)


def head(rows):
    return dict(seq=rows[-1]['seq'], stage=rows[-1]['stage'], entry_sha256=rows[-1]['entry_sha256']) if rows else \
        dict(seq=-1, stage=None, entry_sha256=ZERO)


def machine_rows(path, prefix):
    """Only D1 emits these lines. Human TEST_LOG prose is preserved verbatim."""
    path = safe_artifact(path)
    raw = path.read_bytes()
    rows = []
    for line in raw.splitlines(keepends=True):
        if not line.startswith(prefix):
            continue
        need(line.endswith(b'\n') and not line.endswith(b'\r\n'), 'Incomplete/noncanonical machine line')
        row = strict_json(line[len(prefix):-1])
        need(line == prefix+canonical(row)+b'\n', 'Machine line bytes changed')
        rows.append(row)
    return rows


def read_anchor(test_log, ledger_path):
    ledger_path = str(safe_artifact(ledger_path))
    last, counts = head([]), {}
    for row in machine_rows(test_log, ANCHOR_PREFIX):
        need(set(row) == {'ledger_path', 'entries', 'stage', 'entry_sha256', 'utc'}, 'Invalid anchor schema')
        hash_value(row['entry_sha256'])
        check_utc(row['utc'])
        key = row['ledger_path']
        need(type(row['entries']) is int and row['entries'] == counts.get(key, 0)+1,
             'Missing/duplicate/reordered TEST_LOG anchor')
        need(isinstance(row['stage'], str) and row['stage'], 'Anchor stage required')
        counts[key] = row['entries']
        if key == ledger_path:
            last = dict(seq=row['entries']-1, stage=row['stage'], entry_sha256=row['entry_sha256'])
    return last


def append_anchor(test_log, ledger_path, row):
    """Called only while Ledger.append owns both append locks."""
    test_log = safe_artifact(test_log)
    expected = dict(seq=row['seq']-1, stage=None, entry_sha256=row['prev_entry_sha256'])
    current = read_anchor(test_log, ledger_path)
    need(current['seq'] == expected['seq'] and current['entry_sha256'] == expected['entry_sha256'],
         'External anchor no longer matches predecessor')
    value = dict(ledger_path=str(safe_artifact(ledger_path)), entries=row['seq']+1,
                 stage=row['stage'], entry_sha256=row['entry_sha256'], utc=utc())
    raw = test_log.read_bytes()
    with test_log.open('ab') as stream:
        stream.write((b'\n' if raw and not raw.endswith(b'\n') else b'')+ANCHOR_PREFIX+canonical(value)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def append_confirmation(test_log, confirmation):
    """D1 is the sole log writer; callers must supply the actual author's quote.

    This records an attestation, not a signature or a substitute for authorization.
    No invocation against the real TEST_LOG is part of this implementation task.
    """
    need(confirmation.get('schema') == 'OPENING_CONFIRM_V1' and confirmation.get('card') == CARD,
         'Confirmation schema/card mismatch')
    for key in ('registry_sha256', 'evidence_sha256', 'result_shells_sha256'):
        hash_value(confirmation[key])
    check_utc(confirmation['author_quote_utc'])
    need(isinstance(confirmation.get('author_quote'), str) and confirmation['author_quote'].strip()
         and bool(confirmation.get('author_quote_context')), 'Author quote/context required')
    _append_log_line(test_log, CONFIRM_PREFIX, confirmation)


def _append_log_line(test_log, prefix, value):
    path = safe_artifact(test_log)
    fd = _wait_lock(path.with_name(path.name+'.opening_append_lock'))
    try:
        raw = path.read_bytes()
        with path.open('ab') as stream:
            stream.write((b'\n' if raw and not raw.endswith(b'\n') else b'')+prefix+canonical(value)+b'\n')
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        _unlock(fd)


def _update_confirmation(rec, ledger_path):
    out = dict(schema='OPENING_UPDATE_CONFIRM_V1', card=CARD, ledger_path=str(ledger_path),
                failed_entry_sha256=rec['failed_entry_sha256'], old_registry_sha256=rec['old_registry']['sha256'],
                new_registry_sha256=rec['new_registry']['sha256'], authorization_sha256=rec['authorization_sha256'],
                author_quote=rec['author_quote'], author_quote_utc=rec['author_quote_utc'],
                author_quote_context=rec['author_quote_context'])
    if 'cost_amendment' in rec:
        out['cost_amendment'] = rec['cost_amendment']
    return out


def append_update_confirmation(test_log, confirmation):
    """建议 1 / 待决定 5: the author's TEST_LOG confirmation of one PROGRAM_UPDATE authorization and its new
    registry SHA. The caller supplies the author's own words; the quote, UTC and context must equal the
    authorization file's. Like append_confirmation, an attestation, not a signature.
    """
    need(isinstance(confirmation, dict) and confirmation.get('schema') == 'OPENING_UPDATE_CONFIRM_V1'
         and confirmation.get('card') == CARD
         and (set(confirmation) == UPDATE_CONFIRM_KEYS or set(confirmation) == UPDATE_CONFIRM_F9_KEYS),
         'Update confirmation schema/card mismatch', 'F2')
    for key in ('failed_entry_sha256', 'old_registry_sha256', 'new_registry_sha256', 'authorization_sha256'):
        hash_value(confirmation[key])
    if 'cost_amendment' in confirmation:
        need(confirmation['cost_amendment'] in COST_AMENDMENTS,
             'Cost amendment confirmation mismatch', 'F2')
    check_utc(confirmation['author_quote_utc'])
    need(isinstance(confirmation['author_quote'], str) and confirmation['author_quote'].strip()
         and isinstance(confirmation['author_quote_context'], str) and confirmation['author_quote_context'].strip(),
         'Author quote/context required', 'F2')
    need(isinstance(confirmation['ledger_path'], str) and confirmation['ledger_path'], 'Ledger path required', 'F2')
    _append_log_line(test_log, UPDATE_CONFIRM_PREFIX, confirmation)


def require_stage(ledger, stage, *, anchor, inputs):
    formal_ready()
    need(ledger.plan is REQUIRES and ledger.inputs is FIXED_INPUTS, 'Custom formal plan rejected', 'F4')
    return ledger.require(stage, anchor=anchor, inputs=inputs)


# ======================================================================================
# D1 fix (README_D1_FIX): stage sessions (DONE/FAILED), STEP0_CLOSE, PROGRAM_UPDATE, F8 ABORTED
# ======================================================================================
def _check_update_auth(auth):
    need(isinstance(auth, dict) and auth.get('schema') == 'OPENING_PROGRAM_UPDATE_AUTH_V1'
         and (set(auth) == AUTH_KEYS or set(auth) == AUTH_F9_KEYS),
         'PROGRAM_UPDATE authorization schema', 'F2')
    for k in ('failed_entry_sha256', 'old_registry_sha256', 'new_registry_sha256'):
        hash_value(auth[k])
    # The quote is the author's own words, supplied by the caller in this file; D1 never fills it.
    need(isinstance(auth['author_quote'], str) and auth['author_quote'].strip()
         and isinstance(auth['author_quote_context'], str) and auth['author_quote_context'].strip()
         and isinstance(auth['reason'], str) and auth['reason'].strip(), 'Author quote, context and reason required', 'F2')
    check_utc(auth['author_quote_utc'])
    need(isinstance(auth['extra_stages'], list) and all(isinstance(s, str) for s in auth['extra_stages']),
         'extra_stages list required', 'F2')
    need(isinstance(auth['exclusions'], list), 'exclusions list required ([] voids every affected stage)', 'F2')
    if 'cost_amendment' in auth:
        need(auth['cost_amendment'] in COST_AMENDMENTS, 'Cost amendment mismatch', 'F2')


def _environment():
    def version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    return dict(python=sys.version, numpy=_common.np.__version__, torch=version('torch'), numba=version('numba'),
                threads={k: os.environ.get(k) for k in THREADS})


def _claims_dir(chain):
    return chain.canonical.parent/'RUN_CLAIMS'


def run_claims(chain, rows):
    """Every claim file with whether a ledger row (DONE/FAILED/ABORTED) closes it."""
    folder = _claims_dir(chain)
    out = []
    for p in sorted(folder.glob('*.json')) if folder.is_dir() else ():
        raw = p.read_bytes()
        claim = strict_json(raw)
        ref = dict(role=CLAIM_ROLE, path=str(safe_artifact(p)), sha256=sha(raw))
        closed = any(i == ref for r in rows for i in r['inputs'])
        out.append(dict(path=p, lock=p.with_suffix('.lock'), claim=claim, ref=ref, closed=closed))
    return out


def _anchor(chain):
    need(chain.test_log is not None, 'External TEST_LOG anchor required', 'F2')
    return read_anchor(chain.test_log, chain.canonical)


def _write_atomic(path, value):
    """建议 3: a claim is either absent or complete; a kill mid-write leaves only an ignored *.json.tmp."""
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    write_new(tmp, value)
    need(not path.exists(), 'Claim file already exists', 'F2', path=str(path))
    os.rename(tmp, path)


def _pid_alive(pid):
    """建议 3: the claim's process must be gone before its directory is renamed (the free lock says so too)."""
    if type(pid) is not int or pid <= 0 or pid == os.getpid():
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5                  # access denied: it exists
        try:
            code = wintypes.DWORD()
            ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == 259                # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stage_program(chain, stage, program):
    p = Path(program)
    p = (p if p.is_absolute() else ROOT/p).absolute()
    key = str(p)
    if chain.programs is not None:
        need(key in chain.programs.get(stage, ()), 'Program not allowed to write this stage', 'F2',
             stage=stage, program=key)
    need(p.is_file() and chain.registry.get(key) == digest_file(p), 'Program not in trusted registry or changed',
         'F4', program=key)
    if chain.check_main:
        main = getattr(sys.modules.get('__main__'), '__file__', None)
        need(main is not None and Path(main).resolve() == p.resolve(), 'Stage program must be the running entry',
             'F2', program=key, main=main)
    return dict(path=key, sha256=chain.registry[key])


def _d1_program(chain, program):
    if chain.production:
        need(program is None, 'Production D1 identity is this file', 'F4')
        p = ENTRY
    else:
        need(program is not None, 'Constructed D1 identity required', 'F4')
        p = Path(program).absolute()
    if chain.programs is not None:
        need(str(p) in chain.programs.get('_D1', ()), 'Program is not D1', 'F2')
    return p


def _reads_summary(path):
    audit = strict_json(Path(path).read_bytes())
    need(isinstance(audit, list) and all(isinstance(x, dict) for x in audit), 'READS schema mismatch')
    by_purpose = {}
    for read in audit:
        by_purpose[read['purpose']] = by_purpose.get(read['purpose'], 0)+1
    return dict(test_files=sum(x.get('role') == 'test' for x in audit), by_purpose=by_purpose,
                reads_sha256=digest_file(path))


class StageSession:
    """Write right for one stage, one run directory, one attempt; from begin_stage only.

    done() and failed() each append exactly one row of this stage; the row is replayed in full
    (predecessors, fixed inputs, claim, program) before it is written. A session never closed by
    a row is recorded later as ABORTED by recover_aborted (card F8, 1.9).
    """
    def __init__(self, chain, claim, ref, lockfd, start, _key):
        need(_key is _DRIVER_TOKEN, 'StageSession comes from begin_stage', 'F2')
        self.chain, self.claim, self.ref, self._lockfd, self.start = chain, claim, ref, lockfd, start
        self.stage, self.run_dir, self.requires = claim['stage'], Path(claim['run_dir']), claim['requires']
        self.inputs, self.closed = claim['inputs'], False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        """Release the run lock without a row; the attempt is then an interrupted run (F8)."""
        if self._lockfd is not None:
            _unlock(self._lockfd)
            self._lockfd = None
        self.closed = True

    def _commit(self, status, run_dir, outputs, failure, worker_cpu_seconds):
        need(not self.closed, 'Session already closed', 'F2')
        need(type(worker_cpu_seconds) in (int, float) and math.isfinite(worker_cpu_seconds)
             and worker_cpu_seconds >= 0, 'worker_cpu_seconds must be finite and non-negative', 'F2')
        manifest, reads = run_dir/'MANIFEST.json', run_dir/'READS.json'
        need(manifest.is_file() and reads.is_file(), 'Run directory lacks MANIFEST.json or READS.json', 'F2')
        entry = dict(stage=self.stage, status=status, utc_start=self.claim['utc_start'], utc_end=utc(), card=CARD,
            registry_sha256=self.chain.registry_sha256, program=self.claim['program'], command=list(sys.orig_argv),
            cwd=str(Path.cwd()), environment=_environment(), run_dir=str(run_dir),
            manifest_sha256=digest_file(manifest), requires=self.requires, inputs=self.inputs+[self.ref],
            outputs=outputs, reads=_reads_summary(reads),
            cpu_seconds=time.process_time()-self.start[0]+float(worker_cpu_seconds),
            wall_seconds=time.perf_counter()-self.start[1], failure=failure)
        row = self.chain.append(entry, anchor=_anchor(self.chain), _token=_DRIVER_TOKEN)
        self.close()
        return row

    def done(self, outputs, *, worker_cpu_seconds=0.):
        """outputs: [(role, path)] inside the claimed run directory; D1 hashes them."""
        need(self.run_dir.is_dir(), 'Claimed run directory missing', 'F2')
        rows = []
        for role, path in outputs:
            p = safe_artifact(path)
            need(p.is_relative_to(self.run_dir) and p.is_file(), 'Output outside the claimed run directory', 'F2',
                 role=role, path=str(p))
            rows.append(file_row(p, role))
        need(len({r['role'] for r in rows}) == len(rows), 'Duplicate output role')
        return self._commit('DONE', self.run_dir, rows, None, worker_cpu_seconds)

    def failed(self, *, worker_cpu_seconds=0.):
        """FAILURE.json (category, message) in the claimed directory or its _FAILED rename (card 0.6)."""
        found = [d for d in (self.run_dir, self.run_dir.with_name(self.run_dir.name+'_FAILED')) if d.is_dir()]
        need(len(found) == 1, 'Exactly one claimed or _FAILED run directory required', 'F2')
        path = found[0]/'FAILURE.json'
        need(path.is_file(), 'FAILURE.json required for a FAILED row', 'F2')
        info = strict_json(path.read_bytes())
        need(isinstance(info, dict) and info.get('category') in FAIL_CATEGORIES and isinstance(info.get('message'), str),
             'FAILURE.json needs a card failure category and a message', 'F2', found=info.get('category'))
        need(info['category'] not in LOCAL_STOP or self.stage in SUPP_STAGES, 'F11 belongs to SUPP stages only', 'F2')
        failure = dict(category=info['category'], message=info['message'], failure_json_sha256=digest_file(path))
        return self._commit('FAILED', found[0], [], failure, worker_cpu_seconds)


def begin_stage(chain, stage, *, anchor, inputs, run_dir, program):
    """Check predecessors, claim the stage and the run directory, hold the run lock.

    program: the registered writer of `stage` (card 0.3), root-relative or absolute. In production
    it must also be the running __main__ file. inputs: chain.fixed_inputs(stage, rows) plus extras.
    """
    need(stage in chain.plan and stage not in ('PRECHECK', 'OPEN'), 'Stage unknown or has its own D1 driver',
         'F2', stage=stage)
    if chain.production:
        formal_ready(stage)
        need(chain.plan is REQUIRES and chain.inputs is FIXED_INPUTS, 'Custom formal plan rejected', 'F4')
    need(chain.test_log is not None, 'External TEST_LOG anchor required', 'F2')
    prog = _stage_program(chain, stage, program)
    run_dir = safe_artifact(run_dir)
    if chain.production:
        need(run_dir.is_relative_to(ROOT/'m1/runs'), 'Formal run directory must be under m1/runs', 'F4')
    need(_RESERVED.search(run_dir.name) is None, 'Run directory name reserved', 'F2')
    need(not run_dir.with_name(run_dir.name+'_FAILED').exists()
         and not run_dir.with_name(run_dir.name+'_ABORTED').exists()
         and not _abort_record_name(run_dir).exists(), 'Run directory name already used', 'F2')
    if run_dir.exists():
        need(run_dir.is_dir() and not any(run_dir.iterdir()), 'Run directory must be new and empty', 'F2')
    inputs = [dict(role=i['role'], path=i['path'], sha256=i['sha256']) for i in inputs]
    need(not any(i['role'] == CLAIM_ROLE for i in inputs), 'Run claim role reserved', 'F2')
    folder = _claims_dir(chain)
    folder.mkdir(exist_ok=True)
    guard = _wait_lock(chain.path.with_name(chain.path.name+'.append_lock'))     # M2: OS lock
    lockfd = None
    try:
        checked = chain.require(stage, anchor=anchor, inputs=inputs)
        for c in run_claims(chain, checked['rows']):
            if c['claim'].get('stage') == stage and not c['closed']:
                probe = _lock(c['lock'])
                if probe is None:
                    raise OpeningFailure('F2', 'Another attempt of this stage is running', claim=str(c['path']))
                _unlock(probe)
                raise OpeningFailure('F8', 'An interrupted attempt must be recorded first (--recover-aborted)',
                                     claim=str(c['path']))
        name = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S-%f')+'_'+stage+'_'+str(os.getpid())
        lockfd = _lock(folder/(name+'.lock'))
        need(lockfd is not None, 'Run lock unavailable', 'F2')
        claim = dict(schema='OPENING_RUN_CLAIM_V1', card=CARD, stage=stage, run_dir=str(run_dir), program=prog,
                     ledger_path=str(chain.canonical), head_at_start=checked['head'], requires=checked['requires'],
                     inputs=inputs, pid=os.getpid(), utc_start=utc())
        # 建议 4: the claim names the directory before it exists, so a kill in between is still recovered (F8).
        _write_atomic(folder/(name+'.json'), claim)
        run_dir.mkdir(parents=True, exist_ok=True)
        start = (time.process_time(), time.perf_counter())
    except BaseException:
        if lockfd is not None:
            _unlock(lockfd)
        raise
    finally:
        _unlock(guard)
    ref = file_row(folder/(name+'.json'), CLAIM_ROLE)
    ref.pop('bytes')
    return StageSession(chain, claim, ref, lockfd, start, _DRIVER_TOKEN)


def commit_step0_close(chain, run_dir, *, program=None):
    """STEP0_CLOSE (card 0.3): D1 row whose requires list the 0a-0e entries; no output file."""
    prog = _d1_program(chain, program)
    session = begin_stage(chain, 'STEP0_CLOSE', anchor=_anchor(chain), inputs=[], run_dir=run_dir, program=prog)
    with session:
        write_new(session.run_dir/'READS.json', [])
        write_new(session.run_dir/'MANIFEST.json', dict(card=CARD, stage='STEP0_CLOSE',
            program=session.claim['program'], requires=session.requires, ledger_head_at_start=session.claim['head_at_start'],
            command=list(sys.orig_argv)))
        return session.done([])


def _flat_registry(raw):
    mapping = _mapping(strict_json(raw))
    for path, h in mapping.items():
        need(digest_file(safe_artifact(path)) == h, 'Constructed registry file changed', 'F4', path=path)
    return mapping


def _load_registry(chain, raw):
    """A registry of this chain's kind: C1 OPENING_PROGRAMS_V1 (production, or a constructed C1 root) or flat."""
    if chain.root is not None:
        return verify_registry(strict_json(raw), chain.root)
    return _flat_registry(raw)


def stash_sources(paths, folder):
    """待决定 4: keep the bytes of programs about to be edited, named by SHA, before the edit.
    commit_program_update(old_sources=folder) copies them into the PROGRAM_UPDATE directory."""
    folder = safe_artifact(folder)
    need(not folder.exists(), 'Stash directory must be new', 'F2')
    folder.mkdir(parents=True)
    out = []
    for p in paths:
        raw = safe_artifact(p).read_bytes()
        with (folder/sha(raw)).open('xb') as stream:
            stream.write(raw)
        out.append(dict(path=str(safe_artifact(p)), sha256=sha(raw)))
    return out


def _old_sources(changes, folder):
    folder = safe_artifact(folder)
    found = {}
    for c in changes:
        if c['old_sha256'] is None:
            continue
        p = folder/c['old_sha256']
        need(p.is_file() and digest_file(p) == c['old_sha256'],
             'Bytes of a replaced program are missing: stash them before editing (stash_sources)', 'F2', path=c['path'])
        found[(c['path'], c['old_sha256'])] = str(p)
    return found


def commit_program_update(chain, out, *, failed_entry_sha256, old_registry_path, new_registry_path,
                          authorization_path, old_sources, program=None):
    """PROGRAM_UPDATE (card :123): old/new SHA, reason, the author's quote; voids the rerun closure.

    The closure (update_plan) is computed by D1 from the ledger; the caller cannot narrow it. Reason, extra
    stages, exclusions and the quote come only from the author authorization file, whose SHA the author
    confirms in TEST_LOG (append_update_confirmation). old_sources: the stash_sources directory holding the
    old bytes of every replaced program; they are copied here and bound byte for byte.
    """
    start = (utc(), time.process_time(), time.perf_counter())
    if chain.production:
        formal_ready('PROGRAM_UPDATE')
    out = safe_artifact(out)
    if chain.production:
        need(out.is_relative_to(ROOT/'m1/runs'), 'Formal PROGRAM_UPDATE directory must be under m1/runs', 'F4')
    d1 = _d1_program(chain, program)
    old_path, new_path = safe_artifact(old_registry_path), safe_artifact(new_registry_path)
    old_raw, new_raw = old_path.read_bytes(), new_path.read_bytes()
    need(sha(old_raw) == chain.registry_sha256, 'Old registry copy differs from the chain registry', 'F2')
    new_sha = sha(new_raw)
    need(new_path != old_path,
         'New registry must be a new file (待决定 5); the old one is kept', 'F2')
    new_mapping = _load_registry(chain, new_raw)
    need(new_mapping.get(str(d1)) == digest_file(d1), 'D1 absent from the new registry', 'F4')
    changes = registry_diff(chain.registry, new_mapping)
    pending = _old_sources(changes, old_sources)
    anchor = _anchor(chain)
    rows = chain.verify(anchor=anchor, _pending=pending, _token=_DRIVER_TOKEN)
    if chain.production:
        n = sum(r['stage'] == 'PROGRAM_UPDATE' for r in rows)+2
        need(new_path == ROOT/_OP/('PROGRAMS_V%d.json' % n), 'Production registry versions are PROGRAMS_V<n>.json',
             'F2', expected=str(ROOT/_OP/('PROGRAMS_V%d.json' % n)))
    auth_raw = safe_artifact(authorization_path).read_bytes()
    auth = strict_json(auth_raw)
    _check_update_auth(auth)
    need(auth['failed_entry_sha256'] == failed_entry_sha256 and auth['old_registry_sha256'] == chain.registry_sha256
         and auth['new_registry_sha256'] == new_sha, 'Authorization does not name this failure and these registries', 'F2')
    failed_row = next((r for r in rows if r['entry_sha256'] == failed_entry_sha256), None)
    need(failed_row is not None, 'Failed entry not found', 'F2')
    need(isinstance(failed_row.get('failure'), dict), 'Failed entry has no failure details', 'F2')
    if failed_row['failure']['category'] == 'F4':
        need(new_sha != chain.registry_sha256, 'F4 PROGRAM_UPDATE requires a changed registry', 'F2')
    else:
        expected = update_amendment(failed_row)
        need(expected is not None, 'Only F4/F9, an A3/A4/A5 F8 entry or the A7 F7 entry can be updated', 'F2')
        need(auth.get('cost_amendment') == expected,
             'Authorization requires the sealed cost amendment of this target', 'F2')
        if failed_row['status'] == 'ABORTED':
            need(new_sha != chain.registry_sha256, 'A3 1.3 / A4 1.2 / A5 1.2: F8 PROGRAM_UPDATE requires a changed registry', 'F2')
        if failed_row['failure']['category'] == 'F7':
            need(new_sha != chain.registry_sha256, 'A7 1.1: F7 PROGRAM_UPDATE requires a changed registry', 'F2')
    plan = chain.update_plan(rows, chain.void, failed_entry_sha256, auth['extra_stages'], auth['exclusions'],
                             chain.registry, new_mapping)
    record = dict(schema='OPENING_PROGRAM_UPDATE_V1', failed_entry_sha256=failed_entry_sha256,
        extra_stages=auth['extra_stages'], reason=auth['reason'], author_quote=auth['author_quote'],
        author_quote_utc=auth['author_quote_utc'], author_quote_context=auth['author_quote_context'],
        old_registry=dict(path=str(old_path), sha256=chain.registry_sha256),
        new_registry=dict(path=str(new_path), sha256=new_sha),
        old_mapping=dict(chain.registry), new_mapping=dict(new_mapping), authorization_sha256=sha(auth_raw), **plan)
    if failed_row['failure']['category'] != 'F4':
        record['cost_amendment'] = update_amendment(failed_row)
    need(_update_confirmation(record, chain.canonical) in machine_rows(chain.test_log, UPDATE_CONFIRM_PREFIX),
         'The author has not confirmed this authorization in TEST_LOG (append_update_confirmation)', 'F2')
    need(not out.exists(), 'PROGRAM_UPDATE directory must be new', 'F2')
    out.mkdir(parents=True)
    for name, raw in (('OLD_PROGRAMS.json', old_raw), ('NEW_PROGRAMS.json', new_raw), ('AUTHORIZATION.json', auth_raw)):
        with (out/name).open('xb') as stream:
            stream.write(raw)
    (out/'OLD_SOURCES').mkdir()
    index = []
    for n, ((path, old), src) in enumerate(sorted(pending.items())):
        copy = out/'OLD_SOURCES'/('%02d_%s' % (n, Path(path).name))
        raw = Path(src).read_bytes()
        need(sha(raw) == old, 'Stashed bytes changed', 'F2', path=path)
        with copy.open('xb') as stream:
            stream.write(raw)
        index.append(dict(path=path, sha256=old, bytes=len(raw), copy=str(copy)))
    write_new(out/'OLD_SOURCES.json', index)
    write_new(out/'PROGRAM_UPDATE.json', record)
    write_new(out/'READS.json', [])
    write_new(out/'MANIFEST.json', dict(card=CARD, stage='PROGRAM_UPDATE', program=dict(path=str(d1), sha256=digest_file(d1)),
        record_sha256=digest_file(out/'PROGRAM_UPDATE.json'), ledger_head_at_start=anchor, command=list(sys.orig_argv)))
    entry = dict(stage='PROGRAM_UPDATE', status='PROGRAM_UPDATE', utc_start=start[0], utc_end=utc(), card=CARD,
        registry_sha256=new_sha, program=dict(path=str(d1), sha256=digest_file(d1)), command=list(sys.orig_argv),
        cwd=str(Path.cwd()), environment=_environment(), run_dir=str(out), manifest_sha256=digest_file(out/'MANIFEST.json'),
        requires=[], inputs=[], outputs=[file_row(out/r, r) for r in UPDATE_ROLES],
        reads=_reads_summary(out/'READS.json'), cpu_seconds=time.process_time()-start[1],
        wall_seconds=time.perf_counter()-start[2], failure=None)
    return chain.append(entry, anchor=anchor, _token=_DRIVER_TOKEN, _next_registry=(new_sha, new_mapping),
                        _pending={(x['path'], x['sha256']): x['copy'] for x in index})


def _abort_record_name(rd, n=1):
    return rd.with_name(rd.name+'_ABORT_RECORD'+('' if n == 1 else '_%d' % n))


def _is_abort_record(path, rd):
    """`<rd>_ABORT_RECORD` or `<rd>_ABORT_RECORD_<n>` (n >= 2), with no upper bound (Astra suggestion 3)."""
    path = Path(path)
    if path.parent != rd.parent or not path.name.startswith(rd.name+'_ABORT_RECORD'):
        return False
    tail = path.name[len(rd.name+'_ABORT_RECORD'):]
    return tail == '' or re.fullmatch('_[1-9][0-9]*', tail) is not None and int(tail[1:]) >= 2


def _next_abort_record(rd):
    n = 1
    while _abort_record_name(rd, n).exists():
        n += 1
    return _abort_record_name(rd, n)


def _inventory(folder):
    if folder is None or not folder.is_dir():
        return {}
    return {p.relative_to(folder).as_posix(): dict(sha256=digest_file(p), bytes=p.stat().st_size)
            for p in sorted(folder.rglob('*')) if p.is_file()}


def _established_failure(folder, stage):
    """M1: a dead run whose FAILURE.json names a card category already failed; it was not interrupted."""
    path = folder/'FAILURE.json'
    if not path.is_file():
        return None
    try:
        info = strict_json(path.read_bytes())
    except OpeningFailure:
        return None
    if (isinstance(info, dict) and info.get('category') in FAIL_CATEGORIES and isinstance(info.get('message'), str)
            and (info['category'] not in LOCAL_STOP or stage in SUPP_STAGES)):
        return info
    return None


def _kept_reads(kept, stage):
    """READS.json, else the READS.jsonl journal D2 appends per read (待决定 8); anything doubtful: reads_known false."""
    def usable(x):
        return (isinstance(x, dict) and {'path', 'sha256', 'role', 'stage', 'purpose'} <= set(x)
                and isinstance(x['sha256'], str) and re.fullmatch('[0-9a-fA-F]{64}', x['sha256']) is not None
                and x['stage'] == stage)
    if kept is None:
        return [], False, None
    if (kept/'READS.json').is_file():
        try:
            found = strict_json((kept/'READS.json').read_bytes())
            if isinstance(found, list) and all(usable(x) for x in found):
                return found, True, 'READS.json'
        except OpeningFailure:
            pass
    if (kept/'READS.jsonl').is_file():
        raw = (kept/'READS.jsonl').read_bytes()
        reads, known = [], raw.endswith(b'\n') or not raw
        for line in raw.split(b'\n'):
            if not line:
                continue
            try:
                x = strict_json(line)
            except OpeningFailure:
                known = False
                continue
            if usable(x):
                reads.append(x)
            else:
                known = False
        return reads, known, 'READS.jsonl'
    return [], False, None


def _kept_cost(kept, stage):
    """待决定 9: the last COST.json the program wrote (D12 CostGate.record shape), else unknown."""
    path = None if kept is None else kept/'COST.json'
    if path is None or not path.is_file():
        return False, None, 0
    try:
        cost = strict_json(path.read_bytes())
    except OpeningFailure:
        return False, None, 0
    own = cost_seconds(cost, stage)
    if own is None:
        return False, None, 0
    return True, dict(path=str(path), sha256=digest_file(path)), own


def _cost_number(value):
    """A plain JSON number, or G3 encode()'s {'value', 'hex'} (g3_common.py:72-78; hex is exact and must agree)."""
    if type(value) in (int, float):
        x = float(value)
    elif isinstance(value, dict) and set(value) == {'value', 'hex'} and isinstance(value['hex'], str):
        try:
            x = float.fromhex(value['hex'])
        except ValueError:
            return None
        if type(value['value']) not in (int, float) or float(value['value']) != x:
            return None
    else:
        return None
    return x if math.isfinite(x) and x >= 0 else None


def cost_seconds(cost, stage):
    """This run's own CPU seconds from a COST.json (Astra M3), or None when unknown. The three producer shapes:
    - D3/D5/D10 CostGate.record (test_forward.py:803-807, spectra.py:550-553, stability.py:1024-1027):
      `spent_cpu_seconds`, counted from this run's start; no prior.
    - D12 CostGate.record (d12_common.py:294-297): `own_seconds` = `spent_seconds` - `prior_seconds`.
    - D11/D13 Gate.record (g4_final.py:427-429, figures.py:1564-1566): `spent_seconds` = `prior_seconds` + own.
    Numbers are plain JSON or G3 {'value', 'hex'}. Anything else, or inconsistent fields, is unknown."""
    if not (isinstance(cost, dict) and cost.get('schema') == 'OPENING_COST_V1' and cost.get('stage') == stage):
        return None
    if 'spent_cpu_seconds' in cost:
        if any(k in cost for k in ('own_seconds', 'spent_seconds', 'prior_seconds')):
            return None
        return _cost_number(cost['spent_cpu_seconds'])
    spent, prior = (_cost_number(cost[k]) if k in cost else None for k in ('spent_seconds', 'prior_seconds'))
    if 'own_seconds' in cost:
        own = _cost_number(cost['own_seconds'])
        if ('spent_seconds' in cost or 'prior_seconds' in cost) and not (
                spent is not None and prior is not None and own is not None and spent-prior == own):
            return None
        return own
    if spent is None or prior is None or spent < prior:
        return None
    return spent-prior


def _recover_one(chain, c, d1):
    anchor = _anchor(chain)
    rows = chain.verify(anchor=anchor)
    if any(i == c['ref'] for r in rows for i in r['inputs']):
        return dict(claim=str(c['path']), status='CLOSED')
    claim = c['claim']
    stage, rd = claim['stage'], Path(claim['run_dir'])
    if _pid_alive(claim.get('pid')):
        return dict(claim=str(c['path']), status='PID_ALIVE', pid=claim.get('pid'),
                    message='Run lock is free but the claimed process still exists; not renamed')
    failed_dir, aborted = rd.with_name(rd.name+'_FAILED'), rd.with_name(rd.name+'_ABORTED')
    present = [d for d in (rd, failed_dir, aborted) if d.is_dir()]
    need(len(present) <= 1, 'More than one directory for one claim', 'F2', dirs=[str(d) for d in present])
    found = present[0] if present else None
    failure = _established_failure(found, stage) if found in (rd, failed_dir) else None
    renamed = False
    if failure is not None:
        if found == rd:                       # FAILURE.json written, killed before its _FAILED rename
            rd.rename(failed_dir)
            renamed = True
        kept, status, category, message = failed_dir, 'FAILED', failure['category'], failure['message']
    else:
        if found == rd:
            rd.rename(aborted)
            renamed = True
        kept = aborted if found == rd else found
        status, category = 'ABORTED', 'F8'
    # A recovery interrupted before its row leaves its record directory; never reuse or overwrite it.
    record = _next_abort_record(rd)
    record.mkdir()
    reads, reads_known, reads_source = _kept_reads(kept, stage)
    forbidden = forbidden_reads(stage, reads)          # Astra M1: D2's policy, not only the no-read stages
    cost_known, cost_source, cpu = _kept_cost(kept, stage)
    if status == 'ABORTED':
        message = 'Interrupted run without a ledger row (card F8); READS '+('copied' if reads_known else 'unknown')
    inventory = _inventory(kept)
    write_new(record/'FAILURE.json', dict(category=category, message=message, recovered=True,
        source=None if failure is None else dict(path=str(failed_dir/'FAILURE.json'),
                                                 sha256=digest_file(failed_dir/'FAILURE.json')),
        stage=stage, claim=c['ref'], claimed_run_dir=str(rd), kept_dir=None if kept is None else str(kept),
        renamed=renamed, inventory=inventory, reads_known=reads_known, reads_source=reads_source,
        forbidden_test_reads=forbidden, cost_known=cost_known, cost_source=cost_source,
        cost_cpu_seconds=cpu if cost_known else None, claim_pid=claim.get('pid'),
        claim_utc_start=claim['utc_start'], utc=utc()))
    write_new(record/'READS.json', reads)
    write_new(record/'MANIFEST.json', dict(card=CARD, stage=stage, kind='ABORT_RECORD', status=status,
        program=dict(path=str(d1), sha256=digest_file(d1)), claim=c['ref'], kept_dir=None if kept is None else str(kept),
        inventory_sha256=sha(canonical(inventory)), command=list(sys.orig_argv)))
    entry = dict(stage=stage, status=status, utc_start=claim['utc_start'], utc_end=utc(), card=CARD,
        registry_sha256=chain.registry_sha256, program=dict(path=str(d1), sha256=digest_file(d1)),
        command=list(sys.orig_argv), cwd=str(Path.cwd()), environment=_environment(), run_dir=str(record),
        manifest_sha256=digest_file(record/'MANIFEST.json'), requires=claim['requires'],
        inputs=claim['inputs']+[c['ref']], outputs=[], reads=_reads_summary(record/'READS.json'),
        cpu_seconds=cpu if cost_known else 0, wall_seconds=0,
        failure=dict(category=category, message=message, failure_json_sha256=digest_file(record/'FAILURE.json')))
    row = chain.append(entry, anchor=anchor, _token=_DRIVER_TOKEN)
    return dict(claim=str(c['path']), status=status, category=category, kept_dir=None if kept is None else str(kept),
                record=str(record), entry_sha256=row['entry_sha256'], forbidden_test_reads=forbidden,
                cost_known=cost_known, stops_everything=bool(forbidden) or category not in RESUMABLE | LOCAL_STOP | {'F8'})


def recover_aborted(chain, *, program=None):
    """Card F8/1.9: claims without a ledger row whose run lock is free belong to dead processes.

    A run whose own FAILURE.json (card category) is in its directory or `_FAILED` rename already failed:
    D1 transcribes a FAILED row with that category (M1), keeping or making the `_FAILED` name. Any other run
    is renamed `_ABORTED` and gets an ABORTED (F8) row. Either way a new `<run>_ABORT_RECORD[_n]` directory
    holds D1's FAILURE/READS/MANIFEST. Running claims are skipped; a claim that cannot be recovered (for
    example a rename refused because a file is still open) is reported as ERROR and the others go on.
    """
    if chain.production:
        formal_ready()
    d1 = _d1_program(chain, program)
    rows = chain.verify(anchor=_anchor(chain))
    report = []
    for c in run_claims(chain, rows):
        if c['closed']:
            continue
        lockfd = _lock(c['lock'])
        if lockfd is None:
            report.append(dict(claim=str(c['path']), status='RUNNING'))
            continue
        try:
            report.append(_recover_one(chain, c, d1))
        except (OpeningFailure, OSError) as exc:
            report.append(dict(claim=str(c['path']), status='ERROR', category=getattr(exc, 'category', type(exc).__name__),
                               message=str(exc)))
        finally:
            _unlock(lockfd)
    return report


def trusted_registry(ledger_dir):
    """Current registry of an opening ledger (待决定 5): the ledger directory's PROGRAMS.json copy (the OPEN
    registry) or the new registry of the last PROGRAM_UPDATE row. Only a pointer: the caller loads it with
    verify_registry and Ledger.verify then checks the chain, the anchors and the author confirmation lines."""
    ledger_dir = safe_artifact(ledger_dir)
    raw = (ledger_dir/'LEDGER.jsonl').read_bytes()
    last = None
    for line in raw.splitlines():
        row = strict_json(line)
        if isinstance(row, dict) and row.get('stage') == 'PROGRAM_UPDATE':
            last = row
    if last is None:
        return ledger_dir/'PROGRAMS.json'
    out = [o for o in last['outputs'] if o['role'] == 'PROGRAM_UPDATE.json']
    need(len(out) == 1, 'PROGRAM_UPDATE outputs mismatch')
    verify_file(out[0])
    path = safe_artifact(strict_json(Path(out[0]['path']).read_bytes())['new_registry']['path'])
    return path


def production_chain(ledger_dir, registry_path=None, old_sources=None):
    """Formal chain for the D1 CLI drivers; by default the current trusted registry of the ledger.
    old_sources (PROGRAM_UPDATE entry only, Astra B1): the stash of the programs already edited."""
    ledger_dir = safe_artifact(ledger_dir)
    need(ledger_dir.is_relative_to(ROOT/'m1/runs'), 'Formal ledger directory must be under m1/runs', 'F4')
    path = registry_path or trusted_registry(ledger_dir)
    if old_sources is None:
        raw = safe_artifact(path).read_bytes()
        mapping = verify_registry(strict_json(raw), ROOT)
    else:
        raw, mapping = registry_for_update(path, ROOT, old_sources)
    return Ledger(ledger_dir/'LEDGER.jsonl', registry_sha256=sha(raw), expected_registry=mapping,
                  test_log=ROOT/'main_benchmark/TEST_LOG.md')


def validate_open_record(record, *, root=None, test_log=None, superseded=None):
    # superseded: {(path, old SHA): byte copy} from the ledger's PROGRAM_UPDATE rows (B1); see verify_open_binding.
    # Exactly the status/author_quote predicate used after gru_dt's constant formal refusal.
    need(record.get('status') == 'TEST_SET_OPENED' and bool(record.get('author_quote')),
         'Invalid opening record', 'F3')
    need(isinstance(record['author_quote'], str) and record['author_quote'].strip(), 'Empty author quote', 'F3')
    required = {'status', 'author_quote', 'author_quote_utc', 'author_quote_context', 'opened_utc',
        'card', 'precheck_entry_sha256', 'ledger_path', 'registry', 'test_lock', 'result_shells', 'posthoc', 'check_seals',
        'evidence', 'confirmation_sha256', 'precheck_manifest'}
    need(required <= set(record), 'Opening record fields missing', 'F3')
    check_sha_fields(record)
    need(record['card'] == CARD, 'Opening card binding', 'F3')
    for k in ('author_quote_utc', 'opened_utc'):
        check_utc(record[k])
    need(bool(record['author_quote_context']), 'Author context missing', 'F3')
    need(record['test_lock']['test_lock_sha256'] == LOCK_PINS['TEST_LOCK.json']
         and record['test_lock']['lock_manifest_sha256'] == LOCK_PINS['LOCK_MANIFEST.json'], 'Opening lock pins', 'F3')
    hash_value(record['test_lock']['test_subset_sha256'])
    need(record['check_seals']['sha256'] == PINNED['execution_stage1/check_seals.py']
         and record['check_seals']['all_pass'] is True
         and type(record['check_seals']['rows']) is int and record['check_seals']['rows'] > 0, 'Seal evidence invalid', 'F3')
    need(record['result_shells']['author_confirmation_quote'].strip(), 'RESULT_SHELLS author confirmation required', 'F3')
    check_utc(record['result_shells']['confirmed_utc'])
    root = ROOT if root is None else safe_artifact(root)
    need(root == ROOT or not root.is_relative_to(ROOT), 'Nested record root rejected', 'F4')
    log = safe_artifact(test_log or (root/'main_benchmark/TEST_LOG.md' if root == ROOT else root/'TEST_LOG.md'))
    lock = root/'execution_stage3/g2_lock'
    test = strict_json((lock/'TEST_LOCK.json').read_bytes())
    need(record['test_lock']['test_subset_sha256'] == test['test_subset_sha256'],
         'Opening test subset binding', 'F3')
    need(isinstance(record['posthoc'], list) and record['posthoc'], 'POSTHOC list required', 'F3')
    for item in record['posthoc']:
        need(isinstance(item, dict) and set(item) == {'run_dir', 'table_sha256'}
             and isinstance(item['run_dir'], str), 'POSTHOC record schema', 'F3')
        hash_value(item['table_sha256'])
        table = safe_artifact(Path(item['run_dir'])/'TABLE.json')
        need(table.is_relative_to(root) and not table.is_relative_to(root/'data'), 'Unsafe POSTHOC path', 'F3')
        need(table.is_file() and digest_file(table) == item['table_sha256'], 'POSTHOC TABLE.json binding', 'F3')
    manifest_path = safe_artifact(record['precheck_manifest']['path'])
    evidence_path = safe_artifact(record['evidence']['path'])
    need(manifest_path == safe_artifact(Path(record['ledger_path']).parent/'MANIFEST.json')
         and manifest_path.is_relative_to(root) and not manifest_path.is_relative_to(root/'data')
         and evidence_path.is_relative_to(root) and not evidence_path.is_relative_to(root/'data'),
         'Opening material path binding', 'F3')
    proof = verify_evidence(evidence_path, root, log, superseded=superseded)
    need(all(row['status'] == 'PASS' for row in proof['rows']), 'Opening evidence failed', 'F3')
    verify_precheck_material(record['precheck_manifest'], proof)
    need(record['registry'] == dict(path=str(proof['registry_path']), sha256=proof['registry_sha256'])
         and record['evidence']['sha256'] == proof['evidence_sha256']
         and record['confirmation_sha256'] == proof['confirmation_sha256'], 'Opening evidence binding', 'F3')
    expected = [dict(run_dir=str(evidence_ref(ref, root).parent), table_sha256=ref['sha256'])
                for ref in strict_json(proof['evidence_path'].read_bytes())['items']['P7']['files']
                if Path(ref['path']).name == 'TABLE.json']
    need(record['posthoc'] == expected, 'POSTHOC evidence list differs', 'F3')
    latest = proof['confirmation']
    shells = root/'paper/RESULT_SHELLS.md'
    need(digest_file(shells) == record['result_shells']['sha256'] == latest['result_shells_sha256']
         and record['result_shells']['author_confirmation_quote'] == latest['author_quote']
         and record['result_shells']['confirmed_utc'] == latest['author_quote_utc'], 'Latest confirmation binding', 'F3')
    return record


def verify_open_binding(ledger, record_path, *, anchor, stage, inputs):
    """Gate before every formal stage computation and every D2 test read (card 1.3).

    B1: the record is bound to the registry of the OPEN row (the registry it was written with), not to the
    current one. That OPEN-time registry and its evidence are rechecked as they were: a program a later
    PROGRAM_UPDATE replaced is checked against the byte copy that update kept, not against the edited file.
    The current registry is the last update's new registry (Ledger.verify), and the running D1 must be in it.
    """
    checked = require_stage(ledger, stage, anchor=anchor, inputs=inputs)
    root = ledger.root
    need(root is not None, 'Constructed OPEN binding needs a constructed C1 root', 'F4')
    record_path = safe_artifact(record_path)
    raw = record_path.read_bytes()
    opens = [e for e in checked['rows'] if e['stage'] == 'OPEN' and e['status'] == 'DONE']
    need(len(opens) == 1 and opens[0]['entry_sha256'] not in ledger.void, 'OPEN missing', 'F2')
    need(any(o['path'] == str(record_path) and o['sha256'] == sha(raw)
             and o['role'] == 'TEST_OPEN_RECORD.json' for o in opens[0]['outputs']), 'Record not bound to OPEN', 'F2')
    r = validate_open_record(strict_json(raw), root=root, test_log=ledger.test_log, superseded=ledger.superseded)
    pre = [e for e in checked['rows'] if e['stage'] == 'PRECHECK' and e['status'] == 'DONE']
    need(len(pre) == 1 and r['precheck_entry_sha256'] == pre[0]['entry_sha256'], 'PRECHECK binding', 'F2')
    need(Path(r['ledger_path']).absolute() == ledger.path, 'Record ledger binding', 'F2')
    need(r['precheck_manifest'] == dict(path=str(Path(pre[0]['run_dir'])/'MANIFEST.json'),
         sha256=pre[0]['manifest_sha256']), 'Record PRECHECK manifest binding', 'F2')
    need(r['registry']['sha256'] == opens[0]['registry_sha256'], 'Record registry binding', 'F2')
    verify_file(r['registry'])
    if ledger.production:
        need(ledger.registry.get(str(ENTRY)) == digest_file(ENTRY), 'Running D1 is not in the current registry', 'F4')
        for name, h in PINNED.items():
            need(ledger.registry.get(str(ROOT/name)) == h, 'D1 import absent from the current registry', 'F4', path=name)
        for name in ('TEST_LOCK.json', 'LOCK_MANIFEST.json'):
            need(digest_file(ROOT/'execution_stage3/g2_lock'/name) == LOCK_PINS[name], 'Lock changed', 'F3')
    # A constructed root has its own fictional lock; its record still carries the real pins (validate_open_record).
    need(digest_file(root/'paper/RESULT_SHELLS.md') == r['result_shells']['sha256'], 'RESULT_SHELLS changed', 'F3')
    return checked


def open_test_set(path, record):
    """Write-once record writer. C1/C3 stop formal use before any filesystem mutation.

    The caller must append this file as OPEN's TEST_OPEN_RECORD.json output;
    verify_open_binding refuses a record without that committed ledger binding.
    """
    validate_open_record(record)
    formal_ready()
    write_new(safe_artifact(path), record)
    return file_row(path, 'TEST_OPEN_RECORD.json')


def audit_payload(data, *, summary_file=False):
    """Author decision: exact three-field conjunction for summary READ_AUDIT."""
    summary_keys = {'passed', 'test_paths_opened', 'violations'}
    if summary_file and isinstance(data, dict) and summary_keys.intersection(data):
        passed = (data.get('passed') is True and type(data.get('test_paths_opened')) is int
                  and not isinstance(data.get('test_paths_opened'), bool)
                  and data.get('test_paths_opened') == 0 and type(data.get('violations')) is list
                  and data.get('violations') == [])
        return ('PASS' if passed else 'FAIL'), data
    if isinstance(data, dict) and isinstance(data.get('reads'), list):
        data = data['reads']
    if isinstance(data, list) and all(isinstance(x, dict) for x in data):
        return 'ROWS', data
    return 'AUTHOR_REQUIRED', data


def _audit_reads(tests, root=None):
    root = ROOT if root is None else safe_artifact(root)
    files, unknown, exposed, summaries, failed = [], [], [], [], []
    for base in (root/'m1/runs', root/'execution_stage3'):
        for p in sorted(base.rglob('*')):
            if not p.is_file() or not (p.name.startswith('READS') or p.name.startswith('READ_AUDIT')):
                continue
            files.append(str(p.relative_to(root)))
            try:
                raw = p.read_bytes()
                data = [strict_json(line) for line in raw.splitlines() if line.strip()] if p.suffix == '.jsonl' else strict_json(raw)
                status, rows = audit_payload(data, summary_file=p.name == 'READ_AUDIT.json')
                if status == 'ROWS':
                    for row in rows:
                        name = row.get('path', row.get('relative_path'))
                        if not isinstance(name, str):
                            raise ValueError('unrecognized read row')
                        normalized = name.replace('\\', '/')
                        if row.get('role') == 'test' or any(normalized == t or normalized.startswith(t+'/')
                            or '/'+t+'/' in normalized for t in tests):
                            exposed.append(dict(file=str(p.relative_to(root)), path=name))
                elif status in ('PASS', 'FAIL'):
                    summaries.append(dict(file=str(p.relative_to(root)), status=status, values=rows))
                    if status == 'FAIL':
                        failed.append(str(p.relative_to(root)))
                else:
                    unknown.append(str(p.relative_to(root)))
            except (OpeningFailure, OSError, ValueError, TypeError):
                unknown.append(str(p.relative_to(root)))
    return dict(files=len(files), test_entries=exposed, unrecognized=unknown,
                summaries=summaries, failed_summaries=failed, scanned_files=files)


def _open_material_snapshot(root, report):
    """Hashes of every P11/P12 input which OPEN must recheck."""
    root = safe_artifact(root)
    lock = root/'execution_stage3/g2_lock'
    names = ('TEST_LOCK.json', 'LOCK_MANIFEST.json', 'PERMUTATIONS.npz', 'PERMUTATIONS_INDEX.json')
    lock_hashes = {}
    for name in names:
        path = lock/name
        need(path.is_file(), 'P11 material missing', 'F3')
        lock_hashes[name] = digest_file(path)
    test = strict_json((lock/'TEST_LOCK.json').read_bytes())
    hash_value(test['test_subset_sha256'])
    arrays = {}
    with _common.np.load(io.BytesIO((lock/'PERMUTATIONS.npz').read_bytes()), allow_pickle=False) as z:
        for name in ('main', 'S1'):
            arrays[name] = sha(z[name].tobytes(order='C'))
    p12 = _audit_reads([r['relative_path'] for r in test['paths']], root)
    scanned_sha256 = {name: digest_file(safe_artifact(root/name)) for name in p12['scanned_files']}
    return dict(lock_sha256=lock_hashes, permutation_arrays_sha256=arrays,
                scanned_sha256=scanned_sha256, test_subset_sha256=test['test_subset_sha256'],
                p11_sha256=sha(canonical(report.get('P11', {}))),
                p12_sha256=sha(canonical(p12)), p12=p12)


def precheck(evidence_path=None):
    """Read-only current-state inventory. UNKNOWN never becomes PASS from prose keywords."""
    card_seals()  # F4 stops here, before any other action.
    result = []
    def add(key, status, **evidence):
        result.append(dict(item=key, status=status, **evidence))
    seals = _seals.verify()
    readme = (ROOT/'README.md').read_text(encoding='utf-8')
    card_rows = [r for r in seals if r['file'] == CARD['file']]
    add('P1', 'PASS' if all(r['passed'] for r in seals) and len(card_rows) == 2 else 'FAIL',
        all_pass=all(r['passed'] for r in seals), rows=len(seals), card_rows=card_rows)
    expected = re.findall(r'^\| OPENING_CARD_V1_DRAFT\.md \|[^\n]+', readme, re.M)
    add('P2', 'PASS' if len(expected) == 2 and all(CARD[k] in readme for k in ('section0_sha256', 'protocol_sha256'))
        else 'FAIL', seals=card_seals(), readme_rows=expected)
    registry = ROOT/'execution_stage3/opening/PROGRAMS.json'
    add('P3', 'AUTHOR_REQUIRED' if registry.exists() else 'MISSING', path=str(registry),
        sha256=digest_file(registry) if registry.exists() else None, reason='C1 evidence/confirmation not supplied')
    add('P4', 'AUTHOR_REQUIRED', reason='全程序测试、冒烟、Astra 无阻塞记录未按确认的登记格式绑定')
    summaries = []
    for pattern in ('m1/runs/*/SUMMARY.json', '*RETURN*/*/SUMMARY.json'):
        for p in sorted(ROOT.glob(pattern)):
            summary = strict_json(p.read_bytes())
            summaries.append(dict(path=str(p.relative_to(ROOT)), sha256=digest_file(p),
                completed=summary.get('completed'), expected=summary.get('expected'),
                failures=summary.get('failures'), not_launched=summary.get('not_launched')))
    add('P5', 'INCOMPLETE', summaries=summaries, reason='清单仅为现状；Fx e2 正式导入与逐任务完整性尚无确认绑定')
    add('P6', 'AUTHOR_REQUIRED', reason='175 最佳检查点及 POSTHOC 清单的机器可核对取回证据未指定；不以目录存在代替 JOURNAL 对照')
    posthoc = ROOT/'execution_stage3/posthoc_epoch_cap/posthoc_epoch_cap.py'
    add('P7', 'INCOMPLETE', script_exists=posthoc.is_file(), reason='尚无绑定全部纳入任务（含 Fx e2）的完成分类清单')
    deltas = sorted((ROOT/'m1/runs').glob('*SUPP_TAU_INV*/DELTA_TAU.json'))
    add('P8', 'INCOMPLETE', delta_tau=[dict(path=str(p.relative_to(ROOT)), sha256=digest_file(p)) for p in deltas],
        reason='S1 工程核对及各 SUPP 完整通过证据尚待登记绑定')
    g = ROOT/'main_benchmark/G_RECHECK_ZH.md'
    add('P9', 'AUTHOR_REQUIRED', path=str(g.relative_to(ROOT)), sha256=digest_file(g),
        reason='F0 e2/S1 第二段/Fx/B 最小验证误差汇总的完成证据未指定')
    rs = ROOT/'paper/RESULT_SHELLS.md'
    add('P10', 'AUTHOR_REQUIRED', path=str(rs.relative_to(ROOT)), sha256=digest_file(rs),
        reason='逐条作者确认与全文件 SHA 的绑定记录未指定')
    lock = ROOT/'execution_stage3/g2_lock'
    checks = {n: digest_file(lock/n) == h for n, h in LOCK_PINS.items()}
    need(all(checks.values()), 'Pinned G2 lock changed', 'F3')
    test = strict_json((lock/'TEST_LOCK.json').read_bytes())
    lm = strict_json((lock/'LOCK_MANIFEST.json').read_bytes())
    index = strict_json((lock/'PERMUTATIONS_INDEX.json').read_bytes())
    arrays = {}
    with _common.np.load(io.BytesIO((lock/'PERMUTATIONS.npz').read_bytes()), allow_pickle=False) as z:
        for name in ('main', 'S1'):
            a = z[name]
            arrays[name] = sha(a.tobytes(order='C')) == index['tables'][name]['array_sha256']
    # LOCK_MANIFEST has no top-level subset field: compare every indexed file to
    # its sealed input_hashes, then reproduce the documented subset hash, without opens.
    subset_map = {}
    for r in test['paths']:
        subset_map[r['relative_path']+'/MANIFEST.json'] = r['manifest_sha256']
        subset_map.update({r['relative_path']+'/'+n: h for n, h in r['files_sha256'].items()})
    subset_sha = sha(''.join(k+'\t'+v+'\n' for k, v in sorted(subset_map.items())).encode())
    manifest_matches = all(lm['input_hashes'].get('data/main_A1_A2/'+p) == h for p, h in subset_map.items())
    add('P11', 'PASS' if all(arrays.values()) and manifest_matches and subset_sha == test['test_subset_sha256'] else 'FAIL',
        files=checks, permutation_arrays=arrays, test_subset_sha256=subset_sha, manifest_subset_matches=manifest_matches)
    audit = _audit_reads([r['relative_path'] for r in test['paths']])
    add('P12', 'FAIL' if audit['test_entries'] or audit['failed_summaries'] else
        'AUTHOR_REQUIRED' if audit['unrecognized'] else 'PASS', **audit)
    versions = {}
    for name in ('numpy', 'torch', 'numba'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    add('P13', 'AUTHOR_REQUIRED', python=sys.version, versions=versions,
        threads={k: os.environ.get(k) for k in THREADS},
        reason='当前版本列出；须绑定全部训练 MANIFEST 的环境后才可通过')
    if evidence_path is not None:
        try:
            checked = verify_evidence(evidence_path, ROOT, ROOT/'main_benchmark/TEST_LOG.md')
            by_item = {r['item']: r for r in result}
            for row in checked['rows']:
                by_item[row['item']] = row
            result = [by_item['P'+str(i)] for i in range(1, 14)]
        except (OpeningFailure, OSError, KeyError, TypeError) as exc:
            result[2] = dict(item='P3', status='FAIL', message=str(exc))
    return dict(mode='precheck_dry_run', card=CARD, rows=result, all_pass=all(r['status'] == 'PASS' for r in result),
                pending_author=list(PENDING_AUTHOR), ledger_written=False, test_files_opened=0)


REQUIRED_PROGRAMS = frozenset(['D'+str(i) for i in range(1, 12)]+[
    'D13', 'D12_GRU_DT', 'D12_GRU_DT_TAU', 'D12_M3_DT', 'D12_TAU_INV', 'POSTHOC', 'RETRIEVAL'])
EVIDENCE_CHECKS = {
    'P5': ('all_formal_summary_results', 'fx_e2_completed_imported', 'failures_truncations_retained'),
    'P6': ('best175_journal_matched', 'posthoc_checkpoints_journal_matched'),
    'P7': ('all_included_tasks_classified', 'includes_fx_e2', 'no_compute_after_open'),
    'P8': ('gru_dt_1p2_1p3_including_s1', 'gru_dt_tau_s1_smoke', 'm3_dt_1p2_1p3',
           'tau_inv_1p3_delta_logged_no_stop'),
    'P9': ('g4_f0_e2_s1_phase2_fx', 'b1_b2_b3_validation_minima'),
    'P10': ('supp_posthoc_rows_present', 'each_row_author_confirmed'),
    'P13': ('all_training_manifests_bound',),
}


def evidence_ref(ref, root, superseded=None):
    """C1 refs are root-relative POSIX paths, never data paths or links. superseded: see verify_open_binding."""
    path = _evidence_path(ref, root)
    copy = (superseded or {}).get((str(path), ref['sha256']))
    verify_file(dict(path=str(copy) if copy else str(path), sha256=ref['sha256']))
    return path


def _evidence_path(ref, root):
    name = ref['path']
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name
         and not name.startswith('/') and all(p not in ('', '.', '..') for p in name.split('/')),
         'Unsafe evidence path')
    need(name.split('/')[0] != 'data', 'Evidence may not read dataset files', 'F10')
    path = safe_artifact(root/name)
    need(path.is_relative_to(root), 'Evidence outside root')
    return path


def registry_for_update(registry_path, root, old_sources):
    """Astra B1: the current registry as the PROGRAM_UPDATE entry sees it in a new process, after the programs
    were edited. Every source whose file no longer has its registered SHA must be in the stash_sources
    directory with exactly that SHA; the registry and its review evidence are then verified against those
    copies (nothing else is relaxed). Ledger.verify still requires this to be the chain's last registry and
    commit_program_update verifies the new registry in full against the current files.
    root: the C1 root (ROOT in production) or None for a flat constructed registry. Returns (raw, mapping)."""
    raw = safe_artifact(registry_path).read_bytes()
    folder = safe_artifact(old_sources)
    need(folder.is_dir(), 'Stash directory of the replaced programs required (stash_sources)', 'F2')
    stash = {}

    def check(path, h):
        h = hash_value(h)
        if not (path.is_file() and digest_file(path) == h):
            copy = folder/h
            need(copy.is_file() and digest_file(copy) == h, 'Changed program was not stashed before editing', 'F2',
                 path=str(path))
            stash[(str(path), h)] = copy
    if root is None:
        mapping = _mapping(strict_json(raw))
        for path, h in mapping.items():
            check(safe_artifact(path), h)
        return raw, mapping
    registry = strict_json(raw)
    need(isinstance(registry, dict) and registry.get('schema') == 'OPENING_PROGRAMS_V1', 'Registry schema required')
    for program in registry['programs']:
        for ref in [program]+program['imports']:
            check(_evidence_path(ref, root), ref['sha256'])
    return raw, verify_registry(registry, root, superseded=stash)


def verify_registry(registry, root, superseded=None):
    """superseded (B1): rechecking an earlier registry after PROGRAM_UPDATE rows; replaced programs are checked
    against their kept byte copies, and the running-D1 checks move to the current registry (verify_open_binding)."""
    need(registry.get('schema') == 'OPENING_PROGRAMS_V1', 'Registry schema required')
    programs = registry['programs']
    ids = [p['id'] for p in programs]
    need(len(ids) == len(set(ids)) and REQUIRED_PROGRAMS <= set(ids), 'Registry missing/duplicate program IDs')
    mapping = {}
    for program in programs:
        for ref in [program]+program['imports']:
            path = evidence_ref(ref, root, superseded)
            need(str(path) not in mapping or mapping[str(path)] == ref['sha256'], 'Conflicting registry source hash')
            mapping[str(path)] = ref['sha256']
        for key in ('unit', 'smoke', 'astra'):
            path = evidence_ref(program[key], root)
            report = strict_json(path.read_bytes())
            expected = 'NO_BLOCKING_ISSUES' if key == 'astra' else 'PASS'
            need(report.get('status') == expected, 'Program review/check not passed', program=program['id'], check=key)
            need(report.get('program_sha256') == program['sha256'], 'Program evidence bound to different code')
            if key == 'smoke':
                rejected = report.get('rejected_test_paths')
                need(report.get('test_files') == 0 and isinstance(rejected, list)
                     and len(rejected) >= 4 and all(isinstance(x, str) for x in rejected)
                     and len(set(rejected)) == len(rejected), 'Smoke rejection/READS evidence missing')
            if key == 'astra':
                need(report.get('unresolved_must_fix') == 0, 'Astra MUST_FIX unresolved')
    if root == ROOT and not superseded:
        need(mapping.get(str(ENTRY)) == digest_file(ENTRY), 'Registered D1 is not executing D1')
        for name, h in PINNED.items():
            need(mapping.get(str(ROOT/name)) == h, 'D1 import absent from registry', path=name)
    return mapping


def verify_evidence(evidence_path, root, test_log, superseded=None):
    """Author-confirmed evidence index; no prose keyword inference and no dataset opens.

    P5/P7/P8/P9/P10 semantic completeness is an explicit, author-bound review
    attestation with hashed supporting artifacts. P6 file/JOURNAL pairs and P13
    environment versions are additionally recomputed here.
    """
    root = safe_artifact(root)
    need(root == ROOT or not root.is_relative_to(ROOT), 'Nested constructed root rejected', 'F4')
    evidence_path = safe_artifact(evidence_path)
    need(evidence_path.is_relative_to(root), 'Evidence index outside root')
    raw = evidence_path.read_bytes()
    evidence = strict_json(raw)
    need(evidence.get('schema') == 'OPENING_PRECHECK_EVIDENCE_V1' and evidence.get('card') == CARD,
         'Evidence schema/card mismatch')
    confirms = machine_rows(test_log, CONFIRM_PREFIX)
    need(bool(confirms), 'Author confirmation line missing', 'AUTHOR_REQUIRED')
    confirmation = confirms[-1]  # Do not fall back to an older passing confirmation.
    need(confirmation.get('schema') == 'OPENING_CONFIRM_V1' and confirmation.get('card') == CARD,
         'Author confirmation schema/card mismatch')
    check_sha_fields(confirmation)
    check_utc(confirmation['author_quote_utc'])
    need(isinstance(confirmation.get('author_quote'), str) and confirmation['author_quote'].strip()
         and bool(confirmation.get('author_quote_context')), 'Author confirmation quote/context required')
    need(confirmation['evidence_sha256'] == sha(raw), 'Author confirmation evidence SHA differs')
    registry_path = evidence_ref(evidence['registry'], root)
    need(confirmation['registry_sha256'] == evidence['registry']['sha256'], 'Author confirmation registry SHA differs')
    registry = strict_json(registry_path.read_bytes())
    mapping = verify_registry(registry, root, superseded)
    rows = [dict(item='P3', status='PASS', registry_sha256=evidence['registry']['sha256'],
                 confirmation_sha256=sha(canonical(confirmation))),
            dict(item='P4', status='PASS', programs=len(registry['programs']))]
    items = evidence['items']
    need(set(items) == set(EVIDENCE_CHECKS), 'Evidence item set must be P5-P10/P13')
    for key, labels in EVIDENCE_CHECKS.items():
        item = items[key]
        try:
            need(set(item['checks']) == set(labels) and all(item['checks'][x] is True for x in labels),
                 'Evidence clause is missing or not passed')
            need(isinstance(item.get('review_quote'), str) and item['review_quote'].strip(), 'Evidence review quote required')
            need(isinstance(item['files'], list) and item['files'], 'Supporting artifacts required')
            paths = [evidence_ref(ref, root) for ref in item['files']]
            if key == 'P7':
                need(any(p.name == 'TABLE.json' for p in paths), 'POSTHOC TABLE.json evidence missing')
            if key == 'P6':
                checks = item['checkpoint_checks']
                need(all(c['kind'] in ('best', 'posthoc') for c in checks), 'Unknown checkpoint kind')
                best = [c for c in checks if c['kind'] == 'best']
                groups = {'S1': 75, 'F0_e2': 25, 'Fx_GR': 50, 'Fx_e2': 25}
                need(len(best) == 175 and all(sum(c['group'] == g for c in best) == n for g, n in groups.items()),
                     'P6 requires exact 175 best checkpoint group counts')
                need(any(c['kind'] == 'posthoc' for c in checks), 'POSTHOC checkpoints missing')
                seen = set()
                for c in checks:
                    cp = evidence_ref(c['checkpoint'], root)
                    need(str(cp) not in seen, 'Duplicate checkpoint evidence')
                    seen.add(str(cp))
                    journal = evidence_ref(c['journal'], root)
                    entries = [strict_json(line) for line in journal.read_bytes().splitlines() if line.strip()]
                    found = [r for r in entries if r.get('file') == cp.name and r.get('sha256') == c['checkpoint']['sha256']]
                    need(len(found) == 1 and (c['kind'] != 'best' or found[0].get('event') == 'final'),
                         'Checkpoint SHA/event not uniquely matched in JOURNAL')
            if key == 'P10':
                shells = root/'paper/RESULT_SHELLS.md'
                need(shells in paths and digest_file(shells) == confirmation['result_shells_sha256'],
                     'RESULT_SHELLS not bound to author confirmation')
            if key == 'P13':
                need(item['training_manifests'], 'Training MANIFEST environment evidence missing')
                versions = {name: importlib.metadata.version(name) for name in ('numpy', 'torch', 'numba')}
                need(sys.version_info[:2] == (3, 11) and versions['numpy'] == '2.4.4'
                     and versions['numba'] == '0.68.1' and all(os.environ.get(k) == '1' for k in THREADS),
                     'Current environment differs from card')
                for ref in item['training_manifests']:
                    env = strict_json(evidence_ref(ref, root).read_bytes())['environment']
                    need(env['python'] == sys.version and all(env[name] == v for name, v in versions.items()),
                         'Training/current environment versions differ')
            rows.append(dict(item=key, status='PASS', checks=item['checks'], files=item['files'],
                             basis='author-confirmed semantic attestation; file hashes verified'))
        except (OpeningFailure, OSError, KeyError, TypeError, ValueError) as exc:
            rows.append(dict(item=key, status='FAIL', message=str(exc)))
    return dict(rows=rows, registry=registry, registry_path=registry_path,
                registry_sha256=evidence['registry']['sha256'], mapping=mapping,
                confirmation=confirmation, confirmation_sha256=sha(canonical(confirmation)),
                evidence_path=evidence_path, evidence_sha256=sha(raw))


def _entry(stage, run_dir, registry_sha, program, inputs, outputs, checked, command, start):
    return dict(stage=stage, status='DONE', utc_start=start[0], utc_end=utc(), card=CARD,
        registry_sha256=registry_sha, program=program, command=command, cwd=str(ROOT),
        environment=dict(python=sys.version, numpy=_common.np.__version__,
                         torch=importlib.metadata.version('torch'), numba=importlib.metadata.version('numba'),
                         threads={k: os.environ[k] for k in THREADS}),
        run_dir=str(run_dir), manifest_sha256=digest_file(run_dir/'MANIFEST.json'),
        requires=checked['requires'], inputs=inputs, outputs=outputs,
        reads=dict(test_files=0, by_purpose={}, reads_sha256=digest_file(run_dir/'READS.json')),
        cpu_seconds=time.process_time()-start[1], wall_seconds=time.perf_counter()-start[2], failure=None)


def commit_precheck(out, *, evidence_path, test_log=None, constructed_report=None, fixture_root=None):
    """PRECHECK write-once driver. Constructed report injection is outside ROOT only."""
    start = (utc(), time.process_time(), time.perf_counter())
    out = safe_artifact(out)
    root = ROOT if fixture_root is None else safe_artifact(fixture_root)
    if fixture_root is not None:
        need(not root.is_relative_to(ROOT) and out.is_relative_to(root), 'Unsafe constructed PRECHECK', 'F4')
    else:
        formal_ready('PRECHECK')
        need(constructed_report is None and out.is_relative_to(ROOT/'m1/runs'), 'Production PRECHECK path/report', 'F4')
    log = safe_artifact(test_log or root/'main_benchmark/TEST_LOG.md')
    if root == ROOT:
        need(log == ROOT/'main_benchmark/TEST_LOG.md', 'Production TEST_LOG path')
    proof = verify_evidence(evidence_path, root, log)
    report = precheck(evidence_path) if constructed_report is None else constructed_report
    need(report.get('card') == CARD and len(report['rows']) == 13
         and {r['item'] for r in report['rows']} == {'P'+str(i) for i in range(1, 14)}, 'PRECHECK row/card schema')
    rows = {r['item']: r for r in report['rows']}
    rows.update({r['item']: r for r in proof['rows']})
    report = dict(report, rows=[rows['P'+str(i)] for i in range(1, 14)])
    report['all_pass'] = all(r['status'] == 'PASS' for r in report['rows'])
    need(not out.exists(), 'PRECHECK directory must be new')
    out.mkdir(parents=True)
    write_new(out/'PRECHECK.json', report)
    write_new(out/'READS.json', [])
    material = _open_material_snapshot(root, {r['item']: r for r in report['rows']})
    write_new(out/'MANIFEST.json', dict(card=CARD, program_sha256=digest_file(ENTRY),
        registry_sha256=proof['registry_sha256'], evidence_sha256=proof['evidence_sha256'],
        confirmation_sha256=proof['confirmation_sha256'], open_material=material,
        command=[sys.executable, '-B']+sys.argv))
    if not report['all_pass']:
        write_new(out/'FAILURE.json', dict(category='F1', message='PRECHECK not all PASS'))
        failed = out.with_name(out.name+'_FAILED')
        need(not failed.exists(), 'Failure directory already exists')
        out.rename(failed)
        return dict(status='FAILED', directory=str(failed), ledger_written=False)
    with (out/'PROGRAMS.json').open('xb') as stream:
        stream.write(proof['registry_path'].read_bytes())
    chain = Ledger(out/'LEDGER.jsonl', registry_sha256=proof['registry_sha256'],
                   expected_registry=proof['mapping'], test_log=log, _driver_token=_DRIVER_TOKEN)
    anchor = read_anchor(log, chain.path)
    inputs = [file_row(proof['evidence_path'], 'PRECHECK_EVIDENCE.json'),
              file_row(proof['registry_path'], 'PROGRAMS.json')]
    checked = chain.require('PRECHECK', anchor=anchor, inputs=inputs)
    program = next(p for p in proof['registry']['programs'] if p['id'] == 'D1')
    program = dict(path=str(evidence_ref(program, root)), sha256=program['sha256'])
    entry = _entry('PRECHECK', out, proof['registry_sha256'], program, inputs,
                   [file_row(out/'PRECHECK.json', 'PRECHECK.json')], checked,
                   [sys.executable, '-B']+sys.argv, start)
    row = chain.append(entry, anchor=anchor)
    return dict(status='DONE', directory=str(out), ledger_written=True, entry=row)


def verify_precheck_material(manifest_ref, proof):
    verify_file(manifest_ref)
    manifest = strict_json(Path(manifest_ref['path']).read_bytes())
    need(all(manifest.get(key) == proof[key] for key in
             ('registry_sha256', 'evidence_sha256', 'confirmation_sha256')),
         'OPEN material differs from committed PRECHECK', 'F3')
    return manifest


def commit_open(ledger_dir, out, *, evidence_path, authorization_path, test_log=None, fixture_root=None):
    """Complete OPEN driver; production deferred gate remains closed. Never called on real project in this task."""
    start = (utc(), time.process_time(), time.perf_counter())
    root = ROOT if fixture_root is None else safe_artifact(fixture_root)
    if fixture_root is None:
        formal_ready('OPEN')
    else:
        need(not root.is_relative_to(ROOT), 'Unsafe constructed OPEN', 'F4')
    ledger_dir, out = safe_artifact(ledger_dir), safe_artifact(out)
    need(ledger_dir.is_relative_to(root) and out.is_relative_to(root), 'OPEN directories outside root')
    log = safe_artifact(test_log or root/'main_benchmark/TEST_LOG.md')
    need(root != ROOT or log == ROOT/'main_benchmark/TEST_LOG.md', 'Production TEST_LOG path')
    proof = verify_evidence(evidence_path, root, log)
    need(all(r['status'] == 'PASS' for r in proof['rows']), 'Precheck evidence not all PASS', 'F1')
    need(digest_file(ledger_dir/'PROGRAMS.json') == proof['registry_sha256'], 'Registry copy changed')
    chain = Ledger(ledger_dir/'LEDGER.jsonl', registry_sha256=proof['registry_sha256'],
                   expected_registry=proof['mapping'], test_log=log, _driver_token=_DRIVER_TOKEN)
    anchor = read_anchor(log, chain.path)
    inputs = [file_row(ledger_dir/'PRECHECK.json', 'PRECHECK.json')]
    checked = chain.require('OPEN', anchor=anchor, inputs=inputs)
    pre = checked['rows'][0]
    need(pre['stage'] == 'PRECHECK' and pre['status'] == 'DONE', 'DONE PRECHECK required')
    pre_manifest_ref = dict(path=str(Path(pre['run_dir'])/'MANIFEST.json'), sha256=pre['manifest_sha256'])
    pre_manifest = verify_precheck_material(pre_manifest_ref, proof)
    need(pre_manifest['evidence_sha256'] == proof['evidence_sha256']
         and pre_manifest['confirmation_sha256'] == proof['confirmation_sha256']
         and pre_manifest['registry_sha256'] == proof['registry_sha256'],
         'OPEN evidence/confirmation differs from committed PRECHECK')
    report = strict_json((ledger_dir/'PRECHECK.json').read_bytes())
    need(report['all_pass'] is True and len(report['rows']) == 13 and
         all(r['status'] == 'PASS' for r in report['rows']), 'PRECHECK report not all PASS')
    current_material = _open_material_snapshot(root, {r['item']: r for r in report['rows']})
    need(pre_manifest.get('open_material') == current_material,
         'OPEN P11/P12 material differs from committed PRECHECK', 'F3')
    authorization_path = safe_artifact(authorization_path)
    need(authorization_path.is_relative_to(root), 'Authorization outside root')
    auth = strict_json(authorization_path.read_bytes())
    need(auth.get('schema') == 'OPENING_AUTHORIZATION_V1'
         and auth.get('precheck_entry_sha256') == pre['entry_sha256']
         and auth.get('confirmation_sha256') == proof['confirmation_sha256'], 'Opening authorization binding missing')
    need(isinstance(auth.get('author_quote'), str) and auth['author_quote'].strip()
         and bool(auth.get('author_quote_context')), 'Separate opening authorization quote/context required')
    check_utc(auth['author_quote_utc'])
    lock = root/'execution_stage3/g2_lock'
    for name in ('TEST_LOCK.json', 'LOCK_MANIFEST.json'):
        need(digest_file(lock/name) == LOCK_PINS[name] if root == ROOT else True, 'Opening lock SHA changed', 'F3')
    test = strict_json((lock/'TEST_LOCK.json').read_bytes())
    record = dict(status='TEST_SET_OPENED', author_quote=auth['author_quote'],
        author_quote_utc=auth['author_quote_utc'], author_quote_context=auth['author_quote_context'], opened_utc=utc(),
        card=CARD, precheck_entry_sha256=pre['entry_sha256'], ledger_path=str(chain.path),
        registry=dict(path=str(proof['registry_path']), sha256=proof['registry_sha256']),
        evidence=dict(path=str(proof['evidence_path']), sha256=proof['evidence_sha256']),
        confirmation_sha256=proof['confirmation_sha256'], precheck_manifest=pre_manifest_ref,
        test_lock=dict(test_lock_sha256=LOCK_PINS['TEST_LOCK.json'], lock_manifest_sha256=LOCK_PINS['LOCK_MANIFEST.json'],
                       test_subset_sha256=test['test_subset_sha256']),
        result_shells=dict(sha256=proof['confirmation']['result_shells_sha256'],
            author_confirmation_quote=proof['confirmation']['author_quote'], confirmed_utc=proof['confirmation']['author_quote_utc']),
        posthoc=[dict(run_dir=str(evidence_ref(ref, root).parent), table_sha256=ref['sha256'])
                 for ref in strict_json(proof['evidence_path'].read_bytes())['items']['P7']['files']
                 if Path(ref['path']).name == 'TABLE.json'],
        check_seals=dict(sha256=PINNED['execution_stage1/check_seals.py'], all_pass=True,
                        rows=next(r for r in report['rows'] if r['item'] == 'P1')['rows']))
    need(record['posthoc'], 'POSTHOC TABLE.json evidence missing', 'F1')
    validate_open_record(record, root=root, test_log=log)
    need(not out.exists() and not (ledger_dir/'TEST_OPEN_RECORD.json').exists(), 'OPEN outputs must be new')
    out.mkdir(parents=True)
    write_new(out/'READS.json', [])
    write_new(out/'MANIFEST.json', dict(card=CARD, program_sha256=digest_file(ENTRY),
        registry_sha256=proof['registry_sha256'], ledger_head=anchor,
        confirmation_sha256=proof['confirmation_sha256'], authorization_sha256=digest_file(authorization_path)))
    write_new(ledger_dir/'TEST_OPEN_RECORD.json', record)
    program = next(p for p in proof['registry']['programs'] if p['id'] == 'D1')
    program = dict(path=str(evidence_ref(program, root)), sha256=program['sha256'])
    row = chain.append(_entry('OPEN', out, proof['registry_sha256'], program, inputs,
        [file_row(ledger_dir/'TEST_OPEN_RECORD.json', 'TEST_OPEN_RECORD.json')], checked,
        [sys.executable, '-B']+sys.argv, start), anchor=anchor)
    return dict(status='DONE', entry=row, record=str(ledger_dir/'TEST_OPEN_RECORD.json'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--precheck', action='store_true')
    mode.add_argument('--open', action='store_true')
    mode.add_argument('--step0-close', action='store_true')
    mode.add_argument('--recover-aborted', action='store_true')
    mode.add_argument('--program-update', action='store_true')
    mode.add_argument('--stash-sources', action='store_true', help='copy programs about to be edited (by SHA)')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--evidence')
    parser.add_argument('--out')
    parser.add_argument('--ledger-dir')
    parser.add_argument('--authorization')
    parser.add_argument('--registry', help='current trusted PROGRAMS file (default: trusted_registry)')
    parser.add_argument('--new-registry')
    parser.add_argument('--failed-entry')
    parser.add_argument('--old-sources', help='stash directory of the replaced programs')
    parser.add_argument('--paths', nargs='*', default=[])
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')     # -I ignores PYTHONIOENCODING
    if args.precheck and args.dry_run:
        report = precheck(args.evidence)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if report['all_pass'] else 2
    if args.stash_sources:
        need(args.out and args.paths, '--out and --paths required', 'F2')
        print(json.dumps(dict(status='DONE', stashed=stash_sources([ROOT/p for p in args.paths], args.out)),
                         ensure_ascii=False))
        return 0
    if args.step0_close or args.recover_aborted or args.program_update:
        formal_ready()
        need(args.ledger_dir, '--ledger-dir required', 'F2')
        need(not args.program_update or args.old_sources, '--old-sources required', 'F2')
        # Astra B1: the update entry loads the (old) current registry against the stash of the edited programs.
        chain = production_chain(args.ledger_dir, args.registry, args.old_sources if args.program_update else None)
        code = 0
        if args.step0_close:
            need(args.out, '--out required', 'F2')
            report = dict(status='DONE', entry=commit_step0_close(chain, args.out))
        elif args.recover_aborted:
            recovered = recover_aborted(chain)
            code = 2 if any(r['status'] in ('ERROR', 'PID_ALIVE') for r in recovered) else 0
            report = dict(status='DONE' if code == 0 else 'INCOMPLETE', recovered=recovered)
        else:
            need(args.out and args.new_registry and args.failed_entry and args.authorization and args.old_sources,
                 '--out, --new-registry, --failed-entry, --authorization and --old-sources required', 'F2')
            report = dict(status='DONE', entry=commit_program_update(chain, args.out,
                failed_entry_sha256=args.failed_entry,
                old_registry_path=args.registry or trusted_registry(args.ledger_dir),
                new_registry_path=args.new_registry, authorization_path=args.authorization,
                old_sources=args.old_sources))
        print(json.dumps(report, ensure_ascii=False))
        return code
    need(args.evidence and args.out, '--evidence and --out required')
    if args.precheck:
        report = commit_precheck(args.out, evidence_path=args.evidence)
    else:
        need(not args.dry_run, 'OPEN dry-run is not an opening authorization')
        need(args.ledger_dir and args.authorization, '--ledger-dir and --authorization required')
        report = commit_open(args.ledger_dir, args.out, evidence_path=args.evidence, authorization_path=args.authorization)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['status'] == 'DONE' else 2


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except OpeningFailure as exc:
        print(json.dumps(dict(category=exc.category, message=str(exc), details=exc.details), ensure_ascii=False))
        raise SystemExit(2)
