"""Provenance and shared constants for the sealed Study 2 runs."""
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
THREADS = dict.fromkeys((
    'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'NUMBA_NUM_THREADS', 'GOTO_NUM_THREADS', 'TBB_NUM_THREADS',
), '1')
os.environ.update(THREADS)
os.environ['CUDA_VISIBLE_DEVICES'] = ''

PROTOCOL = ROOT / 'STUDY2_A1C_PROTOCOL_V1_DRAFT.md'
SECTIONS = {
    'predictions': ('## 0. 预测、定义与判定规则',
                    '-----8<----- 研究二第 0 节结束 -----8<-----',
                    '99b9797aa6da6acab1b93e3a8cf21e7b3e16ccb61b7ed17bc95c016a2991022c', 15656),
    'protocol': ('## 1. 协议节', '-----8<----- 研究二协议节结束 -----8<-----',
                 'da013da9617f50ae0b3a6792b22dffe52e9afd431a95c95cd47fe59127e41d82', 13410),
}
CARDS = {
    'A': ('m1/params_d12hr_55C.json', '9af33d2897ae33d4c35fcc0719555a65f38c5af19eb422784e75f8b613874c8c'),
    'B': ('m1/params_d12hr_55C_GS1E-4.json', '7ad0d0cdd949e7abd8c52313e86a048ad320e351adb75994c3668f8de8ae1314'),
}
NS = (4, 8, 16, 32, 64)
MODEL_SEEDS = (30, 31, 32, 33, 34)
FAMILIES = ('F0_B', 'Fx_B', 'Fx_A')
PROBE_SEED = 20262999
PROBE_RUN = ROOT / 'm1/runs/20261120T095848054562Z_STUDY2_TIMING_PROBE'
GEOMETRY_LOCK = HERE / 'locks/GEOMETRY_LOCK_STUDY2.json'
WALL_SECONDS = 96 * 3600


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_bytes(path, expected):
    data = Path(path).read_bytes()
    if sha(data) != expected:
        raise ValueError(f'SHA256 不符：{Path(path).name}')
    return data


def seals():
    lines = PROTOCOL.read_bytes().decode('utf-8').replace('\r\n', '\n').split('\n')
    result = {}
    for name, (start, end, expected, length) in SECTIONS.items():
        if lines.count(start) != 1 or lines.count(end) != 1 or lines.index(start) >= lines.index(end):
            raise ValueError('封存范围标记不唯一或次序错误')
        raw = ('\n'.join(lines[lines.index(start):lines.index(end)+1]) + '\n').encode('utf-8')
        digest = sha(raw)
        if digest != expected or len(raw) != length:
            raise ValueError(f'封存核对失败：{name}')
        result[name] = dict(sha256=digest, bytes=length)
    return result


def canonical(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def digest(data):
    return sha(canonical(data))


def write_json(path, value, *, replace=False):
    path = Path(path)
    if not replace and path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('xb') as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def command():
    return [sys.executable, '-B', *sys.argv]


def make_run(suffix):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = ROOT / 'm1/runs' / f'{stamp}_{suffix}'
    path.mkdir()
    return path


def code_hashes(names):
    return {name: file_sha(ROOT / name) for name in names}


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()
