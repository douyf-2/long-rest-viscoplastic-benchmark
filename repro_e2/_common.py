"""Shared paths and helpers for the E2 reproduction package."""
import hashlib, json, os, sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
SRC, ASSETS = PACKAGE / 'src', PACKAGE / 'assets'
CHECKPOINTS, TRUTH, EXPECTED = PACKAGE / 'checkpoints', PACKAGE / 'truth', PACKAGE / 'expected'
for k in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
          'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
          'NUMBA_NUM_THREADS', 'GOTO_NUM_THREADS', 'TBB_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
UPLUS = {'u10': 50.0, 'u11': 200.0, 'u12': 500.0, 'u13': 1000.0, 'u14': 2000.0}
KEYS = [f'k{k:02d}/{u}' for k in range(8) for u in UPLUS]


def sha256(path):
    with open(path, 'rb') as s:
        return hashlib.file_digest(s, 'sha256').hexdigest()


def content_sha256(path, names=None):
    """SHA256 over the arrays of an .npz (name, dtype, shape, bytes, in file order).
    Independent of the zip container, which differs between Python 3.11 releases."""
    import numpy as np
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for name in names or z.files:
            a = z[name]
            h.update(name.encode()); h.update(a.dtype.str.encode()); h.update(repr(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(cond, msg):
    if not cond:
        raise SystemExit(f'ERROR: {msg}')
