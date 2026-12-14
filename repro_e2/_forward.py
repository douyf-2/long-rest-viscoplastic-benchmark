"""Forward evaluation of one Study 2 checkpoint on one locked path with the
archived Study 2 evaluation kernels (src/, unchanged)."""
import json
import numpy as np
import _common  # noqa: F401  (threads, sys.path)
from execution_stage3.opening_v2 import control
from execution_stage4.study2_opening.numerics import Kernels, rms_for, norm_ok

_K = None


def forward(checkpoint, spec):
    global _K
    if _K is None:
        _K = Kernels(control.State.from_dict({'b_used': False, 'e2_used': False}), True)
    with np.load(checkpoint, allow_pickle=False) as z:
        meta = json.loads(z['metadata'].tobytes())
        theta = z['theta'].copy()
    job = meta['job']
    cell = dict(family=job['family'], model=job['model'], N=job['N'], seed=job['seed'],
                status='OK', theta=theta, norm=norm_ok(meta['normalization']))
    path = _K.f.card_input(spec)
    y, status, reason = _K.forward(cell, path, 'base', rms_for(cell))
    if status != 'OK':
        raise RuntimeError(f'forward failed: {status} {reason}')
    return path['t'], y
