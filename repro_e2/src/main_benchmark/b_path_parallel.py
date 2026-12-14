"""A9 topology, thread accounting and hash-bound equivalence certificate."""
from .g3_common import ROOT, require, sha_file, sealed_range
import ctypes
import json
import os
import struct

A9_HASH = 'a2e4dd6dc92d7b9a98ceba263bfb01fb41663ecf0b758094d534eeccb1a98422'
CERTIFICATE = ROOT/'main_benchmark/A9_EQUIVALENCE.json'
EQUIVALENCE_CODE = ('b_numba.py', 'b_calibration_data.py', 'b_path_parallel.py',
                    'b_calibration_check.py', 'g3_common.py')


def code_hashes():
    return {name: sha_file(ROOT/'main_benchmark'/name) for name in EQUIVALENCE_CODE}


def topology():
    """Count physical cores via Windows topology, without CIM/SMT assumptions."""
    require(os.name == 'nt', 'Physical-core detection currently requires Windows')
    api = ctypes.WinDLL('kernel32', use_last_error=True).GetLogicalProcessorInformationEx
    api.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
    api.restype = ctypes.c_int
    size = ctypes.c_ulong()
    api(0, None, ctypes.byref(size))  # RelationProcessorCore
    require(size.value > 0, 'Cannot query physical processor topology')
    buf = ctypes.create_string_buffer(size.value)
    require(api(0, buf, ctypes.byref(size)), 'Cannot read physical processor topology')
    offset, cores = 0, 0
    while offset < size.value:
        relation, length = struct.unpack_from('II', buf.raw, offset)
        require(relation == 0 and length >= 8 and offset+length <= size.value,
                'Malformed processor topology')
        cores += 1
        offset += length
    require(cores > 1, 'A9 needs at least two physical cores')
    return dict(physical_cores=cores, logical_processors=os.cpu_count(),
                source='GetLogicalProcessorInformationEx(RelationProcessorCore)',
                concurrency_limit=cores-1)


def concurrency(workers, path_workers, machine=None):
    machine = topology() if machine is None else machine
    require(workers >= 1 and path_workers >= 1, 'Worker counts must be positive')
    # Author 2026-10-31: count working threads; blocked task coordinators are not running.
    # The parent coordinator stays counted.
    slots = 1+workers*path_workers
    require(slots <= machine['concurrency_limit'], 'A9 physical-core limit exceeded',
            reserved_slots=slots, machine=machine)
    return dict(**machine, task_workers=workers, path_workers=path_workers,
                reserved_slots=slots, blas_threads_per_process=1)


def require_certificate(width):
    sealed_range(ROOT/'AMENDMENT_A9_PATH_PARALLEL.md', '## 0. 修订内容',
                 '-----8<----- 修订 A9 范围结束 -----8<-----', A9_HASH)
    if width == 1:
        return
    record = json.loads(CERTIFICATE.read_bytes())
    require(record['passed'] and width in record['widths'] and
            record['code_sha256'] == code_hashes() and record['A9_sha256'] == A9_HASH,
            'Missing/stale/failed A9 equivalence certificate')
