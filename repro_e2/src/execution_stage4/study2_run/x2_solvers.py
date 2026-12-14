"""Bounded, lossless A3 log. Records are ordered within each level/solver."""
import gzip
import hashlib
import json
import os

LEGACY = 'SOLVERS.json'
COMPRESSED = 'SOLVERS.jsonl.gz'
SCIENTIFIC = {'EVENTS.json', 'ACCURACY.csv', 'SENSITIVITY.csv', 'Y0_TSTAR.csv', 'truth.npz'}


def valid_files(names):
    names = set(names)
    return names == SCIENTIFIC | {LEGACY} or names == SCIENTIFIC | {COMPRESSED}


class HashWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data):
        size = self.stream.write(data)
        self.digest.update(data)
        return size

    def flush(self):
        self.stream.flush()


class Records:
    def __init__(self, log, solver):
        self.log = log
        self.solver = solver
        self.buffer = bytearray()

    def append(self, record):
        self.buffer.extend(self.log.encode([self.log.level, self.solver, record]))
        if len(self.buffer) >= 64 * 1024:
            self.flush()

    def flush(self):
        if self.buffer:
            self.log.stream.write(self.buffer)
            self.buffer.clear()


class SolverLog:
    def __init__(self, path, hashes):
        self.path = path
        self.hashes = hashes
        self.level = 0
        self.active = {}

    def __enter__(self):
        self.file = self.path.open('xb')
        self.sink = HashWriter(self.file)
        self.stream = gzip.GzipFile(filename='', mode='wb', fileobj=self.sink,
                                    compresslevel=1, mtime=0)
        self.stream.write(self.encode({'schema': 'study2_a3_records_x2'}))
        return self

    @staticmethod
    def encode(value):
        return (json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')

    def attach(self, solvers):
        self.active = {key: Records(self, key) for key in solvers}
        for key, records in self.active.items():
            solvers[key]['float_limit_records'] = records

    def finish_level(self, record):
        for records in self.active.values():
            records.flush()
        solvers = record['stats']['solvers']
        summary = dict(record, stats=dict(record['stats'], solvers={
            key: {name: value for name, value in solver.items() if name != 'float_limit_records'}
            for key, solver in solvers.items()
        }))
        self.stream.write(self.encode([self.level, 'summary', summary]))
        self.stream.flush()
        self.active.clear()
        self.level += 1

    def __exit__(self, *_):
        with self.file:
            with self.stream:
                for records in self.active.values():
                    records.flush()
            self.file.flush()
            os.fsync(self.file.fileno())
        self.hashes[self.path.name] = self.sink.digest.hexdigest()


def compressed_records(path):
    with gzip.open(path, 'rb') as stream:
        if json.loads(stream.readline()) != {'schema': 'study2_a3_records_x2'}:
            raise ValueError('SOLVERS 压缩记录格式不符')
        for line in stream:
            yield json.loads(line)
