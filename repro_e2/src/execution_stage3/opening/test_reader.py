"""D2: hash-checked G2 training/smoke reader and stage-limited test projections.

No formal test read is enabled while README_D1_D2 implementation contracts await
author confirmation. No API returns raw test truth.npz bytes or the NPZ handle.

D2 V2 (2026-11-08, author-authorized direct edit): the first rest of main/S1 is taken from
MANIFEST spec.y0_designated_starts (ordinal 0) and cross-checked against the CSV
`designated` column, as generate_datasets.py:109-126,145,182 define it (real
Y0_TSTAR.csv has no rest_ordinal column); STEP4 also admits variant='base' ('left')
for the model-side variants.
"""
import hashlib
import csv
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Bootstrap D1 is itself hash checked before importing any project module.
LEDGER_SHA256 = '7f0ee3fc0d9790904d16c71b195cd320e45bd0d2629b6174e5a2a39cb4a45c50'
if hashlib.sha256((ROOT/'execution_stage3/opening/ledger.py').read_bytes()).hexdigest() != LEDGER_SHA256:
    raise RuntimeError('F4: D1 source changed before import')
from execution_stage3.opening import ledger

PINNED = {
    'execution_stage3/opening/ledger.py': LEDGER_SHA256,
    'execution_stage3/gru_dt/gru_dt.py': 'd449d833569dc4ac41a4175569a1e13ed813c6d21c2de5ca5e23b58fee82cd8c',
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
gru_dt, learning_data, dataset_paths, a2, m1_model = ledger.import_pinned(PINNED, (
    'execution_stage3.gru_dt.gru_dt', 'main_benchmark.learning_data', 'execution_stage1.dataset_paths',
    'm1s.a2_gates', 'm1.m1_model'))
np = gru_dt.np
need = ledger.need
SMOKE_PURPOSE = 'opening:smoke'
STAGE_PURPOSE = {
    'STEP1_TSTAR_MASKS': 'opening:STEP1:tstar_state',
    'STEP2B_ERRORS': 'opening:STEP2B:truth_output',
    'STEP2C_REPORT': 'opening:STEP2C:truth_output_report',
    'STEP4_STABILITY': 'opening:STEP4:truth_variant',
    'STEP5_G4': 'opening:STEP5:accuracy',
    'STEP6_GRU_DT': 'supp_gru_dt:1.4 formal test truth',
}
# Authorized 2026-11-10 (SCHEME.md item 2): the 2B D1A state projection has its own purpose.
STAGE_EXTRA_PURPOSE = {'STEP2B_ERRORS': 'opening:STEP2B:d1a_state'}
STAGE_FILES = {
    'STEP1_TSTAR_MASKS': frozenset(('MANIFEST.json', 'EVENTS.json', 'Y0_TSTAR.csv', 'truth.npz')),
    'STEP2B_ERRORS': frozenset(('MANIFEST.json', 'truth.npz')),
    'STEP2C_REPORT': frozenset(('MANIFEST.json', 'truth.npz')),
    'STEP4_STABILITY': frozenset(('MANIFEST.json', 'truth.npz')),
    'STEP5_G4': frozenset(('MANIFEST.json', 'ACCURACY.csv', 'SENSITIVITY.csv')),
    'STEP6_GRU_DT': frozenset(('MANIFEST.json', 'truth.npz')),
}
TSTAR_PATHS = {'M1/main/axis_UT/11', 'M1/S1/new_prefix/00'} | {
    'M1/S2/axis/'+n for n in ('09', '10', '11', '12')}
FIRST_REST_PATHS = ('M1/main/axis_UT/11', 'M1/S1/new_prefix/00')
STATE_KEYS = ('right_L2', 'right_L3', 'tight_right_L2', 'tight_right_L3')
# Author 2026-11-11 (scheme A, base t*): truth-side variants read these state rows and D1 arrays.
TRUTH_VARIANT_SOURCE = {'T_L3': ('right_L3', 'D1_truth_levels', 2),
                        'T_tight': ('tight_right_L2', 'D1_tight_use', None),
                        'JOINT': ('tight_right_L3', 'D1_tight_finest', None)}
VARIANTS = {'T_L3': 'left_L3', 'T_tight': 'tight_left_L2', 'JOINT': 'tight_left_L3'}


def _csv_index(text):
    need(isinstance(text, str) and text.isascii() and text.isdigit(), 'Invalid CSV output_index', 'F3')
    return int(text)


def designated_first_rest(manifest, rows):
    """First rest by the generator's definition (generate_datasets.py:109-126,145,182).

    MANIFEST spec.y0_designated_starts gives rest_ordinals_zero_based and output_indices; the
    output_index paired with ordinal 0 selects exactly one CSV row. The CSV `designated` rows
    must equal output_indices exactly. Any disagreement or non-uniqueness is F3.
    """
    spec = manifest.get('spec') if isinstance(manifest, dict) else None
    starts = spec.get('y0_designated_starts') if isinstance(spec, dict) else None
    need(isinstance(starts, dict), 'MANIFEST spec.y0_designated_starts missing', 'F3')
    summary = manifest.get('summary')
    if isinstance(summary, dict) and 'y0_designated_starts' in summary:
        need(summary['y0_designated_starts'] == starts,
             'MANIFEST spec/summary y0_designated_starts differ', 'F3')
    ordinals, indices = starts.get('rest_ordinals_zero_based'), starts.get('output_indices')
    need(isinstance(ordinals, list) and isinstance(indices, list) and len(ordinals) == len(indices)
         and all(type(x) is int and x >= 0 for x in ordinals+indices)
         and len(set(ordinals)) == len(ordinals) and len(set(indices)) == len(indices),
         'Invalid MANIFEST y0_designated_starts', 'F3')
    need(ordinals.count(0) == 1, 'MANIFEST has no first-rest ordinal 0', 'F3')
    first = indices[ordinals.index(0)]
    need(all(r.get('designated') in ('True', 'False') for r in rows), 'Invalid CSV designated column', 'F3')
    marked = [_csv_index(r.get('output_index')) for r in rows if r['designated'] == 'True']
    need(len(marked) == len(set(marked)) and set(marked) == set(indices),
         'CSV designated rows differ from MANIFEST output_indices', 'F3')
    chosen = [r for r in rows if _csv_index(r.get('output_index')) == first]
    need(len(chosen) == 1, 'First rest not unique', 'F3')
    return chosen


def relative_name(name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name,
         'Unsafe dataset path', 'F10')
    p = PurePosixPath(name)
    need(not p.is_absolute() and all(x not in ('', '.', '..') for x in name.split('/')),
         'Unsafe dataset path', 'F10')
    return name


class LockedCatalog:
    """Independent hard pins; never trust a lock's self-reported digest as an anchor."""
    def __init__(self, lock_dir=None, *, constructed_pins=None):
        self.lock_dir = Path(lock_dir) if lock_dir is not None else ROOT/'execution_stage3/g2_lock'
        if constructed_pins is None:
            need(self.lock_dir.absolute() == ROOT/'execution_stage3/g2_lock', 'Alternate production lock rejected', 'F3')
            pins = ledger.LOCK_PINS
        else:
            need(not self.lock_dir.resolve().is_relative_to(ROOT), 'Constructed locks must be outside project', 'F4')
            pins = constructed_pins
        self.constructed = constructed_pins is not None
        raw = (self.lock_dir/'LOCK_MANIFEST.json').read_bytes()
        need(ledger.sha(raw) == pins['LOCK_MANIFEST.json'], 'LOCK_MANIFEST pinned SHA mismatch', 'F3')
        self.manifest = ledger.strict_json(raw)
        self.hashes = self.manifest['files_sha256']
        payload = ''.join(n+'\t'+h+'\n' for n, h in sorted(self.hashes.items())).encode('utf-8')
        aggregate = ledger.sha(payload)
        need(aggregate == self.manifest['lock_sha256'], 'G2 aggregate hash mismatch', 'F3')
        if not self.constructed:
            need(aggregate == '1fa01f5c1f240bf1a8ab1aa9441921b66e04065167ff1574a3bbae67b707eb1b', 'G2 anchor mismatch', 'F3')
        documents = {}
        for name, expected in self.hashes.items():
            relative_name(name)
            need('/' not in name, 'Unsafe lock payload name', 'F3')
            ledger.hash_value(expected)
            data = (self.lock_dir/name).read_bytes()
            need(ledger.sha(data) == expected, 'G2 payload SHA mismatch', 'F3', file=name)
            if name in pins:
                need(expected == pins[name], 'Lock payload pin mismatch', 'F3', file=name)
            if name.endswith('.json'):
                documents[name] = ledger.strict_json(data)
        tests = documents['TEST_LOCK.json']
        whitelist = documents['TRAIN_WHITELIST.json']
        self.tests = self.index(tests['paths'], 'test')
        self.whitelist = self.index(whitelist['paths'], None)
        need(not set(self.tests).intersection(self.whitelist), 'Train/test overlap', 'F3')
        for doc, rows, field in ((tests, self.tests, 'test_subset_sha256'),
                                  (whitelist, self.whitelist, 'whitelist_sha256')):
            mapping = {}
            for r in rows.values():
                mapping[r['relative_path']+'/MANIFEST.json'] = r['manifest_sha256']
                mapping.update({r['relative_path']+'/'+n: h for n, h in r['files_sha256'].items()})
            digest = ledger.sha(''.join(p+'\t'+h+'\n' for p, h in sorted(mapping.items())).encode())
            need(digest == doc[field], 'Dataset subset SHA mismatch', 'F3')
            if not self.constructed:
                need(all(self.manifest['input_hashes'].get('data/main_A1_A2/'+p) == h
                         for p, h in mapping.items()), 'Subset differs from LOCK_MANIFEST', 'F3')
        self.normalization = documents.get('NORMALIZATION.json', {}).get('families', {})

    @staticmethod
    def index(rows, role):
        out = {}
        for r in rows:
            p = relative_name(r['relative_path'])
            need(p not in out and (r['role'] == role if role else r['role'] in ('train', 'validation')),
                 'Duplicate path or invalid dataset role', 'F3')
            ledger.hash_value(r['manifest_sha256'])
            for name, h in r['files_sha256'].items():
                relative_name(name)
                need('/' not in name, 'Unsafe dataset filename', 'F3')
                ledger.hash_value(h)
            out[p] = r
        return out


def formal_chain(ledger_dir, *, test_log=None):
    """Common formal construction (README_D1_FIX §2): current registry -> verified chain + external anchor.

    The registry is the pointer from `ledger.trusted_registry` (the OPEN registry or the last
    PROGRAM_UPDATE's new registry), never a fixed PROGRAMS.json.  Callers keep their own entry/common
    checks on the returned bytes.  Production only: a constructed C1 root builds its chain directly.
    """
    ledger_dir = Path(ledger_dir)
    registry_path = ledger.trusted_registry(ledger_dir)
    need(registry_path.is_file(), 'Trusted registry missing: formal chain refused', 'F1',
         path=str(registry_path))
    raw = registry_path.read_bytes()
    mapping = ledger.verify_registry(ledger.strict_json(raw), ROOT)
    log = ROOT/'main_benchmark/TEST_LOG.md' if test_log is None else Path(test_log)
    chain = ledger.Ledger(ledger_dir/'LEDGER.jsonl', registry_sha256=ledger.sha(raw),
                          expected_registry=mapping, test_log=log)
    anchor = ledger.read_anchor(log, ledger_dir/'LEDGER.jsonl')
    rows = chain.verify(anchor=anchor)
    return dict(chain=chain, anchor=anchor, registry_path=registry_path, registry_raw=raw,
                registry=mapping, rows=rows)


def policy(stage, name, purpose, relative, *, opened):
    """Pure stage policy; production authority additionally comes from verified OPEN/ledger."""
    relative_name(relative)
    need(opened, 'Test read rejected before OPEN', 'F10')
    need(stage in STAGE_FILES and name in STAGE_FILES[stage]
         and purpose in ({STAGE_PURPOSE[stage]} | ({STAGE_EXTRA_PURPOSE[stage]} if stage in STAGE_EXTRA_PURPOSE else set())),
         'Stage/file/purpose rejected', 'F10')
    if stage == 'STEP1_TSTAR_MASKS':
        need(relative in TSTAR_PATHS, 'Path outside 1.5.3', 'F10')
    if stage == 'STEP2C_REPORT':
        need(relative.startswith('M1/main/axis_UT/') or relative.startswith('M3/main/ID/'),
             'Path outside report-only scope', 'F10')
    if stage == 'STEP2B_ERRORS':
        need(relative.startswith(('M1/main/', 'M1/S1/new_prefix/', 'M1/S2/axis/')),
             'Path outside decision-error scope', 'F10')
    if stage == 'STEP4_STABILITY':
        allowed = {'M1/main/axis_UT/'+n for n in ('07', '08', '09', '10', '11', '12')}
        allowed |= {'M1/S1/new_prefix/00'} | {'M1/S2/axis/'+n for n in ('07', '09', '10', '11', '12')}
        need(relative.startswith('M1/main/ID/') or relative in allowed, 'Path outside stability scope', 'F10')
    if stage == 'STEP6_GRU_DT':
        allowed = {'M1/main/axis_UT/'+n for n in ('07', '08', '09', '10', '11', '12')}
        allowed |= {'M1/S2/axis/'+n for n in ('07', '08', '09', '10', '11', '12')}
        need(relative in allowed or relative == 'M1/S1/new_prefix/00', 'Path outside SUPP_GRU_DT scope', 'F10')


class TestReader:
    __test__ = False

    def __init__(self, *, formal=False, stage='SMOKE', chain=None, record=None, anchor=None, inputs=(),
                 run_dir=None):
        ledger.card_seals()
        ledger.verify_pins(PINNED)
        self.catalog = LockedCatalog()
        self.dataset = ROOT/'data/main_A1_A2'
        self.reads = []
        self.stage, self.formal = stage, formal
        self.chain, self.record, self.anchor, self.inputs = chain, record, anchor, inputs
        # D2 ③ (README_D1_FIX §2): every test read is journalled to run_dir/READS.jsonl, fsynced.
        self.run_dir = None if run_dir is None else Path(run_dir)
        self._constructed = False
        if formal:
            ledger.formal_ready()  # Stop before resolving/stat-ing any test dataset path.
            need(chain is not None and record is not None, 'Formal ledger and OPEN record required', 'F2')
        self.training = gru_dt.SuppInputs((SMOKE_PURPOSE,))

    @classmethod
    def constructed(cls, *, catalog, dataset, stage, authorize):
        """Fixture-only harness. Cannot point at project files or its data (including links)."""
        dataset = Path(dataset).absolute()
        need(catalog.constructed and not dataset.resolve().is_relative_to(ROOT), 'Unsafe constructed dataset', 'F4')
        obj = cls.__new__(cls)
        obj.catalog, obj.dataset, obj.stage = catalog, dataset, stage
        obj.reads, obj.formal, obj._constructed = [], True, True
        obj._authorize = authorize
        return obj

    def _gate(self, relative, name, purpose):
        relative_name(relative)
        relative_name(name)
        need('/' not in name and relative in self.catalog.tests, 'Not a locked test file', 'F10')
        need(self.formal, 'Test path rejected before opening', 'F10')
        if self._constructed:
            self._authorize(self.stage)
        else:
            ledger.verify_open_binding(self.chain, self.record, anchor=self.anchor,
                                      stage=self.stage, inputs=self.inputs)
        policy(self.stage, name, purpose, relative, opened=True)

    def _test_bytes(self, relative, name, purpose):
        # Private: all public truth APIs return only an allowed projection.
        self._gate(relative, name, purpose)
        row = self.catalog.tests[relative]
        expected = row['manifest_sha256'] if name == 'MANIFEST.json' else row['files_sha256'].get(name)
        need(expected is not None, 'File absent from TEST_LOCK', 'F3')
        path = self.dataset/relative/name
        need(path.resolve() == path.absolute() and path.resolve().is_relative_to(self.dataset.resolve()),
             'Dataset links rejected', 'F3')
        learning_data._ACCESS.allowed = path.absolute()
        try:
            raw = path.read_bytes()
        finally:
            learning_data._ACCESS.allowed = None
        # Record the actual observed digest even when mismatch causes an immediate F3 stop.
        record = dict(path=relative+'/'+name, sha256=ledger.sha(raw), role='test',
                      stage=self.stage, purpose=purpose)
        self.reads.append(record)
        self._journal(record)
        need(ledger.sha(raw) == expected, 'Test file SHA mismatch', 'F3', path=relative+'/'+name)
        return raw

    def _journal(self, record):
        """D2 ③: append one test-read record and fsync it, so a kill still leaves the reads known."""
        run_dir = getattr(self, 'run_dir', None)
        if run_dir is None:
            return
        with (Path(run_dir)/'READS.jsonl').open('ab') as stream:
            stream.write(ledger.canonical(record)+b'\n')
            stream.flush()
            os.fsync(stream.fileno())

    def read_metadata(self, relative, name, *, purpose):
        need(name != 'truth.npz', 'Raw test NPZ access rejected; choose a projection', 'F10')
        raw = self._test_bytes(relative, name, purpose)
        if name == 'MANIFEST.json':
            need(ledger.strict_json(raw)['status'] == 'PASSED', 'Test MANIFEST not PASSED', 'F3')
        return raw

    def _truth(self, relative, purpose):
        self.read_metadata(relative, 'MANIFEST.json', purpose=purpose)
        return np.load(io.BytesIO(self._test_bytes(relative, 'truth.npz', purpose)), allow_pickle=False)

    def tstar_state(self, relative, output_indices=None, *, purpose):
        need(self.stage == 'STEP1_TSTAR_MASKS', 'State projection only at STEP1', 'F10')
        if output_indices is not None:
            idx = np.asarray(output_indices)
            need(idx.ndim == 1 and idx.size > 0 and idx.dtype.kind in 'iu'
                 and len(set(idx.tolist())) == len(idx) and bool(np.all(idx >= 0)), 'Invalid state row indices', 'F10')
        # 1.5.3 specifies the first rest for main/S1 and every rest of U3.
        # V2: MANIFEST is read once, first (status PASSED), and supplies the first rest.
        manifest = ledger.strict_json(self.read_metadata(relative, 'MANIFEST.json', purpose=purpose))
        raw = self.read_metadata(relative, 'Y0_TSTAR.csv', purpose=purpose)
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        if relative in FIRST_REST_PATHS:
            rows = designated_first_rest(manifest, rows)
        selected = [int(r['output_index']) for r in rows]
        need(selected and len(selected) == len(set(selected)) and min(selected) >= 0, 'Invalid CSV rest rows', 'F3')
        if output_indices is not None:
            need(idx.tolist() == selected, 'State row request differs from 1.5.3 rest selection', 'F10')
        idx = np.asarray(selected, dtype=np.int64)
        with np.load(io.BytesIO(self._test_bytes(relative, 'truth.npz', purpose)), allow_pickle=False) as z:
            t = z['t'].copy()
            need(t.ndim == 1 and t.dtype == np.float64 and bool(np.all(np.isfinite(t)))
                 and bool(np.all(np.diff(t) > 0)) and bool(np.all(idx < len(t))), 'Invalid time array or state indices', 'F3')
            result = dict(t=t, output_indices=idx.copy())
            for key in STATE_KEYS:
                a = z[key]
                need(a.ndim == 2 and a.shape[0] == len(t) and a.shape[1] >= 3, 'State array shape', 'F3')
                # Only selected rows and p, qvp leave the NPZ context; output columns do not.
                result[key] = a[idx[:, None], np.array([1, 2])].copy()
                need(result[key].dtype == np.float64 and bool(np.all(np.isfinite(result[key]))), 'Invalid state values', 'F3')
            return result

    def d1a_state(self, relative, *, purpose=None):
        """2B D1A projection (author 2026-11-10): S2/axis/11 first-rest state row + D1 arrays only.

        Reads truth.npz once through D2, reconstructs `event_hex` -> events, finds the first rest with
        the generator's own `m1s.a2_gates.rest_indices`, takes `right[idx]`, and checks the stored
        D1_truth_levels[1] against generate_datasets.py:483-486's formula bit for bit.  No trajectory
        leaves this method.

        Author 2026-11-11 (scheme A, base t*): the same read also takes the three truth-side variant
        state rows (`right_L3`, `tight_right_L2`, `tight_right_L3`) and the two tight arrays
        (`D1_tight_use`, `D1_tight_finest`), and checks each variant's 16 point values against the
        same formula bit for bit.  The arrays are the generator's own values at the shared base t*.
        """
        purpose = purpose or STAGE_EXTRA_PURPOSE['STEP2B_ERRORS']
        need(self.stage == 'STEP2B_ERRORS' and relative == 'M1/S2/axis/11',
             'D1A state is only projected for S2/axis/11 at STEP2B', 'F10', stage=self.stage, path=relative)
        self.read_metadata(relative, 'MANIFEST.json', purpose=purpose)
        raw = self._test_bytes(relative, 'truth.npz', purpose)
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            fields = z['state_fields'].tolist()
            events = [tuple(float.fromhex(x) for x in row) for row in z['event_hex'].tolist()]
            t = z['t'].copy()
            index = int(a2.rest_indices(events, {'t': t})[0])
            state = z['right'][index].copy()
            times = z['D1_times'].copy()
            levels = z['D1_truth_levels'].copy()
            variant_rows = {name: z[source[0]][index].copy() for name, source in TRUTH_VARIANT_SOURCE.items()}
            tight = {'T_tight': z['D1_tight_use'].copy(), 'JOINT': z['D1_tight_finest'].copy()}
        need(len(state) == len(fields) and 'p' in fields and all('w%d' % i in fields for i in range(7)),
             'D1 state row fields differ from state_fields', 'F4', fields=fields)
        p = float(state[fields.index('p')])
        w = np.array([state[fields.index('w%d' % i)] for i in range(7)], dtype=np.float64)
        params = m1_model.load_params(ROOT/'m1/params_d12hr_55C.json')
        decay = np.exp(-np.outer(times, np.asarray(params['lambda'], dtype=np.float64)))
        recomputed = p+decay @ (-params['g1']*np.asarray(params['D'], dtype=np.float64)*w)
        stored = np.asarray(levels[1], dtype=np.float64)
        need(recomputed.shape == stored.shape and np.array_equal(recomputed.view(np.uint64), stored.view(np.uint64)),
             'D1 truth level recomputation differs from D1_truth_levels[1] bitwise', 'F4',
             recomputed=[float(x).hex() for x in recomputed],
             stored=[float(x).hex() for x in stored])
        truth_variants = {}
        for name, (row_key, array_key, level_index) in TRUTH_VARIANT_SOURCE.items():
            row = variant_rows[name]
            need(len(row) == len(fields) and 'p' in fields and all('w%d' % i in fields for i in range(7)),
                 'D1 variant state row fields differ from state_fields', 'F4',
                 variant=name, row=row_key, fields=fields)
            vp = float(row[fields.index('p')])
            vw = np.array([row[fields.index('w%d' % i)] for i in range(7)], dtype=np.float64)
            want = np.asarray(levels[level_index] if level_index is not None else tight[name], dtype=np.float64)
            have = vp+decay @ (-params['g1']*np.asarray(params['D'], dtype=np.float64)*vw)
            need(have.shape == want.shape and np.array_equal(have.view(np.uint64), want.view(np.uint64)),
                 'D1 variant point values differ from the stored array bitwise', 'F4',
                 variant=name, row=row_key, array=array_key,
                 recomputed=[float(x).hex() for x in have],
                 stored=[float(x).hex() for x in want])
            need(want.shape == times.shape, 'D1 variant point array shape', 'F4', variant=name, array=array_key)
            truth_variants[name] = dict(p=vp, w=vw, level=want.copy())
        return dict(state=state, state_fields=fields, index=index, times=times,
                    truth_levels=levels, use_level=stored.copy(), p=p, w=w,
                    truth_variants=truth_variants)

    def d1a_levels(self, relative, *, purpose=None):
        """2B D1A projection for the other 12 S2-axis cards: D1_times and D1_truth_levels only."""
        purpose = purpose or STAGE_EXTRA_PURPOSE['STEP2B_ERRORS']
        need(self.stage == 'STEP2B_ERRORS' and relative.startswith('M1/S2/axis/'),
             'D1A levels are only projected for S2-axis cards at STEP2B', 'F10', stage=self.stage, path=relative)
        self.read_metadata(relative, 'MANIFEST.json', purpose=purpose)
        raw = self._test_bytes(relative, 'truth.npz', purpose)
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            return dict(times=z['D1_times'].copy(), truth_levels=z['D1_truth_levels'].copy())

    def truth_output(self, relative, family, *, purpose, variant='base'):
        need(self.stage in ('STEP2B_ERRORS', 'STEP2C_REPORT', 'STEP4_STABILITY', 'STEP6_GRU_DT'),
             'Output projection rejected at stage', 'F10')
        if self.stage == 'STEP4_STABILITY':
            # V2: 'base' ('left') is the base truth for the model-side variants at STEP4.
            need((variant == 'base' or variant in VARIANTS) and relative.startswith('M1/'),
                 'Invalid truth variant', 'F10')
        else:
            need(variant == 'base', 'Variant not admitted at base output stage', 'F10')
        need(family in ('M1/main', 'M1/S2/F0', 'M1/S2/Fx', 'M3/main')
             and (relative.startswith('M3/') == family.startswith('M3/')), 'Material/family mismatch', 'F10')
        if family == 'M1/main':
            need(relative.startswith(('M1/main/', 'M1/S1/')), 'Main family/path mismatch', 'F10')
        elif family.startswith('M1/S2/'):
            need(relative.startswith('M1/S2/axis/') or
                 (self.stage == 'STEP2C_REPORT' and relative.startswith('M1/main/axis_UT/')),
                 'S2 family/path mismatch', 'F10')
        with self._truth(relative, purpose) as z:
            if family.startswith('M1/'):
                key = 'left' if variant == 'base' else VARIANTS[variant]
                a = z[key]
                fields = z['state_fields'].tolist()
                need(len(fields) > 6 and fields[6] == 'eps_total' and a.ndim == 2 and a.shape[1] > 6,
                     'M1 output mapping mismatch', 'F3')
                t, y = z['t'].copy(), a[:, 6].copy()
            else:
                keys = self.catalog.normalization[family]['64']['paths'][0]['keys']
                t, y = z[keys['time']].copy(), z[keys['output']].copy()
            need(t.ndim == 1 and y.shape == t.shape and t.dtype == y.dtype == np.float64
                 and bool(np.all(np.isfinite(t))) and bool(np.all(np.isfinite(y)))
                 and bool(np.all(np.diff(t) > 0)), 'Output/time shape or value mismatch', 'F3')
            return dict(t=t, y=y)

    def read_training(self, relative, family, name, *, purpose=SMOKE_PURPOSE):
        need(not self.formal and not self._constructed and self.stage == 'SMOKE', 'Training read only in smoke', 'F10')
        relative_name(relative)
        relative_name(name)
        need(relative not in self.catalog.tests and relative in self.catalog.whitelist,
             'Training whitelist rejected before opening', 'F10')
        raw = self.training.read(relative, family, name, purpose)
        r = self.training.reads[-1]
        self.reads.append(dict(r, stage=self.stage))
        return raw

    def write_reads(self, path):
        ledger.write_new(path, self.reads)

    def summary(self):
        by = {}
        for r in self.reads:
            by[r['purpose']] = by.get(r['purpose'], 0)+1
        return dict(test_files=sum(r['role'] == 'test' for r in self.reads), by_purpose=by)
