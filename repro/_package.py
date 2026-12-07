"""Paths, fingerprints, and process accounting shared by the package entry points."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PACKAGE = Path(__file__).resolve().parent
ASSETS = PACKAGE / "assets"
SRC = PACKAGE / "src"
REPO = PACKAGE.parent
PATH_IDS = ("09", "10", "11", "12")
NS = (4, 8, 16, 32, 64)
SEEDS = (20, 21, 22, 23, 24)
MODELS = ("D3", "RNO")
THREAD_KEYS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS", "OMP_THREAD_LIMIT",
)


def configure():
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload, *, mode="x"):
    with path.open(mode, encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def utc_stamp():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def prevent_forbidden_reads():
    """Fail closed if a vendored code path tries to access forbidden files."""
    repo = os.path.normcase(str(REPO))

    def audit(event, args):
        if event == "import" and args[0].split(".")[0] == "torch":
            raise RuntimeError("Torch is outside the reproduction runtime")
        if event not in {"open", "os.listdir", "os.scandir"} or not args:
            return
        target = args[0]
        if not isinstance(target, (str, bytes)):
            return
        target = os.path.normcase(os.path.abspath(os.fsdecode(target)))
        if not target.startswith(repo + os.sep):
            return
        parts = Path(target[len(repo) + 1:]).parts
        if (parts[0] == "data"
                or parts[:2] == ("pilot", "runs") and "data" in parts[2:]
                or parts[0] == "execution_stage4" and any(s.startswith("study2") for s in parts[1:])
                or parts[:2] == ("m1", "runs") and len(parts) >= 3 and "study2" in parts[2]):
            raise RuntimeError(f"Forbidden filesystem access: {target}")

    sys.addaudithook(audit)


def checked_asset(relative, expected):
    path = ASSETS / relative
    actual = sha256(path)
    require(actual == expected, f"{path}: SHA256 {actual} != {expected}")
    return path


def reader_manifest():
    manifest = read_json(PACKAGE / "MANIFEST.json")
    require(manifest["schema"] == "P4_REPRO_MANIFEST_V1", "Unknown package manifest schema")
    for row in manifest["files"]:
        if row["path"].startswith("src/"):
            require(sha256(PACKAGE / row["path"]) == row["sha256"],
                    f"Packaged source SHA256 mismatch: {row['path']}")
    return manifest


def bit_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def peak_memory_bytes():
    if os.name != "nt":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024

    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            *[(name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )],
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


class Measurement:
    def __init__(self):
        self.wall = time.perf_counter()
        self.cpu = time.process_time()

    def result(self):
        return dict(cpu_seconds=time.process_time() - self.cpu,
                    wall_seconds=time.perf_counter() - self.wall,
                    peak_memory_bytes=peak_memory_bytes())


def path_specs(binding):
    from pilot_adapter import bind_inventory

    source = binding["pilot_inventory"]
    path = checked_asset(source["file"], source["sha256"])
    module = bind_inventory(path, source["sha256"])
    all_specs, _, _ = module.test_specs()
    selected = {
        spec["key"].rsplit("/", 1)[-1]: spec
        for spec in all_specs
        if spec["material"] == "M1" and spec["key"] in {f"S2/axis/{i}" for i in PATH_IDS}
    }
    require(tuple(selected) == PATH_IDS, "Unexpected V2 U3 path registry")
    require([selected[i]["metadata"]["UT"] for i in PATH_IDS] == [20., 50., 200., 1000.],
            "Unexpected U3 rest durations")
    return selected
