"""Read-side interfaces for the separately implemented A6 card entry and manifest."""
import json
from pathlib import Path
from typing import Iterable, Protocol

from execution_stage4.study2_run.common import ROOT, digest, seals


class TruthGenerator(Protocol):
    def __call__(self, row: dict, output_dir: Path, *, parameter_card: Path,
                 geometry_sha256: str, code_sha256: dict[str, str]) -> dict:
        """Use the parameterized A6 entry and return the per-path terminal manifest."""
        ...


class TrainingManifestWriter(Protocol):
    def __call__(self, output: Path, *, parameter_card: Path, geometry_lock: Path,
                 path_manifests: Iterable[dict]) -> str:
        """Write the agreed training inventory and return its SHA256."""
        ...


def locked_paths(geometry_lock: Path, group: str):
    """Supply verified geometry and arguments at the future A6 call site."""
    if group not in ('cardA', 'cardB', 'cardB_train'):
        raise ValueError('未知的几何锁组')
    lock = json.loads(geometry_lock.read_bytes())
    if lock['schema'] != 'study2_geometry_v1' or lock['protocol_sections'] != seals():
        raise ValueError('研究二几何锁来源不符')
    card = ROOT / lock['cards']['A' if group == 'cardA' else 'B']['path']
    from execution_stage4.study2_run.common import file_sha
    expected_card = lock['cards']['A' if group == 'cardA' else 'B']['sha256']
    if file_sha(card) != expected_card:
        raise ValueError('参数卡与几何锁不符')
    for row in lock['paths']:
        if row['group'] == group:
            if (digest(row['spec']) != row['spec_sha256']
                    or digest(row['events']) != row['event_sha256']):
                raise ValueError('路径规格或事件表哈希不符')
            yield row, card, ROOT / 'data/study2' / group / row['spec']['key']


def generate_truth(row, output_dir, *, parameter_card, geometry_sha256, code_sha256):
    from execution_stage4.study2_run.truth_path import generate_locked_path

    return generate_locked_path(row, parameter_card, output_dir,
                                geometry_sha256=geometry_sha256, code_sha256=code_sha256)


def write_training_manifest(output, *, parameter_card, geometry_lock, path_manifests):
    from execution_stage4.study2_run.dataset import write_training_manifest as write

    return write(output, parameter_card=parameter_card, geometry_lock=geometry_lock,
                 path_manifests=path_manifests)
