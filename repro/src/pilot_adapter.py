"""Use the archived pilot inventory for the original V1 and V2 path rules."""
import re


def bind_inventory(asset, expected_sha256):
    from execution_stage1 import dataset_paths
    from execution_stage3.opening_v2 import paths

    def inventory():
        if dataset_paths.sha(asset) != expected_sha256:
            raise dataset_paths.GateFailure("Pilot inventory SHA256 mismatch")
        text = asset.read_text(encoding="utf-8")
        manifest_rows = re.findall(
            r'^\| \x60(pilot/[^\x60]+MANIFEST\.json)\x60 \| \x60([a-f0-9]{64})\x60', text, re.M
        )
        pattern = r'^\| \x60((?:train|val|id|axis)/[^\x60]+)\x60 \| ([0-9.]+) \| (\d+) \| [^|]+ \| (\d+) \| [^|]+ \| (\d+) \|'
        pilots = [
            dict(key=key, Q=float(q), LT=int(load)/100, UT=int(rest)/100, n=int(cycles))
            for key, q, load, rest, cycles in re.findall(pattern, text, re.M)
        ]
        if len(pilots) != 61:
            raise dataset_paths.GateFailure("Expected 61 pilot paths")
        return pilots, dict(path=asset.name, sha256=expected_sha256, manifests=dict(manifest_rows))

    dataset_paths.pilot_inventory = inventory
    paths.pilot_inventory = inventory
    return paths
