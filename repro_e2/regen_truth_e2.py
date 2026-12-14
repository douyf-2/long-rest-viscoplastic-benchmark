"""Regenerate the 40 Study 2 material-B test truths of U+ (8 skeletons x rests
50, 200, 500, 1000, 2000 s) with the locked Study 2 generator, check every full
truth.npz against the SHA256 recorded when the study ran (file, or array content
when a different Python 3.11 release writes the zip container differently), and write the compact
(t, eps_total) arrays used by score_e2.py. Paths run longest first."""
import argparse, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ASSETS, KEYS, SRC, content_sha256, read_json, require, sha256


def worker(key, out):
    import numpy as np
    from execution_stage4.study2_run.truth_path import generate_locked_path
    lock = read_json(ASSETS / 'UPLUS_ROWS.json')
    row = lock['rows'][key]
    card = SRC / 'm1' / 'params_d12hr_55C_GS1E-4.json'
    d = out / key.replace('/', '_')
    if d.exists():  # interrupted earlier attempt: keep it, start anew
        i = 1
        while d.with_name(f'{d.name}_stale{i}').exists():
            i += 1
        d.rename(d.with_name(f'{d.name}_stale{i}'))
    rec = generate_locked_path(row, card, d, geometry_sha256=lock['source_sha256'], code_sha256={})
    got = rec.get('files_sha256', {}).get('truth.npz')
    exp = read_json(ASSETS / 'TRUTH_SHA256.json')[key]
    # The file SHA256 also depends on the zip container written by Python's zipfile
    # (it changed within 3.11); the content SHA256 covers only the arrays.
    content = content_sha256(d / 'truth.npz') if got else None
    exp_c = read_json(ASSETS / 'TRUTH_CONTENT_SHA256.json')['content_sha256'][key]
    res = dict(key=key, status=rec['status'], truth_sha256=got, expected=exp, file_match=got == exp,
               content_sha256=content, content_match=content == exp_c,
               match=got == exp or content == exp_c,
               cpu_seconds=rec['cpu_seconds'], wall_seconds=rec['wall_seconds'])
    if rec['status'] == 'PASSED':
        with np.load(d / 'truth.npz', allow_pickle=False) as z:
            f = z['state_fields'].tolist()
            t, y = z['t'], z['left'][:, f.index('eps_total')]
        np.savez_compressed(out / f"{key.replace('/', '_')}.npz", t=t, eps_total=y)
    (out / f"{key.replace('/', '_')}_CHECK.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    return 0 if res['match'] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True,
                    help='output folder; must lie inside repro_e2/src (the generator writes paths relative to it)')
    ap.add_argument('--keys', nargs='+', choices=KEYS, help='default: all 40')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--_worker')
    a = ap.parse_args()
    out = a.out.resolve()
    require(out.is_relative_to(SRC) and out != SRC, '--out must be a folder inside repro_e2/src')
    if a._worker:
        return worker(a._worker, out)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(a.keys or KEYS)
    cost = read_json(ASSETS / 'TRUTH_CPU_SECONDS_reference.json')
    keys.sort(key=lambda k: -cost[k])
    todo = [k for k in keys if not (out / f"{k.replace('/', '_')}_CHECK.json").exists()]
    run = {}
    while todo or run:
        while todo and len(run) < a.workers:
            k = todo.pop(0)
            run[k] = subprocess.Popen([sys.executable, '-B', __file__, '--out', str(out), '--_worker', k])
        for k, p in list(run.items()):
            if p.poll() is not None:
                del run[k]
        time.sleep(2)
    checks = [read_json(out / f"{k.replace('/', '_')}_CHECK.json") for k in keys
              if (out / f"{k.replace('/', '_')}_CHECK.json").exists()]
    summary = dict(paths=len(keys), matched=sum(c['match'] for c in checks),
                   cpu_hours=sum(c['cpu_seconds'] for c in checks) / 3600,
                   failed=[c['key'] for c in checks if not c['match']])
    (out / 'TRUTH_SUMMARY.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0 if summary['matched'] == len(keys) else 1


if __name__ == '__main__':
    raise SystemExit(main())
