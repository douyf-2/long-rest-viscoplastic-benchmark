"""V2 真解生成入口（目标 data/main_V2）。

正式调度复用 V1 A6 main/worker（独立模块实例，不改 V1 全局），仅替换
路径计划、入口/代码来源以及 M3 后验门。V1 的失败保留和续跑规则照用。
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from execution_stage3.opening_v2.paths import test_specs, summary, accept_m3_hold


def engine():
    original = ROOT/'generate_datasets.py'
    spec = importlib.util.spec_from_file_location('_v2_truth_engine', original)
    g = importlib.util.module_from_spec(spec)
    # V1 记录/子进程命令原为 -B；仅在独立内存副本加入隔离标志 -I。
    # 来源文件不改写；数值函数和失败/续跑逻辑不改。
    source = original.read_text(encoding='utf-8')
    source = source.replace("[sys.executable, '-B'", "[sys.executable, '-I', '-B'")
    source = source.replace("[sys.executable,'-B'", "[sys.executable,'-I','-B'")
    exec(compile(source, str(original), 'exec'), g.__dict__)
    # V1 check_seals 只认 V1 的协议节标题；README 新增的开测 V2 封存行用 '## 1. 协议节'。
    # 在独立副本中把该标题加入允许集合，其余核对（整行唯一界标、字节数、SHA）不变。
    seals_src = (ROOT/'execution_stage1/check_seals.py').read_text(encoding='utf-8')
    old = "start in ('## 1. 协议正文', '## 1. 协议节：数据、算法与输出')"
    if seals_src.count(old) != 1:
        raise RuntimeError('check_seals 标题集合位置变化')
    seals = {'__name__': '_v2_check_seals', '__file__': str(ROOT/'execution_stage1/check_seals.py')}
    exec(compile(seals_src.replace(old, old[:-1]+", '## 1. 协议节')"),
                 str(ROOT/'execution_stage1/check_seals.py'), 'exec'), seals)
    g.verify = seals['verify']
    original_dependencies, original_m3 = g.dependencies, g.m3_truth
    # V1 main 在子进程中用 __file__ 启动；改指本新入口，避免退回 V1 生成器。
    g.__file__ = __file__

    def dependencies():
        dep = original_dependencies()
        for p in (ROOT/'generate_datasets.py', Path(__file__), Path(__file__).with_name('paths.py')):
            dep['code_sha256'][p.relative_to(ROOT).as_posix()] = g.sha(p)
        dep['opening_v2_protocol'] = {
            'section0': '664a3c61e3a8ba41d3754a09bf45b3560952c82f59422df94ae86fa54f030763',
            'protocol': '79a4e9d66c4960e24776d4379c37f2e86cb9c89fcfd91d26f6511409518d2b1f'}
        return dep

    def m3_truth(s, path, gate):
        result = original_m3(s, path, gate)
        if 'prefix' in s['metadata']:
            import csv
            with (path/'INTERVALS.csv').open(encoding='utf-8-sig') as stream:
                intervals = list(csv.DictReader(stream))
            # 每一级均验；V1 payload 同时保存 t_Li/epl_Li，增量由塑性乘子
            # INTERVALS（使用级）以及逐级 epl 差检验，加载为单调正应变。
            with g.np.load(path/'truth.npz', allow_pickle=False) as z:
                for i in range(3):
                    t, ep = z[f't_L{i}'], z[f'epl_L{i}']
                    accept_m3_hold(s['metadata']['prefix'], t, ep, g.np.diff(ep))
                accept_m3_hold(s['metadata']['prefix'], z['input_t'], z['epl'],
                               [float(r['dgamma']) for r in intervals])
        return result

    g.dependencies, g.m3_truth, g.plan = dependencies, m3_truth, lambda dep, gate=1e-4: plan(dep, gate, g)
    return g


def plan(dep=None, gate=1e-4, g=None):
    if g is None:
        g = engine()
    specs, audit, draws = test_specs()
    for s in specs:
        if s['material'] == 'M1':
            ev = g.event_table(s['phases'])
            s['y0_designated_starts'] = g.designated_starts(s, ev, g.output_table(ev, s['phases']))
    files = [s['material']+'/'+s['key']+'/'+f for s in specs for f in g.planned_files(s)]+g.TOP_FILES
    result = dict(specs=specs, audit=audit, pilot_source=draws['pilot_source'], draws=draws,
        counts={m: sum(s['material'] == m for s in specs) for m in ('M1', 'M3')},
        physical_paths=len(specs), planned_files=files, planned_file_count=len(files),
        pilot_full_duplicates=0, pilot_prefix_overlap=sum(r['pilot_prefix_overlap'] for r in audit),
        S3='复用 V2 S2-axis；训练/验证不重生成', target='data/main_V2',
        summary=summary(specs, audit, draws), dependencies=dep or {},
        scheduler=g.SCHEDULER, change_reason=g.CHANGE_REASON)
    if dep is not None:
        result.update(g.a6_records(dep, specs))
    return result


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    # dry-run 不调用 V1 resume_inventory，连 data 路径的 exists/stat 也不需要。
    if '--dry-run' in sys.argv or len(sys.argv) == 1:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--dry-run', action='store_true')
        parser.add_argument('--plan-json', type=Path)
        args = parser.parse_args()
        registry = plan()
        print(json.dumps(registry['summary'], ensure_ascii=False, indent=2))
        print('目标 data/main_V2；计划模式，未生成、未读取真解')
        if args.plan_json:
            if args.plan_json.resolve().is_relative_to(ROOT/'data'):
                raise ValueError('计划模式输出不得写入 data 目录')
            args.plan_json.write_text(json.dumps(registry, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        return 0
    # 正式生成分支：生成目标固定，训练/验证不重生成。
    if '--_worker-job' not in sys.argv:
        if '--generate' not in sys.argv:
            raise ValueError('正式生成须显式 --generate')
        sys.argv.remove('--generate')
        if '--out' in sys.argv or any(x.startswith('--out=') for x in sys.argv):
            raise ValueError('V2 正式输出固定 data/main_V2')
        sys.argv += ['--out', str(ROOT/'data/main_V2')]
    return engine().main()


if __name__ == '__main__':
    raise SystemExit(main())
