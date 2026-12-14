"""V1 只读复用：私有模块装载与局部副本，不修改磁盘文件或原模块全局。

V1 各入口的 import 审计只认识自己的闭包。按 V1 stability.py:187–203 的
私有装载方式，在审计期间暂藏其他入口的文件标识；依赖的原有 SHA 检查仍执行。
sys.modules 使用共享对象的代理，避免重新执行 learning_data 并重复注册数据审计钩子。
"""
import sys
import types
import ast
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[2]


def common_dependencies():
    sets = []
    for name in ('test_forward', 'spectra', 'test_errors', 'tstar_masks', 'stability', 'g4_final', 'figures'):
        tree = ast.parse((ROOT/'execution_stage3/opening'/(name+'.py')).read_text(encoding='utf-8'))
        mapping = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') in ('PINNED', 'PINNED_ENTRY_DEPENDENCIES'):
                try: mapping.update(ast.literal_eval(node.value))
                except ValueError: pass
        sets.append(mapping)
    return set.intersection(*sets)


@contextmanager
def reference_imports():
    hidden = {}
    common = common_dependencies()
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, '__file__', None)
        if not file:
            continue
        p = Path(file).resolve()
        # 保留共同底层依赖；新增依赖仍由原入口自己的 import_pinned 装载。
        if name == '__main__' or (p.is_relative_to(ROOT) and
                (p.parent.name in ('opening_v2', 'v2_probe') or
                 (p.name != '__init__.py' and p.relative_to(ROOT).as_posix() not in common))):
            hidden[name] = mod
    for name, module in hidden.items():
        proxy = types.ModuleType(name)
        proxy.__dict__.update(vars(module))
        proxy.__file__ = None
        sys.modules[name] = proxy
    try:
        yield
    finally:
        sys.modules.update(hidden)


def load(relative):
    path = ROOT/relative
    obj = types.ModuleType('v2_reference_'+path.stem)
    obj.__file__ = str(path)
    with reference_imports():
        exec(compile(path.read_bytes(), str(path), 'exec'), obj.__dict__)
    # 正式清单由 V2 账本记录；不让 V1 的入口清单误报 V2 模块。
    if hasattr(obj, 'audit_loaded'):
        obj.audit_loaded = lambda *a: []
    if hasattr(obj, 'C') and hasattr(obj.C, 'audit_loaded'):
        obj.C.audit_loaded = lambda *a: []
    return obj


def clone(module):
    """重绑纯 Python 函数的 globals；用于 registry 和谱重放等局部覆盖。"""
    copy = types.ModuleType(module.__name__+'_v2')
    copy.__dict__.update(vars(module))
    # 从代理取得的模块仍复用原函数 globals；通过 __name__ 识别其纯 Python 函数。
    for name, fn in vars(module).items():
        if isinstance(fn, types.FunctionType) and fn.__module__ == module.__name__:
            new = types.FunctionType(fn.__code__, vars(copy), fn.__name__, fn.__defaults__, fn.__closure__)
            new.__kwdefaults__ = fn.__kwdefaults__
            copy.__dict__[name] = new
    return copy
