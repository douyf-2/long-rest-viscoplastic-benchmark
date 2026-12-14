"""V2 几何、归一化、前缀谱及模型变体适配；判定/误差公式照用 V1。

派发与使用级无关的模型/谱仍调用原函数。e2/B 的唯一数值替换为 kernels.py。
"""
import math
import threading
import numpy as np
from . import control, kernels, references


def identity(row):
    return '%s/%s/%s/%s' % (row['family'], row['N'], row['seed'], row['relative_path'])


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def verified_reuse(coarse, recomputed):
    if not same(coarse, recomputed):
        raise ValueError('同代码同级输出逐位不一致；拒绝复用')
    return np.asarray(coarse).copy()


class LevelTables:
    """V1 A5 的逐路径表缓存，key 中的 bool 换为 V2 的实际 r。"""
    def __init__(self):
        self.tables, self.lock = {}, threading.Lock()

    def provider(self, relative):
        def get(table, r):
            key = relative, r
            with self.lock:
                if key not in self.tables: self.tables[key] = kernels.b_flat(table, r)
                return self.tables[key]
        return get


class Runtime:
    def __init__(self, specs, state, gate):
        self.specs, self.state, self.gate = specs, state, gate
        self.outputs = {}
        self.f = references.load('execution_stage3/opening/test_forward.py')
        self.s = references.load('execution_stage3/opening/spectra.py')
        self.e = references.load('execution_stage3/opening/test_errors.py')
        self.t = references.load('execution_stage3/opening/tstar_masks.py')
        self.st = references.load('execution_stage3/opening/stability.py')
        self.g4 = references.load('execution_stage3/opening/g4_final.py')
        self.ms = references.clone(self.s.MS)
        self.gd = references.clone(self.f.GD)
        self.gd.registry = lambda: specs
        for module in (self.f, self.s, self.st): module.GD = self.gd
        self.f.MS = self.s.MS = self.ms
        self.e.load_d3 = lambda: self.f
        self.st.d3, self.st.d4, self.st.d6 = self.f, self.e, self.t
        self.original_kernel = self.f.run_kernel
        self.f.run_kernel = self.run_kernel
        self.f.kernel_options = self.options
        self.s.replay_e2_states = self.replay_e2
        self.s.unit_spectrum = self.spectrum
        self.s.MS = self.ms
        # B 前缀 D1A 必须与当前级前向共用同一平铺表与根预算。
        self.f.d1a_state_row = self.d1a_state_row
        self.f.HOLD_PREFIXES = {name: specs['M3/main/'+name+'/00']['phases'][1][1]
                               for name in ('H_el', 'H_pl')}
        self.st.B_TABLES = LevelTables()
        # runner 内部创建的 gate 必须指向当前物理阶段（升级时不计回原步骤）。
        for module in (self.f, self.s):
            module.CostGate = lambda *a, **kw: self.gate
        self.s.write_manifest = self.manifest_spectra
        self.f.write_manifest = self.manifest_forward

    def options(self, model, variant):
        mapping = control.variants(self.state)
        if variant not in mapping: raise ValueError('未知 V2 变体')
        opt = mapping[variant]
        if model == 'e2':
            if variant not in ('base', 'M_e2refine', 'M_e2tight', 'JOINT'):
                raise ValueError('e2 变体不适用')
            return dict(e2_k=opt.get('e2_k', self.state.e2_k), root_tier=opt.get('root_tier', 'ordinary'))
        if model in self.f.B_MODELS:
            if variant not in ('base', 'M_bhalf', 'M_btight', 'JOINT'):
                raise ValueError('B 变体不适用')
            # half 字段是 V1 D1A/cache 的参数位；V2 以实际整数级数替换。
            return dict(half=opt.get('b_r', self.state.b_r), tier=opt.get('root_tier', 'ordinary'))
        if model == 'RNO': return dict(rno_cap=opt.get('rno_cap', .05))
        if model == 'D3': return dict(step_cap=opt.get('d3_cap', .05))
        return {}

    def b_budget(self, cell, card, arrays, tier, inputs, r=None):
        row = dict(family=self.f.FAMILY_DATA[cell['family']], model=cell['model'], N=cell['N'], theta=cell['theta'])
        # 沿用 V1 的 finest-step 上界（r<=2 逐位不变）。作者 2026-11-15 决定（方案 1）：r>=3 时根调用上限
        # 乘 2**(r-2)。作者 2026-11-16 决定（方案 1）：τ 按原公式随放大后的上限计算，同协议 1.3 的 e2。
        count = math.ceil(card['duration']/self.f.FINEST_STEP)+8*card['nodes']
        if r is not None and r > 2: count *= 2**(r-2)
        return kernels.d.b_budget(row, self.f._Rms(inputs), count, tier)

    def run_kernel(self, cell, card, variant, modules, inputs, tables=None):
        model = cell['model']; opt = self.options(model, variant)
        key = self.output_key(cell, card, opt)
        if model == 'e2' or model in self.f.B_MODELS:
            if key in self.outputs: return self.outputs[key].copy()
        if model == 'e2':
            y = kernels.e2_level(cell['theta'], card, cell['norm'], **dict(k=opt['e2_k'], root_tier=opt['root_tier']))[0]
            self.outputs[key] = y.copy()
            return y
        if model in self.f.B_MODELS:
            arrays = kernels.b_flat(card['table'], opt['half']) if tables is None else tables(card['table'], opt['half'])
            budget = self.b_budget(cell, card, arrays, opt['tier'], inputs, opt['half'])
            result = kernels.d.evaluate_b(model, cell['theta'], arrays, budget)
            if result['root_audit'][:, :6].sum() > budget.upper: raise ValueError('B 根调用预算超限')
            self.outputs[key] = result['left'].copy()
            return result['left']
        return self.original_kernel(cell, card, variant, modules, inputs, tables)

    @staticmethod
    def output_key(cell, card, options):
        return (cell['family'], cell['model'], cell['N'], cell['seed'], card['relative'],
                tuple(sorted(options.items())))

    def remember(self, cell, card, options, y):
        key = self.output_key(cell, card, options)
        if key in self.outputs: verified_reuse(self.outputs[key], y)
        self.outputs[key] = np.asarray(y).copy()

    def e2_output(self, cell, card, k):
        options = dict(e2_k=k, root_tier='ordinary')
        key = self.output_key(cell, card, options)
        if key not in self.outputs:
            self.outputs[key] = kernels.e2_level(cell['theta'], card, cell['norm'], k)[0]
        return self.outputs[key].copy()

    def replay_e2(self, theta, path, norm, target, options):
        full = dict(path, duration=float(path['t'][-1]), nodes=len(path['t']), target=target)
        _, rec = kernels.e2_level(theta, full, norm, options['e2_k'], root_tier=options['root_tier'])
        return rec['states'], rec

    def spectrum(self, model, theta, norm, table, rule, variant):
        options = self.options(model, variant)
        # V1 MS.e2_rest_state 明确施加卸载事件，返回 rest 的右侧状态；仍用此函数。
        with self.s.replay_kernels(options):
            return self.ms.unit_spectrum(model, theta, norm, table, rule, dts=self.ms.gru_dts_with_dt_max())

    def d1a_state_row(self, family, n, specs, inputs, variant='base'):
        card = self.f.card_input(specs['M1/S2/axis/11'])
        cell = self.f.load_cell(family, 'B2', n, None, inputs)
        self.f.need(cell['status'] == 'OK', 'D1A 缺 B2 检查点', 'F3')
        opt = self.options('B2', variant)
        arrays = kernels.b_flat(card['table'], opt['half'])
        budget = self.b_budget(cell, card, arrays, opt['tier'], inputs, opt['half'])
        readout = self.f.d1a_state.readout(cell['theta'], arrays, budget)
        return dict(family=family, model='B2', N=n, seed=None, path_key='S2/axis/11', variant=variant,
                    index=readout['index'], p=readout['p'], A=list(readout['A']), a=list(readout['a']),
                    state=list(readout['w']), state_fields=['w%d'%i for i in range(7)], theta=cell['theta'].copy())

    def manifest_forward(self, out, stage, mode, outputs):
        self.f.G3.dump_new(out/'MANIFEST.json', dict(schema='OPENING_RUN_MANIFEST_V2', stage=stage,
                         mode=mode, levels=control.variants(self.state)['base'], outputs=outputs))

    def manifest_spectra(self, out, stage, mode, outputs):
        return self.manifest_forward(out, stage, mode, outputs)
