"""§0.5/1.4：纯证据 G4 与升级调度核心；不创建账本、不运行模型。

e_min 入选范围、真解复核和 override 目标复制自 V1 g4_final.py:149-198,319-365，
仅以 V2 的逐路径 E_use 替换旧 E1/Q7 常数线。驱动须持久化 State，重跑不可重置。
"""
from dataclasses import dataclass, asdict
import math
from .precision import path_gates, b_checkpoint_gate

MESSAGE = '当前方案不满足精度要求'
PRECISION = '精度不足'
ACCURACY_OVERRIDE_REASON = '测试路径 ACCURACY 门控量超 G（F7）'
E2_OVERRIDES = (
    {'prediction_id': 'P-Q1.2(a)'}, {'prediction_id': 'P-Q1.2(c)'},
    {'prediction_id': 't_fail', 'rows': {'model': 'e2'}},
    *({'prediction_id': x} for x in ('P-Q2.1', 'P-Q2.2/slow', 'P-Q2.2/fast', 'S-Q2.1-decay',
       'S2-D2/e2/U_plus', 'S2-D2/e2/saturation', 'S2-X3', 'S2-D1b/slow', 'S2-D1b/fast')))
B_OVERRIDES = (
    *({'prediction_id': x} for x in ('P-Q1.1', 'P-Q1.2(a)', 'P-Q1.2(b)', 'P-Q1.2(c)', 'P-Q1.3', 'P-Q1.4')),
    *({'prediction_id': 't_fail', 'rows': {'model': x}} for x in ('B1', 'B2', 'B3')),
    {'prediction_id': 'S2-D1a'})
DECISION_MODELS = {'main': ('GRU', 'window', 'RNO', 'e2', 'B1', 'B2', 'B3'),
                   'S1': ('GRU', 'RNO', 'e2'), 'F0': ('GRU', 'RNO', 'e2', 'D3'),
                   'Fx': ('GRU', 'RNO', 'e2', 'D3')}


def enters_decision(r):
    if r['model'] not in DECISION_MODELS.get(r['family'], ()):
        return False
    if r['family'] == 'main':
        return r['axis'] == 'ID' or (r['axis'] == 'UT' and r['value'] in (5, 10, 20, 50, 200, 1000))
    if r['family'] == 'S1':
        return r['axis'] == 'S1'
    return r['axis'] == 'S2axis' and r['value'] in ((20, 50, 200, 1000) if r['model'] == 'D3' else (5, 20, 50, 200, 1000))


def e_min_of(errors, supp=()):
    values = [r['e'] for r in errors if enters_decision(r) and r.get('status', 'OK') == 'OK'
              and isinstance(r.get('e'), (int, float)) and math.isfinite(r['e'])]
    values += [r[k] for r in supp for k in ('e_L_D', 'e_L_Dp', 'e_C_D', 'e_C_Dp')
               if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
    if not values or any(x < 0 for x in values):
        raise ValueError('e_min 证据无效/为空')
    return min(values)


@dataclass
class State:
    e2_used: bool = False
    b_used: bool = False

    @property
    def e2_k(self):
        return 7 if self.e2_used else 6

    @property
    def b_r(self):
        return 3 if self.b_used else 2

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, row):
        if set(row) != {'e2_used', 'b_used'} or not all(type(v) is bool for v in row.values()):
            raise ValueError('升级额度记录无效')
        return cls(**row)


def variants(state):
    k, r = state.e2_k, state.b_r
    return {
        'base': dict(e2_k=k, b_r=r),
        'M_e2refine': dict(e2_k=k+1),
        'M_e2tight': dict(e2_k=k, root_tier='tight'),
        'M_bhalf': dict(b_r=r+1),
        'M_btight': dict(b_r=r, root_tier='tight'),
        'JOINT': dict(e2_k=k+1, b_r=r+1, root_tier='tight', truth='tight_L3', rno_cap=.025, d3_cap=.0125),
        'M_rno025': dict(rno_cap=.025), 'M_d3_025': dict(d3_cap=.025),
        'M_d3_0125': dict(d3_cap=.0125), 'T_L3': dict(truth='left_L3'),
        'T_tight': dict(truth='tight_left_L2')}


DOWNSTREAM = ('STEP2B_ERRORS/*', 'STEP2C_REPORT/*', 'STEP3_DECIDE/*',
              'STEP4_STABILITY/STABILITY.json', 'STEP4_STABILITY/FINAL.json',
              'STEP4_STABILITY/VARIANT_ERRORS_*.json', 'STEP4_STABILITY/D1A_VARIANTS.json',
              'STEP5_G4/*', 'STEP6_GRU_DT/*', 'STEP6_GRU_DT_TAU_D/*', 'STEP6_M3_DT/*',
              'STEP6_TAU_INV/*', 'STEP6_G4_RECHECK/*', 'STEP7_FIGURES/*')
INVALIDATED = {
    'e2': ('STEP0/e2_prefix_states', 'STEP0_SPECTRA/e2 (main,S1,F0,Fx)',
           'STEP0_GRU_DT_TAU/e2_tau_D', 'STEP0_TAU_INV_TABLE/e2_tau_D',
           'STEP0_VARIANT_SPECTRA/e2 (含 S1,S2 正式谱)', 'STEP2A_FORWARD/e2',
           'STEP4_STABILITY/e2_all_variants', 'STEP4_STABILITY/JOINT')+DOWNSTREAM,
    'B': ('STEP2A_FORWARD/B', 'STEP4_STABILITY/B_all_variants',
          'STEP4_STABILITY/JOINT', 'B_CHECKPOINTS/*')+DOWNSTREAM}


def evaluate(evidence, state, *, stage='STEP5_G4'):
    if stage not in ('STEP5_G4', 'STEP6_G4_RECHECK'):
        raise ValueError('G4 仅在第 5 步/6e 复核')
    if evidence['levels'] != dict(e2_k=state.e2_k, b_r=state.b_r):
        raise ValueError('证据不是当前使用级；旧产物失效')
    if stage == 'STEP6_G4_RECHECK' and not evidence.get('supp'):
        raise ValueError('6e 缺 SUPP_GRU_DT e_L/e_C')
    e_min = e_min_of(evidence['errors'], evidence.get('supp', ()))
    G = min(1e-4, .01*e_min)
    e2 = path_gates(evidence['e2'], G)
    # 进入误差判定的每条 e2 路径均须有独立精度门，不以全局最大差替代逐路径求阶。
    needed = {r['path'] for r in evidence['errors'] if enters_decision(r) and r['model'] == 'e2'}
    if not needed or {r['path'] for r in e2} != needed:
        raise ValueError('e2 精度证据未覆盖全部进入判定的路径')
    b = b_checkpoint_gate(evidence['b_groups'], G)
    decision = [r for r in evidence['accuracy'] if r['in_decision']]
    over = [r for r in decision if r['E_use'] is not None and r['E_use'] > G]
    stop = []
    for r in decision:
        if not r['passed'] and r not in over:
            stop.append(dict(kind='accuracy_passed_false', path=r['relative_path']))
        if r.get('own_gate_failed') or r.get('y0_sensitivity_failed'):
            stop.append(dict(kind='own_gate_passed_false', path=r['relative_path']))
        if r.get('eps_difference', 0.) > .01*G:
            stop.append(dict(kind='ordinary_tight_difference_over_.01G', path=r['relative_path']))
    fail_e2, fail_b = not all(r['passed'] for r in e2), not b['passed']
    overrides = []
    if fail_e2:
        overrides += [dict(x, final=PRECISION, reason='V2 e2 使用级精度门未通过') for x in E2_OVERRIDES]
    if fail_b:
        overrides += [dict(x, final=PRECISION, reason='B 检查点 E_use 超 G（修订 OPENING_CARD A6）') for x in B_OVERRIDES]
    overrides += [dict(prediction_id=p, final=PRECISION, reason=ACCURACY_OVERRIDE_REASON)
                  for p in sorted({p for r in over for p in r['predictions']})]
    return dict(stage=stage, e_min=e_min, G=G, levels=evidence['levels'],
                e2_gates=e2, B_checkpoint_E_use=b['E_use'], b_checkpoint_gates=b,
                e2_failed=fail_e2, b_failed=fail_b, q7_needed=True,
                q7_passed=not fail_e2, e2_refine_max=max(r['E_use'] for r in e2),
                accuracy_over_G=over, accuracy_message=MESSAGE if over else None,
                b_checkpoint_message=MESSAGE if fail_b else None,
                precision_overrides=overrides, stop_to_author=stop,
                status='STOP_AUTHOR' if stop else 'TRIGGERED' if overrides else 'PASS')


def upgrade_plan(outcome, state):
    models = [m for m, failed, used in (('e2', outcome['e2_failed'], state.e2_used),
                                        ('B', outcome['b_failed'], state.b_used)) if failed and not used]
    plans = []
    for i, model in enumerate(models):
        plans.append(dict(model=model, stage='STEP_V2_ESCALATE_'+('E2' if model == 'e2' else 'B'),
                          invalidated=INVALIDATED[model], phase='upgrade', run_joint=False))
    return plans


def recheck(evidence, state, rebuild, *, stage='STEP5_G4'):
    """rebuild(plan, state) -> 全套当前级证据。

    rebuild 必须在升级阶段内重算、保留旧目录，并返回 complete=True；
    phase='upgrade' 先重算使用级误差和三道门证据，暂缓 JOINT 及依赖它的报告。
    所有升级/全门复核稳定后，以 phase='finalize' 在最后升级阶段内仅计算一次
    JOINT 并完成稳定性/下游产物。此阶段不得改变使用级误差或精度门证据。
    complete=False 且 over_budget=True 则额度已消费、该模型记精度不足。
    state 原地消费额度，调用者须同账本持久化；不允许按阶段新建额度。
    """
    history, plans_run, exhausted = [], [], set()

    def incomplete(plan, outcome):
        exhausted.add(plan['model'])
        targets = E2_OVERRIDES if plan['model'] == 'e2' else B_OVERRIDES
        final = dict(outcome, status='TRIGGERED', upgrade_incomplete=True,
                     precision_overrides=outcome['precision_overrides']+
                     [dict(x, final=PRECISION, reason='V2 升级超预算未完成') for x in targets])
        return dict(outcome=final, state=state.to_dict(), history=history, upgrades=plans_run,
                    incomplete_models=sorted(exhausted))

    while True:
        outcome = evaluate(evidence, state, stage=stage)
        history.append(outcome)
        if outcome['stop_to_author']:
            return dict(outcome=outcome, state=state.to_dict(), history=history, upgrades=plans_run)
        plans = upgrade_plan(outcome, state)
        if not plans:
            if plans_run:
                final_plan = dict(plans_run[-1], phase='finalize', run_joint=True, variants=variants(state))
                final = rebuild(final_plan, state)
                if not final.get('complete'):
                    if not final.get('over_budget'):
                        raise ValueError('升级 JOINT/下游重算未完成，且无超预算记录')
                    return incomplete(final_plan, outcome)
                if 'evidence' in final and evaluate(final['evidence'], state, stage=stage) != outcome:
                    raise ValueError('JOINT 完成阶段改变使用级精度证据；拒绝再次选择升级或重复 JOINT')
            return dict(outcome=outcome, state=state.to_dict(), history=history, upgrades=plans_run)
        for plan in plans:
            # 实际进入该模型升级时才消费额度；另一升级尚未派发时不浪费它的额度。
            if plan['model'] == 'e2': state.e2_used = True
            else: state.b_used = True
            plan = dict(plan, variants=variants(state))
            plans_run.append(plan)
            result = rebuild(plan, state)
            if not result.get('complete'):
                if not result.get('over_budget'):
                    raise ValueError('升级未完成，且无超预算记录；不得使用失效产物')
                return incomplete(plan, outcome)
            evidence = result['evidence']
        # 不复用旧 e_min/G：重新求三道门；新 G 可能使另一个已升级模型失败。
