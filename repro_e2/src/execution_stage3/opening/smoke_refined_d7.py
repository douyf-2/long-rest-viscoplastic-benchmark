"""D7 smoke, using only hash-checked whitelist training/validation paths."""
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
# D7 preflight: stdlib only, before any project package import. The package
# import below is the real entry route; an unlisted parent initializer must be
# refused before Python can execute it.
import ast
KERNEL_PATH = ROOT/'execution_stage3/opening/refined_kernels.py'
KERNEL_SHA256 = '90917b5b0259ad41d00e7f0508f5e57a9ac161fd9541340753149cf4959d1746'
_kernel_raw = KERNEL_PATH.read_bytes()
if hashlib.sha256(_kernel_raw).hexdigest() != KERNEL_SHA256:
    raise RuntimeError('D7 kernel SHA256 mismatch before import: '+str(KERNEL_PATH))
_kernel_tree = ast.parse(_kernel_raw.decode('utf-8'), filename=str(KERNEL_PATH))


def _d7_literal(name):
    for _node in _kernel_tree.body:
        if isinstance(_node, ast.Assign) and any(getattr(_t, 'id', None) == name for _t in _node.targets):
            return ast.literal_eval(_node.value)
    raise RuntimeError('D7 missing '+name+' in kernel source')


_d7_pinned = _d7_literal('PINNED')
_d7_entries = _d7_literal('ENTRY_FILES')
_d7_closure = next(_n for _n in _kernel_tree.body
                   if isinstance(_n, ast.FunctionDef) and _n.name == 'project_closure')
_d7_namespace = dict(ROOT=ROOT, ENTRY_FILES=_d7_entries, ast=ast)
exec(compile(ast.Module(body=[_d7_closure], type_ignores=[]), '<d7-preflight>', 'exec'), _d7_namespace)
_d7_actual = _d7_namespace['project_closure']()
for _d7_parent in ('execution_stage3/__init__.py', 'execution_stage3/opening/__init__.py'):
    if (ROOT/_d7_parent).is_file() and _d7_parent not in _d7_pinned:
        raise RuntimeError('D7 unlisted parent package initializer: '+_d7_parent)
if _d7_actual != set(_d7_pinned):
    raise RuntimeError('D7 project dependency closure changed: added='+
                       repr(sorted(_d7_actual-set(_d7_pinned)))+' removed='+
                       repr(sorted(set(_d7_pinned)-_d7_actual)))
for _d7_name, _d7_expected in _d7_pinned.items():
    if hashlib.sha256((ROOT/_d7_name).read_bytes()).hexdigest() != _d7_expected:
        raise RuntimeError('D7 pinned file changed: '+_d7_name)

sys.path.insert(0, str(ROOT))
from execution_stage3.opening import refined_kernels as d
from main_benchmark.learning_data import LearningInputs
from main_benchmark.b_calibration_data import TrainingInputs
from main_benchmark.b_checkpoint_verify import checkpoints
from execution_stage3.gru_dt.gru_dt import read_checkpoint
import numpy as np

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()



def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    out = ROOT/'m1'/'runs'/(stamp+'_D7_SMOKE')
    out.mkdir(exist_ok=False)
    files = ['OPENING_CARD_V1_DRAFT.md','m1/params_d12hr_55C.json',
             'execution_stage3/opening/refined_kernels.py',
             'execution_stage3/opening/build_refined_d7.py',
             'execution_stage3/opening/test_refined_d7.py',
             'execution_stage3/opening/smoke_refined_d7.py']
    meta = dict(command='python -B execution_stage3/opening/smoke_refined_d7.py',
                utc=datetime.now(timezone.utc).isoformat(), hashes={f:sha(ROOT/f) for f in files},
                opening_section0='11c30060d2dc9730ae806a121b56ef052ae59d2bf383c9ac3042acf94b6e6f13',
                opening_protocol='e9354628d123600b030c35b88a483b21d70a02b9bb36f30759436656222aea24',
                policy='train and validation whitelist only; no test path')
    (out/'RUN_META.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('RUN',out,flush=True)

    specs = [
     ('main','M1/main','RNO','m1/runs/20261031-061224-575372_FORMAL','M1_main_RNO_N04_seed00_c*',0),
     ('main','M1/main','e2','m1/runs/20261102-005121-349133_E2_FORMAL','M1_main_e2_N04_seed00_c*',0),
     ('S1','M1/main','RNO','S1_PHASE1_RETURN_20261103/20261103-071511-485516_S1_TRAIN_PHASE1','M1_main_RNO_S1_N04_seed10_c*',10),
     ('S1','M1/main','e2','S1_PHASE2_RETURN_20261106/20261104-202959-557642_S1_TRAIN_PHASE2','M1_main_e2_S1_N04_seed10_c*',10),
     ('F0','M1/S2/F0','RNO','m1/runs/20261031-061224-575372_FORMAL','M1_S2_F0_RNO_N04_seed20_c*',20),
     ('F0','M1/S2/F0','e2','F0_E2_FORMAL_RETURN_20261105/20261104-015136-142859_F0_E2_FORMAL','M1_S2_F0_e2_N04_seed20_c*',20),
     ('F0','M1/S2/F0','D3','m1/runs/20261104-140631-590757_D3_FORMAL','M1_S2_F0_D3_N04_seed20_c*',20),
     ('Fx','M1/S2/Fx','RNO','FX_GR_FORMAL_RETURN_20261107/20261106-115522-591186_FX_GR_FORMAL','M1_S2_Fx_RNO_N04_seed20_c*',20),
     ('Fx','M1/S2/Fx','e2',None,None,20),
     ('Fx','M1/S2/Fx','D3','m1/runs/20261104-140631-590757_D3_FORMAL','M1_S2_Fx_D3_N04_seed20_c*',20),
     ('M3','M3/main','RNO','m1/runs/20261031-061224-575372_FORMAL','M3_main_RNO_N04_seed00_c*',0),
    ]
    learn = LearningInputs()
    binputs = TrainingInputs()
    selected_b = {(r['family'],r['model']):r for r in checkpoints() if r['N'] == 4}
    paths = {}
    for family in ('M1/main','M1/S2/F0','M1/S2/Fx','M3/main'):
        for role, rows, purpose in (('train',learn.rows(family,4),'train'),
                                     ('validation',learn.validation_rows(family,'mc3'),'mc3')):
            candidates = [learn.load(family,r['relative_path'],purpose) for r in rows]
            paths[(family,role)] = min(candidates,key=lambda p:(p['duration'],p['relative']))

    def resultline(stream,row):
        stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        stream.flush()
        print(row['family'],row['model'],row['role'],row['status'],flush=True)

    def same(a,b):
        return (float(a[0]).hex()==float(b[0]).hex()
                and np.array_equal(a[1].view(np.uint64),b[1].view(np.uint64))
                and np.array_equal(a[2].view(np.uint64),b[2].view(np.uint64))
                and a[3]==b[3])

    def finite(result):
        return all(np.all(np.isfinite(x)) for x in result[:3])

    with (out/'RESULTS.jsonl').open('x',encoding='utf-8',newline='\n') as log:
        for label,family,model,folder,pattern,seed in specs:
            base=dict(family=label,model=model)
            try:
                if folder is None:
                    raise FileNotFoundError('Fx e2 final checkpoint not available in declared sources')
                hits=list((ROOT/folder).glob(pattern))
                if len(hits)!=1:
                    raise FileNotFoundError('Expected one formal task; got '+str(len(hits)))
                ck=read_checkpoint(hits[0],family=family,model=model,n=4,seed=seed)
                if ck['status']!='OK':
                    raise FileNotFoundError('Checkpoint not local: '+str(ck))
                theta=ck['theta']; norm=learn.norm(family,4)
            except Exception as exc:
                for role in ('train','validation'):
                    resultline(log,dict(base,role=role,status='NOT_RUN',reason=repr(exc)))
                continue
            for role in ('train','validation'):
                path=paths[(family,role)]
                row=dict(base,role=role,path=path['relative'],checkpoint=ck['path'],
                         checkpoint_sha256=ck['sha256'],N=4,seed=seed)
                try:
                    t0=time.time()
                    if model == 'D3':
                        old=d.original_d3.evaluate(theta,path,norm,False,None,True)
                        new=d.evaluate_d3(theta,path,norm,False,None,True)
                        variants={str(v):finite(d.evaluate_d3(theta,path,norm,False,None,True,step_cap=v))
                                  for v in (.025,.0125)}
                    else:
                        old=d.original_learning.evaluate(model,theta,path,norm,False,None,True)
                        new=d.evaluate_learning(model,theta,path,norm,False,None,True)
                        if model == 'RNO':
                            variants={'rno025':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,rno_cap=.025))}
                        else:
                            variants={'refine':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,load_scale=.5,rest_scale=.5)),
                                      'tight':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,root_tier='tight')),
                                      'joint':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,load_scale=.5,rest_scale=.5,root_tier='tight'))}
                    equal=same(old,new)
                    row.update(bitwise=equal,variants=variants,status='PASS' if equal and all(variants.values()) else 'FAIL',
                               seconds=time.time()-t0)
                except Exception as exc:
                    row.update(status='ERROR',reason=repr(exc),traceback=traceback.format_exc())
                resultline(log,row)
        for family,label,models in [('M1/main','main',('B1','B2','B3')),('M1/S2/F0','F0',('B2',)),('M1/S2/Fx','Fx',('B2',))]:
            for role in ('train','validation'):
                p=paths[(family,role)]
                try:
                    base=d.b_arrays(p['table'])
                    half=d.b_arrays(p['table'],True)
                    count=len(half[6])
                except Exception as exc:
                    for model in models:
                        resultline(log,dict(family=label,model=model,role=role,path=p['relative'],status='ERROR',
                                            reason=repr(exc),traceback=traceback.format_exc()))
                    continue
                for model in models:
                    row=dict(family=label,model=model,role=role,path=p['relative'],N=4,half_steps=count)
                    try:
                        if family=='M1/S2/Fx':
                            theta=binputs.starts(family,4,model)[0]
                            ckrow=dict(model=model,theta=theta,family=family,N=4)
                            row['parameter_source']='locked Fx LHS start 0; diagnostic, not calibrated checkpoint'
                        else:
                            ckrow=selected_b[(family,model)]; theta=ckrow['theta']
                            row['parameter_source']='B checkpoint SUMMARY'
                        budget=d.b_budget(ckrow,binputs,count,'ordinary')
                        ref=d.bn.simulate(model,theta,d.bn.prepare_path(p['table']),budget)
                        got=d.evaluate_b(model,theta,base,budget)
                        equal=all(np.array_equal(ref[k].view(np.uint64),got[k].view(np.uint64))
                                  for k in ('left','jacobian','root_audit')) and ref['steps']==got['steps']
                        variants={}
                        for name,arrays,tier in (('half',half,'ordinary'),('tight',base,'tight'),('joint',half,'tight')):
                            v=d.evaluate_b(model,theta,arrays,d.b_budget(ckrow,binputs,count,tier))
                            variants[name]=bool(np.isfinite(v['left']).all() and np.isfinite(v['jacobian']).all())
                        row.update(bitwise=equal,variants=variants,
                                   status='PASS' if equal and all(variants.values()) else 'FAIL')
                    except Exception as exc:
                        row.update(status='ERROR',reason=repr(exc),traceback=traceback.format_exc())
                    resultline(log,row)
    (out/'READS.json').write_text(json.dumps(learn.reads,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('DONE',out,flush=True)

if __name__ == '__main__':
    main()
