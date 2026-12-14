"""D7 supplementary diagnostic: missing checkpoint fixtures and Fx B checkpoint."""
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode = True
ROOT=Path(__file__).resolve().parents[2]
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

sys.path.insert(0,str(ROOT))
from execution_stage3.opening import refined_kernels as d
from main_benchmark.learning_data import LearningInputs
from main_benchmark.b_calibration_data import TrainingInputs
from main_benchmark.b_checkpoint_verify import checkpoints
from main_benchmark.b_calibrate import decode
import numpy as np

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    out=ROOT/'m1/runs'/(stamp+'_D7_EXTRA_SMOKE')
    out.mkdir(exist_ok=False)
    fxsrc=ROOT/'m1/runs/20261031-050055-523150_B_CALIBRATION_FAILED/SUMMARY.json'
    meta=dict(command='python -B execution_stage3/opening/smoke_extra_d7.py',
              utc=datetime.now(timezone.utc).isoformat(),
              hashes={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'OPENING_CARD_V1_DRAFT.md',
                  ROOT/'m1/params_d12hr_55C.json',ROOT/'execution_stage3/opening/refined_kernels.py',
                  ROOT/'execution_stage3/opening/smoke_extra_d7.py',fxsrc]},
              opening_section0='11c30060d2dc9730ae806a121b56ef052ae59d2bf383c9ac3042acf94b6e6f13',
              opening_protocol='e9354628d123600b030c35b88a483b21d70a02b9bb36f30759436656222aea24')
    (out/'RUN_META.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print('RUN',out,flush=True)
    learn=LearningInputs(); bi=TrainingInputs()
    selected={(r['family'],r['model']):r for r in checkpoints() if r['N']==4}
    fx=decode(json.loads(fxsrc.read_bytes()))['groups'][str(('M1/S2/Fx','B2',4))]
    fxrow=dict(family='M1/S2/Fx',model='B2',N=4,
               theta=np.asarray(fx['best']['theta'],dtype=np.float64))
    selected[('M1/S2/Fx','B2')]=fxrow
    pathids={
     'M1/main':('M1/main/train/03','M1/main/validation/01'),
     'M1/S2/F0':('M1/S2/F0/train/03','M1/S2/F0/validation/06'),
     'M1/S2/Fx':('M1/S2/Fx/train/00','M1/S2/Fx/validation/04')}
    paths={(f,role):learn.load(f,p,'train' if role=='train' else 'mc3')
           for f,ids in pathids.items() for role,p in zip(('train','validation'),ids)}

    def same(a,b):
        return (float(a[0]).hex()==float(b[0]).hex()
                and np.array_equal(a[1].view(np.uint64),b[1].view(np.uint64))
                and np.array_equal(a[2].view(np.uint64),b[2].view(np.uint64)) and a[3]==b[3])
    def finite(x):
        return all(np.all(np.isfinite(z)) for z in x[:3])
    def save(stream,row):
        stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        print(row['family'],row['model'],row['role'],row['status'],flush=True)

    with (out/'RESULTS.jsonl').open('x',encoding='utf-8',newline='\n') as log:
        for label,family,model in [('S1','M1/main','RNO'),('S1','M1/main','e2'),
                                   ('F0','M1/S2/F0','e2'),('Fx','M1/S2/Fx','RNO'),
                                   ('Fx','M1/S2/Fx','e2')]:
            rng=np.random.default_rng(37041)
            if model=='RNO':
                theta=rng.normal(0.,.001,2661)
                source='synthetic normal(0,0.001), PCG64 seed 37041; diagnostic only'
            else:
                theta=np.concatenate((selected[(family,'B2')]['theta'],rng.normal(0.,.0001,1314)))
                source='same-family N4 B2 checkpoint plus synthetic normal(0,0.0001) NN; PCG64 seed 37041; diagnostic only'
            theta_hash=hashlib.sha256(theta.tobytes()).hexdigest()
            norm=learn.norm(family,4)
            for role in ('train','validation'):
                path=paths[(family,role)]
                row=dict(family=label,model=model,role=role,path=path['relative'],
                         parameter_source=source,theta_sha256=theta_hash,N=4)
                try:
                    old=d.original_learning.evaluate(model,theta,path,norm,False,None,True)
                    new=d.evaluate_learning(model,theta,path,norm,False,None,True)
                    variants=({'rno025':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,rno_cap=.025))}
                              if model=='RNO' else
                              {'refine':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,load_scale=.5,rest_scale=.5)),
                               'tight':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,root_tier='tight')),
                               'joint':finite(d.evaluate_learning(model,theta,path,norm,False,None,True,load_scale=.5,rest_scale=.5,root_tier='tight'))})
                    equal=same(old,new)
                    row.update(bitwise=equal,variants=variants,
                               status='PASS' if equal and all(variants.values()) else 'FAIL')
                except Exception as exc:
                    row.update(status='ERROR',reason=repr(exc),traceback=traceback.format_exc())
                save(log,row)
        for role in ('train','validation'):
            path=paths[('M1/S2/Fx',role)]
            row=dict(family='Fx',model='B2',role=role,path=path['relative'],N=4,
                     parameter_source=str(fxsrc.relative_to(ROOT)),
                     parameter_source_sha256=sha(fxsrc),
                     theta_sha256=hashlib.sha256(fxrow['theta'].tobytes()).hexdigest())
            try:
                base=d.b_arrays(path['table']); half=d.b_arrays(path['table'],True)
                n=len(half[6]); row['half_steps']=n
                budget=d.b_budget(fxrow,bi,n)
                old=d.bn.simulate('B2',fxrow['theta'],d.bn.prepare_path(path['table']),budget)
                new=d.evaluate_b('B2',fxrow['theta'],base,budget)
                equal=all(np.array_equal(old[k].view(np.uint64),new[k].view(np.uint64))
                          for k in ('left','jacobian','root_audit')) and old['steps']==new['steps']
                variants={}
                for name,arrays,tier in (('half',half,'ordinary'),('tight',base,'tight'),('joint',half,'tight')):
                    z=d.evaluate_b('B2',fxrow['theta'],arrays,d.b_budget(fxrow,bi,n,tier))
                    variants[name]=bool(np.isfinite(z['left']).all() and np.isfinite(z['jacobian']).all())
                row.update(bitwise=equal,variants=variants,
                           status='PASS' if equal and all(variants.values()) else 'FAIL')
            except Exception as exc:
                row.update(status='ERROR',reason=repr(exc),traceback=traceback.format_exc())
            save(log,row)
    (out/'READS.json').write_text(json.dumps(learn.reads,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('DONE',out,flush=True)

if __name__ == '__main__':
    main()
