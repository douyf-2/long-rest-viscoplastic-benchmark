"""D7 default-kernel gradient and output bitwise check on train/validation paths."""
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode=True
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
from main_benchmark.b_checkpoint_verify import checkpoints
from main_benchmark.b_calibrate import decode
from execution_stage3.gru_dt.gru_dt import read_checkpoint
import numpy as np

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
    out=ROOT/'m1/runs'/(stamp+'_D7_GRAD_SMOKE');out.mkdir(exist_ok=False)
    fxsrc=ROOT/'m1/runs/20261031-050055-523150_B_CALIBRATION_FAILED/SUMMARY.json'
    sourcefiles=['OPENING_CARD_V1_DRAFT.md','m1/params_d12hr_55C.json',
                 'execution_stage3/opening/refined_kernels.py','execution_stage3/opening/smoke_grad_d7.py',
                 str(fxsrc.relative_to(ROOT))]
    (out/'RUN_META.json').write_text(json.dumps(dict(
        command='python -B execution_stage3/opening/smoke_grad_d7.py',
        hashes={n:sha(ROOT/n) for n in sourcefiles},
        opening_section0='11c30060d2dc9730ae806a121b56ef052ae59d2bf383c9ac3042acf94b6e6f13',
        opening_protocol='e9354628d123600b030c35b88a483b21d70a02b9bb36f30759436656222aea24'),indent=2)+'\n',encoding='utf-8')
    print('RUN',out,flush=True)
    specs=[
     ('main','M1/main','RNO','m1/runs/20261031-061224-575372_FORMAL','M1_main_RNO_N04_seed00_c*',0),
     ('main','M1/main','e2','m1/runs/20261102-005121-349133_E2_FORMAL','M1_main_e2_N04_seed00_c*',0),
     ('S1','M1/main','RNO',None,None,10),('S1','M1/main','e2',None,None,10),
     ('F0','M1/S2/F0','RNO','m1/runs/20261031-061224-575372_FORMAL','M1_S2_F0_RNO_N04_seed20_c*',20),
     ('F0','M1/S2/F0','e2',None,None,20),
     ('F0','M1/S2/F0','D3','m1/runs/20261104-140631-590757_D3_FORMAL','M1_S2_F0_D3_N04_seed20_c*',20),
     ('Fx','M1/S2/Fx','RNO',None,None,20),('Fx','M1/S2/Fx','e2',None,None,20),
     ('Fx','M1/S2/Fx','D3','m1/runs/20261104-140631-590757_D3_FORMAL','M1_S2_Fx_D3_N04_seed20_c*',20),
     ('M3','M3/main','RNO','m1/runs/20261031-061224-575372_FORMAL','M3_main_RNO_N04_seed00_c*',0)]
    ids={'M1/main':('M1/main/train/03','M1/main/validation/01'),
         'M1/S2/F0':('M1/S2/F0/train/03','M1/S2/F0/validation/06'),
         'M1/S2/Fx':('M1/S2/Fx/train/00','M1/S2/Fx/validation/04'),
         'M3/main':('M3/main/train/03','M3/main/validation/03')}
    learn=LearningInputs()
    bs={(r['family'],r['model']):r['theta'] for r in checkpoints() if r['N']==4}
    fx=decode(json.loads(fxsrc.read_bytes()))['groups'][str(('M1/S2/Fx','B2',4))]
    bs[('M1/S2/Fx','B2')]=np.asarray(fx['best']['theta'],dtype=np.float64)
    paths={(f,role):learn.load(f,p,'train' if role=='train' else 'mc3')
           for f,ps in ids.items() for role,p in zip(('train','validation'),ps)}
    with (out/'RESULTS.jsonl').open('x',encoding='utf-8',newline='\n') as log:
        for label,fam,model,folder,pattern,seed in specs:
            try:
                if folder is None:
                    rng=np.random.default_rng(37041)
                    theta=(rng.normal(0.,.001,2661) if model=='RNO' else
                           np.concatenate((bs[(fam,'B2')],rng.normal(0.,.0001,1314))))
                    source='synthetic network; diagnostic only, not the family final checkpoint'
                else:
                    hits=list((ROOT/folder).glob(pattern))
                    assert len(hits)==1
                    ck=read_checkpoint(hits[0],family=fam,model=model,n=4,seed=seed)
                    assert ck['status']=='OK'
                    theta=ck['theta'];source=ck['path']+' sha256='+ck['sha256']
                norm=learn.norm(fam,4)
                for role in ('train','validation'):
                    path=paths[(fam,role)]
                    try:
                        original=d.original_d3.evaluate if model=='D3' else d.original_learning.evaluate
                        refined=d.evaluate_d3 if model=='D3' else d.evaluate_learning
                        args=(theta,path,norm,True,None,True)
                        a=original(*args) if model=='D3' else original(model,*args)
                        b=refined(*args) if model=='D3' else refined(model,*args)
                        eq=(a[0].hex()==b[0].hex() and
                            np.array_equal(a[1].view(np.uint64),b[1].view(np.uint64)) and
                            np.array_equal(a[2].view(np.uint64),b[2].view(np.uint64)) and a[3]==b[3])
                        row=dict(family=label,model=model,role=role,path=path['relative'],source=source,
                                 theta_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
                                 bitwise=bool(eq),status='PASS' if eq else 'FAIL')
                    except Exception as ex:
                        row=dict(family=label,model=model,role=role,status='ERROR',
                                 reason=repr(ex),traceback=traceback.format_exc())
                    log.write(json.dumps(row,ensure_ascii=False)+'\n');log.flush()
                    print(label,model,role,row['status'],flush=True)
            except Exception as ex:
                for role in ('train','validation'):
                    row=dict(family=label,model=model,role=role,status='ERROR',reason=repr(ex),traceback=traceback.format_exc())
                    log.write(json.dumps(row,ensure_ascii=False)+'\n');log.flush()
                    print(label,model,role,row['status'],flush=True)
    (out/'READS.json').write_text(json.dumps(learn.reads,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('DONE',out,flush=True)

if __name__ == '__main__':
    main()
