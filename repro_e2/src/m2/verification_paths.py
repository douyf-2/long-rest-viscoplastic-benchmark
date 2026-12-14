"""Sealed M2 extension path specifications, no model outputs."""
import math
import numpy as np
from execution_stage1.common import geometric


def walk(rng):
    t=e=0.;kn=[(t,e)];draws=[]
    for i in range(100):
        while True:
            de=float(rng.normal(0,.0025));ok=abs(e+de)<=.02
            draws.append(dict(i=i,delta=de.hex(),accepted=ok))
            if ok:break
        d=float(rng.uniform(.02,.1));e+=de;t+=d
        draws[-1]['duration']=d.hex();kn.append((t,e))
    return np.array([a for a,b in kn]),np.array([b for a,b in kn]),dict(draws=draws)


def triangle(blocks):
    t=e=0.;ts=[0.];es=[0.]
    for A,rate,U,n in blocks:
        d=A/rate
        for _ in range(n):
            for duration,end in [(d,A),(d,0.),(U,0.),(d,-A),(d,0.),(U,0.)]:
                b=t+duration
                if end==e:tail=geometric(t,b)
                else:
                    nseg=int(math.ceil(duration/.01))
                    tail=[b if k==nseg else t+k*.01 for k in range(1,nseg+1)]
                ts.extend(tail)
                es.extend([end if ti==b else e+(end-e)*(ti-t)/(b-t) for ti in tail])
                t,e=b,end
    return np.array(ts),np.array(es)


def main_paths():
    for family,seeds in [('A',(20261221,20261222,20261223)),('B',(20261231,20261232,20261233))]:
        for split,seed,count in zip(('train','validation','ID'),seeds,(64,8,16)):
            rng=np.random.Generator(np.random.PCG64(seed))
            for i in range(count):
                before=rng.bit_generator.state
                if family=='A':t,e,raw=walk(rng)
                else:
                    nb=int(rng.integers(1,4));blocks=[]
                    for _ in range(nb):
                        vals=[float(np.exp(rng.uniform(np.log(a),np.log(b)))) for a,b in ((.005,.02),(.01,.2),(.2,2.))]
                        blocks.append(vals+[int(rng.integers(5,31))])
                    blocks=sorted(blocks,key=lambda x:x[0])
                    t,e=triangle(blocks);raw=dict(blocks=blocks)
                raw.update(seed=seed,index=i,rng_before=before,rng_after=rng.bit_generator.state,
                           time_hex=[x.hex() for x in t],eps_hex=[x.hex() for x in e])
                yield f'{family}_{split}_{i:02d}',t,e,raw
    base=(.01,.1,1.,20)
    axes={'UT':[.02,.05,.1,.2,.5,1,2,5,10,20,50,200,1000],
          'rate':[.625,.001],'amplitude':[.03,.04,.05,.06],'cycles':[40,80,160]}
    for axis,values in axes.items():
        for i,value in enumerate(values):
            A,r,U,n=base
            if axis=='UT':U=value
            elif axis=='rate':r=value
            elif axis=='amplitude':A=value
            else:n=value
            blocks=[(A,r,U,n)];t,e=triangle(blocks)
            yield f'axis_{axis}_{i:02d}',t,e,dict(axis=axis,blocks=blocks)
    for reverse in (False,True):
        blocks=[(A,.1,1.,20) for A in (.005,.01,.02)]
        if reverse:blocks.reverse()
        t,e=triangle(blocks)
        yield 'axis_order_'+str(int(reverse)),t,e,dict(blocks=blocks)
