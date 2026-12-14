"""Sealed core/S1/S2/S3 path registry and pilot de-duplication (no solver)."""
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np
from execution_stage1.common import ROOT,sha,GateFailure
from m1s.run_verification import square


def pilot_inventory():
    file=ROOT/'MAIN_PILOT_EXPOSURE_INVENTORY_ZH.md'
    text=file.read_text(encoding='utf-8')
    manifest_rows=re.findall(r'^\| `(pilot/[^`]+MANIFEST\.json)` \| `([a-f0-9]{64})`',text,re.M)
    for f,h in manifest_rows:
        if sha(ROOT/f)!=h:raise GateFailure('pilot来源MANIFEST哈希不一致：'+f)
    paths=[]
    pat=r'^\| `((?:train|val|id|axis)/[^`]+)` \| ([0-9.]+) \| (\d+) \| [^|]+ \| (\d+) \| [^|]+ \| (\d+) \|'
    for key,q,l,u,n in re.findall(pat,text,re.M):
        paths.append(dict(key=key,Q=float(q),LT=int(l)/100,UT=int(u)/100,n=int(n)))
    if len(paths)!=61:raise GateFailure('pilot完整路径解析条数不是61')
    return paths,dict(path=str(file.relative_to(ROOT)),sha256=sha(file),manifests=dict(manifest_rows))


def fingerprint(phases):
    return tuple(tuple(float(x).hex() for x in ph) for ph in phases)


def prefix(phases):
    return tuple(float(x).hex() for x in phases[0])


def draw_skeleton(rng):
    n=int(rng.integers(1,4));raw=[]
    for _ in range(n):
        q=float(np.exp(rng.uniform(np.log(300.),np.log(1000.))))
        l=float(np.exp(rng.uniform(np.log(.1),np.log(1.6))))
        U=float(rng.uniform(0.,1.))
        u=float(np.exp(np.log(.2)+U*np.log(2./.2)))
        cycles=int(rng.integers(5,31))
        raw.append(dict(Q=q,LT=l,U=U,UT=u,n=cycles))
    qs=sorted(range(n),key=lambda i:(raw[i]['Q'],i))
    ls=sorted(range(n),key=lambda i:(raw[i]['LT'],i))
    blocks=[(raw[qs[i]]['Q'],raw[ls[i]]['LT'],raw[i]['UT'],raw[i]['n']) for i in range(n)]
    return raw,blocks,qs,ls


def all_core_specs():
    pilots,source=pilot_inventory()
    pprints={fingerprint(square(p['Q'],p['LT'],p['UT'],p['n'])) for p in pilots}
    prefixes={prefix(square(p['Q'],p['LT'],p['UT'],p['n'])) for p in pilots}
    specs=[];audit=[];seen=set()
    def add(key,material,phases,metadata,kind,strict_prefix=False):
        fp=fingerprint(phases) if material=='M1' else None
        if material=='M1':
            if fp in pprints:raise GateFailure(key+'与pilot完整路径重复')
            if strict_prefix and prefix(phases) in prefixes:raise GateFailure(key+'首加载前缀与pilot重复')
        audit.append(dict(key=key,material=material,pilot_full_duplicate=False,
                          pilot_prefix_overlap=(prefix(phases) in prefixes) if material=='M1' else False,
                          kind=kind))
        specs.append(dict(key=key,material=material,phases=phases,metadata=metadata))
    for split,seed,count in [('train',20261201,64),('validation',20261202,8),('ID',20261203,16)]:
        rng=np.random.Generator(np.random.PCG64(seed))
        for i in range(count):
            rejected=[]
            while True:
                before=rng.bit_generator.state
                raw,blocks,qo,lo=draw_skeleton(rng)
                phases=sum((square(*b) for b in blocks),[]);fp=fingerprint(phases)
                why=[]
                if fp in pprints:why.append('pilot-full')
                if split=='ID' and any(b[2] in (.7,3.,7.,30.,100.) for b in blocks):why.append('pilot-extrapolation-UT')
                if fp in seen:why.append('cross-split-full')
                if not why:break
                rejected.append(dict(raw=raw,rng_before=before,rng_after=rng.bit_generator.state,reasons=why))
            seen.add(fp)
            add(f'main/{split}/{i:02d}','M1',phases,dict(seed=seed,index=i,raw=raw,blocks=blocks,
                 Q_order=qo,LT_order=lo,rng_before=before,rng_after=rng.bit_generator.state,rejected=rejected),'random')
    UT=[.02,.05,.1,.2,.5,1,2,5,10,20,50,200,1000]
    for i,u in enumerate(UT):add(f'main/axis_UT/{i:02d}','M1',square(600.,.4,u,20),dict(UT=u),'fixed')
    orders=[[(600.,l,1.,20) for l in (1.6,.4,.1)],[(600.,l,1.,20) for l in (.1,.4,1.6)],
            [(q,.4,1.,20) for q in (1000.,600.,300.)],[(q,.4,1.,20) for q in (300.,600.,1000.)]]
    for i,blocks in enumerate(orders):add(f'main/axis_order/{i:02d}','M1',sum((square(*b) for b in blocks),[]),dict(blocks=blocks),'fixed')
    for i,q in enumerate((150.,200.,1200.,1500.)):
        add(f'main/axis_amplitude/{i:02d}','M1',square(q,.4,1.,20),dict(Q=q),'fixed')
    rng=np.random.Generator(np.random.PCG64(20261204));qs=np.exp(rng.uniform(np.log(300.),np.log(1000.),20))
    add('main/axis_amplitude/04','M1',sum((square(float(q),.4,1.,1) for q in qs),[]),dict(seed=20261204,Q=qs.tolist()),'random-test')
    for i,n in enumerate((60,120,240)):add(f'main/axis_cycles/{i:02d}','M1',square(600.,.4,1.,n),dict(n=n),'fixed')
    rng=np.random.Generator(np.random.PCG64(20261304));u=float(rng.uniform(0.,1.));q=float(np.exp(np.log(700.)+u*(np.log(900.)-np.log(700.))))
    add('S1/new_prefix/00','M1',square(q,.8,200.,20),dict(seed=20261304,U=u,Q=q),'fixed-new-prefix',True)
    seen_pairs=set()
    for split,seed,count in [('train',20261401,64),('validation',20261402,8)]:
        rng=np.random.Generator(np.random.PCG64(seed))
        for i in range(count):
            rejected=[]
            while True:
                before=rng.bit_generator.state;raw,blocks,qo,lo=draw_skeleton(rng)
                R=[.45/2,2*.45,56.9/2,2*56.9]
                bx=[(b[0],b[1],R[(i+j)%4],b[3]) for j,b in enumerate(blocks)]
                pp=[sum((square(*b) for b in B),[]) for B in (blocks,bx)]
                fps=[fingerprint(ph) for ph in pp]
                why=[]
                if any(fp in pprints for fp in fps):why.append('pilot-full')
                if any(prefix(ph) in prefixes for ph in pp):why.append('pilot-first-prefix')
                if any(fp in seen_pairs for fp in fps):why.append('cross-split-pair-full')
                if not why:break
                rejected.append(dict(raw=raw,rng_before=before,rng_after=rng.bit_generator.state,reasons=why))
            seen_pairs.update(fps)
            for family,ph,B in zip(('F0','Fx'),pp,(blocks,bx)):
                add(f'S2/{family}/{split}/{i:02d}','M1',ph,dict(seed=seed,index=i,raw=raw,blocks=B,Q_order=qo,LT_order=lo,
                    rng_before=before,rng_after=rng.bit_generator.state,rejected=rejected),'paired',True)
    for i,u in enumerate(UT):
        add(f'S2/axis/{i:02d}','M1',square(math.sqrt(300.*1000.),math.sqrt(.1*1.6),u,20),dict(UT=u,reused_by='S3'),'fixed-new-prefix',True)
    # M3 native random-walk paths; increments consume the stream before durations.
    from m2.verification_paths import walk
    for split,seed,count in [('train',20261241,64),('validation',20261242,8),('ID',20261243,16)]:
        rng=np.random.Generator(np.random.PCG64(seed))
        for i in range(count):
            before=rng.bit_generator.state;t,e,raw=walk(rng)
            add(f'main/{split}/{i:02d}','M3',list(zip(t.tolist(),e.tolist())),dict(seed=seed,index=i,raw=raw,rng_before=before,rng_after=rng.bit_generator.state),'random')
    for label,amp in [('H_el',.004),('H_pl',.02)]:
        for i,T in enumerate((.1,.2,.5,1,2,5,10,20,50,200,1000)):
            add(f'main/{label}/{i:02d}','M3',[(0.,0.),(1.,amp),(1.+T,amp)],dict(T=T,prefix=label),'fixed')
    return specs,audit,source
