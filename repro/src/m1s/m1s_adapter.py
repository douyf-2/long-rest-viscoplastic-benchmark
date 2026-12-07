"""Variable-step/event adapter for sealed read-only M1 v3 root kernels.

The legacy-grid interface delegates to the original model unchanged. Continuous
event paths use the identical VE -> VP -> HR split, with per-path residual budget.
"""
import math
import json
import copy
import numpy as np
from m1 import m1_model as old
from m1s import a3_solvers as roots

# A1: ground-truth hierarchy only; legacy() retains the frozen M1 grid.
COARSE_H = 2.5e-4


def event_table(phases):
    events=[];t=prev=0.
    for dur,qs,qe in phases:
        events.append((t,prev,float(qs)))
        t+=float(dur);prev=float(qe)
    events.append((t,prev,prev))
    if not all(b[0]>a[0] for a,b in zip(events,events[1:])):
        raise RuntimeError('event representation failure')
    return events


def output_table(events,phases=None):
    from execution_stage1.common import geometric
    times=[0.];left=[events[0][1]];right=[events[0][2]];cursors=[0]
    for j,((a,_,qa),(b,qb,qr)) in enumerate(zip(events,events[1:])):
        duration=float(phases[j][0]) if phases is not None else b-a
        if qa==qb==0.:
            local=geometric(0.,duration)
            tail=[b if k==len(local)-1 else a+x for k,x in enumerate(local)]
        else:
            n=int(math.ceil(duration/.01))
            tail=[b if k==n else a+k*.01 for k in range(1,n+1)]
        for x in tail:
            q=qb if x==b else qa+(qb-qa)*(x-a)/(b-a)
            times.append(x);left.append(q);right.append(qr if x==b else q)
            cursors.append(j+1 if x==b else j)
    if not np.all(np.diff(times)>0):raise RuntimeError('output representation failure')
    return dict(t=np.array(times),qL=np.array(left),qR=np.array(right),event=np.array(cursors))


def substeps(a,b,h,level):
    # Coarse actual steps, then recursively bisect their actual float endpoints.
    # Reserve enough absolute-time resolution for three nested midpoint levels.
    # This changes no physical/output node and is checked against each nominal cap.
    cap=h-16*max(math.ulp(a),math.ulp(b))
    if cap<=0:raise RuntimeError('integration cap not representable at this time')
    n=int(math.ceil((b-a)/cap))
    for k in range(n):
        lo=a+(b-a)*k/n if k else a
        hi=a+(b-a)*(k+1)/n if k+1<n else b
        stack=[(lo,hi,level)]
        while stack:
            x,y,l=stack.pop()
            if not y>x:raise RuntimeError('nonpositive integration interval')
            if l:
                z=x+(y-x)/2
                if not x<z<y:raise RuntimeError('midpoint representation failure')
                stack.append((z,y,l-1));stack.append((x,z,l-1))
            else:
                if y-x>h/2**level:raise RuntimeError('actual integration step exceeds sealed cap')
                yield x,y


class Adapter:
    def __init__(self,P,strain_scale,N,tight=False,vp=True):
        self.P=P;self.w=[0.]*len(P['lambda'])
        self.h=self.p=self.qvp=self.evp=self.t=0.
        self.k1=float(P['kappa1_init']);self.q=0.
        self.cursor=0;self.jump_done=False;self.steps=0
        self.scale=strain_scale;self.N=N;self.tight=tight;self.vp_enabled=vp
        C=max(1.,2e5*strain_scale/1800.)
        tau=min(3e-15,1e-6/N)
        self.tols=(tau*strain_scale/C,tau*strain_scale/C,tau*1800.)
        if tight:self.tols=tuple(x*.01 for x in self.tols)
        self.cache={}
        self.stats=dict(steps=0,simultaneous_count=0,simultaneous_duration=0.,
                        first_trigger=None,last_trigger=None,trigger_duration=0.,
                        trigger_count=0,update_count=0,jumps=0,
                        solvers={k:roots.new_solver_stat() for k in 'Rrs'},
                        min_resolution_margin={k:None for k in 'Rrs'})

    def state(self):
        return dict(w=[x.hex() for x in self.w],**{k:getattr(self,k).hex() for k in ('h','p','qvp','evp','k1','t','q')},
                    cursor=self.cursor,jump_done=self.jump_done,steps=self.steps,
                    cache={k.hex():[v[0],v[1]] for k,v in self.cache.items()},stats=copy.deepcopy(self.stats))

    def restore(self,st):
        self.w=[float.fromhex(x) for x in st['w']]
        for k in ('h','p','qvp','evp','k1','t','q'):setattr(self,k,float.fromhex(st[k]))
        for k in ('cursor','jump_done','steps'):setattr(self,k,st[k])
        self.cache={float.fromhex(k):v for k,v in st['cache'].items()}
        self.stats=copy.deepcopy(st['stats'])

    def hval(self,q):
        P=self.P
        s=0.
        for n in range(len(self.w)):s+=P['D'][n]*(P['g2']*q-self.w[n])
        return P['g0']*P['D0']*q+P['g1']*s

    def jump(self,q):
        if self.jump_done:return
        if q!=self.q:
            gdq=self.P['g2']*(q-self.q)
            for n in range(len(self.w)):self.w[n]+=gdq
            self.h=self.hval(q);self.stats['jumps']+=1
        self.q=q;self.jump_done=True

    def node(self):
        return [self.h,self.p,self.qvp,self.k1,self.evp,
                self.P['kappa0']+self.k1*(-math.expm1(-self.P['kappa2']*self.p)),self.h+self.p]+self.w.copy()

    def account(self,key,sol,variable):
        tol=self.tols['Rrs'.index(key)]
        ordinary=tol/(.01 if self.tight else 1.)
        spacing=math.ulp(variable)
        margin=ordinary/spacing
        if math.isfinite(margin):
            prev=self.stats['min_resolution_margin'][key]
            self.stats['min_resolution_margin'][key]=margin if prev is None else min(prev,margin)
        if margin<10:
            from execution_stage1.common import GateFailure
            raise GateFailure('M1-S '+key+' 普通物理残差目标低于10倍状态float间距，现有float64预算不足')
        roots.account(self.stats['solvers'][key],sol,self.steps)

    def step(self,ta,tb,q0,q1):
        P=self.P;dt=tb-ta
        if dt not in self.cache:
            E=[];PHI=[]
            for lam in P['lambda']:
                x=lam*dt;E.append(math.exp(-x));PHI.append(1.-x/2+x*x/6 if x<1e-8 else -math.expm1(-x)/x)
            self.cache[dt]=(E,PHI)
        E,PHI=self.cache[dt]
        hstart=self.h;po,ro,ko=self.p,self.qvp,self.k1
        gdq=P['g2']*(q1-q0)
        for n in range(len(self.w)):self.w[n]=E[n]*self.w[n]+gdq*PHI[n]
        h1=self.hval(q1)
        G0=q1-P['alpha']*(3.*P['p_c']+q1)/3.-P['kappa0']
        ftrial=G0-ko*(-math.expm1(-P['kappa2']*po))
        vp=self.vp_enabled and ftrial>0
        dp=0.
        if vp:
            sol=roots.vp_increment(G0,po,ko,dt,P,self.tols[0],200,True)
            dp=sol[0];self.account('R',sol,dp)
        pn=po+dp;evp=self.evp+dp
        trig=self.vp_enabled and pn>0 and h1<hstart
        rn,kn=ro,ko;upd=False
        if trig:
            self.stats['trigger_count']+=1;self.stats['trigger_duration']+=dt
            if self.stats['first_trigger'] is None:self.stats['first_trigger']=ta
            self.stats['last_trigger']=tb
            if vp:
                self.stats['simultaneous_count']+=1;self.stats['simultaneous_duration']+=dt
            if pn-ro>0:
                dq,kn,sr,ss=roots.hr_increment(pn-ro,ko,dt,P,self.tols[1],self.tols[2],200,True)
                self.account('r',sr,dq)
                if ss is not None:self.account('s',ss,kn)
                rn=ro+dq;upd=True;self.stats['update_count']+=1
        if not all(math.isfinite(v) for v in (h1,pn,rn,kn)):
            raise RuntimeError('S3 nonfinite state')
        if pn<po or rn<ro or rn<0 or rn>pn+1e-15 or not(0<kn<=ko<=P['kappa1_init']):
            raise RuntimeError('S3 state domain violation')
        if (kn!=ko and not upd) or (pn!=po and not vp) or evp!=pn:
            raise RuntimeError('S3 update/evp consistency violation')
        if trig != (self.vp_enabled and pn>0 and h1<hstart):raise RuntimeError('S3 trigger mismatch')
        self.h,self.p,self.qvp,self.k1,self.evp=h1,pn,rn,kn,evp
        self.t,self.q=tb,q1;self.steps+=1;self.stats['steps']+=1
        return (vp,trig,upd)


def simulate(P,events,table,level,scale,tight=False,vp=True):
    t=table['t'];N=3*sum(int(math.ceil((b-a)/(COARSE_H-16*max(math.ulp(float(a)),math.ulp(float(b))))))*2**level for a,b in zip(t,t[1:]))
    m=Adapter(P,scale,N,tight,vp)
    nodes=[m.node()];rights=[];flags=[]
    for i,(a,b) in enumerate(zip(t,t[1:])):
        m.cursor=int(table['event'][i]);m.jump_done=False;m.jump(float(table['qR'][i]))
        rights.append(m.node())
        qa,qb=map(float,(table['qR'][i],table['qL'][i+1]))
        counts=[0,0,0]
        for ta,tb in substeps(float(a),float(b),COARSE_H,level):
            q0=qa if ta==a else qa+(qb-qa)*(ta-a)/(b-a)
            q1=qb if tb==b else qa+(qb-qa)*(tb-a)/(b-a)
            fl=m.step(ta,tb,q0,q1)
            counts=[x+int(y) for x,y in zip(counts,fl)]
        m.cursor=int(table['event'][i+1]);m.jump_done=False
        nodes.append(m.node());flags.append(counts)
    m.jump(float(table['qR'][-1]));rights.append(m.node())
    return m,np.array(nodes),np.array(rights),np.array(flags)


def legacy(P,knots,dt,**kw):
    path=old.Path(knots,dt);m=old.M1Model(P,path,**kw)
    rec=old.Recorder(path.n_end,fields=old.NODE_FIELDS,flags=True,interval_fields=old.INTERVAL_FIELDS)
    m.run(path.n_end,rec)
    return m,rec
