"""Continuous constant-amplitude PCF; no integration-kernel import."""
import math
import numpy as np
from m1s.m1s_reference import ve


def constant_amplitude(events,table,P):
    positive={qr for _,ql,qr in events if qr>0}
    if len(positive)!=1:return None
    if any(qa!=qb for (a,_,qa),(b,qb,_) in zip(events,events[1:])):return None
    t=table['t'];pv=np.zeros(len(t));rv=np.zeros(len(t));kv=np.full(len(t),P['kappa1_init'])
    p0=r0=0.;K=P['kappa1_init'];ki=K
    a=(1-P['beta']/3)*P['Gamma_vp']/P['sigma0_y'];k2=P['kappa2']
    rests=[]
    for (ta,_,q),(tb,_,_) in zip(events,events[1:]):
        ix=np.flatnonzero((t>ta)&(t<=tb));u=t[ix]-ta
        if q>0:
            g=q-P['alpha']*(3*P['p_c']+q)/3-P['kappa0']
            if g-K*(-math.expm1(-k2*p0))<=0:
                pp=np.full(len(ix),p0)
            else:
                B=g-K
                if B==0:pp=np.log(math.exp(k2*p0)+a*k2*K*u)/k2
                else:
                    zm1=(B*np.expm1(k2*p0+a*k2*B*u)+K*np.expm1(a*k2*B*u))/B
                    pp=np.log1p(zm1)/k2
            rr=np.full(len(ix),r0);kk=np.full(len(ix),K)
        else:
            y0=p0-r0;e=1-P['S1']
            if y0>0:
                y=np.maximum(y0**e-e*P['Gamma_s']*u,0.)**(1/e)
                dq=y0-y;rr=r0+dq
                kk=ki*((K/ki)**(1-P['S3'])+(P['S3']-1)*P['S2']/ki*dq)**(1/(1-P['S3']))
                rests.append(dict(t=ta,p=p0,qvp=r0,t_star=y0**e/(e*P['Gamma_s'])))
            else:rr=np.full(len(ix),r0);kk=np.full(len(ix),K)
            pp=np.full(len(ix),p0)
        pv[ix]=pp;rv[ix]=rr;kv[ix]=kk
        p0,r0,K=map(float,(pp[-1],rr[-1],kk[-1]))
    h=ve(events,table,P)
    return dict(h=h,p=pv,qvp=rv,k1=kv,eps_total=h+pv,rests=rests)
