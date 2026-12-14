"""Independent arbitrary-event VE superposition, no stepping kernel import."""
import numpy as np


def ve(events,table,P,side='left'):
    t=table['t'];q=table['qL'] if side=='left' else table['qR']
    out=P['g0']*P['D0']*q
    for lam,D in zip(P['lambda'],P['D']):
        acc=np.zeros(len(t))
        for tj,ql,qr in events:
            mask=(t>tj) if side=='left' else (t>=tj)
            u=t[mask]-tj
            acc[mask]+=(qr-ql)*(-np.expm1(-lam*u))
        for (a,_,qa),(b,qb,_) in zip(events,events[1:]):
            if qa==qb:continue
            ix=t>a
            ti=t[ix];end=np.minimum(ti,b)
            acc[ix]+=(qb-qa)/(b-a)*((end-a)-(np.exp(-lam*(ti-end))-np.exp(-lam*(ti-a)))/lam)
        out=out+P['g1']*P['g2']*D*acc
    return out
