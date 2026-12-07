"""Independent segment/yield-event solution; does not import return map."""
import numpy as np


def reference(knots, t, eps, p):
    E,H,Hh,Y0=(p[k] for k in ('E','H','Hhat','sy'))
    ep=alpha=ahat=0.0
    out={k:np.zeros(len(t)) for k in ('sigma','epl','alpha','ahat','psi')}
    for (ta,ea),(tb,eb) in zip(knots,knots[1:]):
        ix=np.flatnonzero((t > ta)&(t <= tb))
        x=eps[ix]
        sign=1.0 if eb > ea else -1.0
        Y=Y0+Hh*ahat
        ey=ep+(H*alpha+sign*Y)/E
        flow=np.maximum(sign*(x-ey),0.0)*E/(E+H+Hh)
        if eb == ea:
            flow[:]=0.0
        pv=ep+sign*flow
        av=alpha+sign*flow
        hv=ahat+flow
        sig=E*(x-pv)
        out['sigma'][ix]=sig
        out['epl'][ix]=pv;out['alpha'][ix]=av;out['ahat'][ix]=hv
        out['psi'][ix]=.5*E*(x-pv)**2+.5*H*av**2+.5*Hh*hv**2
        if len(ix):
            ep,alpha,ahat=float(pv[-1]),float(av[-1]),float(hv[-1])
    return out
