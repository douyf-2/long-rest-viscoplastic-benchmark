"""Sealed P2 return map. No time increment enters the physical update."""
from dataclasses import dataclass, asdict
import math
import json
import numpy as np


@dataclass
class State:
    eps: float = 0.0
    epl: float = 0.0
    alpha: float = 0.0
    ahat: float = 0.0
    sigma: float = 0.0
    psi: float = 0.0
    f: float = -100.0
    t: float = 0.0
    cursor: int = 0

    def dumps(self):
        return json.dumps({k:(v.hex() if isinstance(v,float) else v) for k,v in asdict(self).items()})

    @classmethod
    def loads(cls, text):
        return cls(**{k:(float.fromhex(v) if isinstance(v,str) else v) for k,v in json.loads(text).items()})


def step(old, eps, t, p):
    E,H,Hh,Y0 = (p[k] for k in ('E','H','Hhat','sy'))
    Yold = Y0+Hh*old.ahat
    if not all(math.isfinite(v) for v in asdict(old).values()):
        raise RuntimeError('nonfinite old state')
    if old.ahat < 0 or old.alpha != old.epl or old.f > 1e-6*Yold:
        raise RuntimeError('invalid old state')
    dt = t-old.t
    if dt <= 0:
        raise RuntimeError('time must increase')
    hold = np.float64(eps).tobytes() == np.float64(old.eps).tobytes()
    dg, sign, plastic = 0.0, 0.0, False
    if hold:
        new = State(**asdict(old))
    else:
        trial = E*(eps-old.epl)
        xi = trial-H*old.alpha
        ftrial = abs(xi)-Yold
        epl,alpha,ahat = old.epl,old.alpha,old.ahat
        if ftrial > 0:
            sign = math.copysign(1.0,xi)
            dg = ftrial/(E+H+Hh)
            epl += sign*dg
            alpha += sign*dg
            ahat += dg
            plastic = True
        sigma = E*(eps-epl)
        psi = .5*E*(eps-epl)**2+.5*H*alpha**2+.5*Hh*ahat**2
        f = abs(sigma-H*alpha)-(Y0+Hh*ahat)
        new = State(eps,epl,alpha,ahat,sigma,psi,f)
    new.t, new.cursor = t, old.cursor+1
    Y=Y0+Hh*new.ahat
    pp,ph=-H*new.alpha,-Hh*new.ahat
    dpos=Y0*dg/dt
    draw=(new.sigma*sign+pp*sign+ph)*dg/dt if plastic else 0.0
    scale=max(Y0,Y,abs(new.sigma),abs(pp),abs(ph))*max(1.0,dg/dt)
    ok=(new.f <= 1e-6*Y and dg >= 0 and
        abs(dg*new.f) <= 1e-6*Y*max(dg,.02) and
        draw >= -1e-6*scale and abs(draw-dpos) <= 1e-6*scale and
        new.ahat >= old.ahat and new.alpha == new.epl)
    if not ok:
        raise RuntimeError('KKT/dissipation/state domain violation')
    return new, dict(dgamma=dg, lam=dg/dt,D_raw=draw,D_pos=dpos,
                     plastic=plastic,hold=hold,kkt_f=new.f,complement=dg*new.f,
                     dissipation_difference=draw-dpos,Pstar=scale)


def run(t, eps, p, state=None):
    state=State() if state is None else state
    nodes=[asdict(state)]
    intervals=[]
    for ti,ei in zip(t[1:],eps[1:]):
        state,diag=step(state,float(ei),float(ti),p)
        nodes.append(asdict(state)); intervals.append(diag)
    return state,{k:np.array([s[k] for s in nodes]) for k in nodes[0]}, intervals
