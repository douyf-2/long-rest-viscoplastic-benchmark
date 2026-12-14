"""CPU float64 references and explicitly serialized initialization (§4.1/5.2)."""
from .g3_common import require
from .learning_data import features, standardize
import math
import numpy as np
import torch
from torch import nn

DTYPE = torch.float64
COUNTS = dict(GRU=3585, window=5521, RNO=2661, e2=1326)


def shapes(model):
    if model == 'GRU':
        return [(96,3),(96,32),(96,),(96,),(1,32),(1,)]
    layers = {'window': [(64,48),(48,48),(48,1)],
              'RNO': [(5,32),(32,32),(32,1),(5,32),(32,32),(32,4)],
              'e2': [(5,32),(32,32),(32,2)]}[model]
    return [s for ni,no in layers for s in ((no,ni),(no,))]


def initialize(model, seed, c=1., classical=None, return_rng_state=False):
    """Fresh PCG64(seed) for every candidate; layer W then b, row-major.

    This fixes the engineering serialization, uses the same e2 base arrays as
    g3_verify.network_arrays, and never scales inherited classical coordinates.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    arrays = []
    fan = None
    for shape in shapes(model):
        if len(shape) == 2:
            fan = shape[1]
        bound = 1/math.sqrt(32 if model == 'GRU' else fan)
        arrays.append(rng.uniform(-bound,bound,size=shape).ravel()*c)
    theta = np.concatenate(arrays)
    if model == 'e2':
        require(classical is not None and np.asarray(classical).shape == (12,),
                'e2 needs same-family/current-N B2 result')
        theta[-66:] = 0.
        theta = np.concatenate((classical,theta))
    require(len(theta) == COUNTS[model], 'Parameter count')
    return (theta,rng.bit_generator.state) if return_rng_state else theta


def mlp(ni, width, no):
    return nn.Sequential(nn.Linear(ni,width,dtype=DTYPE), nn.Tanh(),
                         nn.Linear(width,width,dtype=DTYPE), nn.Tanh(),
                         nn.Linear(width,no,dtype=DTYPE))


class NeuralModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'GRU':
            self.core = nn.GRU(3,32,batch_first=True,dtype=DTYPE)
            self.out = nn.Linear(32,1,dtype=DTYPE)
        elif kind == 'window':
            self.core = mlp(64,48,1)
        elif kind == 'RNO':
            self.f, self.g = mlp(5,32,1), mlp(5,32,4)
        else:
            raise ValueError(kind)

    def set_theta(self, theta):
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.as_tensor(theta[offset:offset+p.numel()].reshape(p.shape)))
                offset += p.numel()
        require(offset == len(theta), 'Torch serialization mismatch')

    def forward(self, path, norm):
        feat, dt = features(path,norm)
        x = torch.as_tensor(feat,dtype=DTYPE)
        if self.kind == 'GRU':
            hs,_ = self.core(x.unsqueeze(0))
            y = self.out(hs[0]).squeeze(-1)
        elif self.kind == 'window':
            # W_k contains u_1..u_k only; 31 literal (0,0) prefix slots.
            u = torch.nn.functional.pad(x[:,1:],(0,0,31,0))
            windows = torch.stack([u[k:k+32].reshape(64) for k in range(len(x))])
            y = self.core(windows).squeeze(-1)
        else:
            xi = torch.zeros(4,dtype=DTYPE)
            out = []
            for k,width in enumerate(dt):
                count = math.ceil(float(width)/.05)
                h = float(width)/count
                require(0 < h <= .05, 'RNO actual substep cap')
                for j in range(count):
                    q = x[k,0]+(x[k,1]-x[k,0])*(j/count)
                    xi = xi+h*self.g(torch.cat((q.reshape(1),xi)))
                out.append(self.f(torch.cat((x[k,1:2],xi)))[0])
            y = torch.stack(out)
        return torch.cat((torch.zeros(1,dtype=DTYPE),y*norm['rms']))


def torch_evaluate(module, theta, path, norm, gradient=True):
    module.set_theta(theta)
    with torch.set_grad_enabled(gradient):
        pred = module(path,norm)
        target = torch.as_tensor(path['target'],dtype=DTYPE)
        den = torch.linalg.vector_norm(target/norm['rms'])
        require(float(den) > 0, 'Zero target norm')
        error = torch.linalg.vector_norm((pred-target)/norm['rms'])
        loss = error/den
        if gradient and float(error.detach()) > 0:
            gs = torch.autograd.grad(loss,tuple(module.parameters()))
            g = np.concatenate([v.detach().numpy().ravel() for v in gs])
        else:
            g = np.zeros(len(theta))
    values = pred.detach().numpy().copy()
    require(np.isfinite(float(loss.detach())) and np.all(np.isfinite(g)) and
            np.all(np.isfinite(values)), 'Non-finite torch model', 'nonfinite')
    return float(loss.detach()),g,values
