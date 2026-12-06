"""Profile the RC residual-bath process tensor build: eta decay and bond rank.

Usage: python rc_pt_profile.py DKMAX EPSREL   (dt = 2/(w_c sqrt(3) 2), 3 levels)
"""
import sys
import time
import numpy as np
from _common import load_rc
import oqupy

rc = load_rc()
dkmax, epsrel = int(sys.argv[1]), float(sys.argv[2])
m = rc.RCModel(0.03, np.pi, 3, rc.base_dt*2, dkmax, epsrel, 3.0)
t = time.time()
eta = [m.bath.correlations.correlation_2d_integral(m.dt, k*m.dt)
       for k in range(1, dkmax)]
print('eta integrals %.1fs' % (time.time()-t))
print('|eta_k|:', ', '.join('k=%d %.1e' % (k, abs(eta[k-1]))
                            for k in [1, 2, 5, 10, 20, 49, 99] if k < dkmax))
backend = oqupy.TTITempo(m.bath, 0.0, m.parameters)._backend_instance
backend.initialize()
t = time.time()
while backend.compute_step():
    if backend.step % 10 == 0:
        print('step %d  rank %d  %.1fs' % (backend.step,
                                          backend._sAB.shape[0],
                                          time.time()-t), flush=True)
print('done %.1fs, final rank %d' % (time.time()-t, backend._sAB.shape[0]))
