"""Score reset protocols with the RC model, for convergence checks.

Usage: python rc_reset_check.py LEVELS DKMAX DT_SCALE EPSREL PRE_TIME

Prints the residual-bath process tensor build time and the final infidelity
for (i) the constant control h_x = w_c/2 and (ii) the saved direct-TEMPO
Lorentzian optimum (resampled to the chosen dt). Direct-TEMPO values for
comparison: constant 2.294e-4 (epsrel 1e-7), optimum 2.634e-5 (epsrel 1e-7).
"""
import sys
import time
import numpy as np
from _common import load_rc, saved_optimum

rc = load_rc()
levels, dkmax = int(sys.argv[1]), int(sys.argv[2])
dt_scale, epsrel, pre = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])

x = np.repeat(saved_optimum(), int(round(2/dt_scale)))  # saved run: dt_scale 2
m = rc.RCModel(0.03, np.pi, levels, rc.base_dt*dt_scale, dkmax, epsrel, pre)
t = time.time()
m.compute_process_tensor()
t_pt = time.time()-t
t = time.time()
f_const = m.infidelity_and_gradient(np.ones(len(x))*rc.omega_cutoff/2,
                                    only_dynamics=True)[0]
f_opt = m.infidelity_and_gradient(x, only_dynamics=True)[0]
print('levels %d dkmax %3d dt_scale %g epsrel %g pre %g | PT %6.1fs dyn %5.1fs'
      ' | const %.5e  opt %.5e' % (levels, dkmax, dt_scale, epsrel, pre, t_pt,
                                   time.time()-t, f_const, f_opt), flush=True)
