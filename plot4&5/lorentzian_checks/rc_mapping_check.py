"""Check the reaction-coordinate mapping and the analytic propagator derivatives.

Prints Omega and lam, the max relative error of J reconstructed from
(Omega, lam, J_R), J and J_R at a few frequencies, and the difference between
the analytic (Frechet) propagator derivatives and numdifftools.
"""
import time
import numpy as np
from numdifftools import Jacobian
from scipy.linalg import expm
from _common import load_rc

rc = load_rc()
t = time.time()
m = rc.RCModel(0.03, np.pi, 3, rc.base_dt*2, 50, 1e-7, 3.0)
print('mapping built %.1fs: Omega/2pi=%.4f GHz (w_c/2pi=5), lam=%.4f, '
      'lam/(2 Omega)=%.4f' % (time.time()-t, m.big_omega/2/np.pi, m.lam,
                              m.lam/2/m.big_omega))
print('reconstructed J max rel. error %.2e' % rc.check_mapping(
    m.j_function, m.big_omega, m.lam, m.j_residual))
ws = np.array([0.1, 0.5, 1, 2, 3, 5, 10, 15])*rc.omega_cutoff
print('w/w_c:', ' '.join('%8g' % (w/rc.omega_cutoff) for w in ws))
print('J    :', ' '.join('%.2e' % m.j_function(w) for w in ws))
print('J_R  :', ' '.join('%.2e' % m.j_residual(w) for w in ws))

dt, p = m.dt, np.array([17.3, 1.0])
def prop(q):
    return expm(m.system.liouvillian(*q)*dt/2)
num = Jacobian(lambda q: prop(q).real)(p) + 1j*Jacobian(lambda q: prop(q).imag)(p)
an = m.system._propagator_derivatives(dt, p)
print('propagator derivative max |analytic - numdifftools|:',
      ['%.1e' % np.max(np.abs(an[i]-num[:, i, :])) for i in range(2)],
      '(scale %.1e)' % np.max(np.abs(an[0])))
