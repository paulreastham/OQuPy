"""Pure-dephasing test against the exact result, for RC or direct TEMPO.

Usage: python dephasing_check.py EPSREL DKMAX PRE_TIME {rc,direct}

With h_x = 0 and the qubit starting in |+>, <sigma_x>(t) = exp(-Phi(t)) with
Phi(t) = int J(w) (1 - cos wt) / w^2 dw. Prints 1 - <sigma_x> exact and
computed at t = 0.1, 0.3, 0.6, 1, 2, 3 ns (dt = 2/(w_c sqrt(3) 2)).
"""
import sys
import time
import numpy as np
from scipy import integrate
from _common import load_rc
import oqupy
import oqupy.operators as op

rc = load_rc()
epsrel, dkmax, pre, mode = float(sys.argv[1]), int(sys.argv[2]), \
    float(sys.argv[3]), sys.argv[4]
dt = rc.base_dt*2
nsteps = int(3.0/dt)
J = rc.lorentzian_sd(0.03, np.pi)

def phi(t):
    return integrate.quad(lambda w: J(w)*(1-np.cos(w*t))/w**2, 0, rc.w_max,
                          points=[rc.omega_cutoff], limit=2000)[0]

ts = np.array([0.1, 0.3, 0.6, 1.0, 2.0, 3.0])
exact = np.exp(-np.array([phi(t) for t in ts]))
start = time.time()
if mode == 'rc':
    m = rc.RCModel(0.03, np.pi, 3, dt, dkmax, epsrel, pre)
    m.compute_process_tensor()
    m.initial_state = np.kron(op.spin_dm('x+'), np.diag([1.0, 0, 0]))
    params = m.full_parameters(np.zeros(2*nsteps))
    res = oqupy.state_gradient(
        system=m.system, initial_state=m.initial_state,
        target_derivative=m.target_derivative,
        process_tensors=[m.process_tensor], parameters=params,
        num_steps=len(params)//2, only_dynamics=True, progress_type='silent')
    t, sx = res['dynamics'].expectations(
        np.kron(op.sigma('x'), np.identity(3)), real=True)
    t = t - m.n_pre*dt
else:
    corr = oqupy.CustomSD(J, cutoff=rc.w_max, cutoff_type='hard')
    pt = oqupy.TTITempo(oqupy.Bath(op.sigma('z')/2, corr), 0.0,
                        oqupy.TempoParameters(dt=dt, epsrel=epsrel,
                                              dkmax=dkmax)
                        ).get_process_tensor(progress_type='silent')
    system = oqupy.ParameterizedSystem(lambda h: h*op.sigma('x'))
    res = oqupy.state_gradient(
        system=system, initial_state=op.spin_dm('x+'),
        target_derivative=op.spin_dm('x+'), process_tensors=[pt],
        parameters=np.zeros((2*nsteps, 1)), num_steps=nsteps,
        only_dynamics=True, progress_type='silent')
    t, sx = res['dynamics'].expectations(op.sigma('x'), real=True)
got = np.interp(ts, t, sx)
print('%s epsrel %g dkmax %d pre %g (%.0fs)' % (mode, epsrel, dkmax, pre,
                                               time.time()-start))
print('  t (ns)  :', ' '.join('%10g' % t for t in ts))
print('  exact   :', ' '.join('%.4e' % (1-e) for e in exact))
print('  computed:', ' '.join('%.4e' % (1-g) for g in got))
