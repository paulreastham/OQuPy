"""Direct-TEMPO Lorentzian process tensors versus epsrel and dkmax.

Usage: python direct_tempo_scan.py EPSREL DKMAX [DKMAX ...]

Builds the process tensor for each dkmax at the given epsrel and prints the
build time and final infidelities of the constant control and the saved
optimum, next to those from the reference process tensor (epsrel 1e-7,
dkmax 500; see _common.REFERENCE_PT, written by
`python ../generate_opt_filtered.py --sd lorentzian`).
"""
import sys
import time
import dill
import numpy as np
from _common import REFERENCE_PT, load_rc, saved_optimum
import oqupy
import oqupy.operators as op

rc = load_rc()
wc = rc.omega_cutoff
dt = rc.base_dt*2
epsrel, dkmaxes = float(sys.argv[1]), [int(a) for a in sys.argv[2:]]
corr = oqupy.CustomSD(rc.lorentzian_sd(0.03, np.pi), cutoff=rc.w_max,
                      cutoff_type='hard')
bath = oqupy.Bath(op.sigma('z')/2, corr)
system = oqupy.ParameterizedSystem(lambda h: h*op.sigma('x'))
x = saved_optimum()
n = len(x)//2

def final_infidelity(pt, ctrl):
    r = oqupy.state_gradient(
        system=system, initial_state=op.spin_dm('mixed'),
        target_derivative=op.spin_dm('x-'), process_tensors=[pt],
        parameters=np.expand_dims(ctrl, 1), num_steps=n, only_dynamics=True,
        progress_type='silent')
    return 1-np.sum(r['final_state']*op.spin_dm('x-')).real

const = np.ones(2*n)*wc/2
with open(REFERENCE_PT, 'rb') as f:
    ref = dill.load(f)
print('reference (epsrel 1e-7, dkmax 500): const %.6e  opt %.6e'
      % (final_infidelity(ref, const), final_infidelity(ref, x)))
for dkmax in dkmaxes:
    t = time.time()
    pt = oqupy.TTITempo(bath, 0.0, oqupy.TempoParameters(
        dt=dt, epsrel=epsrel, dkmax=dkmax)).get_process_tensor(
            progress_type='silent')
    print('epsrel %g dkmax %3d: PT %.1fs  const %.6e  opt %.6e'
          % (epsrel, dkmax, time.time()-t, final_infidelity(pt, const),
             final_infidelity(pt, x)), flush=True)
