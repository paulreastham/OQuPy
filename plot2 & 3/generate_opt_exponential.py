"""
Compute the optimised reset protocols used by plots 2 & 3 (plots_exponential.py).

Optimises the piecewise-constant control h_x(t) (H = h_x sigma_x, bath coupling
sigma_z/2, Ohmic with exponential cutoff, T = 0) to take the maximally mixed
state to |x->, starting from the constant control h_x = omega_q0/2, for each
requested initial qubit frequency omega_q0.

Writes
    opt/alpha{alpha}tmax{t_max}wc{f_c}wq0{f_q0}exponential   (optimisation result)
    pt/alpha{alpha}wc{f_c}wq0{f_q0}exponential.processTensor  (process tensor, dill)
with frequencies in GHz (omega/2pi) and dots replaced by dashes. plots_exponential.py
reads both.

The default settings reproduce those stored in the existing opt files: alpha =
0.03, t_max = 11, omega_c/2pi = 5, omega_q0/2pi = 5 and 6, dt = 1/(omega_c
sqrt(3) 2), dkmax = 5000, epsrel = 1e-8, bounds [4 pi, 7 pi], L-BFGS-B with at
most 20 iterations. The gradient uses the exact derivative of the half-step
propagator (see propagator_derivatives below) rather than numerical
differentiation.

Usage:
    python generate_opt_exponential.py                  # defaults above
    python generate_opt_exponential.py --wq0 5          # one initial frequency
    python generate_opt_exponential.py --tmax 0.495     # other protocol time(s)
    python generate_opt_exponential.py --outdir DIR     # write opt/ and pt/ under DIR
"""

import argparse
import os
import pickle
import time

import dill
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize, Bounds

import oqupy
import oqupy.operators as op

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -- fixed parameters ---------------------------------------------------------
omega_cutoff = 2.0*np.pi*5.0
temperature = 0.0
dt = 1./omega_cutoff/np.sqrt(3)/2
dkmax = 5000
epsrel = 10**(-8)
lbx_val = 2.0*np.pi*4.0/2
ubx_val = 2.0*np.pi*7.0/2  # divided by 2 because h_x = w_q/2
maxiter = 20

initial_state = op.spin_dm('mixed')
target_state = op.spin_dm('x-')
target_derivative = target_state.T


def ghz(omega):
    return round(omega/2/np.pi, 2)


def pt_name(alpha, wq0):
    return 'alpha{}wc{}wq0{}exponential'.format(
        alpha, ghz(omega_cutoff), ghz(wq0)).replace('.', '-')


def opt_name(alpha, t_max, wq0):
    return 'alpha{}tmax{}wc{}wq0{}exponential'.format(
        alpha, round(t_max, 3), ghz(omega_cutoff), ghz(wq0)).replace('.', '-')


def hamiltonian(hx):
    return hx*op.sigma('x')


# The Liouvillian is linear in the control, L(h) = h L1, so the half-step
# propagator exp(h L1 dt/2) has the exact derivative (dt/2) L1 exp(h L1 dt/2).
# Supplying it avoids the (much slower) numdifftools finite differences that
# ParameterizedSystem uses by default.
L1 = oqupy.ParameterizedSystem(hamiltonian).liouvillian(1.0)


def propagator_derivatives(dt, params):
    """Derivatives of the half-step propagator w.r.t. each parameter."""
    return [0.5*dt*L1 @ expm(params[0]*L1*dt/2.0)]


system = oqupy.ParameterizedSystem(
    hamiltonian, propagator_derivatives=propagator_derivatives)


def optimise(process_tensor, num_steps, wq0):
    """Run L-BFGS-B for one protocol. Returns (result, convergence)."""

    last = {}

    def infidelity_and_gradient(paras):
        grad_dict = oqupy.state_gradient(
            system=system,
            initial_state=initial_state,
            target_derivative=target_derivative.T,
            process_tensors=[process_tensor],
            parameters=np.expand_dims(paras, 1),
            num_steps=num_steps,
            progress_type='silent')
        fidelity = np.sum(grad_dict['final_state']*target_derivative.T)
        infidelity = 1 - fidelity.real
        last['x'], last['f'] = paras.copy(), infidelity
        return infidelity, (-1.0*grad_dict['gradient'].real)

    # Record the objective at the end of each iteration. L-BFGS-B passes the
    # accepted point, which is the last one evaluated, so reuse that value
    # rather than recomputing the gradient.
    convergence = [np.inf]

    def callback(x):
        if 'x' in last and np.array_equal(x, last['x']):
            convergence.append(last['f'])
        else:
            convergence.append(infidelity_and_gradient(x)[0])

    num_params = 2*num_steps
    result = minimize(
        fun=infidelity_and_gradient,
        x0=np.ones(num_params)*wq0/2,
        method='L-BFGS-B',
        jac=True,
        bounds=Bounds([lbx_val]*num_params, [ubx_val]*num_params),
        options={'disp': False, 'ftol': 1e-99, 'gtol': 1e-8,
                 'maxiter': maxiter},
        callback=callback)
    return result, convergence


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--alpha', type=float, nargs='+', default=[0.03],
                        help='couplings (default: 0.03)')
    parser.add_argument('--tmax', type=float, nargs='+', default=[11.0],
                        help='protocol times in ns (default: 11.0)')
    parser.add_argument('--wq0', type=float, nargs='+', default=[5.0, 6.0],
                        help='initial qubit frequencies in GHz, i.e. '
                             'omega_q0/2pi (default: 5 6)')
    parser.add_argument('--outdir', default=SCRIPT_DIR,
                        help='directory to hold opt/ and pt/ '
                             '(default: this script\'s directory)')
    args = parser.parse_args()

    opt_dir = os.path.join(args.outdir, 'opt')
    pt_dir = os.path.join(args.outdir, 'pt')
    os.makedirs(opt_dir, exist_ok=True)
    os.makedirs(pt_dir, exist_ok=True)

    for alpha in args.alpha:
        correlations = oqupy.PowerLawSD(alpha=alpha,
                                        zeta=1,
                                        cutoff=omega_cutoff,
                                        cutoff_type='exponential',
                                        temperature=temperature)
        bath = oqupy.Bath(op.sigma("z")/2.0, correlations)
        parameters = oqupy.TempoParameters(dt=dt, epsrel=epsrel, dkmax=dkmax)

        start = time.time()
        process_tensor = oqupy.TTITempo(
            bath, start_time=0.0, parameters=parameters).get_process_tensor(
                progress_type='silent')
        print('alpha={}: process tensor in {:.1f} s'.format(
            alpha, time.time()-start), flush=True)

        for wq0_ghz in args.wq0:
            wq0 = 2.0*np.pi*wq0_ghz

            # The process tensor does not depend on wq0, but
            # plots_exponential.py looks it up by a name that includes it.
            with open(os.path.join(pt_dir, pt_name(alpha, wq0)
                                   + '.processTensor'), 'wb') as pt_file:
                dill.dump(process_tensor, pt_file)

            for t_max in args.tmax:
                num_steps = int(t_max/dt)
                start = time.time()
                result, convergence = optimise(process_tensor, num_steps, wq0)

                dict_run = {'optimization_result': result,
                            'optimization_convergence': convergence,
                            'parameters': parameters}
                name_path = os.path.join(opt_dir, opt_name(alpha, t_max, wq0))
                with open(name_path, 'wb') as opt_file:
                    pickle.dump(dict_run, opt_file)

                print('  wq0/2pi={} t_max={:.4g} ({} steps): infidelity '
                      '{:.4e} -> {:.4e}, {} iterations, {:.1f} s -> {}'.format(
                          wq0_ghz, t_max, num_steps,
                          convergence[1] if len(convergence) > 1 else np.nan,
                          result.fun, result.nit, time.time()-start,
                          os.path.basename(name_path)),
                      flush=True)


if __name__ == '__main__':
    main()
