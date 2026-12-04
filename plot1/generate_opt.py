"""
Compute the optimised reset protocols used by plot1 (generate_plot_data.py).

For each coupling alpha and each protocol time t_max in
np.linspace(0, 0.33/alpha, 11)[1:], optimise the piecewise-constant control
h_x(t) (H = h_x sigma_x, bath coupling sigma_z/2, Ohmic with exponential cutoff,
T = 0) to take the maximally mixed state to |x->, and pickle the result to
plot1/opt/alpha{alpha}tmax{t_max} (dots replaced by dashes).

The settings reproduce those stored in the existing plot1/opt files: dkmax =
50000, dt = 1/(omega_c sqrt(3) 4) (ten times smaller for alpha >= 0.6),
epsrel = 1e-10 for alpha = 0.003 and 1e-8 otherwise, bounds [4 pi, 7 pi],
initial control omega_c/2, L-BFGS-B with at most 20 iterations. The gradient
uses the exact derivative of the half-step propagator (see
propagator_derivatives below) rather than numerical differentiation.

Usage:
    python generate_opt.py                        # all alphas and t_max values
    python generate_opt.py --alpha 0.03           # one alpha
    python generate_opt.py --alpha 0.3 --tmax-index 0 1   # first two t_max values
    python generate_opt.py --outdir /some/dir     # write somewhere else
"""

import argparse
import os
import pickle
import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize, Bounds

import oqupy
import oqupy.operators as op

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -- fixed physical parameters -------------------------------------------------
omega_cutoff = 2.0*np.pi*5.0
temperature = 0.0
dkmax = 50000
lbx_val = 1.0*np.pi*4.0
ubx_val = 1.0*np.pi*7.0
maxiter = 20

initial_state = op.spin_dm('mixed')
target_state = op.spin_dm('x-')
target_derivative = target_state.T

alpha_list = [0.003, 0.03, 0.3, 0.6, 1.2]


def tempo_settings(alpha):
    """(dt, epsrel) used for each alpha; matches generate_plot_data.py."""
    dt = 1./omega_cutoff/np.sqrt(3)/4
    if alpha <= 0.003:
        return dt, 10**(-10)       # needed to converge alpha = 0.003
    if alpha >= 0.6:
        return dt/10, 10**(-8)     # needed for alpha = 0.6, 1.2
    return dt, 10**(-8)


def t_max_values(alpha):
    return np.linspace(0, 0.33/alpha, 11)[1:]


def output_name(alpha, t_max):
    return 'alpha{}tmax{}'.format(alpha, round(t_max, 3)).replace('.', '-')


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


def optimise(process_tensor, num_steps):
    """Run L-BFGS-B for one protocol time. Returns (result, convergence)."""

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
        x0=np.ones(num_params)*omega_cutoff/2,
        method='L-BFGS-B',
        jac=True,
        bounds=Bounds([lbx_val]*num_params, [ubx_val]*num_params),
        options={'disp': False, 'ftol': 1e-99, 'gtol': 1e-8,
                 'maxiter': maxiter},
        callback=callback)
    return result, convergence


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--alpha', type=float, nargs='+', default=alpha_list,
                        help='couplings to run (default: all)')
    parser.add_argument('--tmax-index', type=int, nargs='+', default=None,
                        help='indices 0-9 into the t_max grid (default: all)')
    parser.add_argument('--outdir', default=os.path.join(SCRIPT_DIR, 'opt'),
                        help='output directory (default: plot1/opt)')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    for alpha in args.alpha:
        dt, epsrel = tempo_settings(alpha)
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

        t_maxs = t_max_values(alpha)
        indices = range(len(t_maxs)) if args.tmax_index is None \
            else args.tmax_index
        for i in indices:
            t_max = t_maxs[i]
            num_steps = int(t_max/dt)
            start = time.time()
            result, convergence = optimise(process_tensor, num_steps)

            dict_run = {'optimization_result': result,
                        'optimization_convergence': convergence,
                        'parameters': parameters}
            name_path = os.path.join(args.outdir, output_name(alpha, t_max))
            with open(name_path, 'wb') as opt_file:
                pickle.dump(dict_run, opt_file)

            print('  t_max={:.4g} ({} steps): infidelity {:.4e} -> {:.4e}, '
                  '{} iterations, {:.1f} s -> {}'.format(
                      t_max, num_steps, convergence[1] if len(convergence) > 1
                      else np.nan, result.fun, result.nit,
                      time.time()-start, os.path.basename(name_path)),
                  flush=True)


if __name__ == '__main__':
    main()
