"""
Compute optimised reset protocols for filtered (structured) environments, as
used by plots 4 & 5 (plots_filtered.py, plots_lorentzian_tdvp.py).

Optimises the piecewise-constant control h_x(t) (H = h_x sigma_x, bath coupling
sigma_z/2, T = 0) to take the maximally mixed state to |x->, starting from the
constant control h_x = omega_c/2, for one of two spectral densities:

  gaussian:   J(w) = 2 alpha w exp(-(w - w_c)^2 / (2 sigma^2))
  lorentzian: J(w) = 2 alpha w  w^2 / (w^2 + (w_c^2/sigma - w^2/sigma)^2)
                     * exp(-w/w_c)

Writes
    opt/alpha{alpha}tmax{t_max}wc{f_c}sigma{f_sigma}{suffix}   (optimisation result)
    pt/alpha{alpha}wc{f_c}sigma{f_sigma}{suffix}.processTensor (process tensor, dill)
with frequencies in GHz (omega/2pi) and dots replaced by dashes.

The defaults for each spectral density reproduce a run stored in opt/:
  --sd gaussian   -> alpha0-013tmax11-0wc5-0sigma0-5filtered   (read by
                     plots_filtered.py): alpha 0.013, sigma/2pi 0.5,
                     dt = 1/(w_c sqrt(3) 2), dkmax 500, epsrel 1e-8
  --sd lorentzian -> alpha0-03tmax11-0wc5-0sigma0-5lorentzian: alpha 0.03,
                     sigma/2pi 0.5, dt twice as large, dkmax 500, epsrel 1e-7
Both use bounds [4 pi, 7 pi] and L-BFGS-B with at most 20 iterations. The
other runs in opt/ (suffix gaussian_filter) used --dt-scale 2 with dkmax 100
or 200 and various alpha and sigma. The gradient uses the exact derivative of
the half-step propagator (see propagator_derivatives below).

Usage:
    python generate_opt_filtered.py                        # gaussian defaults
    python generate_opt_filtered.py --sd lorentzian        # lorentzian defaults
    python generate_opt_filtered.py --sigma 0.25 --dt-scale 2 --dkmax 200 \\
        --suffix gaussian_filter                           # other settings
    python generate_opt_filtered.py --outdir DIR           # write opt/, pt/ under DIR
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
base_dt = 1./omega_cutoff/np.sqrt(3)/2
lbx_val = 2.0*np.pi*4.0/2
ubx_val = 2.0*np.pi*7.0/2  # divided by 2 because h_x = w_q/2
maxiter = 20

initial_state = op.spin_dm('mixed')
target_state = op.spin_dm('x-')
target_derivative = target_state.T

# Defaults for each spectral density (see module docstring).
DEFAULTS = {
    'gaussian': dict(alpha=0.013, sigma=0.5, dt_scale=1.0, dkmax=500,
                     epsrel=1e-8, suffix='filtered'),
    'lorentzian': dict(alpha=0.03, sigma=0.5, dt_scale=2.0, dkmax=500,
                       epsrel=1e-7, suffix='lorentzian'),
}


def make_correlations(sd, alpha, sigma):
    """Bath correlations for the chosen spectral density (sigma in rad/ns)."""
    if sd == 'gaussian':
        def j_function(w):
            return 2*alpha*w*np.exp(-(w-omega_cutoff)**2/2/sigma**2)
        # J is negligible above 5 w_c (a factor ~exp(-800) for sigma/2pi=0.5),
        # so a hard cutoff there is equivalent to integrating to infinity.
        return oqupy.CustomSD(j_function=j_function,
                              cutoff=5*omega_cutoff,
                              cutoff_type='hard',
                              temperature=temperature)
    if sd == 'lorentzian':
        def j_function(w):
            return 2*alpha*w*w**2/(w**2+(omega_cutoff**2/sigma-w**2/sigma)**2) \
                * np.exp(-w/omega_cutoff)
        # Integrate up to 20 w_c, where J is ~exp(-20) of its peak. (Using
        # oqupy's exponential cutoff instead integrates to infinity, but the
        # oscillatory tail then leaves ~1e-7 numerical noise in eta at long
        # times, which stops the process tensor compressing.)
        return oqupy.CustomSD(j_function=j_function,
                              cutoff=20*omega_cutoff,
                              cutoff_type='hard',
                              temperature=temperature)
    raise ValueError(sd)


def ghz(omega):
    return round(omega/2/np.pi, 2)


def pt_name(alpha, sigma, suffix):
    return 'alpha{}wc{}sigma{}{}'.format(
        alpha, ghz(omega_cutoff), ghz(sigma), suffix).replace('.', '-')


def opt_name(alpha, t_max, sigma, suffix):
    return 'alpha{}tmax{}wc{}sigma{}{}'.format(
        alpha, round(t_max, 3), ghz(omega_cutoff), ghz(sigma),
        suffix).replace('.', '-')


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
        x0=np.ones(num_params)*omega_cutoff/2,
        method='L-BFGS-B',
        jac=True,
        bounds=Bounds([lbx_val]*num_params, [ubx_val]*num_params),
        options={'disp': False, 'ftol': 1e-99, 'gtol': 1e-8,
                 'maxiter': maxiter},
        callback=callback)
    return result, convergence


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0],
        epilog='Options left unset take the defaults for the chosen --sd.')
    parser.add_argument('--sd', choices=sorted(DEFAULTS), default='gaussian',
                        help='spectral density (default: gaussian)')
    parser.add_argument('--alpha', type=float, nargs='+',
                        help='couplings')
    parser.add_argument('--sigma', type=float, nargs='+',
                        help='filter widths in GHz, i.e. sigma/2pi')
    parser.add_argument('--tmax', type=float, nargs='+', default=[11.0],
                        help='protocol times in ns (default: 11.0)')
    parser.add_argument('--dt-scale', type=float,
                        help='time step in units of 1/(w_c sqrt(3) 2)')
    parser.add_argument('--dkmax', type=int, help='TEMPO memory cutoff')
    parser.add_argument('--epsrel', type=float, help='TEMPO SVD tolerance')
    parser.add_argument('--suffix', help='suffix for output file names')
    parser.add_argument('--outdir', default=SCRIPT_DIR,
                        help='directory to hold opt/ and pt/ '
                             '(default: this script\'s directory)')
    args = parser.parse_args()

    defaults = DEFAULTS[args.sd]
    alphas = args.alpha or [defaults['alpha']]
    sigmas = args.sigma or [defaults['sigma']]
    dt = base_dt*(args.dt_scale or defaults['dt_scale'])
    dkmax = args.dkmax or defaults['dkmax']
    epsrel = args.epsrel or defaults['epsrel']
    suffix = args.suffix or defaults['suffix']

    opt_dir = os.path.join(args.outdir, 'opt')
    pt_dir = os.path.join(args.outdir, 'pt')
    os.makedirs(opt_dir, exist_ok=True)
    os.makedirs(pt_dir, exist_ok=True)

    for alpha in alphas:
        for sigma_ghz in sigmas:
            sigma = 2.0*np.pi*sigma_ghz
            bath = oqupy.Bath(op.sigma("z")/2.0,
                              make_correlations(args.sd, alpha, sigma))
            parameters = oqupy.TempoParameters(dt=dt, epsrel=epsrel,
                                               dkmax=dkmax)

            start = time.time()
            process_tensor = oqupy.TTITempo(
                bath, start_time=0.0, parameters=parameters
                ).get_process_tensor(progress_type='silent')
            print('{} alpha={} sigma/2pi={}: process tensor in {:.1f} s'
                  .format(args.sd, alpha, sigma_ghz, time.time()-start),
                  flush=True)
            with open(os.path.join(pt_dir, pt_name(alpha, sigma, suffix)
                                   + '.processTensor'), 'wb') as pt_file:
                dill.dump(process_tensor, pt_file)

            for t_max in args.tmax:
                num_steps = int(t_max/dt)
                start = time.time()
                result, convergence = optimise(process_tensor, num_steps)

                dict_run = {'optimization_result': result,
                            'optimization_convergence': convergence,
                            'parameters': parameters}
                name_path = os.path.join(
                    opt_dir, opt_name(alpha, t_max, sigma, suffix))
                with open(name_path, 'wb') as opt_file:
                    pickle.dump(dict_run, opt_file)

                print('  t_max={:.4g} ({} steps): infidelity {:.4e} -> '
                      '{:.4e}, {} iterations, {:.1f} s -> {}'.format(
                          t_max, num_steps,
                          convergence[1] if len(convergence) > 1 else np.nan,
                          result.fun, result.nit, time.time()-start,
                          os.path.basename(name_path)),
                      flush=True)


if __name__ == '__main__':
    main()
