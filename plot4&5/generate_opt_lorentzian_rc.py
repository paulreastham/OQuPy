"""
Optimised reset protocols for the Lorentzian environment of plots 4 & 5, using
an exact reaction-coordinate (RC) mapping instead of TEMPO on the original bath.

Why: the Lorentzian spectral density

    J(w) = 2 alpha w  w^2 / (w^2 + (w_c^2 - w^2)^2 / sigma^2)  exp(-w/w_c)

is sharply peaked at w_c (half-width sigma/2), so its correlations ring at w_c
for many ns. Direct TEMPO then needs dkmax ~ 500 and epsrel <= 1e-7, building
the process tensor takes ~10-20 min, and results are still not converged in
epsrel. Here the resonance becomes an explicit damped mode, and TEMPO only
handles a smooth, short-memory residual bath.

Mapping (exact for the linear bath; no fitting). The original coupling
(sigma_z/2) X, with <X(t)X> = int J(w) exp(-iwt) dw (oqupy's convention), is
replaced by

    H = h_x sigma_x + lam (sigma_z/2) (a + a^dag) + Omega a^dag a
        + (a + a^dag) X_R ,          <X_R(t) X_R> = int J_R(w) exp(-iwt) dw

where, with M_n = int w^n J(w) dw and K0(w) = P int J(v) 2v/(v^2-w^2) dv
+ i pi J(w) the bath response function,

    Omega^2 = M_3 / M_1,   lam^2 = M_1 / Omega,
    J_R(w)  = lam^2 J(w) / |K0(w)|^2 .

This makes lam^2 <x x> response of the RC + residual bath equal K0 at all
frequencies; check_mapping() verifies this numerically. Approximations that
remain, and should be checked: the RC Fock truncation (--levels), TEMPO
convergence for the residual bath (--dkmax, --epsrel, --dt-scale), and the
initial state. The original problem starts from the bath vacuum, which in the
RC picture is the correlated ground state of RC + residual bath; this is
prepared by relaxing the RC with the qubit decoupled for --pre-time ns before
the protocol (the maximally mixed qubit is unaffected by that stage).

Writes opt/alpha{alpha}tmax{t_max}wc{f_c}sigma{f_sigma}lorentzian_rc with the
same dictionary layout as the other generators; optimization_result.x holds the
h_x controls for the protocol only (2 per time step).

Usage:
    python generate_opt_lorentzian_rc.py                  # defaults
    python generate_opt_lorentzian_rc.py --levels 4 --dkmax 100
    python generate_opt_lorentzian_rc.py --outdir DIR
"""

import argparse
import os
import pickle
import time
import warnings

import numpy as np
from scipy import integrate
from scipy.interpolate import CubicSpline
from scipy.linalg import expm_frechet
from scipy.optimize import minimize, Bounds

import oqupy
import oqupy.operators as op

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -- fixed parameters ---------------------------------------------------------
omega_cutoff = 2.0*np.pi*5.0
temperature = 0.0
base_dt = 1./omega_cutoff/np.sqrt(3)/2
w_max = 20*omega_cutoff     # J and J_R are negligible beyond this
lbx_val = 2.0*np.pi*4.0/2
ubx_val = 2.0*np.pi*7.0/2   # divided by 2 because h_x = w_q/2
maxiter = 20

target_state = op.spin_dm('x-')


def lorentzian_sd(alpha, sigma):
    def j_function(w):
        return 2*alpha*w**3/(w**2+(omega_cutoff**2-w**2)**2/sigma**2) \
            * np.exp(-w/omega_cutoff)
    return j_function


def response(j_function, w):
    """K0(w) = P int_0^w_max J(v) 2v/(v^2-w^2) dv + i pi J(w), for w > 0."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', integrate.IntegrationWarning)
        # 2v/(v^2-w^2) = 1/(v-w) + 1/(v+w); the first is a Cauchy integral.
        pv = integrate.quad(j_function, 0, w_max, weight='cauchy', wvar=w,
                            limit=1000)[0]
        reg = integrate.quad(lambda v: j_function(v)/(v+w), 0, w_max,
                             points=[omega_cutoff], limit=1000)[0]
    return pv + reg + 1j*np.pi*j_function(w)


def rc_mapping(j_function, n_grid=3000):
    """Return (Omega, lam, J_R) for the exact reaction-coordinate mapping."""
    m1 = integrate.quad(lambda w: w*j_function(w), 0, w_max,
                        points=[omega_cutoff], limit=1000)[0]
    m3 = integrate.quad(lambda w: w**3*j_function(w), 0, w_max,
                        points=[omega_cutoff], limit=1000)[0]
    big_omega = np.sqrt(m3/m1)
    lam = np.sqrt(m1/big_omega)

    grid = np.linspace(0, w_max, n_grid)
    j_r = np.zeros(n_grid)
    # J_R(0) = 0, and J is negligible at w_max (also a quad limit), so
    # leave both end points at zero.
    for i, w in enumerate(grid[1:-1], start=1):
        j_r[i] = lam**2*j_function(w)/abs(response(j_function, w))**2
    spline = CubicSpline(grid, j_r)

    def j_residual(w):
        return np.clip(spline(w), 0.0, None)
    return big_omega, lam, j_residual


def check_mapping(j_function, big_omega, lam, j_residual, n_check=200):
    """Max relative error of the J reconstructed from (Omega, lam, J_R)."""
    ws = np.linspace(0.05, 3, n_check)*omega_cutoff
    j_orig = np.array([j_function(w) for w in ws])
    j_back = []
    for w in ws:
        k_r = response(j_residual, w)
        chi0 = 2*big_omega/(big_omega**2-w**2)
        j_back.append(lam**2*np.imag(chi0/(1-chi0*k_r))/np.pi)
    mask = j_orig > 1e-3*j_orig.max()
    return np.max(np.abs(np.array(j_back)[mask]-j_orig[mask])/j_orig[mask])


class RCModel:
    """Qubit + reaction coordinate, with a residual bath on the RC."""

    def __init__(self, alpha, sigma, levels, dt, dkmax, epsrel,
                 pre_time, n_grid=3000):
        self.j_function = lorentzian_sd(alpha, sigma)
        self.big_omega, self.lam, self.j_residual = rc_mapping(
            self.j_function, n_grid)
        self.dt = dt
        self.levels = levels
        self.n_pre = int(round(pre_time/dt))

        a = op.destroy(levels)
        x = a + a.conj().T
        n_op = a.conj().T @ a
        eye_q, eye_rc = np.identity(2), np.identity(levels)
        self._h_x = np.kron(op.sigma('x'), eye_rc)
        self._h_c = self.lam*np.kron(op.sigma('z')/2, x)
        self._h_rc = self.big_omega*np.kron(eye_q, n_op)

        def hamiltonian(hx, coupling_on):
            return hx*self._h_x + coupling_on*self._h_c + self._h_rc

        # The Liouvillian is affine in both parameters, so
        # d/dp exp(L dt/2) is the Frechet derivative of expm along dL/dp.
        plain = oqupy.ParameterizedSystem(hamiltonian)
        l00 = plain.liouvillian(0.0, 0.0)
        self._dl = [plain.liouvillian(1.0, 0.0)-l00,
                    plain.liouvillian(0.0, 1.0)-l00]

        def propagator_derivatives(dt, params):
            arg = plain.liouvillian(*params)*dt/2.0
            return [expm_frechet(arg, dl*dt/2.0, compute_expm=False)
                    for dl in self._dl]

        self.system = oqupy.ParameterizedSystem(
            hamiltonian, propagator_derivatives=propagator_derivatives)

        correlations = oqupy.CustomSD(j_function=self.j_residual,
                                      cutoff=w_max,
                                      cutoff_type='hard',
                                      temperature=temperature)
        self.bath = oqupy.Bath(np.kron(eye_q, x), correlations)
        self.parameters = oqupy.TempoParameters(dt=dt, epsrel=epsrel,
                                                dkmax=dkmax)

        ground = np.zeros((levels, levels))
        ground[0, 0] = 1.0
        self.initial_state = np.kron(op.spin_dm('mixed'), ground)
        self.target_derivative = np.kron(target_state, eye_rc).T
        self.process_tensor = None

    def compute_process_tensor(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', integrate.IntegrationWarning)
            self.process_tensor = oqupy.TTITempo(
                self.bath, start_time=0.0, parameters=self.parameters
                ).get_process_tensor(progress_type='silent')

    def full_parameters(self, hx):
        """(2(n_pre+n), 2) array: decoupled pre-relaxation, then protocol."""
        pre = np.tile([omega_cutoff/2, 0.0], (2*self.n_pre, 1))
        prot = np.column_stack([hx, np.ones(len(hx))])
        return np.vstack([pre, prot])

    def infidelity_and_gradient(self, hx, only_dynamics=False):
        """Infidelity 1 - <x-|rho_q|x-> after the protocol hx (2 per step),
        its gradient w.r.t. hx, and the dynamics (including pre-relaxation)."""
        params = self.full_parameters(hx)
        res = oqupy.state_gradient(
            system=self.system,
            initial_state=self.initial_state,
            target_derivative=self.target_derivative,
            process_tensors=[self.process_tensor],
            parameters=params,
            num_steps=len(params)//2,
            only_dynamics=only_dynamics,
            progress_type='silent')
        fidelity = np.sum(res['final_state']*self.target_derivative).real
        grad = None if only_dynamics else \
            -res['gradient'][2*self.n_pre:, 0].real
        return 1-fidelity, grad, res['dynamics']

    def qubit_infidelity_trajectory(self, hx):
        """Times (from protocol start) and 1 - P(x-) of the reduced qubit."""
        _, _, dynamics = self.infidelity_and_gradient(hx, only_dynamics=True)
        t, p = dynamics.expectations(np.kron(target_state, np.identity(
            self.levels)), real=True)
        t0 = self.n_pre*self.dt
        keep = t >= t0 - 1e-12
        return t[keep]-t0, 1-p[keep]


def optimise(model, num_steps):
    last = {}

    def fun(hx):
        f, g, _ = model.infidelity_and_gradient(hx)
        last['x'], last['f'] = hx.copy(), f
        return f, g

    convergence = [np.inf]

    def callback(x):
        if 'x' in last and np.array_equal(x, last['x']):
            convergence.append(last['f'])
        else:
            convergence.append(fun(x)[0])

    num_params = 2*num_steps
    result = minimize(
        fun=fun,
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
    parser.add_argument('--alpha', type=float, default=0.03)
    parser.add_argument('--sigma', type=float, default=0.5,
                        help='Lorentzian width parameter in GHz (sigma/2pi)')
    parser.add_argument('--tmax', type=float, nargs='+', default=[11.0],
                        help='protocol times in ns (default: 11.0)')
    parser.add_argument('--levels', type=int, default=3,
                        help='RC Fock levels (default: 3)')
    parser.add_argument('--dt-scale', type=float, default=2.0,
                        help='time step in units of 1/(w_c sqrt(3) 2) '
                             '(default: 2, as for the TEMPO Lorentzian run)')
    parser.add_argument('--dkmax', type=int, default=50,
                        help='TEMPO memory cutoff for the residual bath')
    parser.add_argument('--epsrel', type=float, default=1e-7)
    parser.add_argument('--pre-time', type=float, default=3.0,
                        help='RC relaxation time before the protocol, ns')
    parser.add_argument('--outdir', default=SCRIPT_DIR,
                        help='directory to hold opt/ (default: this '
                             'script\'s directory)')
    args = parser.parse_args()

    start = time.time()
    model = RCModel(args.alpha, 2*np.pi*args.sigma, args.levels,
                    base_dt*args.dt_scale, args.dkmax, args.epsrel,
                    args.pre_time)
    err = check_mapping(model.j_function, model.big_omega, model.lam,
                        model.j_residual)
    print('RC mapping: Omega/2pi = {:.4f} GHz, lam = {:.4f} rad/ns, '
          'reconstructed J max rel. error {:.1e} ({:.1f} s)'.format(
              model.big_omega/2/np.pi, model.lam, err, time.time()-start),
          flush=True)

    start = time.time()
    model.compute_process_tensor()
    print('residual-bath process tensor in {:.1f} s'.format(
        time.time()-start), flush=True)

    opt_dir = os.path.join(args.outdir, 'opt')
    os.makedirs(opt_dir, exist_ok=True)
    for t_max in args.tmax:
        num_steps = int(t_max/model.dt)
        start = time.time()
        result, convergence = optimise(model, num_steps)
        name = 'alpha{}tmax{}wc{}sigma{}lorentzian_rc'.format(
            args.alpha, round(t_max, 3), round(omega_cutoff/2/np.pi, 2),
            round(args.sigma, 2)).replace('.', '-')
        dict_run = {'optimization_result': result,
                    'optimization_convergence': convergence,
                    'parameters': model.parameters,
                    'rc': {'levels': args.levels, 'Omega': model.big_omega,
                           'lam': model.lam, 'pre_time': args.pre_time}}
        with open(os.path.join(opt_dir, name), 'wb') as opt_file:
            pickle.dump(dict_run, opt_file)
        print('  t_max={:.4g} ({} steps): infidelity {:.4e} -> {:.4e}, '
              '{} iterations, {:.1f} s -> {}'.format(
                  t_max, num_steps,
                  convergence[1] if len(convergence) > 1 else np.nan,
                  result.fun, result.nit, time.time()-start, name),
              flush=True)


if __name__ == '__main__':
    main()
