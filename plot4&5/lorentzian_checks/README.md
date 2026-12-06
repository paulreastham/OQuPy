# Lorentzian convergence checks

Scripts used to test whether optimised reset protocols for the Lorentzian
environment (plots 4 & 5) are converged, with direct TEMPO
(`../generate_opt_filtered.py --sd lorentzian`) and with the reaction-coordinate
model (`../generate_opt_lorentzian_rc.py`). All paths are relative to this
folder; run them from anywhere.

| script | what it checks |
|---|---|
| `rc_mapping_check.py` | RC mapping (Omega, lam, reconstructed J) and analytic propagator derivatives |
| `dephasing_check.py` | pure dephasing (h_x = 0) against the exact result, RC or direct TEMPO |
| `rc_reset_check.py` | final reset infidelity (constant control, saved optimum) with the RC model |
| `rc_convergence_grid.sh` | `rc_reset_check.py` over a grid of settings, logging to `logs/` |
| `rc_pt_profile.py` | decay of the residual-bath eta and bond rank while building the RC process tensor |
| `direct_tempo_scan.py` | direct-TEMPO process tensors versus epsrel and dkmax |

`direct_tempo_scan.py` needs the reference process tensor
`../pt/alpha0-03wc5-0sigma0-5lorentzian.processTensor` (epsrel 1e-7, dkmax 500,
about 20 min to build): `python ../generate_opt_filtered.py --sd lorentzian`.

Findings so far (alpha 0.03, sigma/2pi 0.5 GHz, t_max 11 ns):

- Direct TEMPO is not converged in epsrel at 1e-7. Constant-control / optimum
  infidelity: 4.41e-4 / 2.10e-4 (1e-6), 2.71e-4 / 4.28e-5 (3e-7),
  2.54e-4 / 4.77e-5 (2e-7), 2.42e-4 / 3.74e-5 (1.5e-7), 2.29e-4 / 2.63e-5
  (1e-7, ~20 min process tensor). dkmax 500 is needed (100 and 50 are far off).
- The RC mapping is exact to ~1e-9 and reproduces pure dephasing to a few %.
- RC reset infidelities (3 levels, 3 ns pre-relaxation), constant / optimum,
  with total run time for both dynamics:

  | dt_scale | dkmax | epsrel | constant | optimum | time |
  |---|---|---|---|---|---|
  | 2   | 50  | 1e-6 | 1.68e-3 | 1.48e-3 | 27 s |
  | 2   | 50  | 1e-7 | 1.61e-3 | 1.41e-3 | 7 min |
  | 1   | 50  | 1e-6 | 4.50e-4 | 2.66e-4 | 50 s |
  | 1   | 100 | 1e-7 | 2.48e-4 | 7.09e-5 | 2 min |
  | 1   | 100 | 3e-8 | 2.01e-4 | 2.49e-5 | 6.2 h |
  | 0.5 | 100 | 1e-6 | 1.85e-3 | 1.79e-3 | 1 min |
  | 0.5 | 200 | 1e-7 | 2.93e-4 | 1.26e-4 | 4 min |

  dt_scale 2 has large Trotter error (the residual bath extends to ~15 w_c).
  At finer dt the results are still moving with epsrel, and smaller dt makes
  that worse (more steps, so more accumulated truncation error).
- The best RC point (dt_scale 1, epsrel 3e-8: 2.01e-4 / 2.49e-5) agrees with
  direct TEMPO at epsrel 1e-7 (2.29e-4 / 2.63e-5) to ~12% / ~5%. The two
  methods have independent errors and the direct-TEMPO values fall with
  epsrel, so the converged values are plausibly ~2.0-2.3e-4 (constant) and
  ~2.5e-5 (optimum). Neither is demonstrably converged, and the RC route is
  far more expensive at this accuracy (6 h vs ~22 min for direct TEMPO).
