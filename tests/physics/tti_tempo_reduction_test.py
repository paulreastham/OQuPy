# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tests for the dimension reduction of the TTI-TEMPO network [Link2026].
"""

import numpy as np
import pytest

import oqupy
from oqupy.tti_tempo import monomial_projector

SX = oqupy.operators.sigma("x")
SZ = oqupy.operators.sigma("z")


def _bath(coupling_operator):
    correlations = oqupy.PowerLawSD(alpha=0.126,
                                    zeta=3,
                                    cutoff=3.04,
                                    cutoff_type='gaussian',
                                    temperature=0.1309)
    return oqupy.Bath(coupling_operator, correlations)


def _expectations(tti_tempo, hamiltonian, initial_state, operators):
    pt = tti_tempo.get_process_tensor(progress_type='silent')
    dynamics = oqupy.compute_dynamics(process_tensor=pt,
                                      system=oqupy.System(hamiltonian),
                                      initial_state=initial_state,
                                      start_time=0.0,
                                      num_steps=60,
                                      progress_type='silent')
    return np.array([dynamics.expectations(op, real=True)[1]
                     for op in operators])


@pytest.mark.parametrize("dimension", [2, 3, 7])
def test_monomial_projector(dimension):
    rng = np.random.default_rng(1)
    op = rng.normal(size=(dimension, dimension))
    op = np.diag(np.linalg.eigvalsh(op + op.T))
    bath = _bath(op)
    s_m = np.pad(bath.coupling_comm, [(0, 1)])
    s_p = np.pad(bath.coupling_acomm, [(0, 1)])
    u = monomial_projector(s_m, s_p)
    assert u.shape[0] == dimension**2 + 1
    assert u.shape[1] <= 6
    np.testing.assert_allclose(u.T @ u, np.identity(u.shape[1]), atol=1e-12)
    # all monomials of degree <= 2 lie in the projected subspace
    for f in [np.ones_like(s_m), s_m, s_p, s_m**2, s_m*s_p, s_p**2]:
        np.testing.assert_allclose(u @ (u.T @ f), f, atol=1e-10)


def test_identity_projector_is_exact():
    params = oqupy.TempoParameters(dt=0.1, epsrel=1e-7, tcut=3.0)
    bath = _bath(SZ/2)
    full = oqupy.TTITempo(bath, 0.0, params)
    ident = oqupy.TTITempo(bath, 0.0, params)
    ident._projector = np.identity(5)
    ident._init_tti_tempo_backend()
    rho_0 = oqupy.operators.spin_dm('z+')
    e_full = _expectations(full, 0.5*SX, rho_0, [SX, SZ])
    e_ident = _expectations(ident, 0.5*SX, rho_0, [SX, SZ])
    np.testing.assert_allclose(e_ident, e_full, atol=1e-10)


def test_reduced_spin_boson():
    params = oqupy.TempoParameters(dt=0.1, epsrel=1e-7, tcut=3.0)
    bath = _bath(SZ/2)
    full = oqupy.TTITempo(bath, 0.0, params)
    reduced = oqupy.TTITempo(bath, 0.0, params, dimension_reduction=True)
    rho_0 = oqupy.operators.spin_dm('z+')
    e_full = _expectations(full, 0.5*SX, rho_0, [SX, SZ])
    e_red = _expectations(reduced, 0.5*SX, rho_0, [SX, SZ])
    np.testing.assert_allclose(e_red, e_full, atol=1e-3)


def test_reduced_spin_one():
    """Spin-1 system, where the reduction shrinks the legs from 10 to 6. """
    j_z = np.diag([1.0, 0.0, -1.0])
    j_x = (np.diag([1.0, 1.0], 1) + np.diag([1.0, 1.0], -1))/np.sqrt(2)
    rho_0 = np.diag([1.0, 0.0, 0.0])
    params = oqupy.TempoParameters(dt=0.1, epsrel=1e-6, tcut=2.0)
    bath = _bath(j_z)
    full = oqupy.TTITempo(bath, 0.0, params)
    reduced = oqupy.TTITempo(bath, 0.0, params, dimension_reduction=True)
    assert reduced._projector.shape == (10, 6)
    e_full = _expectations(full, j_x, rho_0, [j_x, j_z])
    e_red = _expectations(reduced, j_x, rho_0, [j_x, j_z])
    np.testing.assert_allclose(e_red, e_full, atol=2e-3)
