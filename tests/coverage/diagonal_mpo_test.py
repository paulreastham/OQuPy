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
Tests for the compact (diagonal) MPO tensor path in compute_dynamics and
state_gradient.
"""

import numpy as np
import pytest

import oqupy
from oqupy import gradient, system_dynamics
from oqupy.gradient import state_gradient
from oqupy.process_tensor import DiagonalMPOTensor


def _random_process_tensor(rng, hs_dim=2, bond=3, steps=4):
    rho_dim = hs_dim**2
    transform_in = rng.normal(size=(rho_dim, rho_dim)) \
        + 1j*rng.normal(size=(rho_dim, rho_dim))
    transform_out = rng.normal(size=(rho_dim, rho_dim)) \
        + 1j*rng.normal(size=(rho_dim, rho_dim))
    pt = oqupy.SimpleProcessTensor(hilbert_space_dimension=hs_dim,
                                   dt=0.1,
                                   transform_in=transform_in,
                                   transform_out=transform_out)
    for step in range(steps):
        left = 1 if step == 0 else bond
        pt.set_mpo_tensor(step, rng.normal(size=(left, bond, rho_dim)))
    for step in range(steps + 1):
        pt.set_cap_tensor(step, np.ones(1 if step == 0 else bond))
    return pt


def test_compact_tensor_matches_dense():
    rng = np.random.default_rng(0)
    pt = _random_process_tensor(rng)
    compact = pt.get_mpo_tensor_compact(1)
    assert isinstance(compact, DiagonalMPOTensor)
    dense = np.einsum('ia,pqa,ao->pqio', compact.transform_in,
                      compact.tensor, compact.transform_out)
    np.testing.assert_allclose(dense, pt.get_mpo_tensor(1), atol=1e-12)


def test_compact_dynamics_matches_dense(monkeypatch):
    rng = np.random.default_rng(1)
    pts = [_random_process_tensor(rng), _random_process_tensor(rng)]
    system = oqupy.System(0.5*oqupy.operators.sigma("x"))
    initial_state = oqupy.operators.spin_dm("z+")

    def run():
        return np.array(oqupy.compute_dynamics(
            process_tensor=pts,
            system=system,
            initial_state=initial_state,
            start_time=0.0,
            num_steps=4,
            progress_type='silent').states)

    compact_states = run()
    original = system_dynamics._get_pt_mpos
    monkeypatch.setattr(system_dynamics, "_get_pt_mpos",
                        lambda p, s, compact=False: original(p, s))
    dense_states = run()
    np.testing.assert_allclose(compact_states, dense_states, atol=1e-10)


def test_compact_backprop_swap_matches_dense():
    rng = np.random.default_rng(2)
    pt = _random_process_tensor(rng)
    compact = pt.get_mpo_tensor_compact(2)
    dense = pt.get_mpo_tensor(2)
    swapped = system_dynamics._get_pt_mpos_backprop([[compact]], 0)[0]
    swapped_dense = system_dynamics._get_pt_mpos_backprop([[dense]], 0)[0]
    assert isinstance(swapped, DiagonalMPOTensor)
    np.testing.assert_allclose(system_dynamics._dense_mpo(swapped),
                               swapped_dense, atol=1e-12)


@pytest.mark.parametrize("num_envs", [1, 2])
def test_compact_state_gradient_matches_dense(monkeypatch, num_envs):
    rng = np.random.default_rng(3)
    pts = [_random_process_tensor(rng) for _ in range(num_envs)]
    num_steps = len(pts[0])
    system = oqupy.ParameterizedSystem(
        hamiltonian=lambda hx: 0.5*hx*oqupy.operators.sigma("x"))
    parameters = np.ones((2*num_steps, 1))

    def run():
        return state_gradient(
            system=system,
            initial_state=oqupy.operators.spin_dm("x-"),
            target_derivative=oqupy.operators.spin_dm("x+").T,
            process_tensors=pts,
            parameters=parameters,
            progress_type='silent')

    compact = run()
    original = system_dynamics._get_pt_mpos
    monkeypatch.setattr(gradient, "_get_pt_mpos",
                        lambda p, s, compact=False: original(p, s))
    dense = run()
    # random process tensors give large entries with strong cancellations,
    # so compare relative to the overall scale
    scale = np.abs(dense['gradient']).max()
    np.testing.assert_allclose(compact['gradient'], dense['gradient'],
                               rtol=0, atol=1e-12*scale)
    for g_compact, g_dense in zip(compact['gradprop'], dense['gradprop']):
        g_compact = getattr(g_compact, 'tensor', g_compact)
        g_dense = getattr(g_dense, 'tensor', g_dense)
        np.testing.assert_allclose(g_compact, g_dense, rtol=0,
                                   atol=1e-12*np.abs(g_dense).max())
