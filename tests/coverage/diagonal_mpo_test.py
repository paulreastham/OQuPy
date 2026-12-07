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
Tests for the compact (diagonal) MPO tensor path in compute_dynamics.
"""

import numpy as np

import oqupy
from oqupy import system_dynamics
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
