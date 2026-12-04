"""Transmon-ancilla jump channels for the lumped trajectory backends.

Protocol and derivations: docs/transmon_jumps_2026-12-04.md.
Both backends (quantum/reference_runner.py, quantum/torch_reference.py) draw
from these functions on the host, so CPU and CUDA runs see identical jumps.

Ancilla flip. In an sBs round the transmon can decay during the Big echoed
conditional displacement (ECD, |beta| = sqrt(2 pi), Sivak et al. 2023 Table
S2). Step 0 (experiments/ecd_error_model.py, results/ecd_error_model/
20261204/v1) shows that a decay at fraction f of the gate leaves the
oscillator displaced by (1-f) beta along the Big direction, with sign set by
the branch: +(1-f) for f < 1/2 (decay while the qubit started in |e>),
-(1-f) for f >= 1/2. With f uniform, the kick in quadrature units is
J (1-f) s(f), J = ancilla_flip_length * L (beta sqrt 2 = 2L for the Big
step). It acts on the quadrature conjugate to the one this round corrects;
displacements in that quadrature commute with this round's measurement.

Readout misassignment. A misread ancilla makes the controller apply the
wrong virtual rotation (Sivak 2023 Sec. S4, "erroneous rotation angle
distributed in the range 0.0-0.6 radians"). Model: a rotation
exp(-i theta n), theta = +/- u * misassign_angle, u uniform, sign uniform.
"""
import numpy as np

FLIP_STREAM, MISASSIGN_STREAM = 7355, 7356


class JumpStreams:
    def __init__(self, seed, physics):
        self.physics = physics
        self.flip = np.random.default_rng(np.random.SeedSequence([seed, FLIP_STREAM]))
        self.misassign = np.random.default_rng(np.random.SeedSequence([seed, MISASSIGN_STREAM]))

    def flip_kicks(self, b, length):
        """Kicks (absolute quadrature units) for one round; zeros if disabled.

        When enabled, every trajectory draws both uniforms every round, so
        runs that differ only in the probability share random numbers.
        """
        p = self.physics.ancilla_flip_probability
        if not p:
            return np.zeros(b)
        occur, f = self.flip.random(b) < p, self.flip.random(b)
        return np.where(occur, length*(1-f)*np.where(f < .5, 1., -1.), 0.)

    def misassign_angles(self, b):
        p = self.physics.misassign_probability
        if not p:
            return np.zeros(b)
        occur, u, sign = self.misassign.random(b) < p, self.misassign.random(b), self.misassign.random(b) < .5
        return np.where(occur, self.physics.misassign_angle*u*np.where(sign, 1., -1.), 0.)
