"""PyTorch port of the finite-ancilla trajectory pipeline in reference_runner.py.

Status: bounded CPU port/channel checks passed on 30 November 2026; noisy
cutoff convergence is inconclusive and CUDA is unvalidated. This remains a
lumped-backend port. See docs/open_system_gpu.md for evidence and scope.

Design contract (kept so equivalence tests can be added without changes):
- Kets are a (Fock levels, trajectories) tensor on a chosen device.
  complex128 is the default; complex64 is accepted by the backend only for
  explicitly labelled experiments and is not exposed as a CLI default.
- Every random number is drawn on the host with numpy, from the same named
  seed streams and in the same call order as reference_runner.simulate:
  exogenous displacement/measurement uniforms from sample_noise(seed),
  loss from SeedSequence([seed,7351]), dephasing [seed,7352] and detector
  noise [seed,7353]. Only the state-dependent auxiliary loss index is
  computed on the device and copied to the host before its binomial draw.
- Environmental loss counts, true displacements and hidden ancilla outcomes
  are diagnostics only. A decoder receives exactly one argument per call:
  the wrapped reported syndrome, as in the CPU runner.
- Only the finite_ancilla arm with the lumped (instantaneous-gate) backend is
  ported. The explicit QuTiP finite-gate backend remains CPU only.
"""
import math

import numpy as np
import torch

from quantum.continuous_ancilla import ContinuousAncilla
from quantum.qutip_reference import Ancilla, L
from quantum.quality import Physics, Gates
from quantum.reference_noise import sample_noise
from quantum.transmon_jumps import JumpStreams
from simulator.sim import wrap

REAL = {torch.complex128: torch.float64, torch.complex64: torch.float32}


def resolve_device(device=None):
    """Return the requested torch device, falling back to CPU if CUDA is absent."""
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
    return device


class TorchOscillator:
    """Device copy of a quantum.qutip_reference.Oscillator.

    The CPU Oscillator still builds every operator (q eigensystem, finite-energy
    code, modular logical operators), so both backends use identical matrices.
    q eigenvectors are real, p eigenvectors are diag(i^n) times them, and the
    logical operators are real or i*real; all products therefore use real
    matrices acting on the stacked real/imaginary parts of the kets.
    """

    def __init__(self, osc, device=None, dtype=torch.complex128):
        if dtype not in REAL:
            raise ValueError("dtype must be torch.complex128 or torch.complex64")
        self.osc, self.n = osc, osc.n
        self.device, self.dtype, self.real = resolve_device(device), dtype, REAL[dtype]
        put = lambda x, t: torch.as_tensor(np.ascontiguousarray(x), dtype=t, device=self.device)
        if np.abs(np.imag(osc.qvectors)).max() > 0:
            raise ValueError("Real-matrix fast path requires real q eigenvectors")
        self.vectors = put(np.real(osc.qvectors), self.real)
        self.vectors_t = self.vectors.T.contiguous()
        self.vals = put(osc.qvals, self.real)
        self.phase = put(1j**np.arange(self.n), dtype)
        self.number = put(osc.number, self.real)
        x, y, z = osc.logical_ops
        if np.abs(np.imag(x)).max() > 0 or np.abs(np.real(y)).max() > 0 or np.abs(np.imag(z)).max() > 0:
            raise ValueError("Unexpected logical-operator structure")
        self.logical = [put(np.real(x), self.real), put(np.imag(y), self.real), put(np.real(z), self.real)]
        self.code = put(osc.code, dtype)
        self.extraction_trace_error = osc.extraction_trace_error

    def rmul(self, matrix, psi):
        """Real (n,n) matrix times complex (n,b) kets via one real matmul."""
        b = psi.shape[1]
        stacked = torch.view_as_real(psi.contiguous()).reshape(self.n, 2*b)
        return torch.view_as_complex((matrix@stacked).reshape(self.n, b, 2).contiguous())

    def to_basis(self, psi, axis):
        if axis == "q":
            return self.rmul(self.vectors_t, psi)
        return self.rmul(self.vectors_t, self.phase.conj()[:, None]*psi)

    def from_basis(self, amp, axis):
        out = self.rmul(self.vectors, amp)
        return out if axis == "q" else self.phase[:, None]*out

    def diagonal_phase(self, psi, axis, angle):
        """vec@(exp(1j*vals*angle)*(vec^H@psi)); angle is a (b,) tensor."""
        amp = self.to_basis(psi, axis)
        amp = amp*torch.exp(1j*self.vals[:, None]*angle[None, :]).to(self.dtype)
        return self.from_basis(amp, axis)

    def correct(self, psi, correction, axis):
        # Same sign convention as Oscillator.correct.
        return self.diagonal_phase(psi, "p" if axis == "q" else "q", (1 if axis == "q" else -1)*correction)

    def observables(self, psi):
        probability = psi.real**2+psi.imag**2
        bloch = []
        for k, op in enumerate(self.logical):
            value = (psi.conj()*self.rmul(op, psi)).sum(0)
            bloch.append((1j*value).real if k == 1 else value.real)
        return {"bloch": torch.stack(bloch), "energy": self.number@probability,
                "edge": probability[-max(4, self.n//10):].sum(0),
                "norm_error": (probability.sum(0)-1).abs()}


class TorchResource:
    """Device evaluator of a CPU ancilla resource's measured-quadrature amplitude.

    Sampling outcomes (inverse CDF) depends only on host uniforms and stays on
    the host through the CPU resource object; only the amplitude grid, which
    scales as (Fock levels x trajectories), is evaluated on the device.
    """

    def __init__(self, resource, device, real):
        self.resource, self.device, self.real = resource, device, real
        if isinstance(resource, Ancilla):
            self.table = torch.as_tensor(resource.amp, dtype=real, device=device)

    def sample(self, u, jitter):
        return self.resource.sample(u, jitter)

    def amplitude(self, x):
        r = self.resource
        if isinstance(r, ContinuousAncilla):
            nearest = torch.round(x/r.spacing)
            value = torch.zeros_like(x)
            for offset in range(-r.neighbours, r.neighbours+1):
                j = nearest+offset
                exponent = -.5*r.v*(j*L)**2-(x-j*r.spacing)**2/(2*r.v)
                value = value+torch.where(j.abs() <= r.jmax, torch.exp(exponent), torch.zeros_like(x))
            return value/r.normalizer
        if isinstance(r, Ancilla):
            index = torch.floor((x-r.x0)/r.dx+.5).to(torch.int64)
            valid = (index >= 0) & (index < len(r.amp))
            return torch.where(valid, self.table[index.clamp(0, len(r.amp)-1)], torch.zeros_like(x))
        raise TypeError("Unsupported ancilla resource")


class HostRandomness:
    """Host numpy streams, named and ordered exactly as in reference_runner."""

    def __init__(self, params, trials, rounds, seed, noise_extension=None):
        (self.dq, self.dp, self.nq, self.np_, self.uq, self.up,
         self.schedule) = sample_noise(params, trials, rounds, seed, noise_extension)
        self.loss = np.random.default_rng(np.random.SeedSequence([seed, 7351]))
        self.phase = np.random.default_rng(np.random.SeedSequence([seed, 7352]))
        self.detector = np.random.default_rng(np.random.SeedSequence([seed, 7353]))

    def loss_uniforms(self, b):
        return self.loss.random(b)

    def loss_counts(self, auxiliary, eta):
        return self.loss.binomial(auxiliary, 1-eta)

    def dephasing_angles(self, strength, b):
        return self.phase.normal(0, math.sqrt(strength), b)

    def detector_noise(self, variance, b):
        return self.detector.normal(0, math.sqrt(variance), b)


def _require_normalized(psi, tolerance=1e-9):
    norms = (psi.real**2+psi.imag**2).sum(0)
    if not torch.isfinite(norms).all() or (norms-1).abs().max() > tolerance:
        raise ValueError("Input kets must be finite and normalized")


def pure_loss(psi, eta, uniforms, counts_from_auxiliary, log_probability=False):
    """Torch port of channels.pure_loss with host-supplied randomness.

    uniforms: (b,) host uniforms for the auxiliary photon-number sampler.
    counts_from_auxiliary: host callable aux -> lost photon counts (binomial).
    Returns (kets, lost counts); counts are environmental diagnostics only.
    With log_probability=True also returns log P(lost count | input ket), the
    squared norm of the unnormalized Kraus output (used for replay weights).
    """
    eta = float(eta)
    if not np.isfinite(eta) or not 0 <= eta <= 1:
        raise ValueError("Transmissivity must be in [0,1]")
    _require_normalized(psi, 1e-9 if psi.dtype == torch.complex128 else 1e-4)
    n, b = psi.shape
    if eta == 1:
        lost = np.zeros(b, dtype=int)
        return (psi.clone(), lost, np.zeros(b)) if log_probability else (psi.clone(), lost)
    probability = psi.real**2+psi.imag**2
    cdf = torch.cumsum(probability, 0);cdf[-1] = 1
    u = torch.as_tensor(uniforms, dtype=cdf.dtype, device=psi.device)
    aux = (cdf < u[None, :]).sum(0).cpu().numpy()
    lost = np.asarray(counts_from_auxiliary(aux))
    if eta == 0:
        out = torch.zeros_like(psi);out[0] = 1
        if log_probability:
            index = torch.as_tensor(lost, dtype=torch.int64, device=psi.device).clamp(max=n-1)
            p = probability[index, torch.arange(b, device=psi.device)].detach().cpu().numpy()
            p = np.where(np.asarray(lost) < n, p, 0.)
            with np.errstate(divide="ignore"):
                return out, lost, np.log(p)
        return out, lost
    real = probability.dtype
    k = torch.as_tensor(lost, dtype=torch.int64, device=psi.device)[None, :]
    output_n = torch.arange(n, device=psi.device)[:, None]
    input_n = output_n+k
    valid = input_n < n
    kf, of, inf = k.to(real), output_n.to(real), input_n.to(real)
    logfactor = .5*(torch.lgamma(inf+1)-torch.lgamma(of+1)-torch.lgamma(kf+1)
                    +of*math.log(eta)+kf*math.log1p(-eta))
    gathered = torch.gather(psi, 0, input_n.clamp(max=n-1).expand(n, b))
    out = torch.where(valid, gathered*torch.exp(logfactor).to(psi.dtype), torch.zeros_like(psi))
    norms = torch.linalg.vector_norm(out, dim=0)
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise FloatingPointError("Invalid loss-trajectory normalization")
    if log_probability:
        return out/norms, lost, 2*torch.log(norms).detach().cpu().numpy()
    return out/norms, lost


def dephasing(psi, angles, number):
    """Torch port of channels.dephasing: exp(-i theta n) with host angles theta."""
    theta = torch.as_tensor(angles, dtype=number.dtype, device=psi.device)
    return psi*torch.exp(-1j*number[:, None]*theta[None, :]).to(psi.dtype)


def _measure(tosc, psi, resource, uniforms, axis, coupling, forced=None):
    """Sample (or, with forced latent outcomes, replay) one ancilla readout.

    The returned log density is log p(outcome | input ket) for the sampler's
    exact outcome law, so it is valid for replay reweighting either way.
    """
    amp = tosc.to_basis(psi, axis)
    if forced is None:
        cdf = torch.cumsum(amp.real**2+amp.imag**2, 0);cdf[-1] = 1.
        u0 = torch.as_tensor(uniforms[0], dtype=tosc.real, device=tosc.device)
        selected = (cdf < u0[None, :]).sum(0)
        offset = torch.as_tensor(resource.sample(uniforms[1], uniforms[2]), dtype=tosc.real, device=tosc.device)
        outcome = coupling*tosc.vals[selected]+offset
    else:
        outcome = torch.as_tensor(np.asarray(forced, dtype=float), dtype=tosc.real, device=tosc.device)
    amp = amp*resource.amplitude(outcome[None, :]-coupling*tosc.vals[:, None]).to(amp.dtype)
    norm = torch.linalg.vector_norm(amp, dim=0)
    if not torch.isfinite(norm).all() or (norm <= 0).any():
        raise FloatingPointError("Invalid conditional density")
    return tosc.from_basis(amp/norm, axis), outcome, 2*torch.log(norm)


def initial_kets(tosc, per_state):
    from quantum.qutip_reference import CARDINAL
    cols = [tosc.code@torch.as_tensor(c, dtype=tosc.dtype, device=tosc.device) for _, c, _, _ in CARDINAL]
    psi = torch.stack(cols, 1).repeat_interleave(per_state, dim=1).contiguous()
    axes = np.repeat([a for _, _, a, _ in CARDINAL], per_state)
    signs = np.repeat([s for _, _, _, s in CARDINAL], per_state)
    return psi, axes, signs


def simulate(osc, ancilla, params, decoder, per_state, rounds, seed, physics=None,
             noise_extension=None, device=None, dtype=torch.complex128, randomness=None, replay=None,
             skip_zero_displacement=False):
    """Finite-ancilla arm of reference_runner.simulate on a torch device.

    decoder: a name understood by experiments.qutip_reference.decoder, or a
    factory callable(trials) -> fresh decoder. Two independent decoders are
    built, one per quadrature, exactly as in the CPU runner.
    randomness: optional HostRandomness; by default it is built from seed.
    replay: optional dict from an earlier run with the same seed and settings,
    holding its latent "outcomes" (2, trajectories, rounds) and
    "environment_loss_counts" (stages, trajectories). Those events are forced
    instead of sampled; every other random input is regenerated from seed.
    The output then records the log-probability of each forced event under
    this run's states ("log_outcome_density", "loss_log_probability"), so
    exp(sum of this run's log-probabilities minus the earlier run's) is the
    likelihood ratio for importance reweighting (see
    experiments/cutoff_convergence_replay.py).
    skip_zero_displacement: opt-in fast path. A round whose exogenous q (or p)
    displacements are exactly zero for every trajectory skips that
    displacement's two basis changes. Mathematically the identity; the
    output differs from the default path only by rounding (~1e-15).
    """
    physical = Physics(**physics) if isinstance(physics, dict) else physics or Physics()
    if physical.gate_backend != "lumped":
        raise NotImplementedError("Only the lumped gate backend is ported to torch")
    if per_state < 2 or rounds < 1:
        raise ValueError("Invalid trajectory budget")
    tosc = osc if isinstance(osc, TorchOscillator) else TorchOscillator(osc, device, dtype)
    psi, axes, signs = initial_kets(tosc, per_state)
    b = psi.shape[1]
    rand = randomness or HostRandomness(params, b, rounds, seed, noise_extension)
    jumps = JumpStreams(seed, physical)
    flip_on, misassign_on = bool(physical.ancilla_flip_probability), bool(physical.misassign_probability)
    flip_kicks, misassign_angles = np.zeros((2, b, rounds)), np.zeros((2, b, rounds))
    widths = rand.schedule.get("sigma_m")
    if callable(decoder):
        decq, decp = decoder(b), decoder(b)
    else:
        from experiments.qutip_reference import decoder as named
        decq, decp = named(decoder, params, b), named(decoder, params, b)
    resources = {}
    def resource_for(width):
        if width not in resources:
            cpu = ContinuousAncilla(width) if isinstance(ancilla, ContinuousAncilla) else Ancilla(width, ancilla.dx)
            resources[width] = TorchResource(cpu, tosc.device, tosc.real)
        return resources[width]
    base_resource = TorchResource(ancilla, tosc.device, tosc.real)
    host = lambda t: t.detach().cpu().numpy()
    x, z = np.zeros(b), np.zeros(b)
    fidelity = np.empty((b, rounds+1));energy = np.empty_like(fidelity);edge = np.empty_like(fidelity)
    outcomes = np.full((2, b, rounds), np.nan)
    records = np.empty_like(outcomes);syndromes = np.empty_like(outcomes);corrections = np.empty_like(outcomes)
    log_density = np.full_like(outcomes, np.nan)
    stage_names, all_e, all_edge, all_norm, private_loss, loss_logp = [], [], [], [], [], []
    if replay is not None:
        forced_outcomes = np.asarray(replay["outcomes"], dtype=float)
        forced_losses = np.asarray(replay["environment_loss_counts"])
        if forced_outcomes.shape != (2, b, rounds) or forced_losses.ndim != 2 or forced_losses.shape[1] != b:
            raise ValueError("Replay record shape does not match this run")
    norm_max = 0.
    arange_b = torch.arange(b, device=tosc.device)
    axes_t = torch.as_tensor(axes, device=tosc.device)
    signs_np = signs.astype(float)
    def observe():
        p = psi.real**2+psi.imag**2
        return (host(tosc.number@p), host(p[-max(4, tosc.n//10):].sum(0)), host((p.sum(0)-1).abs()))
    for t in range(rounds+1):
        obs = tosc.observables(psi)
        fidelity[:, t] = (1+signs_np*host(obs["bloch"][axes_t, arange_b]))/2
        energy[:, t], edge[:, t] = host(obs["energy"]), host(obs["edge"])
        norm_max = max(norm_max, float(obs["norm_error"].max()))
        if t == rounds:
            break
        labels, cycle_e, cycle_edge, cycle_norm = [], [], [], []
        def log(label):
            nonlocal norm_max
            e, ed, nr = observe()
            labels.append(label);cycle_e.append(e);cycle_edge.append(ed);cycle_norm.append(nr)
            norm_max = max(norm_max, float(nr.max()))
        def dissipate(label, duration, cooling=False):
            nonlocal psi
            eta = physical.cooling_transmissivity if cooling else math.exp(-physical.loss_rate*duration)
            if replay is not None:
                stage = len(private_loss)
                if stage >= len(forced_losses):
                    raise ValueError("Replay record has fewer loss stages than this run")
                forced = forced_losses[stage]
                counts = lambda aux: forced.copy()
            else:
                counts = lambda aux: rand.loss_counts(aux, eta)
            if eta != 1:
                psi, lost, logp = pure_loss(psi, eta, rand.loss_uniforms(b), counts, log_probability=True)
            else:
                if replay is not None and np.any(forced != 0):
                    raise ValueError("Replay record has losses at a lossless stage")
                lost, logp = np.zeros(b, dtype=int), np.zeros(b)
            private_loss.append(lost);loss_logp.append(logp)
            log(label+"_loss")
            if physical.dephasing_rate and duration:
                psi = dephasing(psi, rand.dephasing_angles(physical.dephasing_rate*duration, b), tosc.number)
            log(label+"_dephasing")
        log("before_cycle")
        dissipate("idle", max(0., physical.idle_time))
        put = lambda a: torch.as_tensor(a, dtype=tosc.real, device=tosc.device)
        if not (skip_zero_displacement and not np.any(rand.dq[:, t])):
            psi = tosc.diagonal_phase(psi, "p", -put(rand.dq[:, t]))
        log("q_displacement")
        if not (skip_zero_displacement and not np.any(rand.dp[:, t])):
            psi = tosc.diagonal_phase(psi, "q", put(rand.dp[:, t]))
        log("p_displacement")
        x += rand.dq[:, t];z += rand.dp[:, t]
        for a, (axis, residual, uniforms, dec) in enumerate((("q", x, rand.uq, decq), ("p", z, rand.up, decp))):
            lumped = physical.gate_duration/2
            dissipate(axis+"_gate_before", lumped)
            forced_y = forced_outcomes[a, :, t] if replay is not None else None
            if widths is None:
                psi, y, lp = _measure(tosc, psi, base_resource, uniforms[:, :, t], axis, physical.coupling, forced_y)
                y, lp = host(y), host(lp)
            else:
                y, lp = np.empty(b), np.empty(b)
                for width in np.unique(widths[:, t]):
                    if not 0 < 2*width*width < 1:
                        raise ValueError("Schedule's quantum resource width outside supported range")
                    idx = np.flatnonzero(widths[:, t] == width)
                    tidx = torch.as_tensor(idx, device=tosc.device)
                    updated, yi, li = _measure(tosc, psi[:, tidx], resource_for(float(width)),
                                               uniforms[:, idx, t], axis, physical.coupling,
                                               None if forced_y is None else forced_y[idx])
                    psi[:, tidx] = updated
                    y[idx], lp[idx] = host(yi), host(li)
            reported = y+rand.detector_noise(physical.detector_variance, b)
            s = wrap(reported/physical.coupling)
            outcomes[a, :, t], records[a, :, t], log_density[a, :, t] = y, reported, lp
            log(axis+"_measurement")
            if flip_on:
                # Transmon decay during the Big ECD: kick along the conjugate quadrature.
                kick = jumps.flip_kicks(b, physical.ancilla_flip_length*L)
                psi = tosc.correct(psi, put(-kick), "p" if axis == "q" else "q")
                conjugate = z if axis == "q" else x
                conjugate += kick
                flip_kicks[a, :, t] = kick
                log(axis+"_ancilla_flip")
            dissipate(axis+"_gate_after", lumped)
            dissipate(axis+"_feedback_delay", physical.feedback_delay)
            # The decoder sees only the wrapped reported syndrome.
            c = dec.decode(s);c = ((c+L) % (2*L)-L)*physical.feedback_gain
            psi = tosc.correct(psi, put(c), axis);residual -= c
            log(axis+"_feedback")
            if physical.control_rotation:
                psi = psi*torch.exp(-1j*physical.control_rotation*tosc.number[:, None]).to(psi.dtype)
            log(axis+"_control_rotation")
            if misassign_on:
                theta = jumps.misassign_angles(b)
                psi = psi*torch.exp(-1j*tosc.number[:, None]*put(theta)[None, :]).to(psi.dtype)
                misassign_angles[a, :, t] = theta
                log(axis+"_misassignment")
            syndromes[a, :, t], corrections[a, :, t] = s, c
        dissipate("explicit_cooling", 0., cooling=True)
        if not stage_names:
            stage_names = labels
        elif stage_names != labels:
            raise RuntimeError("Inconsistent stage sequence")
        all_e.append(np.stack(cycle_e, 1));all_edge.append(np.stack(cycle_edge, 1));all_norm.append(np.stack(cycle_norm, 1))
    residual = max([getattr(r.resource, "max_quantile_residual", 0.) for r in [base_resource, *resources.values()]])
    out = {"fidelity": fidelity, "energy": energy, "edge": edge, "syndromes": syndromes,
            "corrections": corrections, "outcomes": outcomes, "reported_outcomes": records,
            "log_outcome_density": log_density, "dq": rand.dq, "dp": rand.dp,
            "state_ids": np.repeat(np.arange(6), per_state),
            "stage_energy": np.stack(all_e, 1), "stage_edge": np.stack(all_edge, 1),
            "stage_norm_error": np.stack(all_norm, 1), "stage_names": np.array(stage_names),
            "max_norm_error": norm_max, "max_edge_weight": max(float(edge.max()), float(np.max(all_edge))),
            "max_inverse_cdf_residual": residual,
            "environment_loss_counts": np.array(private_loss), "loss_log_probability": np.array(loss_logp),
            "replayed": replay is not None, "schema": 2,
            "backend": f"torch:{tosc.device.type}:{str(tosc.dtype).split('.')[-1]}"}
    if flip_on:
        out["ancilla_flip_kicks"] = flip_kicks
    if misassign_on:
        out["misassign_angles"] = misassign_angles
    return out
