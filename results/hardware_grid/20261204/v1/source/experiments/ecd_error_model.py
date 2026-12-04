"""Step 0 for the transmon jump channels: what does an ECD gate do under
cavity loss and transmon decay?

Model (lab frame rotating at the mean cavity frequency, ancilla qubit with
H = (chi/2) sigma_z n, instantaneous displacements and pi pulse), following
the echoed conditional displacement construction of Eickbusch et al.,
Nature Physics 18, 1464 (2022), arXiv:2111.06414:

    D(a0 cos 2th) . W(tau) . sigma_x . D(-2 a0 cos th) . W(tau) . D(a0),
    W(tau) = exp(-i chi tau sigma_z n / 2),  th = chi tau / 2.

The branches end displaced by -/+ i a0 sin(2 th) relative to each other's
mean, i.e. a conditional displacement with |beta/2| = a0 sin 2th.  We fix
|beta| = sqrt(2 pi), the Big step of Sivak et al. 2023 (Table S2), and vary
the intermediate amplitude a0; the gate time 2 tau = 4 th / chi shrinks as
a0 grows.

Part A (loss): compare, for a finite-energy GKP data state and the ancilla
in |+>, the output of (i) the ideal gate, (ii) the gate with cavity loss
during both waits (the physical case), (iii) the lumped model used by our
simulator (plain data loss for half the gate time before and after an ideal
gate).  If loss "grew with a0", ||(ii)-(iii)|| would grow with a0.

Part B (transmon decay): data in vacuum, a single sigma_- jump at time t
while the qubit is in |e>.  Records the resulting displacement error versus
the jump time, to fix the size distribution of the jump channel.

Usage: python -m experiments.ecd_error_model OUT_DIR [--smoke]
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import qutip as qt

from quantum.qutip_reference import gkp_code, L

CHI = 2*math.pi*46.5e3          # Sivak 2023, Table S1 (rad/s)
KAPPA_SIVAK = 1/606e-6          # Sivak 2023, Table S1, T1 cavity
BETA = math.sqrt(2*math.pi)      # Sivak 2023, Table S2, SBS Big step
DELTA = .34                      # Sivak 2023, Sec. S4 (Delta = 0.34, 9.4 dB)


def gate_angles(a0):
    th = .5*math.asin(BETA/2/a0)
    return th, 2*th/CHI            # theta, tau


class ECD:
    def __init__(self, n, a0):
        self.n, self.a0 = n, a0
        self.th, self.tau = gate_angles(a0)
        a = qt.tensor(qt.destroy(n), qt.qeye(2))
        self.a = a
        self.num = qt.tensor(qt.num(n), qt.qeye(2))
        sz = qt.tensor(qt.qeye(n), qt.sigmaz())
        self.sx = qt.tensor(qt.qeye(n), qt.sigmax())
        self.sm = qt.tensor(qt.qeye(n), qt.sigmam())
        self.H = .5*CHI*sz*self.num
        diag = np.kron(np.arange(n), [1, -1])   # sigma_z eigenvalue per basis state of tensor(osc, qubit)
        self.diag = diag
        self.D = lambda g: qt.tensor(qt.displace(n, g), qt.qeye(2))
        self.steps = [self.D(a0), None, self.D(-2*a0*math.cos(self.th)), self.sx, None,
                      self.D(a0*math.cos(2*self.th))]

    def wait_unitary(self, t):
        return qt.Qobj(np.diag(np.exp(-.5j*CHI*self.diag*t)), dims=self.a.dims)

    def run(self, rho, kappa=0.):
        """Apply the sequence to a density matrix; loss acts during the waits."""
        for op in self.steps:
            if op is None:
                if kappa:
                    rho = qt.mesolve(self.H, rho, [0, self.tau], [math.sqrt(kappa)*self.a],
                                     options={"atol": 1e-10, "rtol": 1e-8, "nsteps": 10**6}).states[-1]
                else:
                    U = self.wait_unitary(self.tau)
                    rho = U*rho*U.dag()
            else:
                rho = op*rho*op.dag()
        return rho

    def lumped(self, rho, kappa):
        """Our simulator's model: plain data loss for tau, ideal gate, loss for tau."""
        loss = lambda r: qt.mesolve(qt.qzero(self.a.dims[0]), r, [0, self.tau], [math.sqrt(kappa)*self.a],
                                    options={"atol": 1e-10, "rtol": 1e-8}).states[-1]
        return loss(self.run(loss(rho)))


def gate_unitary(g):
    U = qt.tensor(qt.qeye(g.n), qt.qeye(2))
    for op in g.steps:
        U = (g.wait_unitary(g.tau) if op is None else op)*U
    return U


def syndrome_metrics(g, U, rho):
    """Undo the ideal gate, then read what the syndrome cycle depends on.

    qubit_sx: ancilla coherence <sigma_x> (1 initially; which-path dephasing
    lowers it).  stab_q, stab_p: |<D(sqrt(2 pi))>|, |<D(i sqrt(2 pi))>| of
    the data, the GKP stabilizers (shift q or p by 2L); loss lowers them.
    """
    r = U.dag()*rho*U
    Sq = qt.tensor(qt.displace(g.n, math.sqrt(2*math.pi)), qt.qeye(2))
    Sp = qt.tensor(qt.displace(g.n, 1j*math.sqrt(2*math.pi)), qt.qeye(2))
    return dict(qubit_sx=float(qt.expect(g.sx, r)), stab_q=abs(complex((Sq*r).tr())),
                stab_p=abs(complex((Sp*r).tr())))


def trace_distance(r1, r2):
    return float(.5*np.abs(np.linalg.eigvalsh((r1-r2).full())).sum())


def part_a(a0_values, kappa, smoke):
    rows = []
    for a0 in a0_values:
        n = int(math.ceil((a0+5)**2))+40 if not smoke else int(math.ceil((a0+4)**2))+20
        g = ECD(n, a0)
        code = gkp_code(n, DELTA)[:, 0]
        psi = qt.tensor(qt.Qobj(code[:, None]), (qt.basis(2, 0)+qt.basis(2, 1)).unit())
        rho = psi*psi.dag()
        t0 = time.time()
        ideal = g.run(rho)
        real = g.run(rho, kappa)
        lump = g.lumped(rho, kappa)
        edge = float(sum(abs(real.ptrace(0).diag()[-max(4, n//10):])))
        U = gate_unitary(g)
        m0, mr, ml = (syndrome_metrics(g, U, x) for x in (ideal, real, lump))
        row = dict(a0=a0, n_cutoff=n, gate_time_us=2*g.tau*1e6, kappa_gate_time=kappa*2*g.tau,
                   td_real_vs_ideal=trace_distance(real, ideal),
                   td_lumped_vs_ideal=trace_distance(lump, ideal),
                   td_real_vs_lumped=trace_distance(real, lump),
                   syndrome_ideal=m0, syndrome_real=mr, syndrome_lumped=ml,
                   intermediate_photons=a0*a0, edge_population=edge, seconds=time.time()-t0)
        kt = row["kappa_gate_time"]
        for key in ("qubit_sx", "stab_q", "stab_p"):
            row[key+"_loss_per_kappa_t_real"] = (m0[key]-mr[key])/kt
            row[key+"_loss_per_kappa_t_lumped"] = (m0[key]-ml[key])/kt
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def part_b(a0, fractions, smoke):
    """Data in vacuum; qubit decays once at time t. Returns the displacement error."""
    n = int(math.ceil((a0+5)**2))+40 if not smoke else int(math.ceil((a0+4)**2))+20
    g = ECD(n, a0)
    T = 2*g.tau
    def apply(psi, jump_time):
        clock = 0.
        for op in g.steps:
            if op is None:
                if jump_time is not None and clock <= jump_time < clock+g.tau:
                    psi = g.wait_unitary(jump_time-clock)*psi
                    psi = (g.sm*psi).unit()
                    psi = g.wait_unitary(clock+g.tau-jump_time)*psi
                else:
                    psi = g.wait_unitary(g.tau)*psi
                clock += g.tau
            else:
                psi = op*psi
        return psi
    rows = []
    # QuTiP convention: basis(2,0) has sigma_z=+1 and sigmam() maps it to basis(2,1);
    # we call basis(2,0) |e>. start=1 means the qubit starts in |e>.
    for start in (1, 0):   # qubit starts in |e> (decay possible in 1st wait) or |g> (2nd wait)
        psi0 = qt.tensor(qt.basis(n, 0), qt.basis(2, 0 if start else 1))
        ideal = apply(psi0, None)
        mean_ideal = complex(qt.expect(g.a, ideal))
        for f in fractions:
            t = f*T
            in_e = (start == 1 and t < g.tau) or (start == 0 and t >= g.tau)
            if not in_e:
                continue
            out = apply(psi0, t)
            err = complex(qt.expect(g.a, out))-mean_ideal
            rows.append(dict(start="e" if start else "g", fraction=f,
                             error_alpha=[err.real, err.imag], error_abs_alpha=abs(err),
                             error_abs_over_beta=abs(err)/BETA,
                             error_q_units_over_L=math.sqrt(2)*abs(err)/L))
    return dict(a0=a0, n_cutoff=n, beta=BETA, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"refusing to overwrite {args.out}")
    os.makedirs(args.out)
    kappa = 5*KAPPA_SIVAK   # effects are first order in kappa; enlarged 5x to stay far above solver tolerance
    a0_values = [2., 4.] if args.smoke else [2., 4., 8., 12.]
    fractions = [.05, .25, .45] if args.smoke else list(np.linspace(.025, .975, 20))
    result = dict(
        purpose="Step 0 of docs/transmon_jumps_2026-12-04.md",
        constants=dict(chi_rad_s=CHI, kappa_used=kappa, kappa_sivak=KAPPA_SIVAK, beta=BETA, delta=DELTA,
                       sources={"chi, T1": "Sivak 2023 Table S1", "beta": "Sivak 2023 Table S2",
                                "delta": "Sivak 2023 Sec. S4", "ECD": "Eickbusch 2022"}),
        smoke=args.smoke,
        git=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        environment=dict(python=platform.python_version(), qutip=qt.__version__, numpy=np.__version__),
        part_a=part_a(a0_values, kappa, args.smoke),
        part_b=part_b(4. if args.smoke else 12., fractions, args.smoke))
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)
    for r in result["part_b"]["rows"]:
        print(r["start"], round(r["fraction"], 3), round(r["error_abs_over_beta"], 4))


if __name__ == "__main__":
    main()
