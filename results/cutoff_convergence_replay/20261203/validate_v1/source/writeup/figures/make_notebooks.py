"""Generate and execute the results-overview figure notebooks.

Each notebook re-creates one section of the claude.ai dashboard
"QKP research results overview" in matplotlib, reading only saved result
files (see qkp_figs.py). Executing a notebook writes its PNGs to png/.

Usage (repository root, project venv with nbformat, nbclient, ipykernel):
    .venv/bin/python writeup/figures/make_notebooks.py [--kernel python3] [--no-execute]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent

SETUP = """\
import sys, pathlib, textwrap
sys.path.insert(0, str(pathlib.Path.cwd()))
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import qkp_figs as q
q.style()

def pct(p):
    if p is None: return '—'
    if p == 0: return '0'
    return f'{100*p:.0f}%' if p >= 0.1 else f'{100*p:.1f}%' if p >= 0.01 else f'{100*p:.2f}%'

PF = mpl.ticker.FuncFormatter(lambda v, _: pct(v))

def log_ticks(axis, fmt):
    # Major ticks at 1-2-5 steps with readable labels; no minor labels.
    axis.set_major_locator(mpl.ticker.LogLocator(subs=(1, 2, 5)))
    axis.set_major_formatter(fmt); axis.set_minor_formatter(mpl.ticker.NullFormatter())

def annotated_heat(ax, M, rows, cols, lo=1e-4, hi=0.5, sub=None):
    \"\"\"Log-scaled single-hue heatmap with the value written in each cell.\"\"\"
    A = np.array([[np.nan if v is None else max(v, lo) for v in r] for r in M], dtype=float)
    im = ax.imshow(A, cmap=q.heat_cmap(), norm=LogNorm(lo, hi), aspect='auto')
    for i, r in enumerate(M):
        for j, v in enumerate(r):
            if v is None: continue
            dark = np.log10(max(v, lo)) > np.log10(lo) + 0.55 * (np.log10(hi) - np.log10(lo))
            s = pct(v) + ('' if sub is None or sub[i][j] is None else '\\n' + sub[i][j])
            ax.text(j, i, s, ha='center', va='center', fontsize=7.5, color='white' if dark else q.TEXT)
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows)
    ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    return im
"""


def md(text):
    return ("md", text.strip())


def code(text):
    return ("code", text.strip())


def build(cells):
    out = [new_code_cell(SETUP)]
    for kind, text in cells:
        out.append(new_markdown_cell(text) if kind == "md" else new_code_cell(text))
    n = new_notebook(cells=out)
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


SCOPE = ("Numbers are read from files already saved under `results/`; nothing is re-simulated. "
         "Everything except the reproduction and validation notebook is a classical displacement study "
         "and does not validate finite-energy hardware.")

NOTEBOOKS = {}

# ------------------------------------------------------------------ 01
NOTEBOOKS["01_status_and_baseline"] = [
    md(f"""# Status and classical baseline (E1–E7)

Matplotlib version of the dashboard's *Status* and *Classical baseline* sections. {SCOPE}

Shot failure P_L(50) is the share of trials whose logical parity is wrong after 50 rounds (lower is better).
Bars are Wilson 95% intervals; LSTM rows are 3-seed means with no interval.
Nominal point: σq = 0.2L, σm = 0.05L, ρ = 0.9."""),
    code("""ws = q.load('workstreams')
order = ['Complete', 'Partial', 'Inconclusive', 'Target not met', 'Design only']
counts = [sum(r['state'] == s for r in ws) for s in order]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.barh(order[::-1], counts[::-1], color=[q.STATE_COLOR[s] for s in order[::-1]], height=0.6)
for y, n in enumerate(counts[::-1]): ax.text(n + 0.1, y, str(n), va='center', color=q.TEXT)
ax.set_xlabel('Work items'); ax.grid(axis='y', visible=False)
ax.set_title(f'{counts[0]} of {len(ws)} notebook work items are complete')
fig.text(0, -0.08, 'States are a one-word reading of the RESEARCH_NOTES.md status table, assigned by the dashboard builder.', color=q.TEXT2, fontsize=8)
q.save(fig, '01_status_counts'); plt.show()
for s in order:
    print(f'{s}:'); [print('   ', r['item']) for r in ws if r['state'] == s]"""),
    code("""def interval_plot(ax, rows, log):
    rows = sorted([r for r in rows if r['ler50'] is not None and r['decoder'] != 'No correction'], key=lambda r: r['ler50'])
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        if r['ler50_lo'] is not None and r['ler50_lo'] > 0:
            ax.plot([r['ler50_lo'], r['ler50_hi']], [yi, yi], color=q.SERIES[0], alpha=0.45, lw=3, solid_capstyle='round')
        ax.plot(r['ler50'], yi, 'o', color=q.SERIES[0], ms=6)
        ax.annotate(pct(r['ler50']), (r['ler50'], yi), xytext=(7, 4), textcoords='offset points', fontsize=7.5, color=q.TEXT2)
    ax.set_yticks(y, [r['decoder'] for r in rows]); ax.grid(axis='y', visible=False)
    if log: ax.set_xscale('log')
    ax.xaxis.set_major_formatter(PF)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
interval_plot(axs[0], q.load('e1_nominal'), True); axs[0].set_title('E1: nominal point, 60,000 trials'); axs[0].set_xlabel('Shot failure at round 50 (log)')
interval_plot(axs[1], q.load('e6_switching'), False); axs[1].set_title('E6: regime-switching noise, 20,000 trials'); axs[1].set_xlabel('Shot failure at round 50')
fig.tight_layout(); q.save(fig, '01_e1_e6_intervals'); plt.show()"""),
    code("""sw = q.load('sweeps')
DEC = ['NL', 'Bayes (matched)', 'Bayes (nominal)', 'Bayes-broad', 'LSTM-nominal', 'LSTM-broad', 'LSTM-matched']
XL = {'rho': 'ρ (AR(1) correlation)', 'sigma_q': 'σq (units of L)', 'sigma_m': 'σm (units of L)'}
series = list(dict.fromkeys(r['series'] for r in sw))
fig, axs = plt.subplots(1, len(series), figsize=(4.0 * len(series), 3.6), sharey=True)
for ax, s in zip(axs, series):
    pts = [r for r in sw if r['series'] == s]
    for i, dname in enumerate(DEC):
        d = sorted([r for r in pts if r['decoder'] == dname and r['ler50'] and r['ler50'] > 0], key=lambda r: r['x'])
        if d: ax.plot([r['x'] for r in d], [r['ler50'] for r in d], '-o', ms=4, lw=1.8, color=q.SERIES[i], label=dname)
    ax.set_yscale('log'); ax.set_xlabel(XL[pts[0]['x_var']])
    ax.set_title(s.replace('E2 (', 'E2: ρ sweep (').replace('sigma_q=', 'σq = ').replace('sigma_m=', 'σm = ') if s.startswith('E2') else {'E3': 'E3: σq sweep', 'E4': 'E4: σm sweep'}[s], fontsize=9.5)
    ax.yaxis.set_major_formatter(PF)
axs[0].set_ylabel('Shot failure at round 50 (log)')
hl = {}
for ax in axs:
    for h, l in zip(*ax.get_legend_handles_labels()): hl.setdefault(l, h)
h, l = [hl[d] for d in DEC if d in hl], [d for d in DEC if d in hl]
fig.legend(h, l, loc='lower center', ncol=len(DEC), bbox_to_anchor=(0.5, -0.06))
fig.text(0, -0.13, 'E2–E4, 20,000 trials per point. Zero-failure points are omitted from the log axis (one-sided 95% upper bound 1.5×10⁻⁴).', color=q.TEXT2, fontsize=8)
fig.tight_layout(); q.save(fig, '01_e2_e4_sweeps'); plt.show()"""),
    code("""e5 = q.load('e5_mismatch')
grid = [r for r in e5 if r['assumed_rho'] is not None]
rhos = sorted({r['assumed_rho'] for r in grid}); mults = sorted({r['assumed_sq_mult'] for r in grid})
M = [[next((r['mean_ler'] for r in grid if r['assumed_rho'] == a and r['assumed_sq_mult'] == m), None) for m in mults] for a in rhos]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
im = annotated_heat(ax, M, [f'ρ′ = {a}' for a in rhos], [f'×{m}' for m in mults], lo=1e-3, hi=0.2)
i, j = rhos.index(0.9), mults.index(1.0)
ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=q.TEXT, lw=2))
ax.set_xlabel('Filter’s assumed σq′ multiplier'); fig.colorbar(im, ax=ax, label='Time-averaged logical error', shrink=0.85, format=PF)
ax.set_title('E5: Bayes filter with a wrong noise model (40,000 trials per cell)')
others = [r for r in e5 if r['assumed_rho'] is None]
fig.text(0, -0.05, 'True noise ρ = 0.9, σq nominal. Outlined cell: matched filter. Other arms: ' + ' · '.join(f"{r['decoder']} {pct(r['mean_ler'])}" for r in others)[:160], color=q.TEXT2, fontsize=7.5)
q.save(fig, '01_e5_mismatch'); plt.show()"""),
    code("""e7 = q.load('e7_timing')
keys = list(dict.fromkeys(r['decoder'] for r in e7))
fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(keys) + 1.2))
for k, dev in enumerate(['cpu', 'cuda']):
    rows = [r for r in e7 if r['device'] == dev]
    for r in rows:
        y = len(keys) - 1 - keys.index(r['decoder'])
        ax.plot(r['latency_ms_per_round'], y + (0.12 if dev == 'cuda' else -0.12), 'o', color=q.SERIES[k], ms=6, label=dev.upper())
        ax.annotate(f"batch {r['batch']}", (r['latency_ms_per_round'], y + (0.12 if dev == 'cuda' else -0.12)), xytext=(0, 6 if dev == 'cuda' else -11), textcoords='offset points', ha='center', fontsize=7, color=q.TEXT2)
h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); ax.legend(u.values(), u.keys(), loc='lower right')
ax.set_yticks(range(len(keys)), keys[::-1]); ax.set_xscale('log'); ax.grid(axis='y', visible=False)
ax.set_xlabel('Latency per round, ms (log)'); ax.set_title('E7: decoder latency')
fig.tight_layout(); q.save(fig, '01_e7_latency'); plt.show()"""),
]

# ------------------------------------------------------------------ 02
NOTEBOOKS["02_memory_and_pareto"] = [
    md(f"""# Memory vs accuracy, and Pareto frontiers

Matplotlib version of the dashboard's *Memory vs accuracy* and *Pareto frontiers* sections. {SCOPE}

Accuracy = 1 − shot failure after 50 rounds, on the development split with 1,024 trials per setting; the
size-sweep LSTMs were scored on the same paired streams. *Memory* counts the numbers a decoder carries between
rounds: LSTM h and c vectors (2 × width × depth); for a Bayes filter, its grid posterior at the nominal setting.
The Bayes figure depends on our 96-point grid, so it is a property of this implementation, not a minimum.
Nearest lattice carries nothing. **Bayes · matched is given the true noise parameters at every cell (an oracle).**"""),
    code("""mem = q.load('memory')
FAM = {'Memoryless': q.MUTED, 'Bayes filter': q.SERIES[0], 'LSTM (main models)': q.SERIES[1], 'LSTM (size sweep)': q.SERIES[2]}
NLX = 12  # plotting position for zero memory on the log axis

def mem_x(r):
    if r['state_numbers'] == 0: return NLX
    jit = 1.0
    if r['family'] == 'LSTM (size sweep)': jit = 1 + 0.07 * (int(r['decoder'][-1]) - 1)
    if r['family'] == 'LSTM (main models)': jit = 1.12
    return r['state_numbers'] * jit

def mem_axes(ax):
    ax.set_xscale('log'); ax.set_xlim(8, 2.5e5)
    ax.set_xticks([NLX, 100, 1e3, 1e4, 1e5], ['0', '100', '1k', '10k', '100k']); ax.minorticks_off()
    ax.text(25, ax.get_ylim()[0], '//', ha='center', va='center', color=q.AXIS, fontsize=10, clip_on=False)
    ax.set_xlabel('Numbers carried between rounds (log)')
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))

def mem_plot(ax, rows, key, label_bayes=True):
    for fam, c in FAM.items():
        d = [r for r in rows if r['family'] == fam]
        sweep = fam == 'LSTM (size sweep)'
        ax.scatter([mem_x(r) for r in d], [r[key] for r in d], s=22 if sweep else 46, color=c, alpha=0.55 if sweep else 0.95,
                   edgecolor='white', linewidth=1, label=fam, zorder=2 if sweep else 3)
    for r in rows:
        if r['family'] == 'Memoryless' or (label_bayes and r['family'] == 'Bayes filter'):
            ax.annotate(r['decoder'], (mem_x(r), r[key]), xytext=(7, -3), textcoords='offset points', fontsize=7.5, color=q.TEXT)

fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, key, t in [(axs[0], 'grid_accuracy', 'Mean of 61 stationary noise settings'), (axs[1], 'nominal_accuracy', 'Nominal setting only')]:
    mem_plot(ax, mem, key, label_bayes=(key == 'grid_accuracy'))
    mt = next(r for r in mem if r['id'] == 'bayes_matched')
    ax.axhline(mt[key], color=q.MUTED, ls='--', lw=1, zorder=1)
    mem_axes(ax); ax.set_title(t); ax.set_ylabel('Accuracy after 50 rounds')
axs[0].legend(loc='lower right')
fig.text(0, -0.04, 'Right panel: blue points at ~100% are the four Bayes filters (unlabelled; they overlap). Dashed line: Bayes · matched (oracle). At the nominal setting 1,024 trials cannot separate accuracies above ~99.7%.', color=q.TEXT2, fontsize=8)
fig.tight_layout(); q.save(fig, '02_memory_vs_accuracy'); plt.show()"""),
    code("""def frontier_plot(ax, pts, x, y, xlabel, ylabel, higher_better=True, xzero=None):
    front = q.pareto(pts, x, y, higher_better)
    fx = lambda d: (xzero if (xzero and x(d) == 0) else x(d))
    on = {id(d) for d in front}
    ax.scatter([fx(d) for d in pts if id(d) not in on], [y(d) for d in pts if id(d) not in on], s=18, color=q.MUTED, alpha=0.7, label='Dominated')
    xs = [fx(d) for d in front] + [ax.get_xlim()[1] if False else fx(front[-1]) * 3]
    ys = [y(d) for d in front] + [y(front[-1])]
    ax.step(xs, ys, where='post', color=q.SERIES[0], lw=2, zorder=3)
    ax.scatter([fx(d) for d in front], [y(d) for d in front], s=55, color=q.SERIES[0], edgecolor='white', linewidth=1.5, zorder=4, label='Frontier')
    ax.set_xscale('log'); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax._front = (front, fx, y)  # labelled by label_points once the axes are final
    return front

def label_points(ax, pts, fx, y):
    # Label frontier points best-first; drop any label that would overlap one already placed.
    fig = ax.figure; fig.canvas.draw(); placed = []
    for d in reversed(pts):
        first = d is pts[0]  # leftmost point: label to the right so it stays inside the axes
        t = ax.annotate(d['decoder'], (fx(d), y(d)), xytext=(6 if first else -6, 7), textcoords='offset points', ha='left' if first else 'right', fontsize=7.5, color=q.TEXT)
        bb = t.get_window_extent(fig.canvas.get_renderer()).expanded(1.05, 1.15)
        if any(bb.overlaps(p) for p in placed): t.remove()
        else: placed.append(bb)

fig, ax = plt.subplots(figsize=(7.2, 4.4))
front = frontier_plot(ax, mem, lambda d: d['state_numbers'], lambda d: d['grid_accuracy'],
                      'Numbers carried between rounds (log)', 'Accuracy after 50 rounds (61-setting mean)', xzero=NLX)
mem_axes(ax); ax.legend(loc='lower right'); ax.set_title('Memory–accuracy Pareto frontier (with matched Bayes)')
label_points(ax, *ax._front)
q.save(fig, '02_pareto_memory'); plt.show()
for d in front: print(f"{d['decoder']:32s} {d['state_numbers']:>7,d}  {d['grid_accuracy']:.1%}")"""),
    code("""cost = q.load('cost_pareto'); env = q.cost_env()
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, key, xl in [(axs[0], 'us_per_trial_round', 'GPU time per trial-round, µs (log)'), (axs[1], 'peak_gpu_gb', 'Peak GPU memory, GB (log)')]:
    pts = [d for d in cost if d[key] is not None]
    front = frontier_plot(ax, pts, lambda d: d[key], lambda d: d['mean_ler'], xl, 'Time-averaged error (log, better ↑)', higher_better=False)
    ax.set_yscale('log'); ax.invert_yaxis(); log_ticks(ax.yaxis, PF)
    log_ticks(ax.xaxis, mpl.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    label_points(ax, *ax._front)
    ax.set_title('Compute cost vs error at the nominal setting' if key == 'us_per_trial_round' else 'Peak GPU memory vs error')
    print(xl); [print(f"   {d['decoder']:32s} {d[key]:.3g}  {d['mean_ler']:.3%}") for d in front]
axs[0].legend(loc='lower right')
fig.text(0, -0.05, f"σq = 0.2L, σm = 0.05L, ρ = 0.9, 50 rounds, 8,000 trials (2,000 for Bayes-IMM and windowed filters). Measured on {env.get('gpu')}. "
         "Nearest lattice runs on the CPU and is absent from the GPU-memory panel.", color=q.TEXT2, fontsize=8)
fig.tight_layout(); q.save(fig, '02_pareto_cost'); plt.show()"""),
]

# ------------------------------------------------------------------ 03
NOTEBOOKS["03_noise_heatmaps"] = [
    md(f"""# Noise heatmaps: decoders across 61 noise settings

Matplotlib version of the dashboard's *Noise heatmaps* section (run `e940f6fb63229b90`). {SCOPE}

Shot failure at round 50, 1,024 development-split trials per cell. Each figure is one slice through the
(σq, σm, ρ) grid; panels are six representative decoders. The full set of 20 decoders on the σq × ρ slice
follows at the end."""),
    code("""hm = q.load('heatmaps')
PLANES = {'q_rho': ('sigma_q', 'rho', 'sigma_m', 0.05), 'q_m': ('sigma_q', 'sigma_m', 'rho', 0.9), 'rho_m': ('rho', 'sigma_m', 'sigma_q', 0.2)}
SYM = {'sigma_q': 'σq', 'sigma_m': 'σm', 'rho': 'ρ'}
names = dict((r['decoder_id'], r['decoder']) for r in hm)

def slice_matrix(did, plane):
    xk, yk, fk, fv = PLANES[plane]
    cells = [r for r in hm if r['decoder_id'] == did and abs(r[fk] - fv) < 1e-9]
    xs = sorted({r[xk] for r in cells}); ys = sorted({r[yk] for r in cells}, reverse=True)
    M = [[next((r['p_fail'] for r in cells if r[xk] == x and r[yk] == y), None) for x in xs] for y in ys]
    return M, xs, ys

def slice_figure(ids, plane, ncols=3, fname=None):
    xk, yk, fk, fv = PLANES[plane]
    nrows = -(-len(ids) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.4 * nrows), squeeze=False)
    for ax, did in zip(axs.flat, ids):
        M, xs, ys = slice_matrix(did, plane)
        im = annotated_heat(ax, M, [f'{y:g}' for y in ys], [f'{x:g}' for x in xs])
        ax.set_title(names[did], fontsize=9.5); ax.set_xlabel(SYM[xk]); ax.set_ylabel(SYM[yk])
    for ax in list(axs.flat)[len(ids):]: ax.set_visible(False)
    fig.suptitle(f'Shot failure at round 50 — {SYM[xk]} × {SYM[yk]} slice at {SYM[fk]} = {fv:g}' + ('L' if fk != 'rho' else ''), x=0.01, ha='left', fontsize=11)
    fig.tight_layout(); fig.colorbar(im, ax=axs, shrink=0.6, label='Shot failure (log)', format=PF)
    if fname: q.save(fig, fname)
    plt.show()

KEY = ['nl', 'bayes_matched', 'bayes_broad', 'bayes_nominal', 'lstm_broad_s0', 'lstm_nominal_s0']"""),
    code("slice_figure(KEY, 'q_rho', fname='03_heatmap_sigmaq_rho')"),
    code("slice_figure(KEY, 'q_m', fname='03_heatmap_sigmaq_sigmam')"),
    code("slice_figure(KEY, 'rho_m', fname='03_heatmap_rho_sigmam')"),
    code("""ALL = [i for i in names if i != 'no_correction']
slice_figure(ALL, 'q_rho', ncols=5, fname='03_heatmap_all_decoders_sigmaq_rho')"""),
]

# ------------------------------------------------------------------ 04
NOTEBOOKS["04_lstm_size_sweep"] = [
    md(f"""# LSTM width × depth × seed sweep (36 models)

Matplotlib version of the dashboard's *LSTM size sweep* section (run `9aab4963bc37dcea`). {SCOPE}

Each dot is one trained model, 3 seeds per width × depth; 50 rounds; 1,024 trials per cell."""),
    code("""ls = q.load('lstm_sweep')
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, key, t in [(axs[0], 'nominal_p', 'Shot failure at the nominal cell'), (axs[1], 'grid_mean_p', 'Mean shot failure over the 61-cell grid')]:
    for L in (1, 2, 3):
        d = [r for r in ls if r['layers'] == L]
        ax.scatter([r['parameters'] * (1 + 0.06 * (r['seed'] - 1)) for r in d], [r[key] for r in d], s=40, color=q.SERIES[L - 1],
                   edgecolor='white', linewidth=1, label=f'{L} layer' + ('s' if L > 1 else ''))
    ax.set_xscale('log'); ax.set_xlabel('Trainable parameters (log)'); ax.set_title(t)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=1)); ax.set_ylim(bottom=0)
axs[0].set_ylabel('Shot failure at round 50'); axs[0].legend()
fig.tight_layout(); q.save(fig, '04_lstm_size_sweep'); plt.show()
best = min(ls, key=lambda r: r['grid_mean_p'])
print(f"Best grid mean: {best['hidden']}x{best['layers']} seed {best['seed']}: {best['grid_mean_p']:.2%} failure ({1-best['grid_mean_p']:.1%} accuracy)")"""),
]

# ------------------------------------------------------------------ 05
NOTEBOOKS["05_statistical_binary_continuous"] = [
    md(f"""# Statistical decoders (non-stationary noise), one-bit syndromes (E14) and fine corrections (E15)

Matplotlib version of the dashboard's *Statistical decoders* and *Binary & continuous* sections. {SCOPE}

Statistical benchmark (run `e2352f69bed4e9a3`): terminal logical error after 100 rounds, 2,048 shared evaluation
episodes per scenario. Seeded methods show the mean, with min–max over 3 seeds underneath when the seeds differ at the displayed precision. These are exploratory
local results: the robust beam and particle decoders are under-resolved and the Markov fits hit their iteration caps.
`schedule_oracle` is privileged (it knows the schedule)."""),
    code("""st = q.load('statistical')
SCEN = ['nominal', 'white', 'readout', 'sigma_step', 'rho_step', 'sinusoid', 'telegraph', 'burst']
methods = sorted({r['method'] for r in st}, key=lambda m: np.mean([r['p_mean'] for r in st if r['method'] == m]))
cell = {(r['method'], r['scenario']): r for r in st}
M = [[cell[(m, s)]['p_mean'] if (m, s) in cell else None for s in SCEN] for m in methods]
S = [[(f"{pct(cell[(m, s)]['p_min'])}–{pct(cell[(m, s)]['p_max'])}" if (m, s) in cell and cell[(m, s)]['seeds'] > 1 and pct(cell[(m, s)]['p_min']) != pct(cell[(m, s)]['p_max']) else None) for s in SCEN] for m in methods]
fig, ax = plt.subplots(figsize=(11, 7))
im = annotated_heat(ax, M, [m.replace('_', ' ') for m in methods], [s.replace('_', ' ') for s in SCEN], lo=1e-3, hi=0.5, sub=S)
ax.xaxis.tick_top(); fig.colorbar(im, ax=ax, shrink=0.7, label='Terminal logical error, round 100 (log)', format=PF)
ax.set_title('Statistical / quant-finance decoders, sorted by mean error across scenarios', pad=28)
q.save(fig, '05_statistical_decoders'); plt.show()"""),
    code("""e14 = q.load('e14_binary')
lab = lambda d: f"{d['scale']} · ρ {d['rho']} · vis {d['visibility']} · p_flip {d['p_flip']} · m {d['m']}"
rows = list(dict.fromkeys(lab(d) for d in e14)); decs = list(dict.fromkeys(d['decoder'] for d in e14))
c = {(lab(d), d['decoder']): d['pl_h'] for d in e14}
fig, ax = plt.subplots(figsize=(2.0 + 1.25 * len(decs), 0.36 * len(rows) + 1.5))
im = annotated_heat(ax, [[c.get((r, k)) for k in decs] for r in rows], rows, [textwrap.fill(k, 12) for k in decs], lo=1e-3, hi=0.5)
ax.xaxis.tick_top(); fig.colorbar(im, ax=ax, shrink=0.5, label='Logical error at horizon (log)', format=PF)
ax.set_title('E14: one-bit syndromes (bit-LSTM never trained, so absent)', pad=40)
q.save(fig, '05_e14_binary'); plt.show()"""),
    code("""e15 = q.load('e15_continuous')
rows = list(dict.fromkeys(d['point'] for d in e15)); decs = list(dict.fromkeys(d['decoder'] for d in e15))
c = {(d['point'], d['decoder']): d['pl_h'] for d in e15}
fig, ax = plt.subplots(figsize=(2.5 + 1.4 * len(decs), 0.45 * len(rows) + 1.6))
im = annotated_heat(ax, [[c.get((r, k)) for k in decs] for r in rows], rows, [textwrap.fill(k, 12) for k in decs], lo=1e-3, hi=0.5)
ax.xaxis.tick_top(); fig.colorbar(im, ax=ax, shrink=0.7, label='Logical error at 200 rounds (log)', format=PF)
ax.set_title('E15: continuous vs parity corrections, 20,000 trials (DQN never trained, so absent)', pad=34)
q.save(fig, '05_e15_continuous'); plt.show()"""),
]

# ------------------------------------------------------------------ 06
NOTEBOOKS["06_reproductions_and_validation"] = [
    md("""# Published-paper reproductions and simulator validation checks

Matplotlib version of the dashboard's *Reproductions* and *Simulator validation* sections.

Baireuther 2018 Fig. 3 (run `aaacc7ab3e3a280d`) is compared on fitted error per cycle against the published 0.00209,
with a bootstrap 95% interval. Convy 2022 has no published target here because the published-control mismatch is
unresolved; its intervals are Wilson 95%. Validation rows are component checks only: they do not validate the full
GKP protocol, hardware or decoder performance. Deterministic errors have no Monte Carlo interval."""),
    code("""curve = q.load('baireuther_curve'); rep = q.load('reproductions')
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={'width_ratios': [1.3, 1, 1]})
ax = axs[0]
ax.plot([d['cycle'] for d in curve], [d['fidelity'] for d in curve], '-o', ms=4, color=q.SERIES[0])
ax.set_xlabel('QEC cycles'); ax.set_ylabel('Logical fidelity'); ax.set_title('Baireuther 2018 Fig. 3: measured fidelity (50,000 trials per point)', fontsize=9.5)
b = next(r for r in rep if r['study'].startswith('Baireuther'))
ax = axs[1]
ax.plot([b['lo'], b['hi']], [0, 0], color=q.SERIES[0], lw=3, alpha=0.5, solid_capstyle='round')
ax.plot(b['measured'], 0, 'o', color=q.SERIES[0], ms=8, label=f"Measured {b['measured']:.5f}")
ax.axvline(b['published'], color=q.STATUS['critical'], ls='--', lw=1.5, label=f"Published {b['published']:.5f}")
ax.set_yticks([]); ax.set_xlabel('ε per cycle'); ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4)); ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25)); ax.grid(axis='y', visible=False)
ax.set_title(b['verdict'], fontsize=9.5)
cv = [r for r in rep if r['study'].startswith('Convy')]
ax = axs[2]
for i, r in enumerate(cv):
    ax.plot([r['lo'], r['hi']], [i, i], color=q.SERIES[0], lw=3, alpha=0.5, solid_capstyle='round'); ax.plot(r['measured'], i, 'o', color=q.SERIES[0], ms=7)
ax.set_yticks(range(len(cv)), [r['arm'] for r in cv]); ax.set_xlabel('Final-step fidelity'); ax.grid(axis='y', visible=False)
ax.set_title('Convy 2022 anchor (diagnostic; no target)', fontsize=9.5)
fig.tight_layout(); q.save(fig, '06_reproductions'); plt.show()"""),
    code("""val = q.load('validation')
RC = {'Pass': q.STATUS['good'], 'Mixed': q.STATUS['warning'], 'Fail': q.STATUS['critical'], 'Not run': q.MUTED}
fig, ax = plt.subplots(figsize=(10, 0.42 * len(val) + 1.2))
for i, r in enumerate(val[::-1]):
    tot, ok = r['total'] or 0, r['passed'] or 0
    ax.barh(i, 1 if tot else 0, color='#efefef', height=0.6)
    ax.barh(i, ok / tot if tot else 0, color=RC[r['result']], height=0.6)
    err = '' if r['max_error'] is None else f" · max {r['max_error']:.2g} ({r['error_kind']})"
    txt = f"{r['result']}: {ok}/{tot}{err}" if tot else f"{r['result']} ({r['error_kind']})"
    ax.text(1.02, i, txt, va='center', fontsize=8, color=q.TEXT)
ax.set_yticks(range(len(val)), [f"{r['check']}  [{r['study'].split(' (')[0]}]" for r in val[::-1]])
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0)); ax.grid(axis='y', visible=False)
ax.set_xlabel('Share of registered checks passed'); ax.set_title('Simulator validation checks (component scope only)')
q.save(fig, '06_validation_checks'); plt.show()"""),
]

# ------------------------------------------------------------------ 07
NOTEBOOKS["07_without_matched_bayes"] = [
    md(f"""# Decoder ranking without the matched (oracle) Bayes filter

`Bayes · matched` is handed the true σq, σm and ρ at every cell, so it is an oracle reference and not a deployable
decoder. This notebook drops it (and the no-correction reference) and re-ranks everything else on the paired
61-cell heatmap grid (run `e940f6fb63229b90`; 1,024 dev trials per cell; accuracy = 1 − counts[49]/trials, higher is
better). The best size-sweep LSTM, scored on the same streams, is included. {SCOPE}

No paired significance test was run: the ~1-point gaps among the leading decoders are not established as significant.
"Best in cell" counts include ties."""),
    code("""p, names, params, trials = q.heatmap_cells()
ids = [i for i in names if i not in ('bayes_matched', 'no_correction')]
nom = next(k for k, v in params.items() if v == q.NOMINAL)
cells = list(params)
best = {k: min(p[i][k] for i in ids) for k in cells}
rows = []
for i in ids:
    v = sorted(p[i].values())
    rows.append({'id': i, 'decoder': names[i], 'grid': 1 - sum(v) / len(v), 'nominal': 1 - p[i][nom], 'worst': 1 - v[-1],
                 'median': 1 - v[len(v) // 2], 'best_in_cell': sum(p[i][k] == best[k] for k in cells),
                 'beats_nl': sum(p[i][k] < p['nl'][k] for k in cells)})
mem = q.load('memory')
sweep_best = max((r for r in mem if r['family'] == 'LSTM (size sweep)'), key=lambda r: r['grid_accuracy'])
rows.append({'id': sweep_best['id'], 'decoder': sweep_best['decoder'] + ' (best of 36)', 'grid': sweep_best['grid_accuracy'],
             'nominal': sweep_best['nominal_accuracy'], 'worst': None, 'median': None, 'best_in_cell': None, 'beats_nl': None})
rows.sort(key=lambda r: -r['grid'])
f = lambda v, s='{:.1%}': '—' if v is None else s.format(v)
print(f"{'Decoder':44s} {'61-cell':>8s} {'nominal':>8s} {'worst':>7s} {'median':>7s} {'best-in-cell':>12s} {'beats NL':>9s}")
for r in rows:
    print(f"{r['decoder']:44s} {f(r['grid']):>8s} {f(r['nominal'], '{:.2%}'):>8s} {f(r['worst']):>7s} {f(r['median']):>7s} {f(r['best_in_cell'], '{}'):>12s} {f(r['beats_nl'], '{}'):>9s}")
matched = next(r for r in mem if r['id'] == 'bayes_matched')['grid_accuracy']
print(f"\\nExcluded oracle reference: Bayes · matched, 61-cell mean {matched:.1%}")"""),
    code("""def fam_color(r):
    if r['id'] == 'nl': return q.MUTED
    return q.SERIES[0] if r['id'].startswith('bayes') else q.SERIES[1]
fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(rows) + 1.3))
y = np.arange(len(rows))[::-1]
ax.barh(y, [r['grid'] for r in rows], color=[fam_color(r) for r in rows], height=0.68)
for yi, r in zip(y, rows): ax.text(r['grid'] + 0.002, yi, f"{r['grid']:.1%}", va='center', fontsize=7.5, color=q.TEXT)
nl = next(r for r in rows if r['id'] == 'nl')['grid']
ax.axvline(nl, color=q.TEXT2, ls=':', lw=1)
ax.set_yticks(y, [r['decoder'] for r in rows]); ax.set_xlim(0.6, 0.76); ax.grid(axis='y', visible=False)
ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0)); ax.set_xlabel('Accuracy after 50 rounds, mean of 61 noise settings')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=q.SERIES[0], label='Bayes filter'), Patch(color=q.SERIES[1], label='LSTM'), Patch(color=q.MUTED, label='Nearest lattice (dotted line)')], loc='lower right')
ax.set_title('Deployable decoders ranked, matched Bayes excluded')
fig.text(0, -0.03, f'Excluded oracle Bayes · matched would sit at {matched:.1%}. 1,024 dev trials per cell; no paired significance test run. Axis starts at 60%.', color=q.TEXT2, fontsize=8)
q.save(fig, '07_ranking_without_matched_bayes'); plt.show()"""),
    code("""top = [r for r in rows if r['best_in_cell'] is not None and r['id'] != 'nl'][:8]
diffs = [[(1 - p[r['id']][k]) - (1 - p['nl'][k]) for k in cells] for r in top]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.axvline(0, color=q.TEXT2, lw=1)
bp = ax.boxplot(diffs[::-1], orientation='horizontal', widths=0.5, showfliers=False, patch_artist=True,
                medianprops={'color': q.TEXT}, whiskerprops={'color': q.AXIS}, capprops={'color': q.AXIS})
for b, r in zip(bp['boxes'], top[::-1]): b.set_facecolor(fam_color(r)); b.set_alpha(0.35); b.set_edgecolor(fam_color(r))
rng = np.random.default_rng(0)
for j, (d, r) in enumerate(zip(diffs[::-1], top[::-1]), start=1):
    ax.scatter(d, j + rng.uniform(-0.15, 0.15, len(d)), s=9, color=fam_color(r), alpha=0.7, zorder=3)
ax.set_yticks(range(1, len(top) + 1), [r['decoder'] for r in top[::-1]]); ax.grid(axis='y', visible=False)
ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel('Per-cell accuracy gain over nearest lattice (percentage points; paired streams)')
ax.set_title('Where the gains come from: 61 paired cells per decoder')
q.save(fig, '07_gain_over_nl_per_cell'); plt.show()"""),
    code("""dep = [r for r in mem if r['id'] != 'bayes_matched']
fig, ax = plt.subplots(figsize=(7.4, 4.5))
FAM = {'Memoryless': q.MUTED, 'Bayes filter': q.SERIES[0], 'LSTM (main models)': q.SERIES[1], 'LSTM (size sweep)': q.SERIES[2]}
NLX = 12
mx = lambda r: NLX if r['state_numbers'] == 0 else r['state_numbers'] * (1 + 0.07 * (int(r['decoder'][-1]) - 1) if r['family'] == 'LSTM (size sweep)' else 1.12 if r['family'] == 'LSTM (main models)' else 1)
for fam, c in FAM.items():
    d = [r for r in dep if r['family'] == fam]; sw = fam == 'LSTM (size sweep)'
    ax.scatter([mx(r) for r in d], [r['grid_accuracy'] for r in d], s=22 if sw else 46, color=c, alpha=0.55 if sw else 0.95, edgecolor='white', linewidth=1, label=fam)
front = q.pareto(dep, lambda d: d['state_numbers'], lambda d: d['grid_accuracy'])
ax.step([mx(d) for d in front] + [mx(front[-1]) * 3], [d['grid_accuracy'] for d in front] + [front[-1]['grid_accuracy']], where='post', color=q.TEXT2, lw=1.2, ls='--', label='Pareto frontier', zorder=1)
ax.set_xscale('log'); ax.set_xlim(8, 2.5e5); ax.set_xticks([NLX, 100, 1e3, 1e4, 1e5], ['0', '100', '1k', '10k', '100k']); ax.minorticks_off()
fig.canvas.draw(); placed = []
for d in reversed(front):
    first = d is front[0]
    t = ax.annotate(d['decoder'], (mx(d), d['grid_accuracy']), xytext=(6 if first else -6, 7), textcoords='offset points', ha='left' if first else 'right', fontsize=7.5)
    bb = t.get_window_extent(fig.canvas.get_renderer()).expanded(1.05, 1.15)
    if any(bb.overlaps(p) for p in placed): t.remove()
    else: placed.append(bb)
ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel('Numbers carried between rounds (log)'); ax.set_ylabel('Accuracy after 50 rounds (61-setting mean)')
ax.legend(loc='lower right'); ax.set_title('Memory vs accuracy, matched Bayes excluded')
fig.text(0, -0.08, 'Frontier labels that would overlap are dropped; the full frontier is printed below.', color=q.TEXT2, fontsize=8)
fig.text(0, -0.04, 'Bayes memory is the 96-point grid posterior, an implementation choice; a 64-point grid gave the same error within MC noise.', color=q.TEXT2, fontsize=8)
q.save(fig, '07_memory_vs_accuracy_without_matched'); plt.show()
for d in front: print(f"{d['decoder']:32s} {d['state_numbers']:>7,d}  {d['grid_accuracy']:.1%}")"""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="python3", help="Jupyter kernel used to execute the notebooks")
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--only", nargs="*", help="notebook names to (re)build")
    a = ap.parse_args()
    for name, cells in NOTEBOOKS.items():
        if a.only and name not in a.only:
            continue
        n = build(cells)
        if not a.no_execute:
            from nbclient import NotebookClient
            NotebookClient(n, kernel_name=a.kernel, timeout=900, resources={"metadata": {"path": str(HERE)}}).execute()
            n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = HERE / f"{name}.ipynb"
        nbformat.write(n, path)
        print("wrote", path.name)


if __name__ == "__main__":
    main()
