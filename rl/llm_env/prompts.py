"""Build the pocketrl JSONL prompt sets (train / heldout x disclosed / blind).

  python -m rl.llm_env.prompts --out results/llm_env/prompts [--conditions S1 S2 ...]

Each row: prompt, condition_id, variant, split, dataset (pocketrl reports
evaluation separately per `dataset`). The answer is never in the row: the
reward simulates the program.
"""
import argparse
import hashlib
import json
from pathlib import Path

from rl.llm_env.conditions import BLIND_TEXT, CONDITIONS

TEMPLATE = """You are writing a real-time decoder for a GKP (Gottesman-Kitaev-Preskill) qubit stored in an oscillator.

Setting. Let L = sqrt(pi). Every QEC round, each quadrature (q and p, handled by two independent copies of your decoder) is measured with a finite-energy ancilla. Your decoder receives the wrapped syndrome s in [-L/2, L/2): the accumulated displacement of that quadrature modulo L, plus measurement noise of standard deviation about 0.05 L. Your decoder returns a correction c; the controller displaces the oscillator by -c (c is reduced to [-L, L)). A logical error occurs when the residual displacement ends up nearer an odd multiple of L than an even one, so the important choice each round is between c = s and c = s +/- L. The noise is time-correlated, so the syndrome history carries information that a memoryless rule (c = s) ignores. The run lasts {rounds} rounds; you are scored on the logical fidelity at the end, relative to the memoryless rule and to a Bayesian filter.

Noise. {noise}

Write one Python code block that defines exactly this interface, using only numpy (as np) and math:

```python
import numpy as np

class Decoder:
    def reset(self, trials: int) -> None:
        # called once before the run; trials independent runs are decoded in parallel
        ...

    def decode(self, s: np.ndarray) -> np.ndarray:
        # s: shape (trials,), this round's wrapped syndromes; return corrections, shape (trials,)
        ...
```

Rules: vectorize over trials; keep any memory inside the object; no file, network or system access; each decode call must finish within one second for 512 trials. Think briefly, then give the final code block."""


def build(conditions=None, rounds=8):
    rows = []
    for cid, c in CONDITIONS.items():
        if conditions and cid not in conditions:
            continue
        for variant, noise in (('disclosed', c.disclosed), ('blind', BLIND_TEXT)):
            rows.append({'prompt': TEMPLATE.format(rounds=rounds, noise=noise), 'condition_id': cid,
                         'variant': variant, 'split': c.split, 'dataset': f'{c.split}-{variant}-{c.family}'})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conditions', nargs='+', help='restrict to these ids (e.g. the Phase 1 trainable set)')
    ap.add_argument('--rounds', type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out);out.mkdir(parents=True, exist_ok=True)
    rows = build(args.conditions, args.rounds)
    for split in ('train', 'heldout'):
        part = [r for r in rows if r['split'] == split]
        path = out/f'{split}.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in part))
        print(path, len(part), hashlib.sha256(path.read_bytes()).hexdigest()[:16])


if __name__ == '__main__':
    main()
