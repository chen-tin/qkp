"""Hidden closed-loop fidelity verifier. Photon loss uses the oscillator loss channel."""
import json
import os
import sys
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from quantum import torch_reference as tr
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.quality import Physics
from quantum.qutip_reference import L
from rl.llm_env.sandbox import MAX_CODE_CHARS, CandidateError, CandidateProcess, check_code
from rl.llm_env.simulation import oscillator, summarize

ROUNDS = 8
SEEDS = (26121731, 26121732)


def simulate(factory, seed):
    return tr.simulate(oscillator(4096), ContinuousAncilla(.05 * L),
                       (.20, .05, .90), factory, 2, ROUNDS, seed,
                       physics=Physics(loss_rate=.01614))


class IndependentStreams:
    def __init__(self, streams):
        self.streams = streams

    def decode(self, samples):
        return np.array([stream.decode(np.array([sample]))[0]
                         for stream, sample in zip(self.streams, samples, strict=True)])


def evaluate(path):
    if not path.is_file() or path.stat().st_size > MAX_CODE_CHARS:
        raise CandidateError('missing or oversized decoder.py')
    try:
        code = check_code(path.read_text(encoding='utf-8'))
    except UnicodeError as exc:
        raise CandidateError('invalid source encoding') from exc
    def open_stream(stack):
        process = stack.enter_context(CandidateProcess(code, memory_mb=2048))
        return process.factory(1)
    return score_streams(open_stream)


def score_streams(open_stream, reference="nearest"):
    per_seed = {}
    scores, baselines = [], []
    for seed in SEEDS:
        ref = summarize(simulate(reference, seed), ROUNDS, 0)
        if not ref['gates_pass']:
            raise RuntimeError('reference failed numerical checks')
        with ExitStack() as stack:
            def factory(count):
                return IndependentStreams([open_stream(stack) for _ in range(count)])
            result = summarize(simulate(factory, seed), ROUNDS, 0)
        if not result['gates_pass']:
            return dict(kind='candidate_gate_failure', reward=0.)
        per_seed[str(seed)] = float(np.mean(np.subtract(result['final_fidelity'], ref['final_fidelity'])))
        scores.extend(result['final_fidelity'])
        baselines.extend(ref['final_fidelity'])
    fidelity = float(np.mean(scores))
    if not np.isfinite(fidelity) or not 0 <= fidelity <= 1:
        raise RuntimeError('invalid simulated fidelity')
    return dict(kind='scored', reward=fidelity, reference_fidelity=float(np.mean(baselines)),
                paired_difference=float(np.mean(np.subtract(scores, baselines))), trajectories=len(scores), per_seed_difference=per_seed)


def evaluate_hardware(source, output):
    from fpga import build, Stream, SCALE
    from resource_score import grade

    class QuantizedNearest:
        def decode(self, samples):
            return np.clip(np.rint(samples*SCALE), -8192, 8191) / SCALE

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        hardware = build(source, work)
        reference_dir = work/'reference'
        reference_dir.mkdir()
        try:
            baseline = build(Path(__file__).with_name('reference.v'), reference_dir)
        except CandidateError as exc:
            raise RuntimeError('trusted reference build failed') from exc
        # Exercise boundaries and reset after an unrelated history. Decoders may
        # legitimately disagree with nearest-lattice on individual corrections.
        rng = np.random.default_rng(261218)
        probe = [-8192, 8191, 0, -1, 1, *rng.integers(-8192, 8192, 32).tolist()]
        stream = Stream(work)
        try:
            stream.reset()
            expected = [stream.exchange(1, sample) for sample in probe]
            for sample in rng.integers(-8192, 8192, 17):
                stream.exchange(1, int(sample))
            stream.reset()
            if [stream.exchange(1, sample) for sample in probe] != expected:
                raise CandidateError('stream history survived reset')
        finally:
            stream.close()
        traces = []
        def open_stream(stack):
            stream = Stream(work)
            stack.callback(stream.close)
            stream.reset()
            traces.append(stream.trace)
            return stream
        report = score_streams(open_stream, lambda count: QuantizedNearest())
        report = grade(report, hardware, baseline)
        shutil.copy(work/'decoder.bin', output)
        (output/'replay.json').write_text(json.dumps({
            'bitstream_sha256': hardware['bitstream_sha256'], 'streams': traces}))
        return dict(report, hardware=hardware)


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'reward.txt').unlink(missing_ok=True)
    try:
        rtl = Path('/logs/artifacts/decoder.v')
        if rtl.is_file():
            report = evaluate_hardware(rtl, output)
        elif os.environ.get('GKP_REQUIRE_FPGA') == '1':
            raise CandidateError('hardware track requires decoder.v')
        else:
            report = evaluate(source)
    except CandidateError as exc:
        report = dict(kind='invalid_decoder', reward=0., reason=str(exc))
    (output / 'details.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'reward.txt').write_text(str(report['reward']) + '\n')
