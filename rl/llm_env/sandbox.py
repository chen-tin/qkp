"""Turn an LLM completion into a Decoder the simulator can call, in isolation.

extract_code   last fenced python block that defines `class Decoder`
check_code     static allowlist (imports numpy/math only, no dunder or file APIs)
CandidateProcess  child process running the candidate; .factory(b) returns a
               proxy with the simulator's Decoder contract (reset, decode).

The child only ever receives syndrome arrays. Process isolation and resource
limits are the boundary; the static check and restricted builtins are a cheap
first filter, not a security guarantee (docs/llm_rl_decoder_experiment.md).
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import time

import numpy as np

CHILD = Path(__file__).with_name('_child.py')
FENCE = re.compile(r'```(?:python|py)?[ \t]*\n(.*?)```', re.S)
ALLOWED_IMPORTS = {'numpy', 'math'}
BANNED_NAMES = {'__import__', 'eval', 'exec', 'compile', 'open', 'globals', 'locals', 'vars', 'getattr',
                'setattr', 'delattr', 'input', 'breakpoint', 'memoryview'}
# numpy file, process and foreign-function entry points
BANNED_ATTRS = {'load', 'save', 'savez', 'savez_compressed', 'savetxt', 'loadtxt', 'genfromtxt', 'fromfile',
                'tofile', 'memmap', 'DataSource', 'ctypeslib', 'ctypes', 'f2py', 'lib', 'distutils',
                'testing', 'dump', 'dumps', 'fromregex', 'show_config', 'os', 'sys'}
MAX_CODE_CHARS = 20000


class CandidateError(Exception):
    """The candidate program is invalid: parse, policy, exception, timeout or output."""


def extract_code(completion):
    blocks = [b for b in FENCE.findall(completion or '') if re.search(r'^\s*class\s+Decoder\b', b, re.M)]
    if not blocks:
        raise CandidateError('no ```python block defining class Decoder')
    return blocks[-1].strip()+'\n'


def check_code(code):
    if len(code) > MAX_CODE_CHARS:
        raise CandidateError('code too long')
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise CandidateError(f'SyntaxError: {e.msg} (line {e.lineno})') from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split('.')[0] not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            bad = [node.module or '.'] if node.level or (node.module or '').split('.')[0] not in ALLOWED_IMPORTS else []
        else:
            bad = []
        if bad:
            raise CandidateError(f'import not allowed: {bad}')
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise CandidateError(f'name not allowed: {node.id}')
        if isinstance(node, ast.Attribute):
            if node.attr.startswith('__') and node.attr != '__init__':
                raise CandidateError(f'attribute not allowed: {node.attr}')
            if node.attr in BANNED_ATTRS:
                raise CandidateError(f'attribute not allowed: {node.attr}')
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise CandidateError(f'construct not allowed: {type(node).__name__}')
    if not any(isinstance(n, ast.ClassDef) and n.name == 'Decoder' for n in tree.body):
        raise CandidateError('no top-level class Decoder')
    return code


def code_hash(code):
    return hashlib.sha256(code.encode()).hexdigest()


class CandidateProcess:
    """Context manager owning one sandbox child for one simulation run."""

    def __init__(self, code, call_timeout=2., cpu_seconds=60, memory_mb=1024, start_timeout=30.):
        self.code, self.call_timeout = code, call_timeout
        self.cpu_seconds, self.memory_mb, self.start_timeout = cpu_seconds, memory_mb, start_timeout
        self.proc = None
        self.calls = 0
        self.decode_seconds = 0.

    def __enter__(self):
        self._dir = tempfile.TemporaryDirectory(prefix='qkp_candidate_')
        env = {'PATH': '/usr/bin:/bin', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
               'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
        self.proc = subprocess.Popen([sys.executable, '-I', str(CHILD), str(self.cpu_seconds), str(self.memory_mb)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     cwd=self._dir.name, env=env, start_new_session=True)
        self._buffer = b''
        self._send({'code': self.code})
        head, _ = self._receive(self.start_timeout)
        if not head.get('ok'):
            raise CandidateError(head.get('error', 'candidate failed to load'))
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill();self.proc.wait()
        self._dir.cleanup()
        return False

    def _send(self, head, payload=None):
        if payload is not None:
            head = {**head, 'n': int(payload.size)}
        try:
            self.proc.stdin.write(json.dumps(head).encode()+b'\n')
            if payload is not None:
                self.proc.stdin.write(np.ascontiguousarray(payload, dtype='<f8').tobytes())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise CandidateError(f'candidate process exited (code {self.proc.poll()})') from None

    def _read(self, n, deadline):
        fd = self.proc.stdout.fileno()
        while len(self._buffer) < n:
            left = deadline-time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                self.proc.kill()
                raise CandidateError('timeout')
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                raise CandidateError(f'candidate process exited (code {self.proc.wait()})')
            self._buffer += chunk
        out, self._buffer = self._buffer[:n], self._buffer[n:]
        return out

    def _receive(self, timeout):
        deadline = time.monotonic()+timeout
        line = b''
        while not line.endswith(b'\n'):
            line += self._read(1, deadline)
            if len(line) > 4096:
                raise CandidateError('malformed reply')
        try:
            head = json.loads(line)
            n = int(head.get('n', 0))
        except (ValueError, TypeError, AttributeError):
            raise CandidateError('malformed reply') from None
        if not 0 <= n <= 1 << 24:
            raise CandidateError('malformed reply')
        payload = np.frombuffer(self._read(8*n, deadline), dtype='<f8') if n else None
        return head, payload

    def _call(self, head, payload=None):
        tick = time.monotonic()
        self._send(head, payload)
        reply, out = self._receive(self.call_timeout)
        self.calls += 1;self.decode_seconds += time.monotonic()-tick
        if not reply.get('ok'):
            raise CandidateError(reply.get('error', 'candidate error'))
        return reply, out

    def factory(self, trials):
        reply, _ = self._call({'op': 'new', 'trials': int(trials)})
        return _Proxy(self, reply['id'], int(trials))


class _Proxy:
    """Simulator-side Decoder: forwards syndromes and validates corrections."""

    name = 'candidate'

    def __init__(self, owner, index, trials):
        self.owner, self.index, self.trials = owner, index, trials

    def reset(self, trials):
        self.trials = int(trials)
        self.owner._call({'op': 'reset', 'id': self.index, 'trials': self.trials})

    def decode(self, syndrome):
        s = np.asarray(syndrome, dtype=np.float64).reshape(-1)
        _, out = self.owner._call({'op': 'decode', 'id': self.index}, s)
        if out is None or out.shape != s.shape:
            raise CandidateError(f'decode returned shape {None if out is None else out.shape}, expected {s.shape}')
        if not np.all(np.isfinite(out)):
            raise CandidateError('decode returned non-finite values')
        return out.copy()
