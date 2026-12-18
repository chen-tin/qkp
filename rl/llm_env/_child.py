"""Sandbox child: runs one candidate Decoder class, sees syndromes only.

Started by sandbox.CandidateProcess as `python -I _child.py <cpu_s> <mem_mb>`.
Protocol on the original stdin/stdout: one JSON header line, optionally
followed by a raw little-endian float64 payload of header["n"] values. Never
pickle. The candidate's own prints go to /dev/null.
"""
import builtins
import json
import math
import os
import sys

import numpy as np

ALLOWED_MODULES = ('numpy', 'math')
REMOVED_BUILTINS = ('open', 'exec', 'eval', 'compile', 'input', 'breakpoint', 'help', 'exit', 'quit',
                    'globals', 'locals', 'vars', 'memoryview')


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split('.')[0] not in ALLOWED_MODULES:
        raise ImportError(f'import of {name!r} is not allowed')
    return __import__(name, globals, locals, fromlist, level)


def _limit(cpu_seconds, memory_mb):
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds+1))
    for name in ('RLIMIT_AS', 'RLIMIT_DATA'):
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        try:
            resource.setrlimit(limit, (memory_mb << 20, memory_mb << 20))
        except (ValueError, OSError):
            pass  # macOS does not enforce RLIMIT_AS; recorded as a sandbox limitation
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    except (ValueError, OSError):
        pass
    if hasattr(resource, 'RLIMIT_NPROC'):
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
        except (ValueError, OSError):
            pass


def main():
    cpu_seconds, memory_mb = int(sys.argv[1]), int(sys.argv[2])
    rx = os.fdopen(os.dup(0), 'rb', buffering=0)
    tx = os.fdopen(os.dup(1), 'wb', buffering=0)
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1):
        os.dup2(null, fd)

    def read_exact(n):
        chunks = []
        while n:
            chunk = rx.read(n)
            if not chunk:
                raise EOFError
            chunks.append(chunk);n -= len(chunk)
        return b''.join(chunks)

    def receive():
        line = bytearray()
        while not line.endswith(b'\n'):
            c = rx.read(1)
            if not c:
                raise EOFError
            line += c
            if len(line) > 1 << 22:
                raise ValueError('header too long')
        head = json.loads(line)
        payload = np.frombuffer(read_exact(8*head['n']), dtype='<f8') if head.get('n') else None
        return head, payload

    def send(head, payload=None):
        if payload is not None:
            head = {**head, 'n': int(payload.size)}
        tx.write(json.dumps(head).encode()+b'\n')
        if payload is not None:
            tx.write(payload.astype('<f8').tobytes())

    head, _ = receive()
    for sub in ('random', 'fft', 'linalg'):  # load lazily imported submodules before file limits
        getattr(np, sub)
    safe = {k: v for k, v in vars(builtins).items() if k not in REMOVED_BUILTINS}
    safe['__import__'] = _guarded_import
    scope = {'__builtins__': safe, '__name__': 'candidate', 'np': np, 'numpy': np, 'math': math}
    _limit(cpu_seconds, memory_mb)
    try:
        exec(head['code'], scope)
        cls = scope['Decoder']
        if not isinstance(cls, type):
            raise TypeError('Decoder is not a class')
    except BaseException as e:  # report, never crash silently
        send({'ok': False, 'error': f'{type(e).__name__}: {e}'[:500]})
        return
    send({'ok': True})
    instances = []
    while True:
        try:
            head, payload = receive()
        except EOFError:
            return
        try:
            op = head['op']
            if op == 'new':
                d = cls();d.reset(int(head['trials']));instances.append(d)
                send({'ok': True, 'id': len(instances)-1})
            elif op == 'reset':
                instances[head['id']].reset(int(head['trials']));send({'ok': True})
            elif op == 'decode':
                out = np.asarray(instances[head['id']].decode(payload.copy()), dtype=np.float64).reshape(-1)
                send({'ok': True}, out)
            else:
                raise ValueError(op)
        except BaseException as e:
            send({'ok': False, 'error': f'{type(e).__name__}: {e}'[:500]})


if __name__ == '__main__':
    main()
