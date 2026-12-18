"""Build a board bitstream and run the mapped logic through its external SPI pins."""
import hashlib
import json
from pathlib import Path
import re
import select
import shutil
import subprocess

import numpy as np

from rl.llm_env.sandbox import CandidateError

HERE = Path(__file__).resolve().parent
SCALE = 16384 / np.sqrt(np.pi)


def run(args, cwd, candidate=False):
    try:
        result = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=120, text=True)
    except subprocess.TimeoutExpired:
        if candidate:
            raise CandidateError('FPGA build timeout') from None
        raise
    if result.returncode:
        message = f'{args[0]} failed: {result.stdout[-1500:]}'
        if candidate:
            raise CandidateError(message)
        raise RuntimeError(message)
    return result.stdout


def build(source, work):
    if source.stat().st_size > 20000:
        raise CandidateError('oversized RTL')
    try:
        rtl = source.read_text(encoding='ascii')
    except UnicodeError as exc:
        raise CandidateError('RTL must be ASCII') from exc
    # Accept a single plain RTL module; reject directives, file references,
    # special comments and system tasks before any external frontend sees it.
    if re.search(r'[`$"\\]|\(\*|translate[_ ](?:off|on)|synopsys|synthesis\s+(?:off|on)', rtl, re.I):
        raise CandidateError('unsupported RTL directive or construct')
    clean = re.sub(r'//[^\n]*|/\*.*?\*/', ' ', rtl, flags=re.S)
    if re.findall(r'\bmodule\s+(\w+)', clean) != ['decoder'] or re.search(r'\b(?:SB_\w+|specify|primitive)\b', clean):
        raise CandidateError('expected a single portable decoder module')
    (work/'decoder.v').write_text(rtl)
    shutil.copy(HERE/'board.v', work)
    # Validate the original interface before the board wrapper can pad/truncate it.
    run(['yosys', '-Q', '-p', 'read_verilog decoder.v; hierarchy -check -top decoder; '
         'proc; check -assert; write_json interface.json'], work, candidate=True)
    core = json.loads((work/'interface.json').read_text())['modules']['decoder']
    expected = {'clk': ('input', 1), 'reset': ('input', 1), 'valid': ('input', 1),
                'sample': ('input', 16), 'correction': ('output', 16)}
    ports = core['ports']
    if {name: (p['direction'], len(p['bits'])) for name, p in ports.items()} != expected:
        raise CandidateError('wrong decoder interface')
    if any(not ports[name].get('signed') for name in ('sample', 'correction')):
        raise CandidateError('sample and correction must be signed')
    for cell in core['cells'].values():
        kind = cell['type']
        if 'latch' in kind or kind in ('$ff', '$sr'):
            raise CandidateError('only synchronous state is supported')
        if 'dff' in kind and (kind != '$dff' or cell['connections']['CLK'] != ports['clk']['bits']
                              or int(cell['parameters']['CLK_POLARITY'], 2) != 1):
            raise CandidateError('use the rising edge of clk for all state')
    script = ('read_verilog decoder.v board.v; hierarchy -check -top board; '
              'synth_ice40 -top board -json board.json; write_verilog -noattr mapped.v')
    run(['yosys', '-Q', '-p', script], work, candidate=True)
    run(['nextpnr-ice40','--hx1k','--package','tq144','--json','board.json',
         '--pcf',str(HERE/'board.pcf'),'--asc','board.asc','--freq','12',
         '--seed','1','--report','timing.json'], work, candidate=True)
    timing = json.loads((work/'timing.json').read_text())
    clocks = timing['fmax']
    if not clocks or any(c['achieved'] < 12 for c in clocks.values()):
        raise CandidateError('12 MHz internal clock target not met')
    run(['icepack','board.asc','decoder.bin'], work)
    cells = Path(run(['yosys-config','--datdir'], work).strip())/'ice40/cells_sim.v' if shutil.which('yosys-config') else Path('/usr/share/yosys/ice40/cells_sim.v')
    run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','spi_tb','-o','replay.vvp',
         str(cells),'mapped.v',str(HERE/'spi_tb.v')], work)
    return dict(target='iCEstick HX1K-TQ144', constraint_mhz=12, clocks=clocks,
                utilization=timing['utilization'], bitstream_sha256=hashlib.sha256((work/'decoder.bin').read_bytes()).hexdigest())


class Stream:
    def __init__(self, work):
        self.proc = subprocess.Popen(['vvp',str(work/'replay.vvp')], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True)
        self.trace = []

    def close(self):
        self.proc.kill()
        self.proc.communicate()

    def exchange(self, command, sample):
        self.proc.stdin.write(f'{command} {sample}\n')
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], 3)[0]:
            raise CandidateError('SPI reply timeout')
        word = self.proc.stdout.readline().strip()
        if not re.fullmatch('[0-9a-fA-F]{4}', word):
            raise CandidateError('undefined SPI correction')
        value = int(word, 16)
        return value if value < 32768 else value - 65536

    def reset(self):
        if self.exchange(0, 0) != 0:
            raise CandidateError('reset must clear correction')
        self.trace.clear()

    def decode(self, sample):
        fixed = int(np.clip(np.rint(sample[0]*SCALE), -8192, 8191))
        correction = self.exchange(1, fixed)
        self.trace.append([fixed, correction])
        return np.array([correction/SCALE])
