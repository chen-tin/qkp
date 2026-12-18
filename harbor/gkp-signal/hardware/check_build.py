"""CI smoke test: produce a routed image and check SPI word order, sign, and state."""
from pathlib import Path
import sys
import tempfile

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK.parents[1]))
sys.path.insert(0, str(TASK/'tests'))
from fpga import build, Stream


def check(source, expected):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        summary = build(source, work)
        stream = Stream(work)
        try:
            for _ in range(2):
                stream.reset()
                actual = [stream.exchange(1, word) for word in (-8192, -1, 0, 8191)]
                if actual != expected:
                    raise ValueError(f'SPI mismatch: {actual} != {expected}')
        finally:
            stream.close()
        print(summary)


if __name__ == '__main__':
    check(TASK/'solution/decoder.v', [-8192, -1, 0, 8191])
    with tempfile.TemporaryDirectory() as tmp:
        stateful = Path(tmp)/'decoder.v'
        stateful.write_text((TASK/'solution/decoder.v').read_text().replace(
            'correction <= sample;', 'correction <= correction + sample;'))
        check(stateful, [-8192, -8193, -8193, -2])
