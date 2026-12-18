"""Compare a programmed iCEstick's SPI replies with the verifier's exact traces."""
import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
import struct
from time import perf_counter_ns


def replay(spi, streams, deadline_us=None):
    timings = []
    resets = 0
    total_stream_ns = 0
    if not streams or any(not stream for stream in streams):
        raise ValueError('expected at least one recorded sample per stream')
    for stream_id, stream in enumerate(streams):
        for step, (cmd, sample, expected) in enumerate([(0, 0, 0)] + [(1, s, c) for s, c in stream]):
            frame = struct.pack('>Bhxxx', cmd, sample)
            transfer = list(frame)
            started = perf_counter_ns()
            response = bytes(spi.xfer2(transfer))
            elapsed = perf_counter_ns() - started
            actual, = struct.unpack('>h', response[-2:])
            if actual != expected:
                raise ValueError(f'stream {stream_id}, frame {step}: expected {expected}, received {actual}')
            if cmd:
                timings.append(elapsed)
            else:
                resets += 1
                stream_started = perf_counter_ns()
        total_stream_ns += perf_counter_ns() - stream_started
    return dict(samples=len(timings), resets=resets, matched=True,
                mean_host_roundtrip_us=sum(timings)/len(timings)/1000,
                sustained_samples_per_second=len(timings)*1e9/total_stream_ns,
                p99_host_roundtrip_us=sorted(timings)[ceil(.99*len(timings))-1]/1000,
                max_host_roundtrip_us=max(timings)/1000,
                host_deadline_us=deadline_us,
                deadline_misses=None if deadline_us is None else
                sum(ns > deadline_us*1000 for ns in timings))


if __name__ == '__main__':
    import spidev
    parser = argparse.ArgumentParser()
    parser.add_argument('vectors', type=Path)
    parser.add_argument('bitstream', type=Path)
    parser.add_argument('--bus', type=int, default=0)
    parser.add_argument('--cs', type=int, default=0)
    parser.add_argument('--host-deadline-us', type=float)
    args = parser.parse_args()
    if args.host_deadline_us is not None and not 0 < args.host_deadline_us < float('inf'):
        parser.error('host deadline must be positive and finite')
    data = json.loads(args.vectors.read_text())
    if hashlib.sha256(args.bitstream.read_bytes()).hexdigest() != data['bitstream_sha256']:
        parser.error('bitstream and replay vectors do not match')
    with spidev.SpiDev() as spi:
        spi.open(args.bus, args.cs)
        spi.mode = 0
        spi.max_speed_hz = 1_000_000
        result = replay(spi, data['streams'], args.host_deadline_us)
        print(json.dumps(result, indent=2))
        if result['deadline_misses']:
            raise SystemExit(1)
