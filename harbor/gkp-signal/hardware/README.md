# FPGA decoder and physical replay

The FPGA track accepts a single Verilog decoder. The fitted design includes the decoder and its SPI transport. Yosys synthesizes it, nextpnr routes it for an iCEstick iCE40HX1K-TQ144 at 12 MHz, and IceStorm packs the bitstream. The verifier scores an Icarus simulation of the synthesized logic through the board's SPI pins. The closed-loop signal model uses the same conditions and reward as the Python track. Each trial and quadrature gets its own instance of the fitted design's logical netlist.

Run the full FPGA reference submission from the repository root with Docker running:

```sh
uvx harbor run -p harbor/gkp-signal -a oracle --verifier-env GKP_REQUIRE_FPGA=1
```

Set this verifier flag on hardware-only evaluations so a Python submission receives zero even if it could pass the software track. The trial's verifier directory contains `decoder.bin`, `replay.json`, `details.json`, and `reward.txt` for a completed score. The replay file holds the exact quantized input and expected output for each stream. The timing report covers internal clocked logic. Physical IO timing and feedback latency require a board measurement. The build-only CI check runs `python3 harbor/gkp-signal/hardware/check_build.py` with NumPy, Yosys, nextpnr-ice40, IceStorm and Icarus installed.

## Physical replay

Use a Lattice iCEstick and a Linux SPI host with 3.3 V logic. With power disconnected, connect host chip select to J2 pin 1, MOSI to J2 pin 2, clock to J2 pin 3, MISO to J2 pin 4, and a common ground at J2 pin 5. Power the iCEstick over USB. The SPI host supplies the FPGA design clock. See the [iCEstick board documentation](https://www.latticesemi.com/icestick) and [pin constraints](../tests/board.pcf).

Program the **intended board** with the generated bitstream using your normal iCEstick programmer. For IceStorm, `iceprog decoder.bin` writes board flash. On the Linux SPI host, enable the wired SPI device, install the Python `spidev` package, and run:

```sh
python3 replay_board.py /path/to/replay.json /path/to/decoder.bin --bus 0 --cs 0
```

The script checks that the local bitstream matches the replay manifest, sends a stream reset, issues one transfer per sample at a requested 1 MHz, and compares every response exactly. It stops at the first mismatch and reports sustained host samples per second and the mean, 99th percentile, and maximum host-observed sample round-trip time. Supply an optional `--host-deadline-us` to count misses and exit unsuccessfully if any sample exceeds that budget. Host timings include Linux and SPI overhead. Programming and board identity are operator-controlled. This replay verifies digital responses on the captured input sequence. It does not measure logical fidelity on a physical oscillator.

Each SPI mode-0 frame is six bytes, MSB first under a single chip select: opcode (0 reset or 1 sample), signed 16-bit input, one padding byte, and two readback bytes. This takes 48 clocks per sample, or 48 microseconds of wire time at 1 MHz, excluding inter-frame gaps. To measure physical latency, capture CS, clock, input and output on a logic analyzer and report the observed clock and frame timing separately from the routed clock estimate.

### FPGA scoring v1

The FPGA reference is compiled with the same board wrapper, toolchain, clock constraint and placement seed as the submission. The scorer compares trajectory fidelity with a fixed-point nearest-lattice policy on identical noise draws. Each evaluation seed must pass the 0.01 absolute fidelity margin independently. A deterministic boundary and randomized sequence tests whether reset restores the same outputs after another history. Area is used logic cells / available cells plus used RAM blocks / available blocks. Qualified designs receive reference area / (reference area + candidate area). Unqualified submissions receive zero. Details retain measured fidelity, per-seed differences and both area values. Historical FPGA receipts used raw fidelity as reward.

The [GitHub Actions workflow template](gkp-fpga.yml) can be activated by placing it at `.github/workflows/gkp-fpga.yml` using an account credential with workflow write access.
