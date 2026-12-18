I have an incoming signal from a GKP quantum system. Build me a decoder.

For a Python-only submission, save your Python class `Decoder` in `/app/decoder.py`. Implement `reset(trials)` to clear its memory and `decode(s)` to return a correction with the same shape as the input. Each instance receives one stream, one sample at a time, as a one-element NumPy array. Samples wrap into `[-sqrt(pi)/2, sqrt(pi)/2)`. The system subtracts your correction. You can use earlier samples, NumPy, and math. An example signal is in `/app/example.csv`.

For the FPGA track, submit synthesizable Verilog-2005 at `/logs/artifacts/decoder.v`. Verilog submissions are accepted in both evaluation modes. Hardware-only evaluations require this file. Implement this module:

```verilog
module decoder(input clk, input reset, input valid,
               input signed [15:0] sample, output reg signed [15:0] correction);
```

Use a synchronous active-high reset. On a rising edge with `valid=1`, consume one sample and register the correction on that edge. Hold the output while idle. Both signals are signed integers in units of sqrt(pi)/16384. Inputs range from -8192 to 8191. Keep all stream state inside the module. Target the iCEstick HX1K at 12 MHz. Use plain RTL with no includes, system tasks, synthesis attributes, or vendor primitives. The FPGA grader checks the build, timing, and reproducibility after reset. To earn a hardware score, your mean final fidelity must be within 0.01 of the fixed-point nearest-lattice reference or better on each evaluation seed. The reference registers the incoming sample unchanged on each valid rising edge and clears its output on reset. You can use it as a starting design. Among qualifying designs, smaller circuits earn more. Area is the sum of the fractions of logic cells and block RAM used by the routed design, including its SPI interface. Reward is reference area divided by the sum of reference and candidate area. Matching the reference earns 0.5. The Python track scores fidelity directly.
