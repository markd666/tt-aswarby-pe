# INT8 PE: MAC + requantize + activation

## How it works

A byte-serial, weight-stationary **INT8 processing element** — the compute
primitive of a quantized neural-network accelerator, and the successor to the
`tt-aswarby-mac` GF180 design (GF26B shuttle). v2 extends the proven MAC core
with the full post-accumulation stage of real INT8 inference: fixed-point
requantization and fused activations (ReLU / ReLU6 as programmable clamp
bounds, Hard-Swish as a dedicated fixed-point datapath).

The datapath follows the TFLite integer-inference scheme with one documented
deviation: the requantize scale multiplier is **Q15** (16-bit mantissa) rather
than TFLite's Q31, because the int8 output clamp makes the extra mantissa
precision unobservable (cross-checked bit-level against a verbatim port of the
gemmlowp reference kernels: >=97.9% exact, never more than 1 LSB apart).

Commands are issued byte-serially over a strobe handshake (one strobe edge =
one operation), 3-bit command on `uio[2:0]`:

| cmd | operation |
|-----|-----------|
| 000 | NOP |
| 001 | LOAD_W — load the stationary INT8 weight from `ui_in` |
| 010 | MAC — acc += weight × activation (`ui_in`), saturating INT32 |
| 011 | CLEAR — zero the accumulator + sticky overflow flag |
| 100 | LOAD_CFG — write config registers (auto-incrementing pointer) |
| 101 | EMIT — requantize the accumulator to INT8 + apply activation |
| 110 | GEMIT — gated EMIT, signed threshold on `ui_in` |
| 111 | RUN — repeat block-mode MACs while strobe is high |

**Block mode** (config byte 2, bit 6) is a 2x2 kernel: two weights by two data bytes on
four accumulators. LOAD_W, LOAD_W, MAC, MAC performs four MACs in four strobes instead of
eight. LOAD_W fills weight 0 then 1; each MAC applies both weights to one data byte, and
successive MACs alternate between the two data columns. EMIT returns (w0,x0), (w1,x0),
(w0,x1), (w1,x1) in turn and then starts over; readback shows the accumulator the next EMIT
will use. CLEAR zeroes all four and restarts the order; the weights stay. The overflow flag
is shared. With the bit at 0 the chip behaves exactly as described above.

**GEMIT** reports only results at or above the threshold on `ui_in`. In block mode one command
works through the lanes and stops at the first hit, or after the last lane. While the result
is on show `uio[7]` is the hit flag and any `rd_sel` other than 0 reads the lane pointer,
which is one past the lane reported. Repeat until the pointer is back at 0. A full scan can
take about 500 clocks with Hard-Swish.

**RUN** is for power and speed measurements. Load two weights in block mode, put a key on
`ui_in` and hold strobe: the chip does two MACs every three clocks with no host activity, and
never raises DONE. The data byte is the key XOR the low byte of an accumulator, so the result is
exactly predictable: ceil(clocks / 3) passes of `GoldenPeBlock.run`. Hold the command and key for
four clocks after dropping strobe.

Load all eleven config bytes before using the PE: storage is shared between the two
activation kinds, and byte 2 decides which pair is kept.

One 35-bit adder and one working register do all the arithmetic. A MAC takes 3
clocks from strobe to `done`, 4 in block mode. EMIT multiplies one bit per clock, LSB first, while
the working register shifts right, so the scaling shift needs no extra hardware;
a sticky bit supplies exact round-half-away-from-zero. EMIT takes 21 + n clocks for the
clamp activations and at most 123 with Hard-Swish (2.5 us at 50 MHz).

**Handshake:** set `ui_in` and the command, raise STROBE, wait for DONE
(`uio[6]`), then drop STROBE. STROBE is synchronised on chip and may be
asynchronous to `clk`. DONE stays high until STROBE falls, so a slow host cannot
miss it. After EMIT the result stays on `uo_out` until the next command.
`uio[7]` is a sticky saturation flag. The accumulator is readable byte-by-byte via
`uio[5:4]`.

The arithmetic contract is frozen in `model/pe_golden.py` (pure-Python golden
model, the single source of truth for both the cocotb testbench and the
host-side configuration helpers).

## How to test

Run the cocotb testbench in `test/` (`make -C test`) — it drives the full
command set against the golden model, including exhaustive INT32 saturation
sweeps in both directions and randomized MAC/requantize sequences.

On the demoboard: enable the project, then strobe commands per the table
above. Quick smoke test: LOAD_W 3, MAC 5, then read the accumulator back
LSB-first with `rd_sel` 0→3 — expect 15. A full real-layer demo (weights and
quantization parameters exported from a deployed INT8 YOLO model) lives in
the repo's vector-replay tooling.

## External hardware

None — fully digital, drivable from the demoboard's RP2040 MicroPython SDK.
