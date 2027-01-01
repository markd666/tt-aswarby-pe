# INT8 compute-in-stream engine with 1 KB of weights on chip

## How it works

The chip holds up to 1,024 INT8 weights in an IHP SRAM macro (512 x 16). Each data byte is sent
once and multiplied by 2, 4, 6 or 8 stored weights, two per clock, on as many saturating 32-bit
accumulators (lanes). With eight lanes that is eight MACs per byte on the pins. Results are
requantised to INT8 (Q15 multiplier and shift, round half away from zero) and go through a clamp
(ReLU, ReLU6) or Hard-Swish, exactly as in `tt_um_aswarby_pe`.

| cmd | name | `ui_in` | operation |
|-----|------|---------|-----------|
| 0 | NOP | | |
| 1 | LOADW | weight | write to SRAM, address + 1 |
| 2 | MAC | data | data x the next 2, 4, 6 or 8 weights, one per lane |
| 3 | CLEAR | base | zero the lanes, flag and lane pointer; weight address = 4 x base |
| 4 | LOAD_CFG | config | next of eleven config bytes |
| 5 | EMIT | 0 or 1 | 0: requantised result of the next lane. 1: read back the next SRAM byte |
| 6 | GEMIT | | result of the next lane whose accumulator is not negative |
| 7 | RUN | key | repeat MAC while strobe is high, for power and speed tests |

**Strobe.** Set `ui_in` and the command, raise STROBE, wait for DONE (`uio[6]`), drop STROBE.
LOADW and MAC can be streamed instead: one byte every four clocks, strobe high for two and low
for two, without looking at DONE. STROBE may be asynchronous. A strobe that comes too early
sets the flag on `uio[7]`, as does accumulator saturation.

**Timed results.** EMIT takes a fixed number of clocks from accepting the strobe to DONE, so results can
also be read by counting: L = 11 + ceil(n/2) with a clamp, 32 + ceil(n/2) + ceil(nhs/2) with hard-swish.
Strobe once every L + 1 clocks and read each byte just before the next result starts. Leave three
clocks after the last streamed byte. `emit_burst` in `test/test.py` does exactly this.

**Weights** are stored in the order they are used: for each data byte, one weight per lane.
CLEAR goes back to any multiple of four, so several weight sets can be resident.

**Detection gate.** To keep only results above a threshold, start each accumulator at minus the
threshold (a bias weight) and set ZP to the threshold's output value. GEMIT then passes over
lanes below it at one clock each, before any requantisation. After GEMIT `uio[7]` is 1 for a
result and 0 when no lane is left.

**Readback.** With `uio[5:4]` = 0 to 3 `uo_out` shows a byte of the next lane's accumulator. After
EMIT or GEMIT it shows the result at 0, and the lane pointer (one past the lane reported) at 1 to 3.

**Config bytes:** M0 low, M0 high, {pairs[1:0], act, n[4:0]}, ZP, QMIN, QMAX, Q3, Q6, MHS low,
MHS high, NHS. Lanes in use = 2 x (pairs + 1). Load all eleven.

**RUN** makes its own data: the key XOR the low byte of lane 0. One byte slot takes four clocks, and
`GoldenEngine.run` predicts the result exactly.

The arithmetic contract is `model/pe_golden.py`.

## How to test

`make -C test` runs the suite against the golden model, including a real layer of a SAR ship
detector. On the demoboard, first check the memory: CLEAR 0, LOADW a pattern, CLEAR 0, then EMIT
with `ui_in` = 1 reads it back. Then load weights 1 to 8, CLEAR 0, MAC 3, and EMIT each lane.

## External hardware

None.
