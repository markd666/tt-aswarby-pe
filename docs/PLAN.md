# v2 Tiny Tapeout plan — `tt_um_aswarby_pe`

## STATUS (updated 2026-06-12 end of day)

P0–P3 COMPLETE; design is submittable. All four TT gates green on sky130.

| Gate | Outcome |
|------|---------|
| G1 (baseline) | v1 MAC on 1x2: 37.3% util, all corners clean |
| G2 (fit) | Parallel datapath FAILED at 241% of 1x2 -> rewritten sequential (7,326 -> 2,690 cells) -> 103% of 1x2 -> **2x2 tiles (~€280), 53.2% util** |
| G3 (B in/out) | **Hard-Swish IS IN** — sequential engine made it ~free (3 states + reuse) |
| Timing | tt/ff corners clean; ss-only setup WNS -0.54 ns ACCEPTED as warning (v1 precedent was -1.57; failure mode = EMIT glitch at 1.60V+100C+slow die, recoverable by 45 MHz host clock) |
| Verification | cocotb 13/13 vs frozen golden model (incl. both saturation sweeps) |

Remaining: P4 FPGA bring-up (blocked on FPGA kit + demoboard purchase);
P5 real-layer vector export + submission when the shuttle opens (July).
Two findings for the portfolio narrative: (1) v1 = pipeline the multiply
(process too slow); v2 = serialize the multiply (tile too small) — same
primitive, opposite constraint, both learned from harden reports.
(2) The $signed() concat bug — caught by golden-model equivalence tests.

---


**Created 2026-06-12. Target: SkyWater sky130 shuttle — opens July 2026, tapes out September (app deadline ~2026-09-07, confirm exact date + `tt-gds-action` tag when the shuttle opens in the TT app).**

Scope = Option A (full INT8 PE: v1 MAC core + requantize + ReLU) with Option B
(Hard-Swish/ReLU6 activation menu) as a gated bolt-on. Options C (weight register
file) and D (PE array) are explicitly OUT — they go to the FPGA board as v3
exploration. Plan assumes 1×2 tiles (€140) from day one; fitting 1×1 is a bonus,
never a constraint to design against.

---

## 1. Design specification

### 1.1 Datapath (what the chip computes)

Weight-stationary INT8 PE, byte-serial I/O, strobe-handshake (all inherited from v1):

```
acc      = saturating Σ (w_int8 × a_int8)            # v1 mac_core, unchanged math
requant  = clamp_int8( rnd(acc × M0 >> (15 + n)) + zp )   # NEW — Q15 scale
out      = activation(requant)                        # NEW — see 1.3
```

- **M0 in Q15 (int16), not TFLite's Q31 (int32).** This halves the requantize
  multiplier (32×16 instead of 32×32 → 64-bit product) at a relative precision
  cost of ~2⁻¹⁵, irrelevant for a demo PE. **Documented deviation** from the
  TFLite reference (Jacob et al. 2018) — state it in the README and quantify the
  error in the golden-model notebook. Fallback if area is desperate: Q12.
- **Rounding**: round-half-away-from-zero on the post-multiply shift (simpler
  than TFLite's doubling-high-mul + nudge; the golden model quantifies the
  difference; exhaustive small-domain tests pin the exact behaviour).
- **Output zero-point `zp`**: signed 9-bit add after the shift, then clamp to
  [-128, 127]. Signed-int8 output domain only (no uint8 mode).
- **Requantize is a separate command (`EMIT`)**, not fused after every MAC —
  accumulate K terms, then emit once. Matches real PE usage and keeps MAC
  throughput untouched.

### 1.2 Why ReLU/ReLU6 are nearly free

In the quantized output domain, fused ReLU/ReLU6 are just **clamp bounds**
(TFLite does exactly this): ReLU → clamp_min = zp; ReLU6 → clamp_max =
quantize(6.0). So the "activation menu" for A is two programmable clamp
registers — trivial area. **Hard-Swish is the only activation needing real
compute**, which is why it's the B bolt-on and the natural cut line.

### 1.3 Activation menu

| sel | fn         | implementation |
|-----|-----------|----------------|
| 00  | passthrough | clamp [-128,127] |
| 01  | ReLU       | clamp [zp, 127] |
| 10  | ReLU6      | clamp [zp, q(6)] |
| 11  | Hard-Swish (B, gated) | int16 intermediate: h = clamp(x+q(3), 0, q(6)); y = (x·h·C₁₆) >> s where C₁₆ ≈ ⌈2¹⁶/6·scale⌉ |

Hard-Swish costs one int8×int9 multiply plus one constant multiply (or shift-add
tree) — pipeline it over 2–3 stages. Exact fixed-point scheme is **decided by the
golden model in P0**, not in RTL.

### 1.4 Interface / pin map (delta from v1)

Keep the v1 strobe handshake verbatim (one strobe edge = one op) so the cocotb
harness ports over. Changes:

- **cmd widens 2→3 bits** (`uio_in[2:0]`; strobe moves to `uio_in[3]`, rd_sel to
  `uio_in[5:4]`): NOP / LOAD_W / MAC / CLEAR / LOAD_CFG / EMIT / (2 spare).
- **LOAD_CFG** writes an auto-incrementing config pointer (M0.lo, M0.hi,
  shift n + act sel, zp, [hard-swish consts]) — one opcode, no cmd-space
  pressure if config grows.
- **uo_out** carries the int8 result directly after EMIT; rd_sel still selects
  acc bytes for debug readback (keep — it earned its keep in v1 bring-up).
- done on `uio_out[6]`, sticky ovf on `uio_out[7]` (or keep v1 positions if the
  remap annoys — decide at RTL time, document in info.yaml).

### 1.5 Pipeline (the v1 lesson, applied from day one)

v1 retrofitted a 4-stage pipeline after a −27 ns WNS failure; the worst path was
the bare 8×8 multiply. v2's 32×16 requantize multiply is bigger — **design it
split-and-pipelined from the start**:

- Requant: 2×(16×16) half-products → reconstruct → round+shift → zp+clamp
  ≈ 4–5 stages.
- Hard-Swish: +2–3 stages.
- Total EMIT latency ~8–10 cycles behind a DONE_DELAY shift register exactly like
  v1. Throughput is irrelevant (strobe-spaced ops); latency is cheap; slack is
  what we buy. sky130 is faster than GF180, so closing 50 MHz typical with this
  depth should be comfortable — but verify at the first harden, never assume.

---

## 2. Verification plan

- **P0 golden model first** (`model/pe_golden.py`, numpy): MAC (port v1's),
  requantize with the exact Q15/rounding scheme, all four activations.
  **Cross-check ReLU/ReLU6 paths against the real TFLite/LiteRT quantized
  kernels** on small cases — that cross-check is the credibility anchor and
  decides the Hard-Swish fixed-point scheme empirically (error histogram vs
  float reference in a small notebook).
- **cocotb suite** (port v1 patterns, Icarus + cocotb 2.0.1 from the python3.8
  user site — same toolchain quirk as v1, PATH note applies):
  - requant rounding edges: ±half-LSB, negative values, acc = INT32_MIN/MAX,
    M0 extremes, shift 0 and max;
  - zp extremes, clamp boundaries per activation;
  - randomized sweeps vs golden (thousands of cases);
  - **end-to-end real-layer test**: extend v1's `tools/export_vectors.py` to dump
    weights + M0 + shift + zp from a real quantized layer of a deployed model
    (v5.2 Hailo-quantized YOLO is the obvious source) and verify the PE
    reproduces the layer's int8 outputs term-for-term. This is also the demo.
  - Gate-level: exhaustive sweeps auto-skip under GATES=yes (v1 pattern).
- **FPGA hardware replay** (P4): same vectors via demoboard MicroPython SDK.
  Function-only (UP5K maps multiplies to SB_MAC16 DSPs — proves RTL + SDK +
  pinout, NOT ASIC timing).

---

## 3. Phases (each independently verifiable)

| Phase | Deliverable | Verify by | Gate |
|-------|------------|-----------|------|
| **P0** Spec + golden model | `pe_golden.py` + error notebook; Q15 + rounding + Hard-Swish scheme frozen | golden vs LiteRT kernels on ReLU/ReLU6 cases; Hard-Swish error histogram acceptable | — |
| **P1** Scaffold + v1 port | New repo `tt-aswarby-pe` from `ttsky-verilog-template` (sky130A); v1 mac_core/mac_fsm ported; cmd field widened; cocotb green | 7/7 v1 tests pass on sky130 sim; **first harden of skeleton** | **G1: area/timing baseline** — % of 1×2, WNS |
| **P2** Requantize | Pipelined 32×16 requant + LOAD_CFG + EMIT; full cocotb requant suite green | randomized sweeps vs golden; harden | **G2: fits with slack?** sets B's budget |
| **P3** Activations | ReLU/ReLU6 clamp bounds (cheap, always in). Then **B decision**: margin at G2 → implement Hard-Swish, re-harden | activation tests vs golden; real-layer vector test passes | **G3: B in or out** (cut line = Hard-Swish) |
| **P4** FPGA bring-up | Bitstream via `tt_fpga.py harden`; demoboard SDK replay of real-layer vectors on hardware | vectors pass on UP5K | hardware-verified RTL |
| **P5** Submission | All four TT gates green (gds/precheck/gl_test/viewer), docs + info.yaml + 3D viewer Pages, submit | TT app shows accepted | **submitted well before Sept 7** |

P4 can run in parallel with P5 prep; P4 is not a blocker for submission if the
kit ships late (cocotb + GL sim remain the formal verification basis — v1
precedent).

### Timeline sketch (runway is generous; phases coexist with model-training arcs)

- **June**: P0–P2. Order hardware in week 1.
- **Early July**: P3, P4. Shuttle opens → confirm deadline, tile pricing, action tag.
- **Mid/late July**: P5 submit. ~6 weeks of slack to the September close.

---

## 4. Immediate actions (week 1)

1. **[user] Order the FPGA Development Kit** (€90, store.tinytapeout.com — 9 in
   stock on 2026-06-12, preliminary-firmware note applies) **and check/order a
   TT demoboard** (sold separately; needed for v1 GF26B bring-up anyway; current
   FPGA kit revision is NOT compatible with TT08-and-earlier demoboards).
2. **[claude] P0**: write `pe_golden.py` + the LiteRT cross-check notebook;
   freeze the arithmetic spec.
3. **[claude] P1**: fork/scaffold `tt-aswarby-pe` (gmail git identity; public on
   github.com/markd666), port v1 core, first harden for G1.

## 5. Risks

| Risk | Mitigation |
|------|-----------|
| 32×16 requant multiply blows area | 1×2 budgeted from day one; Q15→Q12 fallback; Hard-Swish is the cut line |
| Rounding-mode bugs (classic quantization trap) | golden model frozen in P0 before RTL; exhaustive small-domain sweeps; LiteRT cross-check |
| sky130 timing surprise despite faster process | pipeline designed-in; G1 baseline harden before any new datapath lands |
| Shuttle details unknown until July | nothing blocks on them; confirm tag/deadline at open; submit margin ~6 weeks |
| FPGA kit stock/lead time | order week 1; P4 explicitly non-blocking for submission |
| Pin remap breaks v1 harness reuse | handshake semantics unchanged; only field positions move; single constants file shared by RTL + cocotb |

## 6. Out of scope (parked for v3)

Weight register file / micro-neuron (Option C) and multi-PE array (Option D) —
prototype on the UP5K (5.3k LUTs, 128 KB SPRAM hosts both trivially) once P4
infrastructure exists. Standalone requantizer (E) and sky130 port of bare v1 (F)
are dead unless G2 catastrophically fails; F's cross-process datapoint falls out
of G1/G2 harden reports for free anyway.

## Retarget: IHP TTIHP27a (branch `ttihp27a`, 2026-12-29)

TTSKY26c/d/e and TTGF26c–g all closed without a v2 submission. TTIHP27a (IHP SG13,
`ihp-sg13cmos5l`) is the only open shuttle: closes 2027-03-08, chips ~2027-08-23.
Retarget is config-only, RTL unchanged: workflows from `ttihp-verilog-template` @ 3b87b05
(`tt-gds-action@ttihp27a`, `pdk: ihp-sg13cmos5l`), LibreLane 3 config keys, IHP cell
models for GL sim, no power ports in `tb.v` (IHP netlists have none), cocotb 2.1.0.
IHP tiles are ~202x155 um vs sky130 167x108 (~1.7x area), so 1x2 was tried first
(v2 was 103% of a sky130 1x2). **Result: overflow.** Cell area 62,771 um^2 vs 60,109 um^2
core, 118% placement utilization (CI run 52575139807): IHP cells take ~1.7x the sky130_hd
area for this design, cancelling the bigger tile. Moved to **2x2**.
cocotb RTL suite: 14/14 pass after the retarget.
**2x2 harden (CI 52575735647):** all 4 gates green, util 59.2%, setup WS +10.15 ns slow corner.
The netlist showed yosys had one-hot re-encoded `u_requant.state` (4 -> 11 bits) and `pass`
(2 -> 3), i.e. illegal codes with no exit (an SEU lockup; seen in silicon on the GF26B CORDIC).
**Fix (022ced9):** `(* fsm_encoding = "none" *)` on both. Re-harden (CI 52582747090): netlist
now `state[0..3]`, `pass[0..1]`; all 4 gates green, util 58.9%, setup WS +8.91 ns slow /
+10.78 typ / +11.12 fast, hold clean.

## Compact redesign (branch `v2-compact`, 2026-12-31)

Same pins, commands and arithmetic; new datapath with one 35-bit adder and one working
register. Local LibreLane 3.1.0 harden, both designs through the same flow:

| | 2x2 (`ttihp27a`) | compact |
|---|---|---|
| Tiles | 2x2 | **1x1** (87.0% util) |
| Cell area | 74,583 um^2 | 25,184 um^2 |
| Flops | 415 | 190 |
| Setup slack at 20 ns, slow corner | +8.91 ns (~90 MHz) | +8.00 ns (~83 MHz) |
| Clocks strobe to done: MAC / EMIT clamp / EMIT hard-swish (n = nhs = 0) | 7 / 38 / 92 | 3 / 22 / 62 |
| Energy, real SAR layer test (gate-level VCD, typ, zero-glitch) | 386 nJ | 37 nJ |

Both: DRC / LVS / antenna 0, hold met. What did it: right-shift serial multiply using `acc` in
place (no 48-bit copies), sticky-bit rounding (no negate passes), async reset (every IHP flop
has one anyway; sync reset added gates to all 415), clock gating (needed to fit 1x1),
`AREA 2` synthesis. Fixed on the way: strobe had no synchroniser, and done was a 20 ns pulse.
Verification: 15 cocotb tests (13 at gate level), plus `test/test_deep.py` (24,000 random EMITs over
4 seeds, all 65,536 weight x data products). TT precheck has not been run locally; CI does it.

## Second optimisation round (branch `v2-compact2`, 2026-12-31)

Same pins, commands and arithmetic, plus an optional 2x2 block mode (config byte 2, bit 6).
Local LibreLane 3.1.0 harden with the committed config. Energy: gate-level VCD of 448 real
SAR-layer MACs, typical corner, zero-glitch models, 100 MHz simulated clock. Simulated only.

| | `v2-compact` | `v2-compact2` |
|---|---|---|
| Cell area (1x1 tile) | 25,184 um^2, 87.0% | 23,437 um^2, 81.0% |
| Accumulators / weights | 1 / 1 | 4 / 2 |
| Setup slack at 20 ns, slow corner | +8.00 ns | +2.40 ns |
| Clocks strobe to done: MAC / EMIT clamp / EMIT hard-swish (n = nhs = 0) | 3 / 22 / 62 | 3 (block 4) / 21 / 61 |
| Energy per MAC, single / block | 81 pJ / - | 48 / 35 pJ |
| Time for the 448 MACs, single / block | 74.7 us / - | 79.3 / 44.7 us |
| Idle power at 100 MHz | 0.287 mW | 0.040 mW |

DRC / LVS / antenna 0, setup and hold met in all corners. What did it, in order of effect:

- Latches instead of flops for storage (27 against 49 um^2 per bit), each bank written by one
  NOR3 pulse in the second half of a clock in which its input is stable. `src/pe.sdc` tells
  timing analysis that latch outputs are not used until the next clock, and nothing more.
- One clock gate for everything but the strobe and reset synchronisers.
- No clock-tree delay padding (`src/pe_pnr.sdc`): OpenROAD added about 20 delay buffers to
  align the few always-on flops with the gated branch, burning over a quarter of the power.
- Block mode: one multiplier and adder shared by four accumulators, half the strobes per MAC.
- An ABC recipe from random search (`src/pe.abc`), deterministic passes only.
  ABC proves the result equivalent to its input.

Tried and rejected: bit-serial MAC without a multiplier (smaller, 61% more energy than
`v2-compact`), two-step 8x4 multiplier (no smaller), Baugh-Wooley, multiplier operand isolation
(no gain), latch pulses left out of the clock tree (hold violations, 23% more energy), zero
skipping (4% of the weights and none of the pixels are zero), `&deepsyn` (0.2% smaller but
time-limited, so not repeatable).

Verification: 13 standard tests, both INT32 saturation sweeps, 4,000 random EMITs, all 65,536
weight x data products, asynchronous strobe, and block mode against `GoldenPeBlock` in random
command order. Gate level: standard and block tests with two cell-model sets, and the
real-layer replay on Icarus 13 with IHP's own models. TT precheck has not been run; CI does it.

## v3 trial: gate and self-run (branch `v3-trial`, 2027-01-01)

Two commands on top of `ttihp27a`, which stays the submission. Same flow and same caveats: simulated only.

| | v2 | + GEMIT | + RUN | both |
|---|---|---|---|---|
| Cell area, 1x1 tile | 23,437 um^2, 81.0% | 23,812, 82.3% | 23,868, 82.5% | 24,037, 83.1% |
| Energy per MAC, single / block | 48 / 35 pJ | - | - | 50 / 37 pJ |
| Idle power at 100 MHz | 0.040 mW | - | - | 0.040 mW |

- RUN: 19.6 pJ per MAC, 1.30 mW at 100 MHz (simulated), against 0.040 mW idle.
- GEMIT, four results that all miss: 1 command and 106 clocks, against 4 commands, 4 reads and 128 clocks;
  616 against 631 pJ per block. The gain is host traffic, not chip time or energy.
- Setup slack, slow corner: +0.73 ns. The worst path starts at the command pins, which are stable for two
  clocks before use, so `src/pe.sdc` now says so at signoff: +2.68 ns on the same layout.
- Rejected: taking `start` out of the lane select (3.7% more area, +1.35 ns without the pin rule).
- SRAM macros are accepted on TTIHP27a: TinyTapeout/ttihp-cmos5l-sram-example (256x16 in 2x2, CI green incl. precheck)
  and tt_um_tinytracer (512x16) is already on the shuttle. Not yet silicon-proven on CMOS5L. The macros cannot be
  rotated (vertical Metal4 power) and there is no 2x1 tile, so **2x2 is the smallest size** (up to 512x16, 1 KB).
- Checks on the final layout: 28 RTL jobs and 18 gate-level jobs pass; DRC, LVS, antenna, setup and hold 0.
  TT precheck not run.
- Bug found by test: with strobe dropped mid-RUN the gated clock stopped before `stb_d` cleared,
  and the next command was lost. The clock now also runs while `stb_d` is set.

## v3: weights in SRAM (branch `v3-sram`, `tt_um_aswarby_engine`, 2x2 tiles, 2027-01-01)

One IHP RM_IHPSG13_1P_512x16 macro (1 KB), two multipliers, eight 32-bit lanes, a byte every four clocks.
Local LibreLane 3.1.0 harden; energy from gate-level VCD at the typical corner, 100 MHz simulated clock.
Simulated only. CI and TT precheck pass (b4e3ccc), with the same metrics as the local build.

| | v2 (`ttihp27a`, block mode) | v3 |
|---|---|---|
| Tiles | 1x1 | 2x2 |
| Weights on chip | 2 | 1,024 |
| MACs per byte on the pins | 1 | 8 |
| Clocks per MAC, real SAR layer, results included | 10.0 | 1.80 (streaming alone 0.54) |
| Energy per MAC, same | 37 pJ | 34 pJ (weight loading excluded: 8 nJ, once) |
| Idle power at 100 MHz | 0.040 mW | 0.042 mW |
| Gate, all lanes miss | 106 clocks for 4 results | 13 clocks for 8 |
| Setup slack at 20 ns, slow corner | +2.68 ns | +2.85 ns |

Cells 46,298 um^2 + macro 45,309 um^2 = 72.3% of the core (cells alone fill 56.9% of what the macro leaves). DRC (the precheck's KLayout deck), LVS, antenna, slew, load, setup
and hold 0; both supplies fully connected. 23 RTL jobs and 14 gate-level jobs pass.

- EMIT is now the bottleneck: 282 of 404 clocks per patch with 27 inputs. Two multiplier bits per clock
  (two chained adders) would about halve the serial part. Layers with more inputs are less affected.
- LibreLane 3.1.0 (TT since 23 Dec 2026) calls the stripes over the macro's VDD!/VDDARRAY! gap a short and stops; TT's own
  example fails the same way locally. The GDS has no Metal4 or Via3 there, so `src/` carries the macro's LEF without
  those 16 blockages and the check still runs on everything else.
- The power scheme is TT's, and is not silicon-proven on CMOS5L.
- Found by test: done never rose with fewer than eight lanes, and a strobe waiting behind a stream saw the stream's done.

## v3 with faster results (branch `v3-fast`, 2027-01-01)

Two scaling steps per clock through two chained adders, and results read by counting clocks. Same pins,
commands, config and arithmetic. Same flow and caveats: simulated only. Not pushed; CI and TT precheck not run.

| | `v3-sram` | 2 steps (chosen) | 4 steps |
|---|---|---|---|
| Results, real layer (8 patches of 8) | 2,256 clocks | 1,040 | 720 |
| Clocks per MAC, results included | 1.80 | 1.12 | 0.95 |
| Cell area | 46,298 um^2 | 50,562 | 55,965 |
| Core used, macro included | 72.3% | 75.7% | 79.9% |
| Setup slack at 20 ns, slow corner | +2.85 ns | +1.98 ns | -1.02 ns, fails |
| Energy, whole layer with weight loading | 68.5 nJ (38 pJ/MAC) | 71.0 nJ (40 pJ/MAC) | - |

Checks on the chosen layout: 29 RTL and 16 gate-level jobs pass; precheck's KLayout deck, LVS, antenna, slew,
load, setup and hold 0.

- The four-step version was laid out seven ways. It either missed setup, broke slew limits or did not route.
- `quad` and `fin` are registered a clock ahead; as logic they put a subtraction in front of the adders.
- The rounding half uses the accumulator's sign and the clamped values bypass the adder. Otherwise the sign of t
  reaches the carry chain through paths that never matter but that timing analysis must count.
- The second adder's input is held at 0 outside scaling. Without that (four steps) estimated power was 7.2 against 4.5 mW.
- Found by test: the two-step hard-swish pass dropped its last two multiplier bits.
