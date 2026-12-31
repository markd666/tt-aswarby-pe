# SPDX-License-Identifier: Apache-2.0
"""Heavy randomised comparison against GoldenPe: corner-biased configs, full-range
accumulator values, exact rounding ties, every weight x data pair.

RTL only (it writes the accumulator directly) and minutes long, so CI does not run it:
    DEEP_SEED=1 DEEP_N=4000 make COCOTB_TEST_MODULES=test_deep
"""
import os
import random

import cocotb
from cocotb.triggers import ClockCycles

from test import (
    CMD_CLEAR, CMD_EMIT, CMD_LOADW, CMD_MAC, CMD_NOP, INT32_MAX, INT32_MIN,
    GoldenPe, load_cfg, op, ovf_flag, read_acc, read_result, reset,
)

N = int(os.environ.get("DEEP_N", "4000"))

def pick_acc(r, g):
    k = r.randint(0, 3)
    if k == 0: return r.choice([INT32_MIN, INT32_MAX, 0, 1, -1])
    if k == 1: return r.randint(INT32_MIN, INT32_MAX)
    if k == 2: return r.randint(-(1 << r.randint(1, 31)), (1 << r.randint(1, 30)))
    b = r.randint(0, 15); g.m0 = 1 << b                        # exact tie
    v = (2 * r.randint(-200, 200) + 1) << max(0, 14 + g.n - b)
    return max(INT32_MIN, min(INT32_MAX, v))

def randomise(r, g):
    g.m0 = r.choice([0, 1, 65535, 16384, 32767, r.randint(0, 65535), r.randint(16384, 32767)])
    g.n = r.choice([0, 31, r.randint(0, 31), r.randint(0, 12)])
    g.zp, g.qmin, g.qmax = (r.choice([-128, 127, 0, r.randint(-128, 127)]) for _ in range(3))
    g.act = r.randint(0, 1)
    g.q3, g.q6 = r.choice([0, 255, r.randint(0, 255)]), r.choice([0, 255, r.randint(0, 255)])
    g.mhs = r.choice([0, 1, 65535, r.randint(0, 65535)]); g.nhs = r.choice([0, 31, r.randint(0, 31), 0, 1, 2])

@cocotb.test()
async def deep_emit(dut):
    await reset(dut)
    r = random.Random(int(os.environ.get("DEEP_SEED", "1")))
    acc = dut.user_project.acc
    act = [0, 0]
    for k in range(N):
        g = GoldenPe(); randomise(r, g); g.acc = pick_acc(r, g)
        await load_cfg(dut, g)
        acc.value = g.acc & 0xFFFFFFFF
        await ClockCycles(dut.clk, 1)
        await op(dut, CMD_EMIT, r.randint(-128, 127))
        got = await read_result(dut)
        assert got == g.emit(), (got, vars(g))
        act[g.act] += 1
        await op(dut, CMD_NOP)
        assert await read_acc(dut) == g.acc
    dut._log.info(f"deep_emit {act}")

@cocotb.test()
async def deep_mac_exhaustive(dut):
    """Every weight x data pair, on random accumulator bases incl. near the rails."""
    await reset(dut)
    r = random.Random(3); acc = dut.user_project.acc
    for w in range(-128, 128, int(os.environ.get("W_STEP", "1"))):
        g = GoldenPe(); await op(dut, CMD_CLEAR); g.load_w(w); await op(dut, CMD_LOADW, w)
        for a in range(-128, 128):
            if a % 16 == 0:
                g.acc = r.choice([INT32_MAX - r.randint(0, 40000), INT32_MIN + r.randint(0, 40000), r.randint(INT32_MIN, INT32_MAX)])
                acc.value = g.acc & 0xFFFFFFFF
                await ClockCycles(dut.clk, 1)
            await op(dut, CMD_MAC, a); g.mac(a)
            got = int(acc.value); got -= (got >> 31) << 32
            assert got == g.acc and ovf_flag(dut) == g.ovf, (w, a, got, g.acc)
