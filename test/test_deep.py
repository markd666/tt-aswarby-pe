"""Heavy randomised comparison against GoldenPe: corner-biased configs, full-range
accumulator values (poked), exact rounding ties, asynchronous strobe, held done."""
import os, random, sys
import cocotb
from cocotb.triggers import ClockCycles, ReadOnly, Timer, RisingEdge
from test import *

N = int(os.environ.get("DEEP_N", "4000"))

def acc_h(dut):
    """Poke handle: latch storage in v3 variants, plain register before."""
    u = dut.user_project
    for path in ("l_acc.s", "ga[0].l_acc.s"):
        try:
            h = u
            for p in path.replace("[", ".[").split("."): h = h[int(p[1:-1])] if p[0] == "[" else getattr(h, p)
            return h
        except (AttributeError, IndexError): pass
    return u.acc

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
    acc = acc_h(dut)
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
    r = random.Random(3); acc = acc_h(dut)
    for w in range(-128 + int(os.environ.get("W_BASE", "0")), 128, int(os.environ.get("W_STEP", "1"))):
        g = GoldenPe(); await op(dut, CMD_CLEAR); g.load_w(w); await op(dut, CMD_LOADW, w)
        for a in range(-128, 128):
            if a % 16 == 0:
                g.acc = r.choice([INT32_MAX - r.randint(0, 40000), INT32_MIN + r.randint(0, 40000), r.randint(INT32_MIN, INT32_MAX)])
                acc.value = g.acc & 0xFFFFFFFF
                await ClockCycles(dut.clk, 1)
            await op(dut, CMD_MAC, a); g.mac(a)
            got = int(acc.value); got -= (got >> 31) << 32
            assert got == g.acc and ovf_flag(dut) == g.ovf, (w, a, got, g.acc)

@cocotb.test()
async def async_strobe(dut):
    """Strobe edges at arbitrary phase, host waits on the held done level."""
    await reset(dut)
    r = random.Random(5); g = GoldenPe(); randomise(r, g); g.act = 1
    async def cmd(c, d=0):
        dut.ui_in.value = d & 255; dut.uio_in.value = uio_inputs(cmd=c)
        await Timer(r.randint(1, 23), "ns")
        dut.uio_in.value = uio_inputs(cmd=c, strobe=1)
        while not done_flag(dut): await Timer(r.randint(1, 40), "ns")
        await Timer(r.randint(1, 200), "ns"); assert done_flag(dut)      # held
        dut.uio_in.value = uio_inputs(cmd=c)
        while done_flag(dut): await Timer(r.randint(1, 23), "ns")
    for _ in range(100):
        randomise(r, g); g.clear(); await cmd(CMD_NOP)
        for b in g.cfg_bytes(): await cmd(CMD_LOAD_CFG, b)
        await cmd(CMD_CLEAR)
        for _ in range(r.randint(1, 12)):
            w, a = r.randint(-128, 127), r.randint(-128, 127)
            await cmd(CMD_LOADW, w); await cmd(CMD_MAC, a); g.load_w(w); g.mac(a)
        await cmd(CMD_EMIT); assert await read_result(dut) == g.emit()
