"""GEMIT (command 6) and RUN (command 7) against GoldenPeBlock."""
import os, random
import cocotb, cocotb.utils
from cocotb.triggers import ClockCycles, FallingEdge
from test import (CMD_CLEAR, CMD_EMIT, CMD_LOAD_CFG, CMD_LOADW, CMD_MAC, CMD_NOP,
                  op, ovf_flag, read_acc, read_result, reset)
from test_block import rnd, cfg
from pe_golden import GoldenPe, GoldenPeBlock

CMD_GEMIT, CMD_RUN = 6, 7
N = int(os.environ.get("GR_N", "40")); SEED = int(os.environ.get("DEEP_SEED", "1"))

async def run_cmd(dut, key, clocks):
    """Hold strobe for a given number of clocks; the caller works out the pass count."""
    await FallingEdge(dut.clk)
    dut.ui_in.value = key & 0xFF; dut.uio_in.value = CMD_RUN
    await ClockCycles(dut.clk, 1); await FallingEdge(dut.clk)
    dut.uio_in.value = CMD_RUN | 8
    await ClockCycles(dut.clk, clocks); await FallingEdge(dut.clk)
    dut.uio_in.value = CMD_RUN
    await ClockCycles(dut.clk, 8)

@cocotb.test()
async def gate_soup(dut):
    """GEMIT mixed with every other command, block mode."""
    await reset(dut); r = random.Random(SEED); hits = misses = 0
    w = [0, 0]
    for it in range(N):
        c = GoldenPe(); rnd(r, c); g = GoldenPeBlock(c); g.w = w
        await op(dut, CMD_NOP)
        for b in g.cfg_bytes(): await op(dut, CMD_LOAD_CFG, b)
        await op(dut, CMD_CLEAR)
        for _ in range(50):
            k = r.choice("wwwmmmmmeggg"); d = r.choice([-128, 127, r.randint(-128, 127)])
            if k == "w": await op(dut, CMD_LOADW, d); g.load_w(d)
            elif k == "m": await op(dut, CMD_MAC, d); g.mac(d)
            elif k == "e":
                await op(dut, CMD_EMIT, d); assert await read_result(dut) == g.emit()
                assert ovf_flag(dut) == g.ovf
            else:
                want, hit = g.gemit(d); await op(dut, CMD_GEMIT, d, 520)
                assert await read_result(dut) == want and ovf_flag(dut) == hit, (it, d, want, hit)
                v = dut.uio_in.value.to_unsigned(); dut.uio_in.value = v | 0x10
                await ClockCycles(dut.clk, 1)
                assert dut.uo_out.value.to_unsigned() == 2 * g.col + g.row
                hits += hit; misses += not hit
            await op(dut, CMD_NOP); assert await read_acc(dut) == g.acc and ovf_flag(dut) == g.ovf
        w = g.w
    dut._log.info(f"hits {hits} misses {misses}"); assert hits > 20 and misses > 20

@cocotb.test()
async def gate_single(dut):
    """GEMIT with block mode off is a plain threshold."""
    await reset(dut); r = random.Random(SEED + 50)
    for _ in range(N):
        g = GoldenPe(); rnd(r, g); await cfg(dut, g, 0); await op(dut, CMD_CLEAR)
        w, a, t = (r.randint(-128, 127) for _ in "abc")
        await op(dut, CMD_LOADW, w); await op(dut, CMD_MAC, a); g.load_w(w); g.mac(a)
        await op(dut, CMD_GEMIT, t); e = g.emit()
        assert await read_result(dut) == e and ovf_flag(dut) == int(e >= t)

@cocotb.test()
async def run_match(dut):
    """RUN for random lengths, then every accumulator; passes = ceil(clocks / 3)."""
    await reset(dut); r = random.Random(SEED + 99); w = [0, 0]
    for it in range(N):
        g = GoldenPeBlock(GoldenPe()); g.w = w
        await cfg(dut, GoldenPe(), 1); await op(dut, CMD_CLEAR)
        for _ in "ab":
            d = r.randint(-128, 127); await op(dut, CMD_LOADW, d); g.load_w(d)
        key = r.randint(-128, 127); n = r.randint(1, 400)
        await run_cmd(dut, key, n)
        for _ in range((n + 2) // 3): g.run(key)
        for _ in range(4):
            await op(dut, CMD_NOP); a = await read_acc(dut)
            assert a == g.acc and ovf_flag(dut) == g.ovf, (it, n, a, g.acc)
            await op(dut, CMD_EMIT); assert await read_result(dut) == g.emit()
        w = g.w

@cocotb.test()
async def run_long(dut):
    """20,000 clocks of RUN, for power."""
    await reset(dut); await cfg(dut, GoldenPe(), 1); await op(dut, CMD_CLEAR)
    g = GoldenPeBlock(GoldenPe())
    for d in (77, -53): await op(dut, CMD_LOADW, d); g.load_w(d)
    await run_cmd(dut, 0x5B, 20000)
    for _ in range(6667): g.run(0x5B)
    await op(dut, CMD_NOP); assert await read_acc(dut) == g.acc

async def sift(dut, gated):
    """100 blocks of four results that all miss: four EMITs and reads, or one GEMIT."""
    await reset(dut); c = GoldenPe(); c.act = 0; c.m0 = 16384; c.n = 5; c.zp = -20
    await cfg(dut, c, 1); await op(dut, CMD_CLEAR); g = GoldenPeBlock(c)
    for d in (90, -71): await op(dut, CMD_LOADW, d); g.load_w(d)
    for d in (33, -58): await op(dut, CMD_MAC, d); g.mac(d)
    thr = max(l.emit() for l in g.lanes) + 1
    t0 = cocotb.utils.get_sim_time("ns")
    for _ in range(100):
        if gated:
            want, hit = g.gemit(thr); await op(dut, CMD_GEMIT, thr, 520); assert not hit and not ovf_flag(dut)
        else:
            for _ in range(4):
                await op(dut, CMD_EMIT); assert await read_result(dut) == g.emit()
    dut._log.info(f"SIFT gated={gated} clocks/block={(cocotb.utils.get_sim_time('ns') - t0) / 1000:.1f}")

@cocotb.test()
async def sift_emit(dut): await sift(dut, 0)

@cocotb.test()
async def sift_gemit(dut): await sift(dut, 1)
