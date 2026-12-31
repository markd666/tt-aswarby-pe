"""Block mode (config byte 2, bit 6): 2 weights x 2 data bytes, four accumulators,
checked against four independent GoldenPe models. Same kernel in single mode for energy."""
import json, os, random
from pathlib import Path
import cocotb
from cocotb.triggers import ClockCycles
from test import (CMD_CLEAR, CMD_EMIT, CMD_LOAD_CFG, CMD_LOADW, CMD_MAC, CMD_NOP,
                  op, ovf_flag, read_acc, read_result, reset)
from pe_golden import GoldenPe, GoldenPeBlock

async def cfg(dut, g, blk):
    await op(dut, CMD_NOP)
    b = g.cfg_bytes(); b[2] |= blk << 6
    for x in b: await op(dut, CMD_LOAD_CFG, x)

def rnd(r, g):
    g.m0 = r.randint(16384, 32767); g.n = r.randint(0, 9); g.zp = r.randint(-128, 127)
    g.act = r.randint(0, 1); lo, hi = sorted(r.randint(-128, 127) for _ in 'ab'); g.qmin, g.qmax = lo, hi
    g.q3 = r.randint(0, 255); g.q6 = r.randint(0, 255); g.mhs = r.randint(16384, 32767); g.nhs = r.randint(0, 6)

@cocotb.test()
async def blk_random(dut):
    await reset(dut); r = random.Random(11)
    for it in range(60):
        L = [GoldenPe() for _ in range(4)]; rnd(r, L[0])
        for g in L[1:]: g.__dict__.update(L[0].__dict__)
        await cfg(dut, L[0], 1); await op(dut, CMD_CLEAR)
        for _ in range(r.randint(1, 20)):
            w = [r.randint(-128, 127) for _ in 'ab']; x = [r.randint(-128, 127) for _ in 'ab']
            for v in w: await op(dut, CMD_LOADW, v)
            for c in (0, 1):
                await op(dut, CMD_MAC, x[c])
                for k in (0, 1): L[2*c+k].load_w(w[k]); L[2*c+k].mac(x[c])
        for lane in range(4):
            await op(dut, CMD_NOP)
            assert await read_acc(dut) == L[lane].acc, (it, lane)
            await op(dut, CMD_EMIT)
            got = await read_result(dut); assert got == L[lane].emit(), (it, lane, got, L[lane].emit())
        # lanes survive EMIT; pointer has wrapped to lane 0
        await op(dut, CMD_NOP); assert await read_acc(dut) == L[0].acc
        # back to single mode: must behave like the plain PE
        g = GoldenPe(); rnd(r, g); await cfg(dut, g, 0); await op(dut, CMD_CLEAR)
        for _ in range(3):
            w, a = r.randint(-128, 127), r.randint(-128, 127)
            await op(dut, CMD_LOADW, w); await op(dut, CMD_MAC, a); g.load_w(w); g.mac(a)
        await op(dut, CMD_EMIT); assert await read_result(dut) == g.emit()

FILT, IMG = [(0, 1), (3, 4), (5, 9), (10, 11)], [(0, 2), (3, 5), (8, 12), (14, 15)]

async def kernel(dut, blk):
    """16 real dot products (8 filters x 8 patches of the v5.2 SAR layer, 27 terms + bias)."""
    v = json.load(open(Path(__file__).parent / "vectors/v5p2_layer0.json")); P = [p["ops"] for p in v["pixels"]]
    W = lambda i: [w for w, _ in P[i][:27]] + [P[i][-1][0]]
    X = lambda i: [a for _, a in P[i][:27]] + [1]
    g0 = GoldenPe(); c = v["cfg_bytes"]
    g0.m0 = c[0] | c[1] << 8; g0.n = c[2] & 31; g0.act = c[2] >> 5 & 1
    g0.zp, g0.qmin, g0.qmax = ((b ^ 128) - 128 for b in c[3:6]); g0.q3, g0.q6 = c[6:8]
    g0.mhs = c[8] | c[9] << 8; g0.nhs = c[10]
    await reset(dut); await cfg(dut, g0, blk)
    for fp, ip in zip(FILT, IMG):
        exp = []
        for i in ip:
            for f in fp:
                g = GoldenPe(); g.__dict__.update(g0.__dict__); g.acc = sum(w*x for w, x in zip(W(f), X(i))); exp.append(g.emit())
        got = []
        if blk:
            await op(dut, CMD_CLEAR)
            for k in range(28):
                for f in fp: await op(dut, CMD_LOADW, W(f)[k])
                for i in ip: await op(dut, CMD_MAC, X(i)[k])
            for _ in range(4):
                await op(dut, CMD_EMIT); got.append(await read_result(dut))
        else:
            for i in ip:
                for f in fp:
                    await op(dut, CMD_CLEAR)
                    for k in range(28):
                        await op(dut, CMD_LOADW, W(f)[k]); await op(dut, CMD_MAC, X(i)[k])
                    await op(dut, CMD_EMIT); got.append(await read_result(dut))
        assert got == exp, (fp, ip, got, exp)

@cocotb.test()
async def kern_single(dut): await kernel(dut, 0)

@cocotb.test()
async def kern_block(dut): await kernel(dut, 1)

@cocotb.test()
async def idle(dut):
    """Clock running, host silent."""
    await reset(dut); await cfg(dut, GoldenPe(), 0); await op(dut, CMD_NOP)
    await ClockCycles(dut.clk, 20000)

@cocotb.test()
async def blk_soup(dut):
    """Any command in any order, pointers included, against GoldenPeBlock."""
    await reset(dut); r = random.Random(int(os.environ.get("DEEP_SEED", "1")))
    for it in range(int(os.environ.get("SOUP_N", "25"))):
        c = GoldenPe(); rnd(r, c); w = g.w if it else [0, 0]; g = GoldenPeBlock(c); g.w = w   # weights survive CLEAR
        await op(dut, CMD_NOP)
        for b in g.cfg_bytes(): await op(dut, CMD_LOAD_CFG, b)
        await op(dut, CMD_CLEAR); hist = []
        for k in range(60):
            k = r.choice("wwwmmmmmecn"); d = r.choice([-128, 127, r.randint(-128, 127)])
            if k == "w": await op(dut, CMD_LOADW, d); g.load_w(d)
            elif k == "m": await op(dut, CMD_MAC, d); g.mac(d)
            elif k == "e":
                await op(dut, CMD_EMIT, d); got = await read_result(dut); assert got == g.emit(), it
                await op(dut, CMD_NOP)
            elif k == "c" and r.random() < .3: await op(dut, CMD_CLEAR); g.clear()
            else: await op(dut, CMD_NOP, d)
            hist.append(k); a = await read_acc(dut)
            assert a == g.acc and ovf_flag(dut) == g.ovf, (it, "".join(hist), a, [l.acc for l in g.lanes], g.w, g.row, g.col, ovf_flag(dut), g.ovf)
