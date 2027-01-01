"""The chip against model/pe_golden.py. Every test can be run alone: COCOTB_TEST_FILTER=name."""
import json, os, random, sys
from pathlib import Path
import cocotb, cocotb.utils
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from pe_golden import GoldenEngine, GoldenPe  # noqa: E402

NOP, LOADW, MAC, CLEAR, CFG, EMIT, GEMIT, RUN = range(8)
SEED = int(os.environ.get("DEEP_SEED", "1"))
N = int(os.environ.get("DEEP_N", "1"))          # multiplies the length of the random tests


async def reset(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.ena.value = 1; dut.ui_in.value = 0; dut.uio_in.value = 0; dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 5)


def done(dut): return int(dut.uio_out.value) >> 6 & 1
def flag(dut): return int(dut.uio_out.value) >> 7 & 1


async def op(dut, cmd, data=0):
    """One command with the full handshake. -> clocks until done"""
    dut.ui_in.value = data & 0xFF; dut.uio_in.value = cmd
    await ClockCycles(dut.clk, 1)
    dut.uio_in.value = cmd | 8
    for k in range(200):
        await ClockCycles(dut.clk, 1)
        if done(dut): break
    else: assert False, f"no done for command {cmd}"
    dut.uio_in.value = cmd
    await ClockCycles(dut.clk, 4)
    assert not done(dut)
    return k


async def stream(dut, cmd, data):
    """One byte every four clocks, done ignored."""
    for b in data:
        dut.ui_in.value = b & 0xFF; dut.uio_in.value = cmd | 8
        await ClockCycles(dut.clk, 2)
        dut.uio_in.value = cmd
        await ClockCycles(dut.clk, 2)


STEPS = 2      # scaling steps per clock


def emit_clocks(g):
    """Clocks from the one that accepts an EMIT to done."""
    c = g.cfg
    up = lambda x: -(-x // STEPS)
    n = 3 + up(16 + c.n)
    return n + up(8) + up(30 + c.nhs) + 2 if c.act else n


async def emit_burst(dut, g, count):
    """Results back to back by counting clocks: the next strobe rises while a result is
    still being worked out, and each byte is read just before the next one starts."""
    L = emit_clocks(g) + 1; out = []; hi = max(2, L // 2)
    dut.ui_in.value = 0
    await ClockCycles(dut.clk, 3)            # the last byte leaves the pipeline
    async def strobes():
        for _ in range(count):
            dut.uio_in.value = EMIT | 8; await ClockCycles(dut.clk, hi)
            dut.uio_in.value = EMIT; await ClockCycles(dut.clk, L - hi)
    cocotb.start_soon(strobes())
    await ClockCycles(dut.clk, 3)            # synchroniser
    for _ in range(count):
        await ClockCycles(dut.clk, L)
        v = int(dut.uo_out.value); out.append(v - (v >> 7 << 8))
    await ClockCycles(dut.clk, 4)
    return out


async def read_acc(dut):
    """Needs a command other than EMIT/GEMIT before it (NOP will do)."""
    v = 0
    for i in range(4):
        dut.uio_in.value = i << 4
        await ClockCycles(dut.clk, 1)
        v |= int(dut.uo_out.value) << 8 * i
    return v - (v >> 31 << 32)


async def result(dut):
    dut.uio_in.value = 0
    await ClockCycles(dut.clk, 1)
    v = int(dut.uo_out.value)
    return v - (v >> 7 << 8)


async def pointer(dut):
    dut.uio_in.value = 1 << 4
    await ClockCycles(dut.clk, 1)
    return int(dut.uo_out.value)


async def config(dut, g):
    await op(dut, NOP)
    for b in g.cfg_bytes(): await op(dut, CFG, b)


async def clear(dut, g, base=0):
    await op(dut, CLEAR, base); g.clear(base)


async def check_lanes(dut, g, where):
    """Every accumulator, by stepping the pointer with EMIT; checks the results too."""
    for _ in range(g.n):
        await op(dut, NOP); a = await read_acc(dut)
        assert a == g.acc and flag(dut) == g.ovf, (where, g.lane, a, g.acc, flag(dut), g.ovf)
        await op(dut, EMIT); r = await result(dut); e = g.emit()
        assert r == e and await pointer(dut) == g.lane, (where, g.lane, r, e)


def s8(r): return r.choice([-128, 127, 0]) if r.random() < .1 else r.randint(-128, 127)


def random_cfg(r):
    g = GoldenPe()
    g.m0 = r.randint(16384, 32767); g.n = r.randint(0, 12); g.zp = r.randint(-128, 127)
    g.act = r.randint(0, 1); g.qmin, g.qmax = sorted(r.randint(-128, 127) for _ in "ab")
    g.q3 = r.randint(0, 255); g.q6 = r.randint(0, 255); g.mhs = r.randint(16384, 32767); g.nhs = r.randint(0, 6)
    return g


@cocotb.test()
async def memory(dut):
    """All 1,024 bytes written and read back; then single-byte writes disturb nothing."""
    await reset(dut); r = random.Random(SEED); g = GoldenEngine(); await clear(dut, g)
    w = [r.randint(0, 255) for _ in range(1024)]
    await stream(dut, LOADW, w)
    for b in w: g.loadw(b)
    await clear(dut, g)
    for k in range(1024):
        await op(dut, EMIT, 1); assert await result(dut) == g.peek(), k
    for _ in range(40):
        await clear(dut, g, r.randint(0, 255))
        for _ in range(r.randint(0, 3)): await op(dut, EMIT, 1); g.peek()
        b = r.randint(0, 255); await op(dut, LOADW, b); g.loadw(b)
    for base in range(256):
        await clear(dut, g, base); await op(dut, EMIT, 1); assert await result(dut) == g.peek()


@cocotb.test()
async def mac_random(dut):
    """Random sizes, bases, configurations; streamed and handshaken bytes mixed."""
    await reset(dut); r = random.Random(SEED + 10); g = GoldenEngine(); await clear(dut, g)
    w = [s8(r) for _ in range(1024)]
    await stream(dut, LOADW, w)
    for b in w: g.loadw(b)
    for it in range(30 * N):
        g.cfg, g.pairs = random_cfg(r), r.randint(0, 3); await config(dut, g)
        await clear(dut, g, r.randint(0, 255))
        for _ in range(r.randint(1, 4)):
            x = [s8(r) for _ in range(r.randint(1, 40))]
            if r.random() < .6: await stream(dut, MAC, x)
            else:
                for b in x: await op(dut, MAC, b)
            for b in x: g.mac(b)
        await check_lanes(dut, g, it)


@cocotb.test()
async def soup(dut):
    """Any command after any other, straight after a stream included."""
    await reset(dut); r = random.Random(SEED + 20); g = GoldenEngine(); await clear(dut, g)
    w = [s8(r) for _ in range(1024)]
    await stream(dut, LOADW, w)
    for b in w: g.loadw(b)
    hits = ends = 0
    for it in range(12 * N):
        g.cfg, g.pairs = random_cfg(r), r.randint(0, 3); await config(dut, g); await clear(dut, g, r.randint(0, 255))
        for _ in range(60):
            k = r.choice("mmmmeegggggnpwc"); d = s8(r)
            if k == "m":
                x = [s8(r) for _ in range(r.randint(1, 9))]; await stream(dut, MAC, x)
                for b in x: g.mac(b)
            elif k == "e": await op(dut, EMIT, d & ~1); assert await result(dut) == g.emit()
            elif k == "g":
                e = g.gemit(); await op(dut, GEMIT, d); v = await result(dut)
                assert flag(dut) == (e is not None) and (e is None or v == e), (it, e, v)
                assert await pointer(dut) == g.lane
                hits += e is not None; ends += e is None
            elif k == "n": await op(dut, NOP, d)
            elif k == "p": await op(dut, EMIT, d | 1); assert await result(dut) == g.peek()
            elif k == "w":
                await op(dut, LOADW, d); g.loadw(d)
            elif r.random() < .4: await clear(dut, g, r.randint(0, 255))
            if k not in "m" or r.random() < .5:
                await op(dut, NOP); assert await read_acc(dut) == g.acc and flag(dut) == g.ovf, (it, k)
    dut._log.info(f"gate: {hits} results, {ends} ends"); assert hits > 10 and ends > 10


@cocotb.test()
async def emit_random(dut):
    """Requantisation at every shift, both activations, big and small accumulators,
    timed bursts and handshakes."""
    await reset(dut); r = random.Random(SEED + 40); g = GoldenEngine(); await clear(dut, g)
    w = [s8(r) for _ in range(1024)]; await stream(dut, LOADW, w)
    for b in w: g.loadw(b)
    for it in range(64 * N):
        g.cfg = random_cfg(r); g.cfg.n = it % 32; g.cfg.nhs = r.randint(0, 31); await config(dut, g)
        await clear(dut, g, r.randint(0, 255)); x = [s8(r) for _ in range(r.choice([1, 2, 5, 60]))]
        await stream(dut, MAC, x)
        for b in x: g.mac(b)
        if it & 32:
            got = await emit_burst(dut, g, 8); want = [g.emit() for _ in range(8)]
            assert got == want, (it, got, want)
        else:
            for _ in range(8):
                await op(dut, NOP); k = await op(dut, EMIT); assert await result(dut) == g.emit(), it
                assert k == emit_clocks(g) + 3, (k, emit_clocks(g), g.cfg.n, g.cfg.nhs, g.cfg.act)


@cocotb.test()
async def products(dut):
    """Every weight x data product on both multipliers (W_STEP shards the weights)."""
    await reset(dut); g = GoldenEngine(pairs=0); g.cfg.n = 0; await config(dut, g)
    for w in range(int(os.environ.get("W_BASE", "0")), 256, int(os.environ.get("W_STEP", "32"))):
        for d in range(256):
            await op(dut, CLEAR, 0)
            if d == 0: await op(dut, LOADW, w); await op(dut, LOADW, w ^ 0xFF); await op(dut, CLEAR, 0)
            await stream(dut, MAC, [d]); await op(dut, NOP)
            a = ((w ^ 128) - 128) * ((d ^ 128) - 128); b = (((w ^ 255) ^ 128) - 128) * ((d ^ 128) - 128)
            assert await read_acc(dut) == a
            if d % 16 == 15:
                await op(dut, EMIT); await op(dut, NOP); assert await read_acc(dut) == b


@cocotb.test()
async def products_odd(dut):
    """Every product on the odd lane, 256 at a time, as a running sum."""
    await reset(dut); g = GoldenEngine(pairs=0); await config(dut, g)
    for w in range(int(os.environ.get("W_BASE", "0")), 256, int(os.environ.get("W_STEP", "32"))):
        await op(dut, CLEAR, 0); g.clear(0); g.mem = [7, w] * 512
        await stream(dut, LOADW, [7, w] * 8); await op(dut, CLEAR, 0); tot = [0, 0]
        for d in range(256):
            if d % 8 == 0 and d: pass
            await stream(dut, MAC, [d]); x = (d ^ 128) - 128
            tot[0] += 7 * x; tot[1] += ((w ^ 128) - 128) * x
            if d % 8 == 7:
                await op(dut, EMIT); await op(dut, NOP); assert await read_acc(dut) == tot[1], (w, d)
                await op(dut, CLEAR, 0); tot = [0, 0]


@cocotb.test()
async def saturate(dut):
    """Both INT32 limits on all eight lanes, set up with RUN (key and weights fixed the data)."""
    await reset(dut); g = GoldenEngine(); await config(dut, g); await clear(dut, g)
    sign = -1 if os.environ.get("NEG") else 1
    w = [-128, 127, -127, 126, -128, 127, 125, -126] * 128
    await stream(dut, LOADW, w)
    for b in w: g.loadw(b)
    await clear(dut, g)
    # -128 x -128 = 2^14, so 2^17 bytes reach the limit
    x = -128 * sign
    if sign < 0: x = 127
    for blk in range(139 if sign < 0 else 134):
        await stream(dut, MAC, [x] * 1000)
    k = (139 if sign < 0 else 134) * 1000
    lim = lambda v: max(-2**31, min(2**31 - 1, v))
    for i in range(8):
        g.lanes[i].acc = lim(w[i] * x * k); g.lanes[i].ovf = int(abs(w[i] * x * k) >= 2**31)
    assert g.ovf
    await check_lanes(dut, g, "sat")
    for d in (x, -x - 1, 1, -1, 127, -128):
        await stream(dut, MAC, [d]); g.ba = 0
        for i in range(8):
            g.lanes[i].acc = lim(g.lanes[i].acc + w[i] * d)
        await check_lanes(dut, g, d)
    await clear(dut, g); await op(dut, NOP); assert flag(dut) == 0


async def run_cmd(dut, key, clocks):
    dut.ui_in.value = key & 0xFF; dut.uio_in.value = RUN
    await ClockCycles(dut.clk, 1)
    dut.uio_in.value = RUN | 8
    await ClockCycles(dut.clk, clocks)
    dut.uio_in.value = RUN
    await ClockCycles(dut.clk, 12)


async def run_setup(dut, r, g):
    await config(dut, g); await clear(dut, g)
    w = [r.randint(-128, 127) for _ in range(1024)]; await stream(dut, LOADW, w)
    for b in w: g.loadw(b)


@cocotb.test()
async def run_match(dut):
    """RUN for random lengths: one byte slot per four clocks begun."""
    await reset(dut); r = random.Random(SEED + 30); g = GoldenEngine(); await run_setup(dut, r, g)
    for it in range(12 * N):
        g.pairs = r.randint(0, 3); await config(dut, g); await clear(dut, g, r.randint(0, 255))
        key, n = r.randint(0, 255), r.randint(1, 700); await run_cmd(dut, key, n)
        for _ in range((n + 3) // 4): g.run(key)
        await check_lanes(dut, g, (it, n))


@cocotb.test()
async def too_fast(dut):
    """Bytes three clocks apart lose some, and the flag says so; CLEAR clears it."""
    await reset(dut); g = GoldenEngine(); await config(dut, g); await clear(dut, g)
    for _ in range(12):
        dut.ui_in.value = 1; dut.uio_in.value = MAC | 8; await ClockCycles(dut.clk, 1)
        dut.uio_in.value = MAC; await ClockCycles(dut.clk, 1)
    await ClockCycles(dut.clk, 10); assert flag(dut) == 1
    await clear(dut, g); await op(dut, NOP); assert flag(dut) == 0


# ---- a real layer -------------------------------------------------------------
def layer():
    v = json.load(open(Path(__file__).parent / "vectors/v5p2_layer0.json")); P = [p["ops"] for p in v["pixels"]]
    W = [[w for w, _ in p[:27]] + [p[-1][0]] for p in P[:16]]; X = [[a for _, a in p[:27]] + [1] for p in P]
    c = v["cfg_bytes"]; g = GoldenPe(); g.m0 = c[0] | c[1] << 8; g.n = c[2] & 31; g.act = c[2] >> 5 & 1
    g.zp, g.qmin, g.qmax = ((b ^ 128) - 128 for b in c[3:6]); g.q3, g.q6 = c[6:8]; g.mhs = c[8] | c[9] << 8; g.nhs = c[10]
    return W, X, g


async def layer_setup(dut, gate_at=None):
    """8 filters of the v5.2 SAR detector's first layer in SRAM, 27 terms + bias each."""
    W, X, c = layer(); g = GoldenEngine(c); await reset(dut); await config(dut, g); await clear(dut, g)
    w = [W[f][k] for k in range(28) for f in range(8)]
    await stream(dut, LOADW, w)
    for b in w: g.loadw(b)
    return g, X


@cocotb.test()
async def real_layer(dut):
    """8 filters x 8 patches = 1,792 MACs, bit-exact, and the time it takes."""
    g, X = await layer_setup(dut); t = [0, 0]; now = lambda: cocotb.utils.get_sim_time("ns") / 10
    for p in range(8):
        a = now(); await clear(dut, g); await stream(dut, MAC, X[p]); b = now()
        for v in X[p]: g.mac(v)
        assert await emit_burst(dut, g, 8) == [g.emit() for _ in range(8)]
        t[0] += b - a; t[1] += now() - b
    dut._log.info(f"REAL clocks: {t[0]:.0f} streaming, {t[1]:.0f} results, {(t[0] + t[1]) / 1792:.2f} per MAC")


@cocotb.test()
async def load_layer(dut):
    """The set-up of real_layer alone, to subtract from its energy."""
    await layer_setup(dut)


@cocotb.test()
async def run_long(dut):
    """20,000 clocks of RUN for power."""
    await reset(dut); r = random.Random(5); g = GoldenEngine(); await run_setup(dut, r, g); await clear(dut, g)
    await run_cmd(dut, 0xA5, 20000)
    for _ in range(5000): g.run(0xA5)
    await check_lanes(dut, g, "long")


@cocotb.test()
async def idle(dut):
    await reset(dut); await op(dut, NOP); await ClockCycles(dut.clk, 20000)


@cocotb.test()
async def sift(dut):
    """Eight lanes that all miss: GEMIT against eight EMITs."""
    await reset(dut); g = GoldenEngine(); g.cfg.n = 5; await config(dut, g); await clear(dut, g)
    await stream(dut, LOADW, [-5] * 8); await clear(dut, g); await stream(dut, MAC, [9])
    a = await op(dut, GEMIT); assert flag(dut) == 0
    b = sum([await op(dut, EMIT) for _ in range(8)])
    dut._log.info(f"SIFT clocks to done: GEMIT {a}, 8 x EMIT {b}")
