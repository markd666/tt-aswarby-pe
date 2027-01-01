/*
 * tt_um_aswarby_engine - INT8 compute-in-stream engine with 1 KB of weights on chip
 *
 * Weights live in an SRAM macro (512 x 16). Each data byte is streamed in once and
 * meets 2, 4, 6 or 8 stored weights, two per clock, on as many 32-bit accumulators
 * ("lanes"). Nothing but data crosses the pins while it runs.
 *
 *   clock 0   SRAM reads weight pair k       (the strobe edge is pair 0)
 *   clock 1   two products                   p0, p1
 *   clock 2   two saturating sums            t (shared with EMIT), t2
 *   clock 3   the sums go back into lanes 2k, 2k+1
 *
 * A pair starts every clock and a byte every four, so a byte never waits. Strobe may
 * be high for two clocks and low for two; done need not be watched while streaming.
 *
 * EMIT requantises one lane and steps to the next, in 7 + ceil(n/4) clocks with a clamp:
 *   T = acc * M0 >> (15+n), four multiplier bits or shifts per clock,
 *   q = clamp8(T + ZP), then clamp(QMIN, QMAX) or:
 *   (hard-swish)  T = |u| * v ; T = T * MHS >> (15+NHS) ; +ZP ; clamp8
 * LSB first with T shifting right. T keeps one fraction bit (the rounding half) and
 * `sticky` remembers whether anything below it was non-zero, which is all that
 * round-half-away-from-zero needs. Hard-swish works on |u| and maps back through
 * one's complement: clamp8(zp - y) == ~clamp8(~zp + y).
 *
 * GEMIT does the same for the next lane whose accumulator is >= 0 and passes over the
 * others at one clock each, before any requantisation. A threshold is a bias: start
 * the accumulator at -threshold and set ZP to the threshold's output value.
 *
 * Accumulators, configuration and q are latches (pe_cells.v). A bank is written in the
 * second half of a clock in which its input is stable and nothing uses its output;
 * src/pe.sdc states exactly that, no more.
 *
 * The arithmetic contract is model/pe_golden.py; RTL follows it, never the other way
 * round.
 *
 * Pin map
 *   ui_in[7:0]   data byte
 *   uio_in[2:0]  command
 *     0 NOP
 *     1 LOADW   weight byte -> SRAM, address + 1
 *     2 MAC     data byte times the next 2 * (pairs+1) weights
 *     3 CLEAR   lanes, flag and lane pointer to 0; weight address to 4 * ui_in
 *     4 CFG     next of eleven config bytes
 *     5 EMIT    next lane's result; with ui_in[0] = 1, the next SRAM byte instead
 *     6 GEMIT   next result that is not below the threshold
 *     7 RUN     MAC over and over while strobe is high, for power and speed tests
 *   uio_in[3]    strobe : may be asynchronous to clk. Hold ui_in and cmd for three
 *                         clocks from its rising edge (MAC, LOADW) or until done
 *   uio_in[5:4]  rd_sel : accumulator byte shown on uo_out
 *   uo_out[7:0]  accumulator byte of the next lane; after EMIT or GEMIT the result, or
 *                with rd_sel != 0 the lane pointer (one past the lane reported)
 *   uio_out[6]   done   : command complete; held until strobe is released
 *   uio_out[7]   flag   : sticky: an accumulator saturated or a strobe came too early.
 *                         After GEMIT: 1 = result, 0 = no lane left
 *
 * Copyright (c) 2026 Mark Shilton
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

module tt_um_aswarby_engine (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

  localparam [2:0] CMD_LOADW = 3'd1, CMD_MAC  = 3'd2, CMD_CLEAR = 3'd3, CMD_CFG = 3'd4,
                   CMD_EMIT  = 3'd5, CMD_GEMIT = 3'd6, CMD_RUN  = 3'd7;

  wire [2:0] cmd    = uio_in[2:0];
  wire [1:0] rd_sel = uio_in[5:4];

  // ---- reset: asserts immediately, releases on a clock edge ------------------
  reg rn_meta, rn;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) {rn, rn_meta} <= 2'b00;
    else        {rn, rn_meta} <= {rn_meta, 1'b1};

  // ---- handshake: two-flop synchroniser; stb_d = this strobe has been accepted --
  wire gck;
  reg [1:0] stb;
  reg       stb_d, stb_q;
  always @(posedge clk or negedge rn)
    if (!rn) stb <= 2'b00;
    else     stb <= {stb[0], uio_in[3]};

  // All eight codes are legal states, so the sequencer cannot lock up.
  localparam [2:0] IDLE = 3'd0,   // the MAC pipeline runs in this state
                   WB   = 3'd1,   // latches close, then done
                   REQ  = 3'd2,   // t = (acc * M0 >> 15+n) + ZP
                   ACT  = 3'd3,   // q = clamp8(t) ; clamp and finish, or t = v
                   MUL  = 3'd4,   // t = |u| * v
                   HSW  = 3'd5,   // t = (t * MHS >> 15+NHS) + ZP
                   SATY = 3'd6,   // t = clamp8(t)
                   SCAN = 3'd7;   // GEMIT: find a lane ; EMIT: SRAM byte read back
  (* fsm_encoding = "none" *) reg [2:0] state;

  // ---- MAC pipeline control: slot = clock within the byte ----------------------
  reg  [1:0] slot, l1, l2, l3;
  reg        v1, v2, v3;
  reg        open;               // a byte is in the pipeline and has not been reported
  wire       idle    = (state == IDLE);
  wire       c_run   = (cmd == CMD_RUN);
  wire       c_mac   = (cmd == CMD_MAC) | c_run;
  wire       pend    = stb[1] & ~stb_d;
  wire       drained = (slot == 2'd0) & ~v1 & ~v2 & ~v3;
  wire       go_mac  = idle & (slot == 2'd0) & c_mac & (pend | (c_run & stb[1]));
  wire       start   = idle & drained & pend & ~c_mac;
  wire       issue   = go_mac | ((slot != 2'd0) & (slot <= pairs));
  wire       lost    = stb_q & ~stb[1] & ~stb_d;      // strobe ended before it was accepted

  always @(posedge gck or negedge rn)
    if (!rn) begin
      {stb_d, stb_q}   <= 2'b00;
      slot             <= 2'd0;
      {v1, v2, v3}     <= 3'd0;
      open             <= 1'b0;
      {l1, l2, l3}     <= 6'd0;
    end else begin
      stb_q        <= stb[1];
      stb_d        <= stb[1] & (stb_d | go_mac | start);
      if (go_mac | (slot != 2'd0)) slot <= slot + 2'd1;
      open         <= go_mac | (open & ~drained);
      {v1, v2, v3} <= {issue, v1, v2};
      {l1, l2, l3} <= {slot, l1, l2};
    end

  // ---- clock gate: between commands only the synchroniser is clocked ----------
  wire busy = ~idle | ~drained | open;
  pe_icg i_top (.clk(clk), .en(busy | pend | (stb[1] ^ stb_q) | (c_run & stb[1]) | ((done | stb_d) & ~stb[1])), .gclk(gck));

  // ---- weight memory -----------------------------------------------------------
  reg  [9:0]  ba;                // byte address
  wire [15:0] dout;
  wire        m_wr = start & (cmd == CMD_LOADW);
  wire        m_rd = start & (cmd == CMD_EMIT) & ui_in[0];
  wire [7:0]  din  = ui_in & {8{cmd == CMD_LOADW}};    // the pins are still while data streams
  wire [15:0] din_d;
  pe_drive #(16) i_din (.a({din, din}), .x(din_d));

  RM_IHPSG13_1P_512x16_c2_bm_bist sram (
      .A_CLK(gck), .A_MEN(issue | m_wr | m_rd), .A_WEN(m_wr), .A_REN(~m_wr),
      .A_ADDR(ba[9:1]), .A_DIN(din_d), .A_BM({{8{ba[0]}}, {8{~ba[0]}}}),
      .A_DLY(1'b1), .A_DOUT(dout),
      .A_BIST_CLK(1'b0), .A_BIST_EN(1'b0), .A_BIST_MEN(1'b0), .A_BIST_WEN(1'b0), .A_BIST_REN(1'b0),
      .A_BIST_ADDR(9'd0), .A_BIST_DIN(16'd0), .A_BIST_BM(16'd0)
  );
  always @(posedge gck or negedge rn)
    if (!rn) ba <= 10'd0;
    else if (start & (cmd == CMD_CLEAR)) ba <= {ui_in, 2'b00};
    else if (issue | m_wr | m_rd) ba <= {ba[9:1] + {8'd0, issue | ba[0]}, ba[0] ^ ~issue};

  // ---- configuration ---------------------------------------------------------
  wire [15:0] m0, mhs;
  wire [4:0]  n, nhs;
  wire        act;
  wire [1:0]  pairs;
  wire [7:0]  zp, lim_lo, lim_hi;

  pe_cfg u_cfg (
      .clk(gck), .rst_n(rn),
      .on(state == WB), .w(cmd == CMD_CFG), .ptr(cnt[3:0]), .data(ui_in),
      .m0(m0), .n(n), .act(act), .zp(zp), .lo(lim_lo), .hi(lim_hi),
      .mhs(mhs), .nhs(nhs), .pairs(pairs)
  );

  // ---- registers -------------------------------------------------------------
  wire [127:0] a_even, a_odd;    // lanes 0, 2, 4, 6 and 1, 3, 5, 7
  reg  [2:0]   lane;             // next lane for EMIT, GEMIT and readback
  reg signed [7:0]  xb;          // data byte
  reg signed [15:0] p0, p1;      // products
  reg signed [32:0] t2;          // sum of the odd lane
  reg signed [33:0] t;         // working register, one fraction bit
  reg               sticky;    // OR of every bit shifted out below t[0]
  reg        [5:0]  cnt;
  wire c_gem = (cmd == CMD_GEMIT);
  wire signed [7:0] q;         // linear point
  reg               ovf, done, show, hit;

  // ---- step control ----------------------------------------------------------
  // A scaling pass is a chain of identical steps, add a multiple and shift right by
  // one, done up to four to the clock. cnt counts steps. REQ multiplies in steps 0-15,
  // shifts n more and adds the zero point (`fin`). HSW multiplies in steps -14 to 1 and
  // shifts to 16+NHS; MUL is the 8 steps before that. Every pass starts with four full
  // groups, so `quad` and `fin` are worked out a clock ahead and the adders start early.
  wire [4:0] sh   = (state == HSW) ? nhs : n;
  wire [5:0] left = {sh[4], ~sh[4], sh[3:0]} - cnt;          // 16 + sh - cnt
  wire       t_on = (state == REQ) | (state == MUL) | (state == HSW);
  reg        quad, fin;                                      // four steps or more to go ; none
  wire [2:0] k    = quad ? 3'd4 : {1'b0, left[1:0]};
  wire [3:0] mbit = (state == REQ) ? m0[{cnt[3:2], 2'b00} +: 4] & {4{cnt[5:4] == 2'b00}}
                                   : t[3:0] & {4{(state == MUL) | (cnt[5:4] == 2'b11)}};

  // ---- activation: one adder, one comparator, one mux for both kinds ---------
  //   clamp       lo = QMIN, hi = QMAX : r = clamp(q, lo, hi)
  //   hard-swish  lo = Q3,   hi = Q6   : u = q - ZP, r = clamp(u + Q3, 0, Q6)

  wire signed [8:0] u   = q + $signed({9{act}} & ~{zp[7], zp}) + $signed({8'd0, act});
  wire              neg = u[8];
  wire        [7:0] mag = u[7:0] ^ {8{neg}};           // |u|, less 1 if negative
  wire signed [9:0] x   = u + (act ? $signed({2'b00, lim_lo}) : ~$signed({{2{lim_lo[7]}}, lim_lo})) + $signed({9'd0, ~act});
  wire signed [9:0] w   = act ? x : {{2{q[7]}}, q};
  wire              low = x[9];
  wire              hig = w > $signed({{2{~act & lim_hi[7]}}, lim_hi});
  wire        [7:0] r   = low ? (act ? 8'd0 : lim_lo) : hig ? lim_hi : w[7:0];

  // ---- MAC stages 1 and 2 ------------------------------------------------------
  wire signed [31:0] ae  = a_even[32*(v2 ? l2 : lane[2:1]) +: 32];
  wire signed [31:0] ao  = a_odd [32*(v2 ? l2 : lane[2:1]) +: 32];
  wire signed [31:0] acc = (lane[0] & ~v2) ? ao : ae;
  wire signed [32:0] s2  = ao + p1;
  always @(posedge gck)
    if (go_mac) xb <= ui_in ^ (a_even[7:0] & {8{c_run}});    // RUN makes its own data
  always @(posedge gck)
    if (v1) begin
      p0 <= $signed(dout[7:0])  * xb;
      p1 <= $signed(dout[15:8]) * xb;
    end
  always @(posedge gck)
    if (v2)         t2 <= s2;
    else if (start) t2 <= 33'd0;

  // ---- the adder -------------------------------------------------------------
  wire signed [34:0] acc_b = {acc[31], acc, 2'b00};
  // The sign of t is the sign of acc, which holds still (HSW: t >= 0). They differ only if
  // the product is 0, and then the half makes no difference.
  wire signed [34:0] zp_b  = {{26{zp[7] ^ inv}}, zp ^ {8{inv}}, ~acc[31] | sticky | (state == HSW)};   // + the rounding half
  wire inv = (state == HSW) & neg;
  wire [34:0] mcand = (state == REQ) ? acc_b : (state == MUL) ? {19'd0, mag, 8'd0} : {3'd0, mhs, 16'd0};
  reg  signed [34:0] b;
  always @* begin
    case (state)
      REQ, HSW: b = fin ? zp_b : mcand & {35{mbit[0]}};
      MUL:      b = mcand & {35{mbit[0]}};
      default:  b = v2 ? acc_b : 35'd0;
    endcase
  end
  wire [34:0] s_i = s & {35{t_on}};              // MAC sums stop here, the other rows stay still
  wire [34:0] tx = v2 ? {{17{p0[15]}}, p0, 2'b00} : t_on ? {t[33], t} : 35'd0;
  wire [34:0] s, s_1, s_2, s_3;
  pe_add #(35) i_s0 (.a(tx),                   .b(b),                       .s(s));
  pe_add #(35) i_s1 (.a({s_i[34], s_i[34:1]}),  .b(mcand & {35{mbit[1]}}),   .s(s_1));
  pe_add #(35) i_s2 (.a({s_1[34], s_1[34:1]}), .b(mcand & {35{mbit[2]}}),   .s(s_2));
  pe_add #(35) i_s3 (.a({s_2[34], s_2[34:1]}), .b(mcand & {35{mbit[3]}}),   .s(s_3));
  // t after k steps, and the bits that fell off on the way
  wire [33:0] t_k  = quad ? s_3[34:1] : (k[1] & k[0]) ? s_2[34:1] : k[1] ? s_1[34:1] : s[34:1];
  wire        st_k = s[0] | ((quad | k[1]) & s_1[0]) | ((quad | (k[1] & k[0])) & s_2[0]) | (quad & s_3[0]);
  wire       ovf_q   = (t[33:7] != {27{t[33]}});
  wire [7:0] t8      = (ovf_q ? {t[33], {7{~t[33]}}} : t[7:0]);

  wire last = (lane == {pairs, 1'b1});
  wire fin_e = (state == ACT & cnt[0] & ~act) | (state == SATY);

  // ---- latch banks -----------------------------------------------------------
  wire g_q;
  pe_pulse i_q   (.clk(gck), .on(state == ACT), .sel(~cnt[0]), .g(g_q));
  pe_latch #(8)  l_q   (.g(g_q), .rst_n(rn), .d(t8), .q(q));
  wire [31:0] sat  = (t[33] ^ t[32])   ? {t[33],  {31{~t[33]}}}  : t[32:1];
  wire [31:0] sat2 = (t2[32] ^ t2[31]) ? {t2[32], {31{~t2[32]}}} : t2[31:0];
  genvar i;
  generate for (i = 0; i < 4; i = i + 1) begin : ga
    wire ge, go;
    wire sel = v3 ? (l3 == i) : (cmd == CMD_CLEAR);
    pe_pulse i_e (.clk(gck), .on(v3 | state == WB), .sel(sel), .g(ge));
    pe_pulse i_o (.clk(gck), .on(v3 | state == WB), .sel(sel), .g(go));
    pe_latch #(32) l_acc (.g(ge), .rst_n(rn), .d(sat),  .q(a_even[32*i +: 32]));
    pe_latch #(32) l_aco (.g(go), .rst_n(rn), .d(sat2), .q(a_odd [32*i +: 32]));
  end endgenerate

  always @(posedge gck or negedge rn)
    if (!rn) begin
      state  <= IDLE;
      t      <= 34'd0;
      sticky <= 1'b0;
      cnt    <= 6'd0;
      quad   <= 1'b1;
      fin    <= 1'b0;
      ovf    <= 1'b0;
      done   <= 1'b0;
      show   <= 1'b0;
      hit    <= 1'b0;
      lane   <= 3'd0;
      hit    <= 1'b0;
    end else begin
      done <= done & stb[1];
      quad <= 1'b1;
      fin  <= 1'b0;
      if (((state == REQ) | (state == HSW)) & ~fin) begin
        quad <= quad & (|left[5:3]);                 // left >= 8
        fin  <= ~quad | (left == 6'd4);
      end
      if (fin_e | (state == SCAN & c_gem & acc[31])) lane <= last ? 3'd0 : lane + 3'd1;
      if ((v3 & ((t[33] ^ t[32]) | (t2[32] ^ t2[31]))) | lost) ovf <= 1'b1;

      case (state)
        IDLE: begin
          if (v2 | start)      t    <= s[34:1];        // accumulator + product, or 0
          if (go_mac | start)  show <= 1'b0;
          if (open & drained & stb[1] & stb_d & ~c_run) done <= 1'b1;   // not for a newer, waiting strobe
          if (start) begin
            sticky <= 1'b0;
            hit    <= 1'b0;
            if (cmd != CMD_CFG) cnt <= 6'd0;
            state  <= (c_gem | m_rd) ? SCAN : (cmd == CMD_EMIT) ? REQ : WB;
            if (cmd == CMD_CLEAR) begin
              ovf  <= 1'b0;
              lane <= 3'd0;
            end
          end
        end

        SCAN:
          if (~c_gem) begin                            // ba has already moved on
            t     <= {26'd0, ba[0] ? dout[7:0] : dout[15:8]};
            show  <= 1'b1;
            done  <= 1'b1;
            state <= IDLE;
          end else if (~acc[31]) state <= REQ;
          else if (last) begin
            show  <= 1'b1;
            done  <= 1'b1;
            state <= IDLE;
          end

        WB: begin
          if (cmd == CMD_CFG) cnt <= (cnt[3:0] == 4'd10) ? 6'd0 : cnt + 6'd1;
          done  <= 1'b1;
          state <= IDLE;
        end

        REQ: begin
          t      <= t_k;
          sticky <= sticky | st_k;
          cnt    <= cnt + {3'd0, k};
          if (fin) begin
            state <= ACT;
            cnt   <= 6'd0;
          end
        end

        ACT: if (!cnt[0]) cnt <= 6'd1;                 // the q latch is open
        else begin
          t   <= {18'd0, r & {8{act & neg}}, r};       // with the missing 1 * v if u < 0
          cnt <= act ? 6'd42 : 6'd0;
          if (act) state <= MUL;
          else begin
            show  <= 1'b1;
            done  <= 1'b1;
            hit   <= c_gem | ovf;
            state <= IDLE;
          end
        end

        MUL: begin
          t   <= t_k;
          cnt <= cnt + 6'd4;
          if (cnt[2]) state <= HSW;                    // cnt == 46
        end

        HSW: begin
          t   <= t_k;
          cnt <= cnt + {3'd0, k};
          if (fin) state <= SATY;
        end

        SATY: begin
          t     <= {26'd0, t8 ^ {8{neg}}};
          cnt   <= 6'd0;
          show  <= 1'b1;
          done  <= 1'b1;
          hit   <= c_gem | ovf;
          state <= IDLE;
        end

      endcase
    end

  // ---- pins ------------------------------------------------------------------
  assign uo_out  = ~show ? acc[8*rd_sel +: 8] : (rd_sel != 2'd0) ? {5'd0, lane} : t[7:0];
  assign uio_out = {show ? hit : ovf, done, {6{rn}}};    // the low six are inputs; rn saves tie cells
  assign uio_oe  = 8'b1100_0000;

  wire _unused = &{ena, uio_in[7:6], 1'b0};

endmodule
