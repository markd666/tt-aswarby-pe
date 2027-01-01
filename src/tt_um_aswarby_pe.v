/*
 * tt_um_aswarby_pe - byte-serial, weight-stationary INT8 processing element
 *
 * One adder does everything. T is the only working register:
 *
 *   MAC           T = weight * data ; acc = sat(acc + T)
 *   EMIT          T = acc * M0 >> (15+n), one multiplier bit per clock,
 *                 q = clamp8(T + ZP), then clamp(QMIN, QMAX) or:
 *   (hard-swish)  T = |u| * v ; T = T * MHS >> (15+NHS) ; +ZP ; clamp8
 *
 * The products are formed LSB-first with T shifting right, so the multiplicand
 * never moves and never needs a copy, and the scaling shift is the same step
 * with a zero operand. T keeps one fraction bit (the rounding half) and
 * `sticky` remembers whether anything below it was non-zero, which is all that
 * round-half-away-from-zero needs: add the half, except on a negative exact tie.
 * Hard-swish works on |u| and maps back through one's complement:
 * clamp8(zp - y) == ~clamp8(~zp + y).
 *
 * Block mode (config byte 2, bit 6) is a 2x2 kernel: two weights by two data
 * bytes on four accumulators, so LOADW, LOADW, MAC, MAC does four MACs in four
 * strobes. Rows are weights, columns are data bytes, and a pointer {col, row}
 * steps by itself; each MAC command runs both weights, one per clock.
 *
 * GEMIT is EMIT with a signed threshold on ui_in. In block mode it goes on from
 * lane to lane and stops at the first result >= threshold, or after lane 3. With
 * the result on show, uio_out[7] is the hit flag and rd_sel != 0 reads the lane
 * pointer, which is already one past the lane reported.
 *
 * RUN repeats the block-mode MAC for as long as strobe is high, one pass of two
 * MACs every three clocks, with no help from the host. The data byte is ui_in
 * XOR the low byte of row 0 in the other column, which no pass writes while it
 * reads. Hold cmd and ui_in for four clocks after dropping strobe.
 *
 * Weights, accumulators, configuration and q are latches (pe_cells.v). A bank is
 * written in the second half of a clock in which its input is stable and nothing
 * uses its output. src/pe.sdc states exactly that, no more.
 *
 * The arithmetic contract is model/pe_golden.py; RTL follows it, never the
 * other way round.
 *
 * Pin map
 *   ui_in[7:0]   data byte (signed weight / activation, or config byte)
 *   uio_in[2:0]  command: 000 NOP / 001 load weight / 010 MAC / 011 clear /
 *                         100 LOAD_CFG / 101 EMIT / 110 GEMIT / 111 RUN
 *   uio_in[3]    strobe : may be asynchronous to clk; hold ui_in and cmd stable
 *                         from strobe high until done
 *   uio_in[5:4]  rd_sel : accumulator byte shown on uo_out
 *   uo_out[7:0]  accumulator byte, or the EMIT result from done until the next
 *                command
 *   uio_out[6]   done   : command complete; held until strobe is released
 *   uio_out[7]   ovf    : sticky accumulator saturation flag (hit flag after GEMIT)
 *
 * Copyright (c) 2026 Mark Shilton
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

module tt_um_aswarby_pe #(
    parameter GATE = 1,     // command 110, GEMIT
    parameter RUN  = 1      // command 111, RUN
) (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

  localparam [2:0] CMD_LOADW = 3'd1, CMD_MAC  = 3'd2, CMD_CLEAR = 3'd3,
                   CMD_CFG   = 3'd4, CMD_EMIT = 3'd5;

  wire [2:0] cmd    = uio_in[2:0];
  wire [1:0] rd_sel = uio_in[5:4];

  // ---- reset: asserts immediately, releases on a clock edge ------------------
  reg rn_meta, rn;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) {rn, rn_meta} <= 2'b00;
    else        {rn, rn_meta} <= {rn_meta, 1'b1};

  // ---- handshake: two-flop synchroniser, then a rising-edge detector ---------
  wire gck;
  // Only the synchroniser runs all the time; stb_d moves with the gated clock,
  // which is on whenever stb[1] and stb_d differ and nothing else is running.
  reg [1:0] stb;
  reg       stb_d;
  always @(posedge clk or negedge rn)
    if (!rn) stb <= 2'b00;
    else     stb <= {stb[0], uio_in[3]};
  always @(posedge gck or negedge rn)
    if (!rn) stb_d <= 1'b0;
    else     stb_d <= stb[1];

  // All eight codes are legal states, so the sequencer cannot lock up.
  localparam [2:0] IDLE = 3'd0,
                   WB   = 3'd1,   // latches close, then done
                   REQ  = 3'd2,   // t = (acc * M0 >> 15+n) + ZP
                   ACT  = 3'd3,   // q = clamp8(t) ; clamp and finish, or t = v
                   MUL  = 3'd4,   // t = |u| * v
                   HSW  = 3'd5,   // t = (t * MHS >> 15+NHS) + ZP
                   SATY = 3'd6,   // t = clamp8(t)
                   MAC2 = 3'd7;   // block mode: second weight, same data
  (* fsm_encoding = "none" *) reg [2:0] state;

  wire c_run  = (RUN != 0) & (cmd == 3'd7);
  wire c_gem  = (GATE != 0) & (cmd == 3'd6);
  wire c_mac  = (cmd == CMD_MAC) | c_run;
  wire c_emit = (cmd == CMD_EMIT) | c_gem;

  // RUN, and GEMIT with lanes left, come back to IDLE without done: start again.
  wire start = stb[1] & (~stb_d | ((c_run | c_gem) & ~done)) & (state == IDLE);

  // ---- clock gate: between commands only the synchroniser is clocked ----------
  pe_icg i_top (.clk(clk), .en(start | (state != IDLE) | ((done | stb_d) & ~stb[1])), .gclk(gck));

  // ---- configuration ---------------------------------------------------------
  wire [15:0] m0, mhs;
  wire [4:0]  n, nhs;
  wire        act, blk;
  wire [7:0]  zp, lim_lo, lim_hi;

  pe_cfg u_cfg (
      .clk(gck), .rst_n(rn),
      .on(state == WB), .w(cmd == CMD_CFG), .ptr(cnt[3:0]), .data(ui_in),
      .m0(m0), .n(n), .act(act), .zp(zp), .lo(lim_lo), .hi(lim_hi),
      .mhs(mhs), .nhs(nhs), .blk(blk)
  );

  // ---- registers -------------------------------------------------------------
  wire [15:0]  w2;             // two weights
  wire [127:0] a4;             // four accumulators, {column, row}
  reg          row, col;       // block-mode pointer, 0 otherwise
  reg signed [33:0] t;         // working register, one fraction bit
  reg               sticky;    // OR of every bit shifted out below t[0]
  reg        [5:0]  cnt;
  wire signed [7:0] q;         // linear point
  reg               ovf, done, show, hit;

  // ---- step control ----------------------------------------------------------
  // A scaling pass multiplies for 16 steps, shifts, and ends by adding the zero
  // point: `en` uses this multiplier bit, `fin` is the final step. REQ counts from
  // 0. HSW counts from -14: 16 multiply steps, then 14+NHS shifts; MUL is the 8
  // steps before that.
  wire [4:0] sh   = (state == HSW) ? nhs : n;
  wire       fin  = (cnt == {sh[4], ~sh[4], sh[3:0]});
  wire       hmul = (cnt[5:4] == 2'b11) | (cnt[5:1] == 5'd0);
  wire       en   = (state == REQ) ? (cnt[5:4] == 2'b00) & m0[cnt[3:0]] : hmul;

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

  // ---- multiplier and lane select ----------------------------------------------
  wire               r_a    = (mac & blk) ? (state == MAC2) : row;
  wire signed [7:0]  weight = (state == MAC2) ? w2[15:8] : w2[7:0];
  wire signed [31:0] acc    = a4[32*{col, r_a} +: 32];
  wire signed [7:0]  data   = ui_in ^ (a4[{~col, 6'd0} +: 8] & {8{c_run}});
  wire signed [15:0] prod   = weight * data;
  wire mac  = (start & c_mac) | (state == MAC2);
  wire t_on = (state == REQ) | (state == MUL) | (state == HSW);

  // ---- the adder -------------------------------------------------------------
  wire signed [34:0] acc_b = {acc[31], acc, 2'b00};
  wire signed [34:0] zp_b  = {{26{zp[7] ^ inv}}, zp ^ {8{inv}}, ~t[33] | sticky};   // + the rounding half
  wire inv = (state == HSW) & neg;
  reg  signed [34:0] b;
  always @* begin
    case (state)
      REQ:     b = fin ? zp_b : en ? acc_b : 35'd0;
      ACT:     b = {18'd0, r & {8{act & neg}}, r, 1'b0};    // the missing 1 * v if u < 0
      MUL:     b = t[0] ? {19'd0, mag, 8'd0} : 35'd0;
      HSW:     b = fin ? zp_b : (en & t[0]) ? {3'd0, mhs, 16'd0} : 35'd0;
      SATY:    b = {26'd0, t8 ^ {8{neg}}, 1'b0};
      default: b = mac ? acc_b : 35'd0;
    endcase
  end
  wire [34:0] tx = mac ? {{17{prod[15]}}, prod, 2'b00} : t_on ? {t[33], t} : 35'd0;
  wire [35:0] c;
  assign c[0] = 1'b0;
  wire signed [34:0] s;
  genvar gi;
  generate for (gi = 0; gi < 35; gi = gi + 1) begin : fa
    wire p = tx[gi] ^ b[gi];
    assign s[gi]   = p ^ c[gi];
    assign c[gi+1] = p ? c[gi] : b[gi];
  end endgenerate
  wire       ovf_acc = s[34] ^ s[33];
  wire       ovf_q   = (t[33:7] != {27{t[33]}});
  wire [7:0] t8      = (ovf_q ? {t[33], {7{~t[33]}}} : t[7:0]);

  // An EMIT steps the pointer when its result is ready.
  wire last  = (state == ACT & cnt[0] & ~act) | (state == SATY);
  wire adv   = blk & last;
  wire above = $signed(s[8:1]) >= $signed(ui_in);
  wire stop  = ~c_gem | above | ~blk | (row & col);

  // ---- latch banks -----------------------------------------------------------
  wire g_q;
  // t holds the sum of the previous clock: in WB the last (or only) one, in MAC2
  // the first. row and col still point at the lane being written.
  wire [1:0] g_w;
  wire [3:0] g_acc;
  pe_pulse i_q   (.clk(gck), .on(state == ACT), .sel(~cnt[0]), .g(g_q));
  pe_latch #(8)  l_q   (.g(g_q), .rst_n(rn), .d(t8), .q(q));
  wire [31:0] sat = (t[33] ^ t[32]) ? {t[33], {31{~t[33]}}} : t[32:1];
  genvar i;
  generate
    for (i = 0; i < 2; i = i + 1) begin : gw
      pe_pulse i_w (.clk(gck), .on(state == WB), .sel((cmd == CMD_LOADW) & (row == i)), .g(g_w[i]));
      pe_latch #(8) l_w (.g(g_w[i]), .rst_n(rn), .d(ui_in), .q(w2[8*i +: 8]));
    end
    for (i = 0; i < 4; i = i + 1) begin : ga
      pe_pulse i_a (.clk(gck), .on(state == WB | state == MAC2), .sel((c_mac | cmd == CMD_CLEAR) & (~c_mac | {col, blk & (state == WB)} == i)), .g(g_acc[i]));
      pe_latch #(32) l_acc (.g(g_acc[i]), .rst_n(rn), .d(sat), .q(a4[32*i +: 32]));
    end
  endgenerate

  always @(posedge gck or negedge rn)
    if (!rn) begin
      state  <= IDLE;
      t      <= 34'd0;
      sticky <= 1'b0;
      cnt    <= 6'd0;
      ovf    <= 1'b0;
      done   <= 1'b0;
      show   <= 1'b0;
      hit    <= 1'b0;
      row    <= 1'b0;
      col    <= 1'b0;
    end else begin
      done <= done & stb[1];
      if (start & (cmd == CMD_CLEAR | ~blk)) begin
        row <= 1'b0;
        col <= 1'b0;
      end else begin
        if ((blk & (state == WB) & (cmd == CMD_LOADW)) | adv) row <= ~row;
        if ((blk & (state == WB) & c_mac) | (adv & row)) col <= ~col;
      end

      case (state)
        IDLE: if (start) begin
          t      <= s[34:1];                           // acc + product, or 0
          sticky <= 1'b0;
          if (cmd != CMD_CFG) cnt <= 6'd0;
          show   <= 1'b0;
          state  <= c_emit ? REQ : (mac & blk) ? MAC2 : WB;
          if (mac)              ovf <= ovf | ovf_acc;
          if (cmd == CMD_CLEAR) ovf <= 1'b0;
        end

        WB: begin
          if (cmd == CMD_CFG) cnt <= (cnt[3:0] == 4'd10) ? 6'd0 : cnt + 6'd1;
          done  <= ~c_run;
          state <= IDLE;
        end

        REQ: begin
          t      <= s[34:1];
          sticky <= sticky | s[0];
          cnt    <= cnt + 6'd1;
          if (fin) begin
            state <= ACT;
            cnt   <= 6'd0;
          end
        end

        ACT: if (!cnt[0]) cnt <= 6'd1;                 // the q latch is open
        else begin
          t   <= s[34:1];
          cnt <= act ? 6'd42 : 6'd0;
          if (act) state <= MUL;
          else begin
            show  <= 1'b1;
            done  <= stop;
            hit   <= c_gem ? above : ovf;
            state <= IDLE;
          end
        end

        MUL: begin
          t   <= s[34:1];
          cnt <= cnt + 6'd1;
          if (cnt[4] & cnt[0]) state <= HSW;           // cnt == 49
        end

        HSW: begin
          t   <= s[34:1];
          cnt <= cnt + 6'd1;
          if (fin) state <= SATY;
        end

        SATY: begin
          t     <= s[34:1];
          cnt   <= 6'd0;
          show  <= 1'b1;
          done  <= stop;
          hit   <= c_gem ? above : ovf;
          state <= IDLE;
        end

        MAC2: begin
          t     <= s[34:1];
          ovf   <= ovf | ovf_acc;
          state <= WB;
        end
      endcase
    end

  // ---- pins ------------------------------------------------------------------
  assign uo_out  = ~show ? acc[8*rd_sel +: 8] : ((GATE != 0) & (rd_sel != 2'd0)) ? {6'd0, col, row} : t[7:0];
  assign uio_out = {((GATE != 0) & show) ? hit : ovf, done, {6{rn}}};    // the low six are inputs; rn saves tie cells
  assign uio_oe  = 8'b1100_0000;

  wire _unused = &{ena, uio_in[7:6], c[35], 1'b0};

endmodule
