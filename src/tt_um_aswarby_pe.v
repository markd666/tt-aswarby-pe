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
 * The arithmetic contract is model/pe_golden.py; RTL follows it, never the
 * other way round.
 *
 * Pin map
 *   ui_in[7:0]   data byte (signed weight / activation, or config byte)
 *   uio_in[2:0]  command: 000 NOP / 001 load weight / 010 MAC / 011 clear /
 *                         100 LOAD_CFG / 101 EMIT / 11x reserved (NOP)
 *   uio_in[3]    strobe : may be asynchronous to clk; hold ui_in and cmd stable
 *                         from strobe high until done
 *   uio_in[5:4]  rd_sel : accumulator byte shown on uo_out
 *   uo_out[7:0]  accumulator byte, or the EMIT result from done until the next
 *                command
 *   uio_out[6]   done   : command complete; held until strobe is released
 *   uio_out[7]   ovf    : sticky accumulator saturation flag
 *
 * Copyright (c) 2026 Mark Shilton
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

module tt_um_aswarby_pe (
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
  reg [2:0] stb;
  always @(posedge clk or negedge rn)
    if (!rn) stb <= 3'b000;
    else     stb <= {stb[1:0], uio_in[3]};

  // All eight codes are legal states, so the sequencer cannot lock up.
  localparam [2:0] IDLE = 3'd0,
                   ACC  = 3'd1,   // acc = sat(acc + t)
                   REQ  = 3'd2,   // t = (acc * M0 >> 15+n) + ZP
                   SATQ = 3'd3,   // q = clamp8(t)
                   ACT  = 3'd4,   // clamp q and finish, or set up hard-swish
                   MUL  = 3'd5,   // t = |u| * v
                   HSW  = 3'd6,   // t = (t * MHS >> 15+NHS) + ZP
                   SATY = 3'd7;   // q = clamp8(t)
  (* fsm_encoding = "none" *) reg [2:0] state;

  wire start = stb[1] & ~stb[2] & (state == IDLE);

  // ---- configuration ---------------------------------------------------------
  wire [15:0] m0, mhs;
  wire [4:0]  n, nhs;
  wire        act;
  wire [7:0]  zp, qmin, qmax, q3, q6;

  pe_cfg u_cfg (
      .clk(clk), .rst_n(rn),
      .en(start), .is_cfg(cmd == CMD_CFG), .data(ui_in),
      .m0(m0), .n(n), .act(act), .zp(zp), .qmin(qmin), .qmax(qmax),
      .q3(q3), .q6(q6), .mhs(mhs), .nhs(nhs)
  );

  // ---- registers -------------------------------------------------------------
  reg signed [7:0]  weight;
  reg signed [31:0] acc;
  reg signed [33:0] t;         // working register, one fraction bit
  reg               sticky;    // OR of every bit shifted out below t[0]
  reg        [5:0]  cnt;
  reg signed [7:0]  q;         // linear point, then |u|, then the EMIT result
  reg               neg;       // hard-swish: u was negative
  reg               en, fin;   // step controls for the next clock
  reg               ovf, done, show;

  // ---- step control ----------------------------------------------------------
  // A scaling pass multiplies for 16 steps, shifts, and ends by adding the zero
  // point. `en` (use this multiplier bit) and `fin` (final step) are registered,
  // so cnt runs one step ahead of the datapath and never sits in the adder path.
  // REQ spends its first step adding nothing to t = 0. HSW is prepared from
  // cnt = -14: 16 multiply steps, then 14+NHS shifts; MUL is the 8 steps before.
  wire [4:0] sh   = (state == HSW) ? nhs : n;
  wire       last = (cnt == {sh[4], ~sh[4], sh[3:0]});
  wire       hmul = (cnt[5:4] == 2'b11) | (cnt[5:1] == 5'd0);

  // ---- hard-swish operands: u = q - ZP, v = clamp(u + Q3, 0, Q6) -------------
  wire signed [8:0] u = q - $signed(zp);
  wire signed [9:0] x = u + $signed({2'b00, q3});
  wire        [7:0] v = x[9] ? 8'd0 : (x[8:0] > {1'b0, q6}) ? q6 : x[7:0];

  // ---- the adder -------------------------------------------------------------
  wire signed [34:0] acc_b = {acc[31], acc, 2'b00};
  wire signed [34:0] zp_b  = {{26{zp[7] ^ neg}}, zp ^ {8{neg}}, ~t[33] | sticky};   // + the rounding half
  reg  signed [34:0] b;
  always @* begin
    case (state)
      REQ:     b = fin ? zp_b : en ? acc_b : 35'd0;
      MUL:     b = t[0] ? {19'd0, q, 8'd0} : 35'd0;
      HSW:     b = fin ? zp_b : (en & t[0]) ? {3'd0, mhs, 16'd0} : 35'd0;
      default: b = acc_b;
    endcase
  end
  // Carry-select: both upper halves are formed while the lower one ripples.
  wire [34:0] tx = {t[33], t};
  wire [17:0] lo = tx[16:0] + b[16:0];
  wire [17:0] h0 = tx[34:17] + b[34:17];
  wire [17:0] h1 = tx[34:17] + b[34:17] + 18'd1;
  wire signed [34:0] s = {lo[17] ? h1 : h0, lo[16:0]};

  wire       ovf_acc = s[34] ^ s[33];
  wire       ovf_q   = (t[33:7] != {27{t[33]}});
  wire [7:0] t8      = (ovf_q ? {t[33], {7{~t[33]}}} : t[7:0]) ^ {8{neg}};

  wire signed [15:0] prod = weight * $signed(ui_in);

  always @(posedge clk or negedge rn)
    if (!rn) begin
      state  <= IDLE;
      weight <= 8'd0;
      acc    <= 32'd0;
      t      <= 34'd0;
      sticky <= 1'b0;
      cnt    <= 6'd0;
      q      <= 8'd0;
      neg    <= 1'b0;
      en     <= 1'b0;
      fin    <= 1'b0;
      ovf    <= 1'b0;
      done   <= 1'b0;
      show   <= 1'b0;
    end else begin
      done <= done & stb[1];

      case (state)
        IDLE: if (start) begin
          t      <= (cmd == CMD_MAC) ? {{16{prod[15]}}, prod, 2'b00} : 34'd0;
          sticky <= 1'b0;
          cnt    <= 6'd0;
          neg    <= 1'b0;
          en     <= 1'b0;
          fin    <= 1'b0;
          show   <= 1'b0;
          case (cmd)
            CMD_MAC:  state <= ACC;
            CMD_EMIT: state <= REQ;
            default:  done  <= 1'b1;
          endcase
          if (cmd == CMD_LOADW) weight <= ui_in;
          if (cmd == CMD_CLEAR) begin
            acc <= 32'd0;
            ovf <= 1'b0;
          end
        end

        ACC: begin
          acc   <= ovf_acc ? {s[34], {31{~s[34]}}} : s[33:2];
          ovf   <= ovf | ovf_acc;
          done  <= 1'b1;
          state <= IDLE;
        end

        REQ: begin
          t      <= s[34:1];
          sticky <= sticky | s[0];
          cnt    <= cnt + 6'd1;
          en     <= (cnt[5:4] == 2'b00) & m0[cnt[3:0]];
          fin    <= last;
          if (fin) state <= SATQ;
        end

        SATQ: begin
          q     <= t8;
          state <= ACT;
        end

        ACT: if (act) begin
          neg   <= u[8];
          q     <= u[7:0] ^ {8{u[8]}};                 // |u|, less 1 if negative
          t     <= {18'd0, v & {8{u[8]}}, v};          // the missing 1 * v
          cnt   <= 6'd43;
          state <= MUL;
        end else begin
          q     <= (q < $signed(qmin)) ? qmin : (q > $signed(qmax)) ? qmax : q;
          show  <= 1'b1;
          done  <= 1'b1;
          state <= IDLE;
        end

        MUL: begin
          t   <= s[34:1];
          cnt <= cnt + 6'd1;
          en  <= hmul;
          if (cnt[4] & cnt[1]) state <= HSW;           // cnt == 50
        end

        HSW: begin
          t   <= s[34:1];
          cnt <= cnt + 6'd1;
          en  <= hmul;
          fin <= last;
          if (fin) state <= SATY;
        end

        SATY: begin
          q     <= t8;
          show  <= 1'b1;
          done  <= 1'b1;
          state <= IDLE;
        end
      endcase
    end

  // ---- pins ------------------------------------------------------------------
  assign uo_out  = show ? q : acc[8*rd_sel +: 8];
  assign uio_out = {ovf, done, 6'd0};
  assign uio_oe  = 8'b1100_0000;

  wire _unused = &{ena, uio_in[7:6], 1'b0};

endmodule
