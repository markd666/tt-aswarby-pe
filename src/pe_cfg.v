/*
 * pe_cfg - eleven config bytes, loaded in order by LOAD_CFG.
 * Byte layout: GoldenPe.cfg_bytes() in model/pe_golden.py.
 *
 * Every byte is a latch bank with its own write pulse, sent while the host still
 * holds ui_in. Byte 2 bits 7:6 set the lanes: 2 * (pairs+1). QMIN/QMAX (clamp) and Q3/Q6 (hard-swish)
 * are never needed together, so they share storage: byte 2 carries the
 * activation select and decides which pair is kept.
 *
 * Copyright (c) 2026 Mark Shilton
 * SPDX-License-Identifier: Apache-2.0
 */

`default_nettype none

module pe_cfg (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        on,
    input  wire        w,
    input  wire [3:0]  ptr,
    input  wire [7:0]  data,
    output wire [15:0] m0,
    output wire [4:0]  n,
    output wire        act,
    output wire [7:0]  zp,
    output wire [7:0]  lo,        // QMIN, or Q3 for hard-swish
    output wire [7:0]  hi,        // QMAX, or Q6 for hard-swish
    output wire [15:0] mhs,
    output wire [4:0]  nhs,
    output wire [1:0]  pairs
);
  wire [8:0] g;
  pe_pulse g0 (.clk(clk), .on(on), .sel(w & ptr == 4'd0), .g(g[0]));
  pe_pulse g1 (.clk(clk), .on(on), .sel(w & ptr == 4'd1), .g(g[1]));
  pe_pulse g2 (.clk(clk), .on(on), .sel(w & ptr == 4'd2), .g(g[2]));
  pe_pulse g3 (.clk(clk), .on(on), .sel(w & ptr == 4'd3), .g(g[3]));
  pe_pulse g4 (.clk(clk), .on(on), .sel(w & ptr == {2'b01, act, 1'b0}), .g(g[4]));
  pe_pulse g5 (.clk(clk), .on(on), .sel(w & ptr == {2'b01, act, 1'b1}), .g(g[5]));
  pe_pulse g6 (.clk(clk), .on(on), .sel(w & ptr == 4'd8), .g(g[6]));
  pe_pulse g7 (.clk(clk), .on(on), .sel(w & ptr == 4'd9), .g(g[7]));
  pe_pulse g8 (.clk(clk), .on(on), .sel(w & ptr == 4'd10), .g(g[8]));

  pe_latch #(8, 8'h00) l0 (.g(g[0]), .rst_n(rst_n), .d(data), .q(m0[7:0]));
  pe_latch #(8, 8'h40) l1 (.g(g[1]), .rst_n(rst_n), .d(data), .q(m0[15:8]));
  pe_latch #(8, 8'h00) l2 (.g(g[2]), .rst_n(rst_n), .d(data), .q({pairs, act, n}));
  pe_latch #(8, 8'h00) l3 (.g(g[3]), .rst_n(rst_n), .d(data), .q(zp));
  pe_latch #(8, 8'h80) l4 (.g(g[4]), .rst_n(rst_n), .d(data), .q(lo));
  pe_latch #(8, 8'h7F) l5 (.g(g[5]), .rst_n(rst_n), .d(data), .q(hi));
  pe_latch #(8, 8'h00) l6 (.g(g[6]), .rst_n(rst_n), .d(data), .q(mhs[7:0]));
  pe_latch #(8, 8'h40) l7 (.g(g[7]), .rst_n(rst_n), .d(data), .q(mhs[15:8]));
  pe_latch #(5, 5'h00) l8 (.g(g[8]), .rst_n(rst_n), .d(data[4:0]), .q(nhs));
endmodule
